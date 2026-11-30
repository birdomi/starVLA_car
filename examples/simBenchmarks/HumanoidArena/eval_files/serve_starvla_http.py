"""HumanoidArena policy server for a starVLA checkpoint: the HTTP contract of the benchmark's
lerobot/scripts/serve_lerobot_vla_http.py, so that its evaluators (eval_vla_suite*.py) can start it in place of the
LeRobot server (see run_eval.sh).

    python serve_starvla_http.py --policy-path <run>/checkpoints/steps_N_pytorch_model.pt --device cuda:0 --port 18443

  POST /reset {"seed": int?}            start of an episode: clears the frame history, seeds the sampling noise
  POST /infer {"observation": {"images": {"front": {"shape", "dtype", "data_b64"}}, "state": [64]}, "task": str, ...}
       -> {"action": [40], "action_chunk": [n][40], "chunk_size": n}

The evaluator asks for a chunk when it has executed the previous one, step by step, and it renders the camera only
then. The server therefore decides the replanning period: it returns the first HA_EXECUTE_STEPS rows (default 12 =
0.24 s) of the 100-step chunk, row 0 being the command of the step that starts at the observation. The model's
history frames (t-48 .. t-12 control steps) come from the observations of the earlier calls of the episode, found by
their step count; with the default period they sit exactly at the trained offsets. Before 48 steps have passed, the
first frame of the episode fills the missing ones, as the training loader does.

Environment: HA_EXECUTE_STEPS, HA_INFERENCE_STEPS (denoising steps, default: the checkpoint's), HA_INSTRUCTION
(overrides the instruction looked up from the benchmark's task name), HA_CONFIG_OVERRIDES (comma-separated KEY=VALUE
overrides of the checkpoint's config, e.g. framework.world_model.weights_dtype=bfloat16 to halve the memory),
HA_GPU_MEMORY_GB (upper limit of this server's GPU memory: past it the server fails instead of taking memory from a
training run on the same GPU).
"""

import argparse
import base64
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
os.chdir(REPO)  # the checkpoint's config names the base weights relative to the repository
sys.path.insert(0, str(REPO))

import numpy as np
import torch

# benchmark task name -> the instruction of its released dataset (meta/tasks.parquet)
INSTRUCTIONS = {
    "Isaac-Move-Open-Door-G129-Dex3-Wholebody": "Open the door.",
    "Isaac-Move-PickPlace-DoubleDesk-G129-Dex3-Wholebody": "Put the hammer from the right table into the basket on the left table.",
    "Isaac-Move-Football-Single-G129-Dex3-Wholebody": "Kick the football into the goal.",
    "Isaac-Move-ArtVIP-Livingroom-GrapCup-G129-Dex3-Wholebody": "Place the orange drink can on the table into the basket on the tea table.",
    "Isaac-Move-PickPlace-Box-G129-Dex3-Wholedoby": "Move the box from the table onto the shelf.",
    "Isaac-Move-Boxing-Bag-G129-Dex3-Wholebody": "Strike the green markers on the punching bag.",
    "Isaac-Move-Sit-Sofa-G129-Dex3-Wholebody": "Sit on the sofa.",
    "Isaac-Move-SmallWarehouse-VisionNavigation-G129-Dex3-Wholebody": "Avoid obstacles and move to the yellow marked area.",
}


class Policy:
    """The checkpoint plus the episode's frame history."""

    def __init__(self, checkpoint: str, device: str):
        from deployment.model_server.policy_wrapper import PolicyServerWrapper

        limit = float(os.environ.get("HA_GPU_MEMORY_GB", "0"))
        if limit > 0 and device.startswith("cuda"):
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(limit * 2**30 / total, 1.0), device)
        overrides = [item for item in os.environ.get("HA_CONFIG_OVERRIDES", "").split(",") if item]
        self.wrapper = PolicyServerWrapper(checkpoint, device=device, config_overrides=overrides or None)
        # frameworks without a video clip (no world_model section, e.g. QwenGR00T) see the current frame only
        world_model = self.wrapper._model_cfg["framework"].get("world_model") or {"fps": 1}
        stride = round(float(world_model["fps"]) / float(world_model.get("video_fps", world_model["fps"])))
        self.offsets = [-stride * k for k in range(int(world_model.get("past_frames", 0)), 0, -1)] + [0]
        self.horizon = int(self.wrapper.metadata["action_chunk_size"])
        self.execute_steps = min(int(os.environ.get("HA_EXECUTE_STEPS", "12")), self.horizon)
        self.inference_steps = int(os.environ.get("HA_INFERENCE_STEPS", "0")) or None
        heads = self.wrapper.metadata.get("action_heads") or [None]
        self.action_head = heads[0]
        self.instruction = os.environ.get("HA_INSTRUCTION", "").strip() or None
        self.lock = threading.Lock()
        self.resets = self.calls = 0
        self.reset(None)
        print(
            f"[starvla_server] {checkpoint}: chunk {self.horizon}, returns {self.execute_steps} steps per call, "
            f"frames at {self.offsets}, head {self.action_head}, denoising steps {self.inference_steps or 'default'}",
            flush=True,
        )

    def reset(self, seed):
        with self.lock:
            self.step, self.frames = 0, {}  # control steps since the episode start -> the camera frame seen there
            self.resets += 1
            torch.manual_seed(0 if seed is None else int(seed))

    def infer(self, image: np.ndarray, state: np.ndarray, task) -> np.ndarray:
        with self.lock:
            self.frames[self.step] = image
            seen = sorted(self.frames)
            # the newest frame at or before each wanted step; the episode's first frame before its start
            picked = [self.frames[max([s for s in seen if s <= max(self.step + offset, 0)])] for offset in self.offsets]
            instruction = self.instruction or INSTRUCTIONS.get(str(task or "").strip(), str(task or "").strip())
            example = {"image": picked, "frame_offsets": list(self.offsets), "state_raw": state, "lang": instruction}
            kwargs = {"action_head": self.action_head} if self.action_head else {}
            if self.inference_steps:
                kwargs["num_inference_timesteps"] = self.inference_steps
            start = time.perf_counter()
            actions = self.wrapper.predict_action([example], **kwargs)["actions"][0]
            chunk = np.asarray(actions[: self.execute_steps], dtype=np.float32)
            if not np.isfinite(chunk).all():
                raise RuntimeError("the policy returned non-finite actions")
            self.calls += 1
            if self.calls <= 2 or self.calls % 50 == 0:
                print(
                    f"[starvla_server] infer {self.calls}: step {self.step}, image {image.shape}, instruction "
                    f"{instruction!r}, {time.perf_counter() - start:.2f} s",
                    flush=True,
                )
            for old in [s for s in seen if s < self.step + self.execute_steps + self.offsets[0]]:
                del self.frames[old]
            self.step += len(chunk)
            return chunk


def make_handler(policy: Policy):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/reset":
                    policy.reset(payload.get("seed"))
                    print(f"[starvla_server] reset {policy.resets} seed={payload.get('seed')}", flush=True)
                    return self._send(200, {"ok": True})
                if self.path != "/infer":
                    return self._send(404, {"error": f"unknown path: {self.path}"})
                front = payload["observation"]["images"]["front"]
                image = np.frombuffer(base64.b64decode(front["data_b64"]), dtype=np.dtype(front["dtype"]))
                image = image.reshape(front["shape"]).copy()
                state = np.asarray(payload["observation"]["state"], dtype=np.float32)
                chunk = policy.infer(image, state, payload.get("task", payload.get("task_name")))
                self._send(200, {"action": chunk[0].tolist(), "action_chunk": chunk.tolist(), "chunk_size": int(len(chunk))})
            except BrokenPipeError:
                pass
            except Exception as exc:
                traceback.print_exc()
                try:
                    self._send(500, {"error": str(exc)})
                except BrokenPipeError:
                    pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy-path", required=True, help="starVLA checkpoint (.pt) inside its run directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8443)
    args = parser.parse_args()
    policy = Policy(args.policy_path, args.device)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(policy))
    print(f"[starvla_server] serving on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
