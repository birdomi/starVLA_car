"""HumanoidDojo evaluate.py adapter for a starVLA checkpoint (Main contract: RGB 480 x 640 x 3, 46-D state ->
[action_horizon, 78] = SONIC motion token 64 + Dex3 hand targets 14, physical units).

    cd /mnt/DATA2/yyg/HumanoidDojo-Benchmark
    python3 -I -B evaluate.py run --task H10 --episodes 5 \
        --model-config <this dir>/model.json --checkpoint <dir holding checkpoint.json>

The policy runs in the starVLA Conda env (model.json policy_python). The evaluator replans every 10 control steps
(execute_steps_per_replan) and executes the first 10 rows of the returned chunk; every call brings the camera frame of
that step, so the frames of the earlier calls are exactly the model's history frames (t-40 .. t-10 for a model with
4 past frames 10 steps apart). Before 40 steps have passed, the episode's first frame fills the missing ones, as the
training loader does. The hand columns are returned in the training data's order (thumb-first, the controller's).
"""

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]

REPLAN_STEPS = 10  # HumanoidDojo's execute_steps_per_replan


def checkpoint_file(path):
    """evaluate.py takes a directory of plain files only (no links): one holding checkpoint.json
    {"path": "<run>/checkpoints/steps_N_pytorch_model.pt"}, so the checkpoint stays in its run directory, where its
    config is found. A .pt file itself is also accepted."""
    path = Path(path)
    if path.is_dir():
        path = Path(json.loads((path / "checkpoint.json").read_text())["path"])
    return path


def create_policy(config):
    return StarVLADojoPolicy(config)


class StarVLADojoPolicy:
    def __init__(self, config):
        os.chdir(REPO)  # the checkpoint's config names the base weights relative to the repository
        sys.path.insert(0, str(REPO))
        import numpy as np
        import torch
        from deployment.model_server.policy_wrapper import PolicyServerWrapper

        self.np, self.torch = np, torch
        parameters = dict(config.get("parameters") or {})
        overrides = [item for item in parameters.get("config_overrides", []) if item]
        self.wrapper = PolicyServerWrapper(str(checkpoint_file(config["checkpoint"])), device="cuda:0",
                                           config_overrides=overrides or None)
        world_model = self.wrapper._model_cfg["framework"].get("world_model") or {"fps": 50}
        stride = round(float(world_model["fps"]) / float(world_model.get("video_fps", world_model["fps"])))
        if float(world_model["fps"]) != 50 or stride % REPLAN_STEPS:
            raise ValueError(f"the model's frames ({world_model['fps']} Hz, every {stride} steps) do not fall on the "
                             f"evaluator's observations (50 Hz, every {REPLAN_STEPS} steps)")
        self.past = int(world_model.get("past_frames", 0))
        self.every = stride // REPLAN_STEPS  # calls between two history frames
        self.offsets = [-stride * k for k in range(self.past, 0, -1)] + [0]
        self.horizon = int(config["model"]["action_horizon"])
        if int(self.wrapper.metadata["action_chunk_size"]) < self.horizon:
            raise ValueError(f"model.json action_horizon {self.horizon} exceeds the checkpoint's chunk "
                             f"{self.wrapper.metadata['action_chunk_size']}")
        self.inference_steps = int(parameters.get("num_inference_timesteps", 0)) or None
        self.frames, self.instruction = [], None

    def reset(self, episode):
        self.instruction = str(episode["instruction"]).strip()
        self.frames = []

    def predict(self, observation):
        np, torch = self.np, self.torch
        self.frames.append(np.asarray(observation["rgb"], dtype=np.uint8))
        now = len(self.frames) - 1
        picked = [self.frames[max(now - self.every * k, 0)] for k in range(self.past, -1, -1)]
        torch.manual_seed(int(observation["seed"]) % 2**63)
        example = {"image": picked, "frame_offsets": list(self.offsets),
                   "state_raw": np.asarray(observation["state"], dtype=np.float32), "lang": self.instruction}
        kwargs = {"num_inference_timesteps": self.inference_steps} if self.inference_steps else {}
        actions = np.asarray(self.wrapper.predict_action([example], **kwargs)["actions"][0], dtype=np.float32)
        # keep only the frames a later call can still pick
        drop = len(self.frames) - 1 - self.every * self.past
        if drop > 0:
            self.frames[1:drop] = [None] * (drop - 1)  # frame 0 fills the history at the episode start only
        return actions[: self.horizon]

    def close(self):
        pass
