"""Run policy inference on a LeRobot observation or export recorded SONIC commands."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import yaml

from sonic_bridge import CAMERAS, ObservationHistory

MERGED_CAMERAS = ("head_left", "wrist_left", "wrist_right")


def read_recording(checkpoint, dataset, episode_index, tick):
    config = yaml.safe_load((checkpoint.parents[1] / "config.yaml").read_text())
    # Cosmos3EdgePolicy: past frames from framework.world_model; QwenGR00T / QwenGR00T_Regressor: the current frame only
    world_model = config["framework"].get("world_model") or {"fps": 1, "past_frames": 0}
    stride = round(world_model["fps"] / world_model.get("video_fps", world_model["fps"]))
    size = config["datasets"]["vla_data"]["obs_image_size"]
    history = ObservationHistory(world_model.get("past_frames", 0), stride, image_size=size)
    modalities = json.loads((dataset / "meta/modality.json").read_text())
    info = json.loads((dataset / "meta/info.json").read_text())
    chunk_index = episode_index // info.get("chunks_size", 1000)
    episode = f"episode_{episode_index:06d}"
    chunk = f"chunk-{chunk_index:03d}"
    table = pq.read_table(dataset / "data" / chunk / f"{episode}.parquet", columns=["observation.state", "task_index", "frame_index"])
    if not 0 <= tick < len(table):
        raise ValueError(f"tick must be in [0, {len(table) - 1}]")
    tasks = {item["task_index"]: item["task"] for item in (
        json.loads(line) for line in (dataset / "meta/tasks.jsonl").read_text().splitlines()
    )}
    frames = sorted({max(0, tick + offset) for offset in history.offsets})
    # the merged microwave dataset names the cameras head_left / wrist_left / wrist_right (same order as CAMERAS)
    keys = CAMERAS if CAMERAS[0] in modalities["video"] else MERGED_CAMERAS
    captures = {
        name: cv2.VideoCapture(str(dataset / "videos" / chunk / modalities["video"][key]["original_key"] / f"{episode}.mp4"))
        for name, key in zip(CAMERAS, keys)
    }
    try:
        for frame in frames:
            views = {}
            for name, capture in captures.items():
                # the row's frame in the source video: pose-only copies leave rows out
                video_frame = table["frame_index"][frame].as_py()
                capture.set(cv2.CAP_PROP_POS_FRAMES, video_frame)
                ok, bgr = capture.read()
                if not ok:
                    raise RuntimeError(f"could not read {name} frame {video_frame}")
                views[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            state = np.asarray(table["observation.state"][frame].as_py(), dtype=np.float32)
            groups = [
                state[modalities["state"][key]["start"]:modalities["state"][key]["end"]]
                for key in ("body_q", "left_hand", "right_hand", "pantilt")
            ]
            history.push(frame, views, *groups)
    finally:
        for capture in captures.values():
            capture.release()
    return history.example(tasks[table["task_index"][tick].as_py()])


def read_recorded_sonic_actions(dataset, episode_index, tick):
    from examples.realRobots.G1_microwave_kimbap.prepare_g1_kimbap import modality, sonic_action_table

    info = json.loads((dataset / "meta/info.json").read_text())
    original_fields = json.loads((dataset / "meta/modality.json").read_text())
    fields = modality(original_fields, sonic_tokens=True)
    episode = info["data_path"].format(
        episode_chunk=episode_index // info["chunks_size"], episode_index=episode_index,
    )
    table = sonic_action_table(dataset / episode, fields["state"], fields["action"])
    if not 0 <= tick < len(table) - 1:
        raise ValueError(f"tick must be in [0, {len(table) - 2}]")
    indices = np.minimum(np.arange(tick + 1, tick + 51), len(table) - 1)
    actions = np.asarray(table["action"].take(indices).to_pylist(), dtype=np.float32)
    raw_state = np.asarray(table["observation.state"][tick].as_py(), dtype=np.float32)
    state = np.concatenate([raw_state[f["start"]:f["end"]] for f in fields["state"].values()])
    actions = np.concatenate([actions[:, f["start"]:f["end"]] for f in fields["action"].values()], axis=1)
    root = original_fields["state"]["g1.observation.robot.base_quat"]
    velocity = original_fields["state"]["g1.observation.robot.body_dq"]
    return dict(
        actions=actions, state=state, tick=tick,
        base_quat=raw_state[root["start"]:root["end"]],
        body_dq=raw_state[velocity["start"]:velocity["end"]],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--recorded-sonic", action="store_true", help="export controller actions from the original split")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--tick", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-host", help="query an already running policy server")
    parser.add_argument("--policy-port", type=int, default=10093)
    parser.add_argument("--bf16", action="store_true", help="local policy in bf16 (server_policy.py --use_bf16)")
    args = parser.parse_args()
    if args.recorded_sonic:
        capture = read_recorded_sonic_actions(args.dataset, args.episode, args.tick)
        np.savez(args.output, **capture)
        print(f"Recorded SONIC actions {capture['actions'].shape} saved to {args.output}")
        return
    example = read_recording(args.checkpoint, args.dataset, args.episode, args.tick)
    state = example["state_raw"].copy()
    if args.policy_host:
        from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

        policy = WebsocketClientPolicy(host=args.policy_host, port=args.policy_port)
        try:
            start = time.perf_counter()
            response = policy.predict_action({"examples": [example]})
            if not response["ok"]:
                raise RuntimeError(response["error"])
            actions = response["data"]["actions"][0]
        finally:
            policy.close()
    else:
        from deployment.model_server.policy_wrapper import PolicyServerWrapper

        torch.manual_seed(0)
        policy = PolicyServerWrapper(str(args.checkpoint), use_bf16=args.bf16)
        start = time.perf_counter()
        actions = policy.predict_action([example])["actions"][0]
    inference_sec = time.perf_counter() - start
    np.savez(args.output, actions=actions, state=state, tick=args.tick, inference_sec=inference_sec)
    print(f"Policy prediction {actions.shape} in {inference_sec:.3f} s saved to {args.output}")


if __name__ == "__main__":
    main()
