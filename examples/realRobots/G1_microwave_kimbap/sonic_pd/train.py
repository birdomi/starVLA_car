"""Fine-tune a Cosmos joint-reference readout on 0901 using only frozen SONIC PD loss."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from frozen_sonic import ACTION_SCALE, DEFAULT_Q, ORDER, FrozenSonic


HORIZON = 100
LOSS_TICKS = HORIZON - 45
FRAME_OFFSETS = (-48, -36, -24, -12, 0)
BODY_Q = np.r_[30:42, 75:78, 9:16, 54:61]
BODY_DQ = np.r_[42:54, 78:81, 16:23, 61:68]
BODY_ACTION = np.r_[16:28, 42:45, 2:9, 28:35]
CAMERAS = ("head_center", "wrist_left", "wrist_right")


def _matrix(column):
    column = column.combine_chunks()
    return column.values.to_numpy().reshape(len(column), -1)


def _frames(video, tick, stereo):
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video}")
    try:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, tick + FRAME_OFFSETS[0]):
            raise RuntimeError(f"Could not seek to the clip for tick {tick} in {video}")
        frames = []
        for offset in range(FRAME_OFFSETS[0], 1):
            if offset not in FRAME_OFFSETS:
                if not capture.grab():
                    raise RuntimeError(f"Video ended while seeking to {tick} in {video}")
                continue
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Missing frame {tick+offset} in {video}")
            if stereo:
                frame = frame[:, :frame.shape[1]//2]
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        return frames
    finally:
        capture.release()


def _sample(split, episode, rng, normalize, training):
    episode_id = episode["episode_index"]
    chunk = f"chunk-{episode_id//1000:03d}"
    filename = f"episode_{episode_id:06d}"
    table = pq.read_table(split/"data"/chunk/f"{filename}.parquet",
                          columns=["observation.state", "action", "frame_index"])
    states, actions = (_matrix(table[key]) for key in ("observation.state", "action"))
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(len(states)))
    pd = actions[:, BODY_ACTION]
    if training:
        candidates = rng.integers(-FRAME_OFFSETS[0], len(states)-HORIZON, 8)
        change = abs(pd[candidates[:, None]+np.arange(1, LOSS_TICKS+1)]
                     - pd[candidates[:, None]+np.arange(LOSS_TICKS)])
        tick = int(candidates[np.mean(change, axis=(1, 2)).argmax()])
    else:
        tick = int(rng.integers(-FRAME_OFFSETS[0], len(states)-HORIZON))
    q, dq = states[:, BODY_Q], states[:, BODY_DQ]
    raw = ((pd-DEFAULT_Q)/ACTION_SCALE)[:, ORDER]
    quat = states[:, 3:7]
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    ids = tick + np.arange(1, LOSS_TICKS+1)
    recent = ids[:, None] + np.arange(-9, 1)
    history = ids[:, None] + np.arange(-10, 0)
    rotations = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    feedback = np.concatenate((
        states[recent, :3].reshape(-1, 30),
        (q-DEFAULT_Q)[recent][..., ORDER].reshape(-1, 290),
        dq[recent][..., ORDER].reshape(-1, 290),
        raw[history].reshape(-1, 290),
        (-rotations[:, 2])[recent].reshape(-1, 30),
    ), axis=-1).astype(np.float32)

    heading = 2 * np.arctan2(quat[tick, 3], quat[tick, 0])
    heading_rotation = Rotation.from_euler("z", heading).as_matrix()
    anchor = (rotations[ids].transpose(0, 2, 1) @ heading_rotation).astype(np.float32)
    observation = np.r_[q[tick], states[tick, 24:30], states[tick, 69:75], states[tick, 7:9]]
    views = []
    for camera in CAMERAS:
        video = split/"videos"/chunk/f"observation.images.{camera}"/f"{filename}.mp4"
        views.extend(_frames(video, tick, stereo=camera=="head_center"))
    example = {
        "image": views,
        "frame_offsets": list(FRAME_OFFSETS) * len(CAMERAS),
        "lang": episode["tasks"][0],
        "state": normalize.apply_state(observation),
    }
    return example, {
        "initial_q": q[tick].astype(np.float32),
        "anchor": anchor,
        "feedback": feedback,
        "pd_target": pd[ids].astype(np.float32),
        "previous_target": pd[ids-1].astype(np.float32),
        "episode": episode_id,
        "tick": tick,
    }


def _cache_features(args, path, metadata):
    from deployment.model_server.policy_norm_processor import PolicyNormProcessor
    from starVLA.model.framework.base_framework import baseframework

    print(f"Loading frozen Cosmos checkpoint {args.checkpoint}", flush=True)
    overrides = [
        "framework.world_model.weights_dtype=bfloat16",
        "framework.world_model.vae_encoder_only=true",
    ]
    if args.base_model is not None:
        overrides.append(f"framework.world_model.base_wm={args.base_model.resolve()}")
    model = baseframework.from_pretrained(
        str(args.checkpoint), config_overrides=overrides
    ).requires_grad_(False).eval().to(args.device)
    normalizer = PolicyNormProcessor(str(args.checkpoint))
    captured = []
    hook = model.backbone.action_decoders["joint"].register_forward_pre_hook(
        lambda _module, values: captured.append(values[0])
    )
    rng = np.random.default_rng(args.seed)
    cache = {}
    try:
        for split, count in [("train", args.samples), ("val", args.val_samples)]:
            info = args.dataset/split/"meta/episodes.jsonl"
            episodes = [episode for episode in map(json.loads, info.read_text().splitlines())
                        if episode["length"] > HORIZON-FRAME_OFFSETS[0]]
            records = []
            for index in rng.choice(len(episodes), count, replace=False):
                example, row = _sample(args.dataset/split, episodes[index], rng, normalizer, split=="train")
                captured.clear()
                prediction = model.predict_action([example], action_head="joint")["normalized_actions"][0]
                if len(captured) != model.num_inference_timesteps or prediction.shape[0] != HORIZON:
                    raise RuntimeError("Unexpected Cosmos denoising output")
                features = captured[-1][0].float().cpu()
                row["features"] = features.numpy().astype(np.float16)
                row["base"] = np.concatenate((prediction[:, :29], prediction[:, 43:49]), axis=-1)
                if not np.isfinite(row["base"]).all():
                    raise RuntimeError(f"Non-finite VLA reference at episode {row['episode']}, tick {row['tick']}")
                records.append(row)
                if len(records) == 1 or len(records) % 8 == 0 or len(records) == count:
                    print(f"Cached {split}: {len(records)}/{count}", flush=True)
            cache[split] = {key: np.stack([row[key] for row in records]) for key in records[0]}
    finally:
        hook.remove()
    del model
    if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, metadata=json.dumps(metadata),
             **{f"{split}_{key}": value for split, values in cache.items() for key, value in values.items()})
    temp.replace(path)
    return cache


class ReferenceCorrection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 35))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, features, base):
        return base + self.readout(features).tanh()


def _atomic_save(state, path):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    cache_path = args.output/"cosmos_features.npz"
    metadata = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_mtime_ns": args.checkpoint.stat().st_mtime_ns,
        "base_model": str(args.base_model.resolve()) if args.base_model else None,
        "dataset": str(args.dataset.resolve()),
        "samples": args.samples,
        "val_samples": args.val_samples,
        "seed": args.seed,
        "format_version": 1,
    }
    if cache_path.is_file():
        with np.load(cache_path) as data:
            if "metadata" not in data or json.loads(data["metadata"].item()) != metadata:
                raise ValueError(f"Feature cache {cache_path} belongs to a different run")
            cache = {split: {key[len(split)+1:]: data[key] for key in data if key.startswith(split+"_")}
                     for split in ("train", "val")}
    else:
        cache = _cache_features(args, cache_path, metadata)
    data = {split: {key: torch.as_tensor(val, device=device, dtype=torch.float32)
                    for key, val in values.items() if key not in ("episode", "tick")} for split, values in cache.items()}
    width = data["train"]["features"].shape[-1]
    head = ReferenceCorrection(width).to(device)
    sonic = FrozenSonic(args.sonic_weights).to(device).eval()
    adam = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0)
    stats_path = args.checkpoint.parent.parent/"dataset_statistics.json"
    stats = next(iter(json.loads(stats_path.read_text()).values()))["action"]
    low, high = [torch.tensor(stats[key][:29], device=device) for key in ("q01", "q99")]
    ticks = torch.arange(LOSS_TICKS, device=device)

    def predicted(row):
        reference = head(row["features"], row["base"])
        q = low + .5 * (reference[..., :29].clamp(-2.2, 2.2)+1)*(high-low)
        reference = torch.cat((q, reference[..., 29:]), dim=-1)
        return sonic(reference, row["initial_q"], row["anchor"], row["feedback"], ticks)

    @torch.no_grad()
    def evaluate():
        val = data["val"]
        expected = val["pd_target"]
        actual = predicted(val)
        delta = actual-expected
        active = (expected-val["previous_target"]).abs().amax(-1) > .05
        return {
            "pd_huber": float(F.smooth_l1_loss(actual, expected, beta=.1)),
            "pd_rmse_rad": float(delta.square().mean().sqrt()),
            "active_pd_rmse_rad": float(delta[active].square().mean().sqrt()) if bool(active.any()) else None,
            "previous_target_rmse_rad": float((val["previous_target"]-expected).square().mean().sqrt()),
            "active_ticks": int(active.sum()),
        }

    n = data["train"]["pd_target"].shape[0]
    best = float("inf")
    log_path = args.output/"metrics.jsonl"
    with log_path.open("w", buffering=1) as log:
        def record(row):
            print(json.dumps(row, allow_nan=False), flush=True)
            log.write(json.dumps(row, allow_nan=False)+"\n")

        record({"step": 0, "val": evaluate(), "train_samples": n,
                "val_samples": len(data["val"]["pd_target"]), "loss_ticks": LOSS_TICKS})
        for step in range(1, args.steps+1):
            idx = torch.randperm(n, device=device)[:args.batch_size]
            row = {key:value[idx] for key,value in data["train"].items()}
            adam.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(predicted(row), row["pd_target"], beta=.1)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite SONIC PD loss at step {step}")
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            if step == 1 and float(grad_norm) <= 0:
                raise RuntimeError("The SONIC PD loss did not reach the VLA readout")
            adam.step()
            if step == 1 or step%args.eval_interval == 0 or step == args.steps:
                validation = evaluate()
                record({"step":step,"train_pd_huber":float(loss.detach()),
                        "grad_norm":float(grad_norm),"val":validation})
                state = {"step":step,"readout":head.state_dict(),"width":width,
                         "base_checkpoint":str(args.checkpoint), "validation":validation}
                _atomic_save(state,args.output/"latest.pt")
                if validation["pd_huber"] < best:
                    best = validation["pd_huber"]
                    _atomic_save(state,args.output/"best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "dataset", "sonic-weights", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, help="Override the checkpoint's Cosmos3-Edge path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, default=.17)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--val-samples", type=int, default=16)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())
