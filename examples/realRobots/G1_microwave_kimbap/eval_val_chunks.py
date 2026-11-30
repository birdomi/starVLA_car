"""Held-out val evaluation of a G1 microwave dual-head checkpoint (Cosmos3EdgePolicy / QwenGR00T), in physical units.

For N random val steps it predicts the 100-step action chunk of BOTH heads from the recorded observation (cameras,
state, instruction), each head in its own sampling run, and compares it with the ground-truth chunk:
  joint head   body_q [deg] (29), hand commands [0..1] (6 + 6), pan/tilt [deg] (2), root rot6d [raw] (6)
  sonic head   motion token [min_max-normalized units] (64), hand commands [0..1], pan/tilt [deg]
Chunk mean absolute error, per task and per chunk step, next to the no-model baseline hold_state (the measured
state at t held for the whole chunk: body_q, hands, pan/tilt).

The val split goes through the training data config (same frames, same SONIC pan/tilt clip) and is normalized
with the TRAIN statistics; predictions and ground truth are un-normalized with the checkpoint's
dataset_statistics.json, exactly as the policy server does.

Usage (GPU, from the repo root, PYTHONPATH=.):
  python examples/realRobots/G1_microwave_kimbap/eval_val_chunks.py --ckpt <run>/checkpoints/steps_N_pytorch_model.pt \
      --out <result.json> [--n 1400] [--batch 16] [--workers 12]
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from starVLA.dataloader.gr00t_lerobot.registry import DATASET_NAMED_MIXTURES
from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset
from starVLA.model.framework.base_framework import baseframework
from deployment.model_server.policy_norm_processor import PolicyNormProcessor

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=1400)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--video_backend", default="torchcodec")
args = ap.parse_args()

ckpt = Path(args.ckpt)
cfg = OmegaConf.load(ckpt.parents[1] / "config.yaml")
vd = cfg.datasets.vla_data
assert str(vd.action_mode) == "abs"
root = Path(vd.data_root_dir)
name, _, robot = DATASET_NAMED_MIXTURES[str(vd.data_mix)][0]
assert name.endswith("/train"), name
data_cfg = OmegaConf.to_container(vd)
data_cfg.pop("color_jitter", None)  # train-only augmentation
data_cfg["video_backend"] = args.video_backend
data_cfg["include_state"] = True  # the model's state input (the Cosmos yaml leaves it to the trainer default)
if "world_model" in cfg.framework:  # Cosmos: the past / future frames come with their frame offsets
    data_cfg["emit_frame_meta"] = True
data_cfg = OmegaConf.create(data_cfg)
train_ds = make_LeRobotSingleDataset(root, name, robot, data_cfg=data_cfg)
val_ds = make_LeRobotSingleDataset(root, name[: -len("train")] + "val", robot, data_cfg=data_cfg)
val_ds.set_transforms_metadata(train_ds.metadata)

norm = PolicyNormProcessor(str(ckpt))
keys, dims = norm.action_keys, norm.action_key_dims
cut = np.cumsum([0] + [dims[k] for k in keys])
SL = {k.split(".", 1)[1]: np.r_[a:b] for k, a, b in zip(keys, cut[:-1], cut[1:])}
GROUPS = {  # name -> (head, dims of the 127-D chunk, unit)
    "body_q": ("joint", SL["body_q"], "deg"),
    "hands": ("joint", np.r_[SL["left_hand"], SL["right_hand"]], "cmd"),
    "pantilt": ("joint", SL["pantilt"], "deg"),
    "root_rot6d": ("joint", SL["root_rot6d"], "raw"),
    "sonic_token": ("sonic", SL["motion_token"], "norm"),
    "sonic_hands": ("sonic", np.r_[SL["sonic_left_hand"], SL["sonic_right_hand"]], "cmd"),
    "sonic_pantilt": ("sonic", SL["sonic_pantilt"], "deg"),
}
# hold_state: the measured state at t in the action dims of the same quantity
HOLD = {"body_q": "body_q", "hands": ("left_hand", "right_hand"), "pantilt": "pantilt",
        "sonic_hands": ("left_hand", "right_hand"), "sonic_pantilt": "pantilt"}
STEPS = (0, 24, 49, 99)


class Val(torch.utils.data.Dataset):
    """val sample + the raw (un-normalized) state at t, from one read."""

    def __init__(self, ds, idx):
        self.ds, self.idx = ds, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        tid, base = self.ds.all_steps[int(self.idx[i])]
        raw = self.ds.get_step_data(tid, base)
        state = {k.split(".", 1)[1]: np.asarray(raw[k], np.float64)[-1].copy() for k in self.ds.modality_keys["state"]}
        sample = self.ds._pack_sample(self.ds.transforms(raw), trajectory_id=tid, base_index=base)
        return sample, state


rng = np.random.default_rng(args.seed)
idx = np.sort(rng.choice(len(val_ds), size=min(args.n, len(val_ds)), replace=False))
loader = torch.utils.data.DataLoader(Val(val_ds, idx), batch_size=args.batch, num_workers=args.workers,
                                     collate_fn=lambda b: b, prefetch_factor=2 if args.workers else None)

t0 = time.time()
model = baseframework.from_pretrained(str(ckpt)).cuda().eval()
print(f"{cfg.framework.name} ready in {time.time() - t0:.0f}s; val steps {len(val_ds)}, evaluating {len(idx)}", flush=True)


def unnorm(x):  # [B, T, D] normalized -> physical
    return np.stack([norm.unapply_actions(np.asarray(a, np.float32)) for a in x]).astype(np.float64)


err = defaultdict(list)    # (task, group) -> per-sample chunk mean |err|
hold = defaultdict(list)   # (task, group) -> hold_state chunk mean |err|
step_err = defaultdict(list)
cross = []                 # |joint pantilt - sonic pantilt| of the predictions
t0 = time.time()
with torch.no_grad():
    for bi, batch in enumerate(loader):
        exs = [b[0] for b in batch]
        torch.manual_seed(args.seed * 100003 + bi)
        out = model.predict_action(exs)
        pred = unnorm(out["normalized_actions"])
        gt = unnorm(np.stack([np.asarray(e["action"], np.float32) for e in exs]))
        d = np.abs(pred - gt)
        cross += list(np.abs(pred[:, :, SL["pantilt"]] - pred[:, :, SL["sonic_pantilt"]]).mean((1, 2)))
        for j, (e, st) in enumerate(batch):
            for g, (_, cols, unit) in GROUPS.items():
                v = d[j][:, cols].mean()
                err[(e["lang"], g)].append(v)
                err[("ALL", g)].append(v)
                for s in STEPS:
                    step_err[(g, s)].append(d[j, s, cols].mean())
                if g in HOLD:
                    h = np.concatenate([st[k] for k in np.atleast_1d(HOLD[g])])
                    hv = np.abs(gt[j][:, cols] - h).mean()
                    hold[(e["lang"], g)].append(hv)
                    hold[("ALL", g)].append(hv)
        if bi % 10 == 0:
            print(f"  {min((bi + 1) * args.batch, len(idx))}/{len(idx)}  {time.time() - t0:.0f}s", flush=True)


def fmt(g, v):
    return float(np.degrees(v)) if GROUPS[g][2] == "deg" else float(v)


tasks = sorted({t for t, _ in err if t != "ALL"}) + ["ALL"]
res = {
    "ckpt": str(ckpt), "framework": str(cfg.framework.name), "n": len(idx), "seed": args.seed,
    "units": {g: u for g, (_, _, u) in GROUPS.items()},
    "per_task": {t: {"n": len(err[(t, "body_q")]), **{g: fmt(g, np.mean(err[(t, g)])) for g in GROUPS},
                     **{f"{g}_hold_state": fmt(g, np.mean(hold[(t, g)])) for g in HOLD}} for t in tasks},
    "per_step": {g: {str(s): fmt(g, np.mean(step_err[(g, s)])) for s in STEPS} for g in GROUPS},
    "pred_joint_vs_sonic_pantilt_deg": float(np.degrees(np.mean(cross))),
}
json.dump(res, open(args.out, "w"), indent=1)

G = list(GROUPS)
print(f"\n{ckpt}  n={len(idx)}  ({time.time() - t0:.0f}s)")
print(f"{'task':58s} {'n':>4s} " + " ".join(f"{g[:11]:>11s}" for g in G))
for t in tasks:
    r = res["per_task"][t]
    print(f"{t[:58]:58s} {r['n']:4d} " + " ".join(f"{r[g]:11.4f}" for g in G))
a = res["per_task"]["ALL"]
print(f"{'hold_state baseline':58s} {a['n']:4d} " + " ".join(
    f"{a[g + '_hold_state']:11.4f}" if g in HOLD else f"{'':11s}" for g in G))
for g in G:
    print(f"per step {g:14s} " + "  ".join(f"t+{s + 1}: {res['per_step'][g][str(s)]:.4f}" for s in STEPS))
print(f"predicted joint vs sonic pan/tilt: {res['pred_joint_vs_sonic_pantilt_deg']:.2f} deg")
