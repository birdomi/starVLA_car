"""Held-out val evaluation in end-effector terms, for the EE policy and the joint-head policies alike.

For N random val steps (same seed / indices as eval_val_chunks.py) it predicts the 100-step chunk and scores the
wrist / foot poses (ee_pose.py, pelvis frame) relative to their measured pose at t, and the torso orientation:
  * EE checkpoints (action keys ee_pose / torso_rot6d): the predicted relative poses directly
  * joint-head checkpoints (body_q in the action, dual head: the joint head): forward kinematics of the predicted
    body_q chunk, relative to the FK of the measured body_q at t
Ground truth: the val chunk of the checkpoint's own data config, the same frames for both kinds (forward kinematics
of the recorded body_q, or the recorded ee_pose / torso_rot6d columns = the same FK). Per end effector the chunk mean
position error [mm] and rotation error [deg], per step t+1 / 25 / 50 / 100, the hold baseline (no motion) and, with
--ik N, the joint error of the EE prediction turned back into joints (ee_ik.py, waist from the torso) on N samples.

Usage (GPU, repo root, PYTHONPATH=.):
  python examples/realRobots/G1_microwave_kimbap/eval_val_ee.py --ckpt <run>/checkpoints/steps_N_pytorch_model.pt \
      --out <result.json> [--n 1400] [--ik 100]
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
from examples.realRobots.G1_microwave_kimbap.ee_pose import (
    END_EFFECTORS, EE_POSITION_SCALE, WAIST, absolute_from_relative, ee_poses, matrix_to_rot6d, relative_ee_window,
    relative_torso_window, rot6d_to_matrix, waist_from_relative_torso,
)
from examples.realRobots.G1_microwave_kimbap.ee_ik import solve_chunk

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=1400)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--ik", type=int, default=100, help="samples whose EE prediction is turned into joints by IK")
args = ap.parse_args()

ckpt = Path(args.ckpt)
cfg = OmegaConf.load(ckpt.parents[1] / "config.yaml")
vd = cfg.datasets.vla_data
name, _, robot = DATASET_NAMED_MIXTURES[str(vd.data_mix)][0]
data_cfg = OmegaConf.to_container(vd)
data_cfg.pop("color_jitter", None)
data_cfg["video_backend"] = "torchcodec"
data_cfg["include_state"] = True
data_cfg = OmegaConf.create(data_cfg)
root = Path(vd.data_root_dir)
train_ds = make_LeRobotSingleDataset(root, name, robot, data_cfg=data_cfg)
val_ds = make_LeRobotSingleDataset(root, name[: -len("train")] + "val", robot, data_cfg=data_cfg)
val_ds.set_transforms_metadata(train_ds.metadata)

norm = PolicyNormProcessor(str(ckpt))
keys, dims = norm.action_keys, norm.action_key_dims
cut = np.cumsum([0] + [dims[k] for k in keys])
SL = {k.split(".", 1)[1]: np.r_[a:b] for k, a, b in zip(keys, cut[:-1], cut[1:])}
EE_MODEL = "ee_pose" in SL
assert EE_MODEL or "body_q" in SL, f"no ee_pose / body_q in {list(SL)}"
STEPS = (0, 24, 49, 99)


class Val(torch.utils.data.Dataset):
    """val sample + the raw body_q window t .. t+100 (clamped at the episode end)."""

    def __init__(self, ds, idx):
        self.ds, self.idx = ds, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        tid, base = self.ds.all_steps[int(self.idx[i])]
        raw = self.ds.get_step_data(tid, base)
        q_now = np.asarray(raw["state.body_q"], np.float64)[-1].copy()
        sample = self.ds._pack_sample(self.ds.transforms(raw), trajectory_id=tid, base_index=base)
        return sample, q_now


rng = np.random.default_rng(args.seed)
idx = np.sort(rng.choice(len(val_ds), size=min(args.n, len(val_ds)), replace=False))
loader = torch.utils.data.DataLoader(Val(val_ds, idx), batch_size=args.batch, num_workers=args.workers,
                                     collate_fn=lambda b: b, prefetch_factor=2 if args.workers else None)
model = baseframework.from_pretrained(str(ckpt)).cuda().eval()
print(f"{cfg.framework.name} ({'EE' if EE_MODEL else 'joint'} output) ready; evaluating {len(idx)}", flush=True)


def unnorm(x):
    return np.stack([norm.unapply_actions(np.asarray(a, np.float32)) for a in x]).astype(np.float64)


def ee_now(q):
    return np.concatenate([np.concatenate([p, matrix_to_rot6d(r)], 1) for p, r in ee_poses(q[None]).values()], 1)[0]


def relative(chunk, q_now):
    """[100, D] physical chunk -> ([100, 36] relative EE with positions in m, [100, 6] relative torso)."""
    if EE_MODEL:
        ee = chunk[:, SL["ee_pose"]].copy()
        for i in range(len(END_EFFECTORS)):
            ee[:, 9 * i:9 * i + 3] /= EE_POSITION_SCALE
        return ee, chunk[:, SL["torso_rot6d"]]
    q = np.concatenate([q_now[None], chunk[:, SL["body_q"]]])
    return relative_ee_window(q).astype(np.float64), relative_torso_window(q).astype(np.float64)


def rot_err(a, b):
    ra, rb = rot6d_to_matrix(a), rot6d_to_matrix(b)
    return np.degrees(np.arccos(np.clip((np.trace(np.swapaxes(ra, -1, -2) @ rb, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


pos, rot, hold, steps, torso, torso_hold, ik = (defaultdict(list) for _ in range(7))
t0, done_ik = time.time(), 0
with torch.no_grad():
    for bi, batch in enumerate(loader):
        exs = [b[0] for b in batch]
        torch.manual_seed(args.seed * 100003 + bi)
        out = model.predict_action(exs)  # dual head: both heads, the joint slice from the joint head's own run
        pred, gt = unnorm(out["normalized_actions"]), unnorm(np.stack([np.asarray(e["action"], np.float32) for e in exs]))
        for j, (e, q_now) in enumerate(batch):
            p_ee, p_torso = relative(pred[j], q_now)
            g_ee, g_torso = relative(gt[j], q_now)
            for i, n in enumerate(END_EFFECTORS):
                d = np.linalg.norm(p_ee[:, 9 * i:9 * i + 3] - g_ee[:, 9 * i:9 * i + 3], axis=1) * 1000
                pos[n].append(d.mean())
                hold[n].append(np.linalg.norm(g_ee[:, 9 * i:9 * i + 3], axis=1).mean() * 1000)
                rot[n].append(rot_err(p_ee[:, 9 * i + 3:9 * i + 9], g_ee[:, 9 * i + 3:9 * i + 9]).mean())
                for s in STEPS:
                    steps[(n, s)].append(d[s])
            torso["torso"].append(rot_err(p_torso, g_torso).mean())
            torso_hold["torso"].append(rot_err(np.tile([1, 0, 0, 1, 0, 0], (len(g_torso), 1)), g_torso).mean())
            if EE_MODEL and done_ik < args.ik:
                scaled = p_ee.copy()
                for i in range(len(END_EFFECTORS)):
                    scaled[:, 9 * i:9 * i + 3] *= EE_POSITION_SCALE
                waist = waist_from_relative_torso(p_torso, q_now[WAIST])
                joints = solve_chunk(absolute_from_relative(scaled, ee_now(q_now)), q_now, waist=waist)
                g_scaled = g_ee.copy()
                for i in range(len(END_EFFECTORS)):
                    g_scaled[:, 9 * i:9 * i + 3] *= EE_POSITION_SCALE
                g_joints = solve_chunk(absolute_from_relative(g_scaled, ee_now(q_now)), q_now,
                                       waist=waist_from_relative_torso(g_torso, q_now[WAIST]))
                for part, s in (("legs", slice(0, 12)), ("waist", WAIST), ("arms", slice(15, 29))):
                    ik[part].append(np.degrees(np.abs(joints[:, s] - g_joints[:, s])).mean())
                done_ik += 1
        if bi % 10 == 0:
            print(f"  {min((bi + 1) * args.batch, len(idx))}/{len(idx)}  {time.time() - t0:.0f}s", flush=True)

res = {
    "ckpt": str(ckpt), "output": "ee" if EE_MODEL else "joint (FK)", "n": len(idx), "seed": args.seed,
    "pos_mm": {n: float(np.mean(pos[n])) for n in END_EFFECTORS},
    "rot_deg": {n: float(np.mean(rot[n])) for n in END_EFFECTORS},
    "hold_pos_mm": {n: float(np.mean(hold[n])) for n in END_EFFECTORS},
    "per_step_pos_mm": {n: {str(s + 1): float(np.mean(steps[(n, s)])) for s in STEPS} for n in END_EFFECTORS},
    "torso_deg": float(np.mean(torso["torso"])), "torso_hold_deg": float(np.mean(torso_hold["torso"])),
    "ik_joint_deg_vs_gt_ik": {k: float(np.mean(v)) for k, v in ik.items()},
}
json.dump(res, open(args.out, "w"), indent=1)
print(f"\n{ckpt}  n={len(idx)}  output {res['output']}  ({time.time() - t0:.0f}s)")
for n in END_EFFECTORS:
    print(f"{n:12s} pos {res['pos_mm'][n]:6.1f} mm (hold {res['hold_pos_mm'][n]:6.1f})  rot {res['rot_deg'][n]:5.2f} deg  "
          + "  ".join(f"t+{s}: {v:5.1f}" for s, v in res["per_step_pos_mm"][n].items()))
print(f"torso        rot {res['torso_deg']:.2f} deg (hold {res['torso_hold_deg']:.2f})")
if ik:
    print("IK joints vs IK of the recorded EE, deg: " + "  ".join(f"{k} {v:.2f}" for k, v in res["ik_joint_deg_vs_gt_ik"].items()))
