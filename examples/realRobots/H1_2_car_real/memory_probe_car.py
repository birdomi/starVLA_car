"""Pause / repeat probe of a car QwenGR00T_EpisodeMemory (episode_memory.stream) model on car-v3 val: does its progress
count queries or read the scene? The model and data setup of eval_val_car_v3.py (the run's config, the train mixture's
normalization, the val episode lists); every val episode walked from frame 0, one query per --stride frames on the
recorded observation, the memory carried across the queries, under
  none       the episode as recorded
  pause<P>   at the query nearest the episode's midpoint, the same observation is queried P extra times (P strides of a
             frozen scene: images and state), then the walk continues where it stopped
  repeat<R>  the whole episode walked R more times back to back, one memory throughout
Per episode and condition: the predicted progress of every query and its ground truth t / (T - 1) -> one JSON.

Usage: CUDA_VISIBLE_DEVICES=0 python memory_probe_car.py --ckpt <run>/checkpoints/steps_50000_pytorch_model.pt \
           --out probe.json [--pauses 5 10] [--repeats 1 2] [--part 0/4]
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from starVLA.dataloader.lerobot_datasets import get_vla_dataset, make_LeRobotSingleDataset
from starVLA.model.framework.base_framework import build_framework

HERE = Path(__file__).resolve().parent
VAL = [("car-1015-v3-ep/val", "h1_2_car_3cam_headstate"),
       ("car-0901-ov/val", "h1_2_car_3cam_headstate_ch2clip"),
       ("car-3rd-ov/val", "h1_2_car_3cam_headstate_ch2clip")]

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--config", default="", help="default: <run>/config.full.yaml next to the checkpoint")
ap.add_argument("--out", required=True)
ap.add_argument("--stride", type=int, default=30)
ap.add_argument("--pauses", type=int, nargs="*", default=[5, 10])
ap.add_argument("--repeats", type=int, nargs="*", default=[1, 2])
ap.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
ap.add_argument("--batch", type=int, default=16, help="episodes walked in parallel")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--part", default="", help="i/n: every n-th episode batch")
ap.add_argument("--lists", default=str(HERE / "car_v3_episode_lists_val.json"))
args = ap.parse_args()

ckpt = Path(args.ckpt)
run_dir = ckpt.parents[1]
cfg = OmegaConf.load(args.config or run_dir / "config.full.yaml")
cfg.framework.qwenvl.autocast_dtype = args.dtype
cfg.trainer.pretrained_checkpoint = None
mc = cfg.framework.episode_memory
mc.init_from = None  # the checkpoint holds every memory / decision tensor
if mc.get("decision", None) is not None:
    mc.decision.init_from = None

# the train mixture's merged normalization metadata for the val datasets (as eval_val_car_v3.py)
train_cfg = OmegaConf.create(OmegaConf.to_container(cfg.datasets.vla_data))
for k in ("stream", "color_jitter"):
    train_cfg.pop(k, None)
mix = get_vla_dataset(data_cfg=train_cfg, balance_dataset_weights=bool(train_cfg.get("balance_dataset_weights", False)),
                      balance_trajectory_weights=bool(train_cfg.get("balance_trajectory_weights", False)))
merged = mix.merged_metadata[mix.datasets[0].tag]
del mix
val_cfg = dict(OmegaConf.to_container(cfg.datasets.vla_data))
for k in ("stream", "color_jitter", "exclude_episodes"):
    val_cfg.pop(k, None)
val_cfg.update(emit_progress=True, episode_lists=args.lists)
root = Path(cfg.datasets.vla_data.data_root_dir)
vals = []
for name, robot in VAL:
    ds = make_LeRobotSingleDataset(root, name, robot, data_cfg=OmegaConf.create(val_cfg))
    ds.set_transforms_metadata(merged)
    pos = defaultdict(dict)
    for j, (e, t) in enumerate(ds.all_steps):
        pos[int(e)][int(t)] = j
    vals.append((name, ds, pos, sorted(pos)))
    print(f"{name}: {len(pos)} episodes", flush=True)

t0 = time.time()
model = build_framework(cfg)
missing, unexpected = model.load_state_dict(torch.load(ckpt, map_location="cpu", mmap=True), strict=False)
assert not unexpected and not missing, f"checkpoint mismatch: missing {missing[:4]}, unexpected {unexpected[:4]}"
model.qwen_vl_interface.to(getattr(torch, args.dtype))
model = model.cuda().eval()
assert getattr(model, "mem_tbptt", 0), "needs a streamed episode-memory model (episode_memory.stream)"
print(f"model ready in {time.time() - t0:.0f}s ({type(model).__name__})", flush=True)

conds = {"none": ("pause", 0), **{f"pause{p}": ("pause", p) for p in args.pauses},
         **{f"repeat{r}": ("repeat", r) for r in args.repeats}}
batches = [(vi, eps[g0:g0 + args.batch]) for vi, (_, _, _, eps) in enumerate(vals) for g0 in range(0, len(eps), args.batch)]
p_i, p_n = (int(v) for v in args.part.split("/")) if args.part else (0, 1)
records = []
t0 = time.time()
with torch.no_grad():
    for bi, (vi, group) in enumerate(batches):
        if bi % p_n != p_i:
            continue
        name, ds, pos, _ = vals[vi]
        ts = {e: list(range(0, len(pos[e]), args.stride)) for e in group}
        rec = {e: {"dataset": name, "episode": int(e), "frames": len(pos[e]), "stride": args.stride,
                   "mid_query": len(ts[e]) // 2, "pred": {}, "truth": {}} for e in group}
        for cname, (kind, p) in conds.items():
            walk = {}
            for e in group:
                q, mid = ts[e], len(ts[e]) // 2
                walk[e] = q * (p + 1) if kind == "repeat" else q[:mid + 1] + [q[mid]] * p + q[mid + 1:]
            mem, preds, truth = {}, defaultdict(list), defaultdict(list)
            j = 0
            while True:
                act = [e for e in group if j < len(walk[e])]
                if not act:
                    break
                exs = [ds[pos[e][walk[e][j]]] for e in act]
                torch.manual_seed(args.seed * 1000003 + bi * 1009 + j)
                m = None if j == 0 else torch.stack([mem[e] for e in act])
                out = model.predict_action(exs, memory=m)
                for i, (e, x) in enumerate(zip(act, exs)):
                    mem[e] = out["memory"][i]
                    preds[e].append(round(float(out["progress"][i]), 4))
                    truth[e].append(round(float(x["progress"]), 4))
                    rec[e]["task"] = x["lang"]
                j += 1
            for e in group:
                rec[e]["pred"][cname], rec[e]["truth"][cname] = preds[e], truth[e]
        records += list(rec.values())
        print(f"  batch {bi + 1}/{len(batches)} ({name}, {len(group)} episodes)  {time.time() - t0:.0f}s", flush=True)

Path(args.out).write_text(json.dumps({"ckpt": str(ckpt), "stride": args.stride, "conditions": list(conds),
                                      "part": args.part, "episodes": records}))
print(f"-> {args.out}: {len(records)} episodes ({time.time() - t0:.0f}s)", flush=True)
