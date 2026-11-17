#!/usr/bin/env python3
"""Pause probe: does a pretrained episode memory count time or read the scene?

Walks held-out EgoDex episodes from frame 0 every data.stride frames (1 s), as evaluate() does, under three conditions:
  none       the episode as recorded
  pause<P>   at the update nearest the episode's midpoint, the same frame is fed P extra times (P s of a frozen scene),
             then the walk continues where it stopped
  repeat<R>  the whole episode played R more times back to back, one memory throughout
A memory that only counts updates keeps raising its progress through the pause; one that reads the scene holds it.
On a repeat, a memory reading the scene drops back when the episode's first frames come again.
The VLM tokens of every frame are computed once and shared by the conditions and by the runs compared.

  memory_pause_probe.py <out.json> --runs <run dir> [<run dir> ...] [--ckpt steps_100000.pt] [--vlm qwen35_2b]
      [--root frames448] [--split test] [--episodes 256] [--min-seconds 10] [--pauses 5 10]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from starVLA.dataloader.egodex_stream import EgoDexFrames, load_index  # noqa: E402
from starVLA.model.modules.dual_system.memory_pretrain import MultiVLMMemory, vlm_key  # noqa: E402
from starVLA.training.train_memory_pretrain import load_vlm, vlm_frames  # noqa: E402


def load_model(run_dir: Path, ckpt: str, dev):
    cfg = OmegaConf.load(run_dir / "config.yaml")
    sd = torch.load(run_dir / "checkpoints" / ckpt, map_location="cpu", weights_only=False)
    m = sd["model"]
    dims = {v.name: int(m[f"token_resize.{vlm_key(v.name)}.0.weight"].shape[0]) for v in cfg.vlms}
    mc, dc = cfg.memory, cfg.decision
    model = MultiVLMMemory(dims, token_dim=mc.token_dim, num_tokens=mc.num_tokens, d_model=mc.d_model, depth=mc.depth,
                           num_heads=mc.num_heads, mlp_ratio=mc.mlp_ratio, progress_bins=mc.progress_bins,
                           attention=mc.attention, t5_dim=int(m["candidate_proj.0.weight"].shape[0]),
                           decision_layers=dc.num_layers, decision_heads=dc.num_heads,
                           decision_mlp_ratio=dc.mlp_ratio, decision_progress_bins=dc.progress_bins,
                           subtask_temperature=dc.subtask_temperature)
    model.load_state_dict(m)
    return cfg, model.to(dev).eval(), int(sd["step"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--ckpt", default="steps_100000.pt")
    ap.add_argument("--vlm", default="qwen35_2b")
    ap.add_argument("--root", default="/scratch/t509a04/data/EgoDex/frames448")
    ap.add_argument("--split", default="test")
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--min-seconds", type=float, default=10.0, help="episodes at least this long (a pause mid-way)")
    ap.add_argument("--pauses", type=int, nargs="*", default=[5, 10], help="extra updates on the frozen frame")
    ap.add_argument("--repeats", type=int, nargs="*", default=[], help="extra back-to-back plays of the episode")
    a = ap.parse_args()

    dev = torch.device("cuda", 0)
    runs = []
    for r in a.runs:
        cfg, model, step = load_model(r, a.ckpt, dev)
        runs.append((r.name, cfg, model, step))
    stride = int(runs[0][1].data.stride)
    spec = next(v for v in runs[0][1].vlms if v.name == a.vlm)
    iface, _ = load_vlm(OmegaConf.to_container(spec), dev)

    eps = [e for e in load_index(a.root, [a.split]) if (int(e["n"]) - 1) / float(e["fps"]) >= a.min_seconds]
    eps = random.Random(0).sample(eps, min(a.episodes, len(eps)))
    ds = EgoDexFrames(a.root, eps, {})
    conds = {"none": ("pause", 0), **{f"pause{p}": ("pause", p) for p in a.pauses},
             **{f"repeat{r}": ("repeat", r) for r in a.repeats}}
    out = {"vlm": a.vlm, "ckpt": a.ckpt, "stride_s": stride / float(eps[0]["fps"]),
           "runs": {n: s for n, _, _, s in runs}, "episodes": []}
    tic = time.time()
    for i, e in enumerate(eps):
        n, fps = int(e["n"]), float(e["fps"])
        ts = list(range(0, n, stride))
        mid = len(ts) // 2
        hidden = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for t in ts:
                ex = ds[(0, i, t, 0, 0)]
                hidden[t] = vlm_frames(iface, [ex["image"]], [ex["lang"]])
        rec = {"path": e["path"], "task": e["task"], "duration": round((n - 1) / fps, 2), "mid_update": mid,
               "t": [round(t / fps, 2) for t in ts], "pred": {}}
        for cname, (kind, p) in conds.items():
            if kind == "repeat":
                walk = ts * (p + 1)
            else:  # the frozen frame repeats right after its own update
                walk = ts[:mid + 1] + [ts[mid]] * p + ts[mid + 1:]
            for rname, _, model, _ in runs:
                m = model.init(1).to(dev)
                preds = []
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for t in walk:
                        h, mask = hidden[t]
                        m = model.update(a.vlm, m, h, mask)
                        preds.append(round(float(model.decision_heads(model.decide(m))["progress"][0]), 4))
                rec["pred"].setdefault(rname, {})[cname] = preds
        out["episodes"].append(rec)
        if (i + 1) % 32 == 0:
            print(f"{i + 1}/{len(eps)} episodes, {time.time() - tic:.0f}s", flush=True)
    a.out.write_text(json.dumps(out))
    print(f"-> {a.out}: {len(eps)} episodes, conditions {list(conds)}, runs {list(out['runs'])}", flush=True)


if __name__ == "__main__":
    main()
