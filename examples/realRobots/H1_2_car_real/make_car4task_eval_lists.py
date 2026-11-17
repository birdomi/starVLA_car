"""Evaluation episodes for the car4task-100ep models (car4task_eval_episodes.json, eval_val_car_v3.py --lists / --val):
  car-1015-v3-ep/val    every val episode of the 4 tasks in car_v3_episode_lists_val.json (the official val split)
  car-1015-v3-ep/train  held out: per task --per_task episodes of car-1015-v3-ep/train that car4task-100ep did not pick
                        (car4task_100ep_episodes.json), minus the car-1015-v3 exclusions (car1015_v3_exclude_episodes.json
                        "train"), length >= --min_len, uniformly at random (--seed); unseen by the car4task models.

    python make_car4task_eval_lists.py [--per_task 25] [--seed 0]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/appsdata/t509a04/data/car-1015-v3-ep")
TASKS = {"left_turn_signal": "Activate the left turn signal and inspect its operation.",
         "right_turn_signal": "Activate the right turn signal and inspect its operation.",
         "wiper_once": "Operate the windshield wiper once and inspect its operation.",
         "wiper_twice": "Operate the windshield wiper twice and inspect its operation."}

ap = argparse.ArgumentParser()
ap.add_argument("--per_task", type=int, default=25)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--min_len", type=int, default=150)
ap.add_argument("--out", default=str(HERE / "car4task_eval_episodes.json"))
args = ap.parse_args()


def episodes(split):
    meta = ROOT / split / "meta"
    tp = pd.read_parquet(meta / "tasks.parquet")
    idx2task = {int(r.task_index): t for t, r in tp.iterrows()}
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "length", "tasks"])
                    for f in sorted(glob.glob(str(meta / "episodes/*/*.parquet")))])
    df["task"] = [idx2task[int(list(t)[0])] for t in df.tasks]
    return df


name_of = {v: k for k, v in TASKS.items()}
out, summary = {}, {}

val = episodes("val")
val_list = set(json.load(open(HERE / "car_v3_episode_lists_val.json"))["car-1015-v3-ep/val"]["include"])
v = val[val.episode_index.isin(val_list) & val.task.isin(TASKS.values())]
out["car-1015-v3-ep/val"] = {"include": sorted(int(e) for e in v.episode_index)}
summary["car-1015-v3-ep/val"] = {name_of[t]: int((v.task == t).sum()) for t in TASKS.values()}

tr = episodes("train")
used = {int(e) for p in json.load(open(HERE / "car4task_100ep_episodes.json"))["picked"].values() for e in p["episode_index"]}
excl = {int(e) for e in json.load(open(HERE / "car1015_v3_exclude_episodes.json"))["train"]}
rng = np.random.default_rng(args.seed)
held, hs = [], {}
for name, text in TASKS.items():
    pool = tr[(tr.task == text) & ~tr.episode_index.isin(used | excl) & (tr.length >= args.min_len)]
    pick = sorted(int(e) for e in rng.choice(pool.episode_index.to_numpy(), size=args.per_task, replace=False))
    held += pick
    hs[name] = {"pool": int(len(pool)), "picked": len(pick), "frames": int(pool.set_index("episode_index").loc[pick, "length"].sum())}
assert not set(held) & used
out["car-1015-v3-ep/train"] = {"include": sorted(held)}
summary["car-1015-v3-ep/train (held out)"] = hs
out["_summary"] = {"rule": __doc__.strip().splitlines()[1:4], "seed": args.seed, "per_task": args.per_task, "counts": summary}
json.dump(out, open(args.out, "w"), indent=1)
print(json.dumps(summary, indent=1))
