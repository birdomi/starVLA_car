"""car4task-100ep: 100 episodes each of 4 car-1015-v3 tasks (left / right turn signal, wiper once / twice) as their own
LeRobot v3.0 dataset, drawn from the car-1015-v3-ep/train episodes the car-v3 training used (its exclusions and
min_episode_length 150 applied, i.e. the loader's train set), uniformly at random per task (seed 0).

The episodes keep their car-1015-v3-ep/train episode_index and file indices (the -ep export has one data file and one
mp4 per camera per episode), so the data / video files are copied unchanged to the same relative paths; meta/ is
written new (info.json with the subset's totals, modality.json and tasks.parquet as the source, the 400 rows of the
episodes parquet). stats_gr00t.<mode>.json and steps_data_index.pkl are left out: the loader computes them for the
subset on first use.

    python make_car4task_subset.py --eligible <csv: set, ep, frames, task_loader of the car-v3 train mixture> \
        [--out /appsdata/t509a04/data/car4task-100ep/train]
writes meta/, car4task_100ep_episodes.json (next to this script) and <out>/../copy_files.txt (paths relative to the
source train dir) for `rsync -a --files-from` (run it on a data mover node).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("/appsdata/t509a04/data/car-1015-v3-ep/train")
TASKS = {"left_turn_signal": "Activate the left turn signal and inspect its operation.",
         "right_turn_signal": "Activate the right turn signal and inspect its operation.",
         "wiper_once": "Operate the windshield wiper once and inspect its operation.",
         "wiper_twice": "Operate the windshield wiper twice and inspect its operation."}
CAMS = ["head_left_2", "head_right_2", "wrist_left_2", "wrist_right_2"]

ap = argparse.ArgumentParser()
ap.add_argument("--eligible", required=True)
ap.add_argument("--out", default="/appsdata/t509a04/data/car4task-100ep/train")
ap.add_argument("--per_task", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
out = Path(args.out)

df = pd.read_csv(args.eligible)
df = df[df.set == "car-1015-v3-ep/train"]
rng = np.random.default_rng(args.seed)
picked = {}
for name, text in TASKS.items():
    pool = np.sort(df[df.task_loader == text].ep.to_numpy())
    assert len(pool) >= args.per_task, (name, len(pool))
    picked[name] = sorted(int(e) for e in rng.choice(pool, args.per_task, replace=False))
eps_all = sorted(e for v in picked.values() for e in v)
assert len(set(eps_all)) == len(eps_all)

meta = pd.read_parquet(SRC / "meta/episodes/chunk-000/file-000.parquet")
sub = meta[meta.episode_index.isin(eps_all)].sort_values("episode_index").reset_index(drop=True)
assert len(sub) == len(eps_all)
tidx = {int(i): s for s, i in pd.read_parquet(SRC / "meta/tasks.parquet")["task_index"].items()}
for name, text in TASKS.items():  # the episodes parquet agrees with the loader's task of every pick
    got = {tidx[int(x[0])] for x in sub[sub.episode_index.isin(picked[name])]["tasks"]}
    assert got == {text}, (name, got)

(out / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
sub.to_parquet(out / "meta/episodes/chunk-000/file-000.parquet", index=False)
for f in ("modality.json", "tasks.parquet"):
    shutil.copy(SRC / "meta" / f, out / "meta" / f)
info = json.load(open(SRC / "meta/info.json"))
info.update(total_episodes=len(sub), total_frames=int(sub["length"].sum()), total_videos=len(sub) * len(CAMS))
info["splits"] = {"train": f"0:{len(sub)}"}
info["subset_of"] = {"dataset": str(SRC), "selection": "make_car4task_subset.py", "per_task": args.per_task,
                     "seed": args.seed, "episode_index": "kept from the source"}
json.dump(info, open(out / "meta/info.json", "w"), indent=2)

files = []
for _, r in sub.iterrows():
    files.append(f"data/chunk-{int(r['data/chunk_index']):03d}/file-{int(r['data/file_index']):03d}.parquet")
    for c in CAMS:
        k = f"videos/observation.images.{c}"
        assert float(r[k + "/from_timestamp"]) == 0.0, "per-episode mp4 expected"
        files.append(f"{k}/chunk-{int(r[k + '/chunk_index']):03d}/file-{int(r[k + '/file_index']):03d}.mp4")
(out.parent / "copy_files.txt").write_text("\n".join(files) + "\n")
lens = sub.set_index("episode_index")["length"]
summary = {name: {"episodes": len(v), "frames": int(lens[v].sum()), "hours": round(float(lens[v].sum()) / 30 / 3600, 3),
                  "episode_index": v} for name, v in picked.items()}
json.dump({"source": str(SRC), "seed": args.seed, "tasks": TASKS, "picked": summary},
          open(Path(__file__).with_name("car4task_100ep_episodes.json"), "w"), indent=1, ensure_ascii=False)
for name, s in summary.items():
    print(f"{name:18s} {s['episodes']} episodes  {s['frames']:7d} frames  {s['hours']:.2f} h")
print(f"total {len(sub)} episodes, {int(sub['length'].sum())} frames; {len(files)} files to copy -> {out.parent / 'copy_files.txt'}")
