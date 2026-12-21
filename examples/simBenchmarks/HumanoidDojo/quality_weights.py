"""Per-episode and per-step quality weights of the HumanoidDojo Main demonstrations, for a quality-weighted action loss
(datasets.vla_data.sample_weights: <this script's output>).

    python quality_weights.py --data /mnt/DATA3/yyg/data/humanoiddojo-main-50hz --out <data>/quality_weights.json

Episode weight: the demo's excess over its task's typical demo (robust z against the task median / MAD, each clipped at
8, summed over length, still time, arm jerk, pelvis tilt and motion-token jumps) maps to 1.0 up to an excess of 4 and
falls linearly to 0.3 at 12. Episodes listed in EXCLUDE (seen not to finish the task) get 0.
Step factors (inside an episode, 1 elsewhere):
  * hand-command flicker: two open/close changes of one hand less than 0.5 s apart (after the first 0.5 s, where every
    demo opens the left hand once), from 0.2 s before the first to 0.2 s after the second change -> 0.2
  * recording stutter: 1 s windows in which more than 20% of the steps repeat the previous joint state -> 0.3
The loader multiplies the episode weight by the mean step factor over the sample's action chunk (lerobot_datasets
_pack_sample); the model weights each sample's action loss by it (Cosmos3EdgePolicy.forward).

Output: {"version": 1, "datasets": {"<task>/<split>": {"<episode_index>": {"w": float, "steps": [[start, end, f], ...]}}}}
Episodes with weight 1 and no step intervals are left out (default 1).
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

EXCLUDE = {("R08", 9): "ends after 8.4 s at the freezer: the door is never opened, no drink is moved"}
METRICS = ("dur_s", "idle_frac", "arm_jerk", "tilt_max", "token_jump")
FLOOR = dict(dur_s=2.0, idle_frac=0.03, arm_jerk=1.0, tilt_max=3.0, token_jump=0.2)


def episode(args):
    task, split, ep, path = args
    t = pq.read_table(path, columns=["observation.state", "action"])
    s = np.stack(t.column(0).to_numpy(zero_copy_only=False)).astype(np.float64)
    a = np.stack(t.column(1).to_numpy(zero_copy_only=False)).astype(np.float64)
    n = len(s)
    dq = np.abs(np.diff(s[:, :29], axis=0)).mean(1) * 50
    still = np.convolve(dq, np.ones(25) / 25, mode="same") < 0.05
    g = s[:, 43:46] / np.linalg.norm(s[:, 43:46], axis=1, keepdims=True)
    m = dict(dur_s=n / 50, idle_frac=float(still.mean()),
             arm_jerk=float(np.abs(np.diff(s[:, 15:29], 2, axis=0)).mean() * 1e4),
             tilt_max=float(np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1))).max()),
             token_jump=float(np.abs(np.diff(a[:, :64], axis=0)).mean() * 1e3))
    steps = []
    for hand in (slice(64, 71), slice(71, 78)):  # action hands, thumb-first: left 64:71, right 71:78
        closed = (np.linalg.norm(a[:, hand], axis=1) > 0.5).astype(int)
        changes = np.flatnonzero(np.diff(closed)) + 1
        changes = changes[changes > 25]
        for c0, c1 in zip(changes[:-1], changes[1:]):
            if c1 - c0 < 25:
                steps.append([int(max(c0 - 10, 0)), int(min(c1 + 10, n)), 0.2])
    frozen = np.r_[False, np.abs(np.diff(s[:, :29], axis=0)).max(1) < 1e-7].astype(float)
    density = np.convolve(frozen, np.ones(50) / 50, mode="same")
    bad = np.flatnonzero(density > 0.2)
    if len(bad):
        starts = bad[np.r_[True, np.diff(bad) > 1]]
        ends = bad[np.r_[np.diff(bad) > 1, True]] + 1
        steps += [[int(a0), int(b0), 0.3] for a0, b0 in zip(starts, ends)]
    return task, split, ep, m, steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="prepare_humanoiddojo.py --dst (holds <task>/train, <task>/val)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    root = Path(args.data)
    jobs = []
    for meta in sorted(root.glob("*/*/meta/episodes.jsonl")):
        task, split = meta.parts[-4], meta.parts[-3]
        for line in open(meta):
            ep = json.loads(line)["episode_index"]
            jobs.append((task, split, ep, str(meta.parent.parent / f"data/chunk-000/episode_{ep:06d}.parquet")))
    with Pool(12) as pool:
        rows = pool.map(episode, jobs, chunksize=8)
    by_task = {}
    for r in rows:
        by_task.setdefault(r[0], []).append(r)
    out, summary = {}, []
    for task, rs in by_task.items():  # every demo of the task (train and val) is the reference
        med = {k: float(np.median([r[3][k] for r in rs])) for k in METRICS}
        mad = {k: max(float(np.median([abs(r[3][k] - med[k]) for r in rs])) * 1.4826, FLOOR[k]) for k in METRICS}
        for _, split, ep, m, steps in rs:
            excess = sum(max(min((m[k] - med[k]) / mad[k], 8.0), 0.0) for k in METRICS)
            w = 0.0 if (task, ep) in EXCLUDE else float(np.clip(1 - 0.7 * (excess - 4) / 8, 0.3, 1.0))
            summary.append((task, ep, w, len(steps)))
            if w < 1 or steps:
                out.setdefault(f"{task}/{split}", {})[str(ep)] = dict(w=round(w, 3), steps=steps, excess=round(excess, 2))
    Path(args.out).write_text(json.dumps(dict(version=1, exclude={f"{t}/{e}": why for (t, e), why in EXCLUDE.items()},
                                              datasets=out), indent=0))
    w = np.array([s[2] for s in summary])
    print(f"{len(summary)} episodes: weight 1: {(w == 1).sum()}, 0.3-1: {((w > 0) & (w < 1)).sum()}, 0: {(w == 0).sum()}, "
          f"mean {w.mean():.3f}; episodes with step intervals: {sum(s[3] > 0 for s in summary)} -> {args.out}")


if __name__ == "__main__":
    main()
