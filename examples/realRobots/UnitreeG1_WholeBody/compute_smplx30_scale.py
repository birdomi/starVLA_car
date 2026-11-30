"""Statistics of the SMPL-X windows the policy sees (prepare_smplx30.py corpus, training split), after
SMPLXCurrentFrame: per channel the 1st / 99th percentile, mean and std over [state | t+1 .. t+50] of random windows,
every dataset in proportion to its frames (as datasets.vla_data.balance_dataset_weights). One statistic for the
whole corpus: SMPLXScale (train_files/data_registry/data_config.py) reads it.

    python compute_smplx30_scale.py [--root /hrds/scratch/ygyu/data/smplx30] [--windows 60000] [--workers 16]

Writes <root>/scale_q01_q99.json: q01, q99, mean, std (178 each) and the counts.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "train_files", "data_registry"))
HORIZON = 50


def windows_of(job):
    root, count, seed = job
    import pyarrow.parquet as pq
    from data_config import current_frame

    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(f"{root}/data/*/*.parquet"))
    files = [files[i] for i in rng.permutation(len(files))[: max(4, min(len(files), count // 20))]]
    episodes = []
    for path in files:
        table = pq.read_table(path, columns=["observation.smplx", "episode_index"])
        smplx = np.stack(table["observation.smplx"].to_numpy(zero_copy_only=False)).astype(np.float32)
        index = table["episode_index"].to_numpy()
        for ep in np.unique(index):
            episodes.append(smplx[index == ep])
    lengths = np.array([len(e) for e in episodes], dtype=np.float64)
    out = []
    for _ in range(count):
        ep = episodes[rng.choice(len(episodes), p=lengths / lengths.sum())]
        t = int(rng.integers(len(ep)))
        future = ep[np.minimum(np.arange(t + 1, t + 1 + HORIZON), len(ep) - 1)]  # past the end: the last frame
        state, action = current_frame(ep[t:t + 1], future)
        out.append(np.concatenate([state, action], 0))
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/hrds/scratch/ygyu/data/smplx30")
    ap.add_argument("--windows", type=int, default=60000); ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    names = json.load(open(f"{args.root}/mixture.json"))["train"]
    frames = np.array([json.load(open(f"{args.root}/{n}/meta/info.json"))["total_frames"] for n in names], np.float64)
    counts = np.maximum(50, np.round(args.windows * frames / frames.sum())).astype(int)
    jobs = [(f"{args.root}/{n}", int(c), i) for i, (n, c) in enumerate(zip(names, counts))]
    with mp.get_context("fork").Pool(args.workers) as pool:
        frames_all = np.concatenate(pool.map(windows_of, jobs, chunksize=1), 0)
    q01, q99 = np.percentile(frames_all, [1, 99], axis=0)
    stats = {"q01": q01.tolist(), "q99": q99.tolist(), "mean": frames_all.mean(0).tolist(),
             "std": frames_all.std(0).tolist(), "min": frames_all.min(0).tolist(), "max": frames_all.max(0).tolist(),
             "windows": int(counts.sum()), "frames": int(len(frames_all)), "datasets": len(names)}
    with open(f"{args.root}/scale_q01_q99.json", "w") as f:
        json.dump(stats, f)
    half = (q99 - q01) / 2
    print("windows", stats["windows"], "frames", stats["frames"])
    print("constant channels:", np.flatnonzero(frames_all.max(0) == frames_all.min(0)).tolist())
    print("half range percentiles (5/25/50/75/95):", np.round(np.percentile(half[half > 0], [5, 25, 50, 75, 95]), 3))
    print("transl q01", np.round(q01[165:168], 3), "q99", np.round(q99[165:168], 3))
    print("orient q01", np.round(q01[0:3], 3), "q99", np.round(q99[0:3], 3))


if __name__ == "__main__":
    main()
