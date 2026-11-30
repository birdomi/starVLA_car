"""mncai/G1_Dex3_Trash_LocoManipulation -> training dataset with a 178-D SMPL-X per frame, retargeted from the robot.

Every frame gets observation.smplx (float32, 178), fitted from the measured robot (g1_to_smplx.py): the body from
observation.state through MuJoCo FK, the root rotation from observation.root_orientation, the hands from the
measured Dex3 joints. So it exists on every frame, also where the operator's SMPL is zero (planner driving).

  0:3     global_orient   axis-angle, SMPL-X frame, first-frame heading removed, unwrapped (see below)
  3:66    body_pose       21 x 3
  66:69   jaw_pose        0
  69:72   leye_pose       0
  72:75   reye_pose       0
  75:120  left_hand_pose  15 x 3 (flat_hand_mean=False: offset from the SMPL-X mean hand)
  120:165 right_hand_pose
  165:168 transl          SMPL-X frame (y up); only the height: the lowest vertex is put on the floor
  168:178 expression      0
  (betas are 0: the neutral body)
Every 3-D rotation (global_orient, each body / hand joint) is unwrapped over time: of the equivalent axis-angles
r + 2*pi*k * r/|r| the one nearest the previous frame's is kept, so turning past 180 degrees does not flip the vector
to the other side (a 6 rad jump in the target for a tiny motion). SMPL-X decodes it to the same rotation.

Output (LeRobot v2.0, the same layout as the microwave training data): <dst>/{train,val}/{data,meta,videos}; the
source columns are kept, plus observation.smplx, subtask_index (the source's 5 phases), recovery (episodes 81-117
are failure-and-recovery demonstrations), operator_smpl_valid. task_index / annotation.human.task_description is
the whole-task instruction. Videos are hardlinked.

  python prepare_mncai_smplx.py <src> <dst> --model <dir with smplx/SMPLX_NEUTRAL.npz> [--workers 8]
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SONIC_PY = "/hrds/scratch/ygyu/envs/sonic_sim/bin/python"
INSTRUCTION = "Pick up the trash bag from the floor and put it in the bin."
SMPLX_PARTS = [("global_orient", 3), ("body_pose", 63), ("jaw_pose", 3), ("leye_pose", 3), ("reye_pose", 3),
               ("left_hand_pose", 45), ("right_hand_pose", 45), ("transl", 3), ("expression", 10)]
RECOVERY_FROM = 81
VAL_EVERY = 20  # every 20th episode -> val (6 of 118)


def unwrap_rotvec(r):
    """(T, 3) axis-angle -> the same rotations, continuous in time: each frame takes the 2*pi-equivalent nearest
    the previous frame's."""
    r = r.astype(np.float64).copy()
    for t in range(1, len(r)):
        n = np.linalg.norm(r[t])
        if n < 1e-6:
            continue
        cand = r[t][None] + (2 * np.pi * np.array([-2, -1, 1, 2]))[:, None] * (r[t] / n)[None]
        cand = np.concatenate([r[t][None], cand])
        r[t] = cand[np.argmin(np.linalg.norm(cand - r[t - 1], axis=1))]
    return r


def fit_one(job):
    src_parquet, fk, out, model, threads = job
    import contextlib
    import io

    import torch
    torch.set_num_threads(threads)
    sys.path.insert(0, HERE)
    from g1_to_smplx import fit
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fit(src_parquet, fk, out, model, iters=300)
    return out, buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    import pandas as pd

    work = os.path.join(args.dst, "_work"); os.makedirs(work, exist_ok=True)
    info = json.load(open(f"{args.src}/meta/info.json"))
    names = info["features"]["observation.state"]["names"]
    parquets = sorted(glob.glob(f"{args.src}/data/chunk-*/episode_*.parquet"))
    eps = [int(os.path.basename(p)[8:14]) for p in parquets]

    # 1. FK (MuJoCo env)
    for ep, p in zip(eps, parquets):
        fk = f"{work}/ep{ep:06d}_fk.npz"
        if os.path.exists(fk):
            continue
        q = np.stack(pd.read_parquet(p, columns=["observation.state"])["observation.state"].values)
        np.savez(f"{work}/ep{ep:06d}_q.npz", q=q, names=np.array(names))
        subprocess.run([SONIC_PY, "-I", f"{HERE}/g1_fk.py", f"{work}/ep{ep:06d}_q.npz", fk, "--grid", "0.05"],
                       check=True, stdout=subprocess.DEVNULL)
    print("fk done", flush=True)

    # 2. SMPL-X fit
    jobs = [(p, f"{work}/ep{ep:06d}_fk.npz", f"{work}/ep{ep:06d}_smplx.npz", args.model, args.threads)
            for ep, p in zip(eps, parquets) if not os.path.exists(f"{work}/ep{ep:06d}_smplx.npz")]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (out, log) in enumerate(pool.map(fit_one, jobs)):
            summary = [line for line in log.splitlines() if line.startswith(("iter 299", "vs operator"))]
            print(f"[{i + 1}/{len(jobs)}] {os.path.basename(out)}: {' | '.join(summary)}", flush=True)
            with open(f"{work}/fit.log", "a") as f:
                f.write(f"{os.path.basename(out)}\n{log}\n")

    # 3. assemble train / val
    src_eps = {json.loads(l)["episode_index"]: json.loads(l) for l in open(f"{args.src}/meta/episodes.jsonl")}
    subtasks = [json.loads(l)["task"] for l in open(f"{args.src}/meta/tasks.jsonl")]
    video_key = "observation.images.ego_view"
    for split in ("train", "val"):
        keep = [(ep, p) for ep, p in zip(eps, parquets) if (ep % VAL_EVERY == VAL_EVERY - 1) == (split == "val")]
        root = os.path.join(args.dst, split)
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(f"{root}/meta"); os.makedirs(f"{root}/data/chunk-000"); os.makedirs(f"{root}/videos/chunk-000/{video_key}")
        episodes, index = [], 0
        for new, (ep, p) in enumerate(keep):
            df = pd.read_parquet(p)
            s = np.load(f"{work}/ep{ep:06d}_smplx.npz")
            T = len(df)
            parts = []
            for k, n in SMPLX_PARTS:
                x = s[k].reshape(T, n)
                if k.endswith(("orient", "pose")):
                    x = np.concatenate([unwrap_rotvec(x[:, i:i + 3]) for i in range(0, n, 3)], 1)
                parts.append(x)
            smplx = np.concatenate(parts, 1).astype(np.float32)
            assert smplx.shape == (T, 178) and np.isfinite(smplx).all(), ep
            df["observation.smplx"] = list(smplx)
            df["operator_smpl_valid"] = s["operator_valid"]
            df["subtask_index"] = df["task_index"]
            df["task_index"] = 0
            df["annotation.human.task_description"] = 0
            df["recovery"] = ep >= RECOVERY_FROM
            df["episode_index"] = new
            df["index"] = np.arange(index, index + T); index += T
            df["next.done"] = np.arange(T) == T - 1
            df.to_parquet(f"{root}/data/chunk-000/episode_{new:06d}.parquet")
            os.link(f"{args.src}/videos/chunk-000/{video_key}/episode_{ep:06d}.mp4",
                    f"{root}/videos/chunk-000/{video_key}/episode_{new:06d}.mp4")
            e = src_eps[ep]
            episodes.append({"episode_index": new, "length": T, "task_index": 0, "tasks": [INSTRUCTION],
                             "source_episode_index": ep, "recovery": ep >= RECOVERY_FROM,
                             "phase_boundaries_s": e.get("phase_boundaries_s"),
                             "operator_smpl_frames": int(s["operator_valid"].sum())})
        with open(f"{root}/meta/episodes.jsonl", "w") as f:
            f.writelines(json.dumps(e) + "\n" for e in episodes)
        with open(f"{root}/meta/tasks.jsonl", "w") as f:
            f.write(json.dumps({"task_index": 0, "task": INSTRUCTION}) + "\n")
        with open(f"{root}/meta/subtasks.jsonl", "w") as f:
            f.writelines(json.dumps({"subtask_index": i, "subtask": t}) + "\n" for i, t in enumerate(subtasks))
        feats = dict(info["features"])
        feats["observation.smplx"] = {"dtype": "float32", "shape": [178],
                                      "names": [f"{k}_{i}" for k, n in SMPLX_PARTS for i in range(n)]}
        for k in ("operator_smpl_valid", "recovery"):
            feats[k] = {"dtype": "bool", "shape": [1], "names": None}
        feats["subtask_index"] = {"dtype": "int64", "shape": [1], "names": None}
        feats["annotation.human.task_description"] = {"dtype": "int64", "shape": [1], "names": ["position_0"]}
        meta = dict(info, codebase_version="v2.0", features=feats, total_episodes=len(episodes), total_frames=index,
                    total_tasks=1, total_videos=len(episodes), total_chunks=1, splits={split: f"0:{len(episodes)}"},
                    source="mncai/G1_Dex3_Trash_LocoManipulation", smplx_layout={k: n for k, n in SMPLX_PARTS})
        json.dump(meta, open(f"{root}/meta/info.json", "w"), indent=2)
        modality = {
            "state": {"robot_q": {"start": 0, "end": 43, "original_key": "observation.state", "dtype": "float32"}},
            "action": {}, "video": {"ego_view": {"original_key": video_key}},
            "annotation": {"human.task_description": {}},
        }
        start = 0
        smplx_keys = {"smplx": (0, 178)}
        for k, n in SMPLX_PARTS:
            smplx_keys[f"smplx_{k}"] = (start, start + n); start += n
        for group in ("state", "action"):
            for k, (a, b) in smplx_keys.items():
                modality[group][k] = {"start": a, "end": b, "original_key": "observation.smplx", "dtype": "float32"}
        json.dump(modality, open(f"{root}/meta/modality.json", "w"), indent=2)
        print(f"{split}: {len(episodes)} episodes, {index} frames -> {root}", flush=True)


if __name__ == "__main__":
    main()
