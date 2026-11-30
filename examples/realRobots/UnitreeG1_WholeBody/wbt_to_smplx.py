"""UnifoLM_WBT (unitreerobotics/G1_WBT_*, LeRobot v3.0, 30 fps) episode -> SMPL-X, retargeted from the measured robot.

Body: the 29 measured joints through MuJoCo FK (g1_fk.py) and the bone-direction fit of g1_to_smplx.py. The arm
columns are named shoulder x3, elbow, wrist_yaw, wrist_roll, wrist_pitch, but hold the G1 order wrist roll, pitch,
yaw: with that order FK reproduces observation.state.*_ee_pose_gripper_torso to 1-3 mm and a constant rotation
(with the names' order, 13-16 mm and 28-42 deg of drift). Root: observation.state.state_base_rot_quat (xyzw),
first-frame heading removed; translation: state_base_pose x, y in that heading frame (the measured odometry), the
height from the floor contact. Hands: observation.state.hand_state, 6 per hand, five fingers:
  brainco: thumb bend, thumb tilt, index, middle, ring, little; 0 open .. ~0.8 closed (as the README says)
  inspire: index, middle, ring, little, thumb bend, tilt; the other way round, contrary to the README: the Inspire
           hand's own convention (1 = open), 0.9 open .. 0.3 closed for the fingers (closure = 1 - value, as for the
           Omega Inspire hands), 0.8 open .. 0.27 for the thumb bend (closure = (0.8 - value) / 0.53)
  dex1 (gripper, 1 per hand): 5.5 open .. 0 closed; every finger follows it
The thumb tilt is not used (as for the Omega Inspire hands). The old-format repo (robot_q_current 36 = base xyz,
quat wxyz, 29 joints in MuJoCo order) is read too.

  python wbt_to_smplx.py <repo dir> <episode> <out prefix> --model <dir> [--render]
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from g1_to_smplx import Z_UP, assemble, curl, fit_body, render, root_orient  # noqa: E402

SONIC_PY = "/hrds/scratch/ygyu/envs/sonic_sim/bin/python"
XML = "/hrds/scratch/ygyu/sonic/g1/g1_29dof_with_hand.xml"  # Dex3 links give the hand direction targets
LEGS = [f"{s}_{j}_joint" for s in ("left", "right")
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM = lambda s: [f"{s}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                           "wrist_roll", "wrist_pitch", "wrist_yaw")]
JOINTS = LEGS + WAIST + ARM("left") + ARM("right")  # MuJoCo order
# hand_state column (within one hand's 6) of each SMPL-X finger: index, middle, pinky, ring, thumb
FINGER_COLS = {"brainco": (2, 3, 5, 4, 0), "inspire": (0, 1, 3, 2, 4)}
INSPIRE_THUMB_OPEN, INSPIRE_THUMB_MIN = 0.8, 0.27


def hand_type(robot_type, name):
    for h in ("brainco", "inspire", "dex1"):
        if h in robot_type or h in name.lower():
            return h
    raise ValueError(f"unknown hand: {robot_type} {name}")


def load_episode(repo, ep):
    import pandas as pd

    info = json.load(open(f"{repo}/meta/info.json"))
    meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{repo}/meta/episodes/*/*.parquet"))])
    m = meta[meta.episode_index == ep].iloc[0]
    data = pd.read_parquet(f"{repo}/data/chunk-{int(m['data/chunk_index']):03d}/file-{int(m['data/file_index']):03d}.parquet")
    e = data[data.episode_index == ep].sort_values("frame_index")
    T = len(e)
    col = lambda k: np.stack(e[k].values).astype(np.float64).reshape(T, -1)
    if "observation.state.lower_body" in e:
        q = np.concatenate([col("observation.state.lower_body"), col("observation.state.left_arm"),
                            col("observation.state.right_arm")], 1)
        quat = col("observation.state.state_base_rot_quat")  # xyzw
        xyz = col("observation.state.state_base_pose")[:, :3]
    else:  # old format: base xyz, quat wxyz, 29 joints
        r = col("observation.state.robot_q_current")
        xyz, quat, q = r[:, :3], r[:, [4, 5, 6, 3]], r[:, 7:36]
    name = os.path.basename(repo.rstrip("/"))
    task = m["tasks"][0] if len(m["tasks"]) else ""
    vkey = "observation.images.head_stereo_left"
    if f"videos/{vkey}/file_index" not in m:
        vkey = [k for k in info["features"] if info["features"][k]["dtype"] == "video"][0]
    video = (f"{repo}/videos/{vkey}/chunk-{int(m[f'videos/{vkey}/chunk_index']):03d}/"
             f"file-{int(m[f'videos/{vkey}/file_index']):03d}.mp4",
             float(m[f"videos/{vkey}/from_timestamp"]), float(m[f"videos/{vkey}/to_timestamp"]))
    return dict(q=q, quat=quat, xyz=xyz, hands=col("observation.state.hand_state"), fps=info["fps"],
                hand=hand_type(info["robot_type"], name), task=task, video=video, name=name)


def hand_closure(h, hand):
    """hand_state (T, 2k) -> per-joint closure (T, 15) for each side, SMPL-X joint order."""
    k = h.shape[1] // 2
    out = {}
    for side, part in (("left", h[:, :k]), ("right", h[:, k:])):
        if hand == "dex1":
            c = np.repeat(np.clip(1 - part[:, :1] / 5.5, 0, 1), 15, 1)  # 5.5 open .. 0 closed
        elif hand == "inspire":  # 1 = open
            v = part[:, FINGER_COLS[hand]]
            c = np.concatenate([1 - v[:, :4], (INSPIRE_THUMB_OPEN - v[:, 4:]) / (INSPIRE_THUMB_OPEN - INSPIRE_THUMB_MIN)], 1)
            c = np.clip(c, 0, 1).repeat(3, axis=1)
        else:  # brainco: 0 = open
            c = np.clip(part[:, FINGER_COLS[hand]], 0, 1).repeat(3, axis=1)
        out[side] = c
    return out


def cut_video(src, t0, t1, dst):
    """The episode's segment of a concatenated v3.0 video -> its own mp4 (H.264)."""
    import av
    with av.open(src) as cin, av.open(dst, "w") as cout:
        s = cin.streams.video[0]
        o = cout.add_stream("libx264", rate=int(round(float(s.average_rate))))
        o.width, o.height, o.pix_fmt = s.width, s.height, "yuv420p"
        cin.seek(int(max(0.0, t0 - 1.0) / s.time_base), stream=s)
        for f in cin.decode(s):
            t = float(f.pts * s.time_base)
            if t < t0 - 1e-3:
                continue
            if t >= t1 - 1e-3:
                break
            for pkt in o.encode(av.VideoFrame.from_ndarray(f.to_ndarray(format="rgb24"), format="rgb24")):
                cout.mux(pkt)
        for pkt in o.encode():
            cout.mux(pkt)


def convert(repo, ep, out, model_dir, iters=300, grid=0.05):
    from scipy.spatial.transform import Rotation

    d = load_episode(repo, ep)
    np.savez(f"{out}_q.npz", q=d["q"], names=np.array(JOINTS))
    subprocess.run([SONIC_PY, "-I", f"{HERE}/g1_fk.py", f"{out}_q.npz", f"{out}_fk.npz", "--xml", XML,
                    "--grid", str(grid)], check=True, stdout=subprocess.DEVNULL)
    fk = dict(np.load(f"{out}_fk.npz"))
    model = dict(np.load(f"{model_dir}/smplx/SMPLX_NEUTRAL.npz", allow_pickle=True))
    body_pose, _ = fit_body(fk, model, iters)
    orient, heading = root_orient(d["quat"])
    xy = heading.apply(d["xyz"] - d["xyz"][:1])[:, :2]
    hands = {side: curl(c, model, side) for side, c in hand_closure(d["hands"], d["hand"]).items()}
    params = assemble(body_pose, orient, hands, model_dir, xy=xy.astype(np.float32))
    params.update(fps=d["fps"])
    np.savez(f"{out}_smplx.npz", **params)
    walked = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    print(f"{d['name']} ep {ep} ({d['hand']}, '{d['task']}'): {len(d['q'])} frames, walked {walked:.1f} m, "
          f"pelvis height {d['xyz'][:, 2].min():.2f}-{d['xyz'][:, 2].max():.2f} m")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("episode", type=int); ap.add_argument("out")
    ap.add_argument("--model", required=True); ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--render", action="store_true"); ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    if args.render:  # finer robot meshes for drawing
        d = convert(args.repo, args.episode, args.out, args.model, args.iters, grid=0.01)
        cut_video(*d["video"], f"{args.out}_video.mp4")
        # a fresh process with single-threaded BLAS / OpenMP: render() forks its drawing workers, and a fork after this
        # process's multi-threaded torch / numpy work can deadlock them
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        code = ("import sys; sys.path[:0] = sys.argv[1:3]; from g1_to_smplx import render; "
                "render(*sys.argv[3:8], step=2, workers=int(sys.argv[8]))")
        subprocess.run([sys.executable, "-c", code, HERE, *[p for p in sys.path if p.endswith("pylib")][:1],
                        f"{args.out}_smplx.npz", f"{args.out}_fk.npz", f"{args.out}_video.mp4", args.out, args.model,
                        str(args.workers)], check=True, env=env)
    else:
        convert(args.repo, args.episode, args.out, args.model, args.iters)


if __name__ == "__main__":
    main()
