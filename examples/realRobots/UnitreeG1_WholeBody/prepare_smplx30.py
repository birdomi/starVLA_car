"""UnifoLM_WBT + Omega-HOME + mncai G1 trash -> one 30 fps SMPL-X training corpus, every body retargeted from the
measured robot (g1_to_smplx.py): the 29 measured joints through MuJoCo FK and the bone-direction fit, the root from
the measured pelvis orientation, the hands from the measured hand state.

Per frame: observation.smplx (float32, 178), the layout of prepare_mncai_smplx.py (global_orient 3, body_pose 63,
jaw / eyes 9 = 0, left / right hand 45 + 45, transl 3, expression 10 = 0), every rotation unwrapped over time.
transl: the floor contact height, plus the measured x, y where the dataset has them (UnifoLM odometry, smoothed over
0.3 s: it jitters frame to frame); the root heading and translation stay relative to the episode start here; the
training transform (smplx_transform.SMPLXCurrentFrame) re-expresses each window in the observed frame's heading.

Sources
  unifolm  <unifolm_wbt>/<repo> (and the nested <repo>/<sub> of the MainCamOnly repos), LeRobot v3.0, 30 fps.
           Joints: lower_body + left_arm + right_arm (the arm wrist columns are in G1 order roll, pitch, yaw despite
           their names), root state_base_rot_quat (xyzw), xy from state_base_pose; or robot_q_current (36 = xyz,
           quat wxyz, 29 joints in MuJoCo order) in the old / SMPL / Dex5 repos. Hands by family (from the repo name):
             brainco  thumb bend, thumb tilt, index, middle, ring, little; 0 open .. 1 closed
             inspire  index, middle, ring, little, thumb bend, tilt; 1 = open (the Inspire convention, against the
                      README); the open reading is the repo's 99th percentile (0.9 / 1.0), closure (open - v) / open,
                      thumb bend (open - v) / (0.66 open) (0.8 open .. 0.27)
             dex5     the Inspire layout and convention (G1_WB_Dex5_* in the MainCamOnly repos)
             dex1     gripper, 5.5 open .. 0 closed, every finger follows it
           Written as v3.0 again (meta/episodes with the original video offsets, the head videos hardlinked).
  omega    <omega-HOME>/<task>/<episode>/state_action.hdf5, 30 fps: sonic/body_q_measured (MuJoCo order; retargets to
           4-9 cm of the operator's SMPL), sonic/base_quat_measured (wxyz), no translation; hands
           state/inspire_*_state (0..1000, 1000 open). ego.mp4 is a side-by-side stereo pair: the left half is kept.
           Instruction: the task folder name as a sentence. Written as v2.0.
  mncai    the 50 fps G1_Dex3_Trash-smplx dataset (prepare_mncai_smplx.py), resampled to 30 fps (linear, on the
           unwrapped vectors); the video re-encoded at 30 fps. Written as v2.0.

Every 50th episode (index % 50 == 49) of each dataset goes to val. Output: <dst>/{unifolm/<repo>,omega,mncai}/{train,
val} plus <dst>/mixture.json (the train / val dataset lists of the data registry).

  python prepare_smplx30.py <dst> --model <dir> [--stage extract|fit|assemble|all] [--workers 40 --threads 4]
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# fresh worker processes: forking a parent that already runs torch / BLAS / ffmpeg threads deadlocks the children
SPAWN = multiprocessing.get_context("spawn")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prepare_mncai_smplx import SMPLX_PARTS, unwrap_rotvec  # noqa: E402
from wbt_to_smplx import FINGER_COLS, JOINTS, SONIC_PY, XML  # noqa: E402

FPS = 30
VAL_EVERY = 50
UNIFOLM = "/hrds/scratch/ygyu/data/unifolm_wbt"
OMEGA = "/hrds/scratch/ygyu/data/omega-HOME"
MNCAI = "/hrds/scratch/ygyu/data/G1_Dex3_Trash-smplx"
SMOOTH = 9  # frames (0.3 s) of the odometry moving average
OMEGA_COLS = {"index": 3, "middle": 2, "pinky": 0, "ring": 1, "thumb": 4}  # Inspire state: little, ring, middle, index


def is_val(ep):
    return ep % VAL_EVERY == VAL_EVERY - 1


# ------------------------------------------------------------------ extract: per-episode inputs
def hand_family(name):
    n = name.lower()
    for fam in ("brainco", "dex5", "dex1", "inspire"):
        if fam in n:
            return fam
    raise ValueError(name)


def closure_15(c5):
    """(T, 5) closure index, middle, pinky, ring, thumb -> (T, 15) SMPL-X joint order."""
    return np.clip(c5, 0, 1).repeat(3, axis=1).astype(np.float32)


def unifolm_units():
    units = []
    for info in sorted(glob.glob(f"{UNIFOLM}/*/meta/info.json") + glob.glob(f"{UNIFOLM}/*/*/meta/info.json")):
        root = os.path.dirname(os.path.dirname(info))
        if glob.glob(f"{root}/data/*/*.parquet") and os.path.exists(f"{root}/meta/tasks.parquet"):
            units.append(root)
    return units


def extract_unifolm(root, work):
    import pandas as pd

    name = os.path.relpath(root, UNIFOLM).replace("/", "__")
    out = f"{work}/unifolm/{name}"
    if os.path.exists(f"{out}/unit.json"):
        return name, "cached"
    os.makedirs(out, exist_ok=True)
    info = json.load(open(f"{root}/meta/info.json"))
    feats = info["features"]
    fam = hand_family(root)
    new = "observation.state.lower_body" in feats
    if new and "observation.state.state_base_rot_quat" not in feats:
        # G1_WBT_Inspire_Put_Sink_Towel: no base orientation recorded, the root cannot be placed
        return name, "SKIP: no observation.state.state_base_rot_quat"
    cols = ["episode_index", "frame_index", "timestamp", "task_index", "observation.state.hand_state"]
    cols += (["observation.state.lower_body", "observation.state.left_arm", "observation.state.right_arm",
              "observation.state.state_base_rot_quat", "observation.state.state_base_pose"] if new
             else ["observation.state.robot_q_current"])
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(f"{root}/data/*/*.parquet"))])
    stack = lambda s: np.stack(s.values).astype(np.float64)
    hands_all = stack(df["observation.state.hand_state"])
    open_ref = np.percentile(hands_all, 99, axis=0)  # inspire / dex5: the open reading of this repo
    for ep, e in df.groupby("episode_index", sort=True):
        e = e.sort_values("frame_index")
        if new:
            q = np.concatenate([stack(e["observation.state.lower_body"]), stack(e["observation.state.left_arm"]),
                                stack(e["observation.state.right_arm"])], 1)
            quat, xyz = stack(e["observation.state.state_base_rot_quat"]), stack(e["observation.state.state_base_pose"])[:, :3]
        else:
            r = stack(e["observation.state.robot_q_current"])
            xyz, quat, q = r[:, :3], r[:, [4, 5, 6, 3]], r[:, 7:36]
        h = stack(e["observation.state.hand_state"])
        k = h.shape[1] // 2
        clos = {}
        for side, sl in (("left", slice(0, k)), ("right", slice(k, 2 * k))):
            v, o = h[:, sl], open_ref[sl]
            if fam == "dex1":
                c5 = np.repeat(1 - v[:, :1] / 5.5, 5, 1)
            elif fam == "brainco":
                c5 = v[:, list(FINGER_COLS["brainco"])]
            else:  # inspire / dex5: 1 = open
                cols5 = list(FINGER_COLS["inspire"])
                oo = np.maximum(o[cols5], 1e-3)
                c5 = (oo - v[:, cols5]) / oo
                c5[:, 4] = (oo[4] - v[:, cols5[4]]) / (0.66 * oo[4])
            clos[side] = closure_15(c5)
        np.savez(f"{out}/ep{ep:06d}_in.npz", q=q, quat=quat, xyz=xyz, left=clos["left"], right=clos["right"],
                 timestamp=e["timestamp"].values.astype(np.float32), task_index=e["task_index"].values.astype(np.int64),
                 frame_index=e["frame_index"].values.astype(np.int64))
    json.dump({"root": root, "family": fam, "format": "new" if new else "robot_q_current",
               "episodes": sorted(int(x) for x in df.episode_index.unique()), "fps": info["fps"]},
              open(f"{out}/unit.json", "w"))
    return name, f"{fam} {len(df.episode_index.unique())} episodes"


def crop_left_half(src, dst):
    import av
    with av.open(src) as cin, av.open(dst, "w") as cout:
        s = cin.streams.video[0]
        o = cout.add_stream("libx264", rate=FPS)
        o.width, o.height, o.pix_fmt = s.width // 2, s.height, "yuv420p"
        o.options = {"crf": "20", "preset": "veryfast", "g": "15"}  # keyframe every 0.5 s: cheap random access
        for f in cin.decode(s):
            img = f.to_ndarray(format="rgb24")[:, : s.width // 2]
            for pkt in o.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")):
                cout.mux(pkt)
        for pkt in o.encode():
            cout.mux(pkt)


def video_frames(path):
    import av
    with av.open(path) as c:
        return sum(1 for _ in c.decode(video=0))


def extract_omega(task, work, pylib):
    task = task.rstrip("/")  # the glob of the task folders ends in "/": the basename would be empty
    sys.path.append(pylib)
    import h5py

    out = f"{work}/omega/{os.path.basename(task)}"
    if os.path.exists(f"{out}/unit.json"):
        return os.path.basename(task), "cached"
    os.makedirs(out, exist_ok=True)
    eps = sorted(glob.glob(f"{task}/*/state_action.hdf5"))
    kept = []
    for i, h5 in enumerate(eps):
        d = os.path.dirname(h5)
        with h5py.File(h5) as f:
            q = f["sonic/body_q_measured"][:].astype(np.float64)
            quat = f["sonic/base_quat_measured"][:].astype(np.float64)[:, [1, 2, 3, 0]]
            ins = {s: f[f"state/inspire_{s}_state"][:].astype(np.float64) for s in ("left", "right")}
        try:
            crop_left_half(f"{d}/ego.mp4", f"{out}/ep{i:06d}.mp4")
            T = min(len(q), video_frames(f"{out}/ep{i:06d}.mp4"))
        except Exception as e:  # a broken ego.mp4 (some episodes): drop the episode, not the task
            print(f"omega skip {d}: {type(e).__name__}: {e}", flush=True)
            if os.path.exists(f"{out}/ep{i:06d}.mp4"):
                os.remove(f"{out}/ep{i:06d}.mp4")
            continue
        if T < 60:
            continue
        clos = {}
        for s in ("left", "right"):
            v = ins[s][:T]
            c5 = np.stack([1 - v[:, OMEGA_COLS[k]] / 1000 for k in ("index", "middle", "pinky", "ring")]
                          + [(1000 - v[:, 4]) / (1000 - 474)], 1)
            clos[s] = closure_15(c5)
        np.savez(f"{out}/ep{i:06d}_in.npz", q=q[:T], quat=quat[:T], xyz=np.zeros((0, 3)), left=clos["left"],
                 right=clos["right"], source=d)
        kept.append(i)
    json.dump({"task": os.path.basename(task), "episodes": kept}, open(f"{out}/unit.json", "w"))
    return os.path.basename(task), f"{len(kept)} episodes"


def extract_mncai(work):
    """Resample the 50 fps dataset to 30 fps: the vectors linearly, the video by the nearest frame."""
    import av
    import pandas as pd

    out = f"{work}/mncai/all"
    if os.path.exists(f"{out}/unit.json"):
        return "mncai", "cached"
    os.makedirs(out, exist_ok=True)
    kept = []
    for split in ("train", "val"):
        for line in open(f"{MNCAI}/{split}/meta/episodes.jsonl"):
            e = json.loads(line)
            src = e["source_episode_index"]
            df = pd.read_parquet(f"{MNCAI}/{split}/data/chunk-000/episode_{e['episode_index']:06d}.parquet",
                                 columns=["observation.smplx"])
            x = np.stack(df["observation.smplx"].values).astype(np.float64)
            t50 = np.arange(len(x)) / 50
            t30 = np.arange(int(t50[-1] * FPS) + 1) / FPS
            y = np.stack([np.interp(t30, t50, x[:, j]) for j in range(x.shape[1])], 1).astype(np.float32)
            with av.open(f"{MNCAI}/{split}/videos/chunk-000/observation.images.ego_view/episode_{e['episode_index']:06d}.mp4") as cin, \
                    av.open(f"{out}/ep{src:06d}.mp4", "w") as cout:
                s = cin.streams.video[0]
                o = cout.add_stream("libx264", rate=FPS)
                o.width, o.height, o.pix_fmt = s.width, s.height, "yuv420p"
                o.options = {"crf": "20", "preset": "veryfast", "g": "15"}  # keyframe every 0.5 s: cheap random access
                frames = [f.to_ndarray(format="rgb24") for f in cin.decode(s)]
                n = 0
                for t in t30:
                    i = min(int(round(t * 50)), len(frames) - 1)
                    for pkt in o.encode(av.VideoFrame.from_ndarray(frames[i], format="rgb24")):
                        cout.mux(pkt)
                    n += 1
                for pkt in o.encode():
                    cout.mux(pkt)
            np.save(f"{out}/ep{src:06d}_smplx.npy", y)
            kept.append(src)
    json.dump({"episodes": sorted(kept)}, open(f"{out}/unit.json", "w"))
    return "mncai", f"{len(kept)} episodes"


# ------------------------------------------------------------------ fit: per-episode SMPL-X
def smooth(x, n):
    if len(x) < n:
        return x
    pad = np.concatenate([np.repeat(x[:1], n // 2, 0), x, np.repeat(x[-1:], n // 2, 0)])
    k = np.ones(n) / n
    return np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(x.shape[1])], 1)


def fit_episode(job):
    inp, model_dir, threads, iters = job
    out = inp.replace("_in.npz", "_smplx.npy")
    if os.path.exists(out):
        return inp, "cached"
    try:
        import torch
        torch.set_num_threads(threads)
        from g1_to_smplx import assemble, curl, fit_body, root_orient

        d = np.load(inp)
        stem = inp.replace("_in.npz", "")
        np.savez(f"{stem}_q.npz", q=d["q"], names=np.array(JOINTS))
        subprocess.run([SONIC_PY, "-I", f"{HERE}/g1_fk.py", f"{stem}_q.npz", f"{stem}_fk.npz", "--xml", XML,
                        "--grid", "0.05"], check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, OMP_NUM_THREADS="1"))
        fk = dict(np.load(f"{stem}_fk.npz"))
        model = dict(np.load(f"{model_dir}/smplx/SMPLX_NEUTRAL.npz", allow_pickle=True))
        body_pose, _ = fit_body(fk, model, iters)
        orient, heading = root_orient(d["quat"])
        xy = None
        if len(d["xyz"]):
            xy = heading.apply(smooth(d["xyz"], SMOOTH) - d["xyz"][:1])[:, :2].astype(np.float32)
        hands = {s: curl(d[s], model, s) for s in ("left", "right")}
        p = assemble(body_pose, orient, hands, model_dir, xy=xy)
        T = len(body_pose)
        parts = []
        for k, n in SMPLX_PARTS:
            x = p[k].reshape(T, n) if k != "betas" else None
            if k.endswith(("orient", "pose")):
                x = np.concatenate([unwrap_rotvec(x[:, i:i + 3]) for i in range(0, n, 3)], 1)
            parts.append(x)
        vec = np.concatenate(parts, 1).astype(np.float32)
        assert vec.shape == (T, 178) and np.isfinite(vec).all()
        np.save(out, vec)
        for f in (f"{stem}_q.npz", f"{stem}_fk.npz"):
            os.remove(f)
        return inp, "ok"
    except Exception:
        return inp, "FAIL " + traceback.format_exc(limit=3)


# ------------------------------------------------------------------ assemble
def smplx_feature():
    return {"dtype": "float32", "shape": [178], "names": [f"{k}_{i}" for k, n in SMPLX_PARTS for i in range(n)]}


def modality(video_key, task_key):
    m = {"state": {}, "action": {}, "video": {"ego_view": {"original_key": video_key}},
         "annotation": {"human.task_description": {"original_key": task_key}}}
    start, keys = 0, {"smplx": (0, 178)}
    for k, n in SMPLX_PARTS:
        keys[f"smplx_{k}"] = (start, start + n); start += n
    for g in ("state", "action"):
        for k, (a, b) in keys.items():
            m[g][k] = {"start": a, "end": b, "original_key": "observation.smplx", "dtype": "float32"}
    return m


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        os.link(src, dst)


def assemble_unifolm(name, work, dst):
    import pandas as pd

    unit = json.load(open(f"{work}/unifolm/{name}/unit.json"))
    root = unit["root"]
    info = json.load(open(f"{root}/meta/info.json"))
    vkeys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    vkey = "observation.images.head_stereo_left" if "observation.images.head_stereo_left" in vkeys else \
        ("observation.images.cam_0" if "observation.images.cam_0" in vkeys else vkeys[0])
    meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/meta/episodes/*/*.parquet"))])
    meta = meta.set_index("episode_index", drop=False)
    vcols = [f"videos/{vkey}/{c}" for c in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    # an episode needs its fit and its video entry (Dex1_Put_Clothes_into_Washing_Machine: ep 154 has data, no meta)
    done = [ep for ep in unit["episodes"]
            if os.path.exists(f"{work}/unifolm/{name}/ep{ep:06d}_smplx.npy") and ep in meta.index]
    summary = {}
    for split in ("train", "val"):
        eps = [ep for ep in done if is_val(ep) == (split == "val")]
        out = f"{dst}/unifolm/{name}/{split}"
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(f"{out}/meta/episodes/chunk-000")
        rows, index, frames = [], 0, 0
        for fi in range(0, len(eps), 50):
            parts = []
            for ep in eps[fi: fi + 50]:
                d = np.load(f"{work}/unifolm/{name}/ep{ep:06d}_in.npz")
                vec = np.load(f"{work}/unifolm/{name}/ep{ep:06d}_smplx.npy")
                T = len(vec)
                parts.append(pd.DataFrame({
                    "observation.smplx": list(vec), "timestamp": d["timestamp"][:T], "frame_index": np.arange(T),
                    "episode_index": np.full(T, ep), "index": np.arange(index, index + T),
                    "task_index": d["task_index"][:T]}))
                m = meta.loc[ep]
                rows.append({"episode_index": ep, "tasks": list(m["tasks"]), "length": T, "data/chunk_index": 0,
                             "data/file_index": fi // 50, "dataset_from_index": index, "dataset_to_index": index + T,
                             **{c: m[c] for c in vcols}})
                index += T
            os.makedirs(f"{out}/data/chunk-000", exist_ok=True)
            pd.concat(parts).to_parquet(f"{out}/data/chunk-000/file-{fi // 50:03d}.parquet")
        if not rows:
            shutil.rmtree(out)
            continue
        pd.DataFrame(rows).to_parquet(f"{out}/meta/episodes/chunk-000/file-000.parquet")
        tasks = pd.read_parquet(f"{root}/meta/tasks.parquet")
        if "task" in tasks.columns:  # a few repos store the task as a column: the loader looks tasks up by index
            tasks = tasks.set_index("task")[["task_index"]]
        tasks.to_parquet(f"{out}/meta/tasks.parquet")
        for r in rows:
            c, f = int(r[vcols[0]]), int(r[vcols[1]])
            rel = info["video_path"].format(video_key=vkey, chunk_index=c, file_index=f)
            link(f"{root}/{rel}", f"{out}/{rel}")
        feats = {vkey: info["features"][vkey], "observation.smplx": smplx_feature()}
        for k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
            feats[k] = info["features"][k]
        json.dump(dict(info, features=feats, total_episodes=len(rows), total_frames=index, splits={split: f"0:{len(rows)}"},
                       source=f"unitreerobotics/{os.path.basename(root)}", hand_family=unit["family"],
                       smplx_layout=dict(SMPLX_PARTS)), open(f"{out}/meta/info.json", "w"), indent=2)
        json.dump(modality(vkey, "task_index"), open(f"{out}/meta/modality.json", "w"), indent=2)
        summary[split] = (len(rows), index)
    return name, summary


def write_v2(out, episodes, tasks, robot_type, source, video_shape):
    """episodes: list of (vec (T,178), video path, task_index, extra dict) -> v2.0 dataset at out."""
    import pandas as pd

    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(f"{out}/meta")
    index, lines = 0, []
    vkey = "observation.images.ego_view"
    for i, (vec, video, task, extra) in enumerate(episodes):
        T, chunk = len(vec), i // 1000
        os.makedirs(f"{out}/data/chunk-{chunk:03d}", exist_ok=True)
        pd.DataFrame({"observation.smplx": list(vec), "timestamp": (np.arange(T) / FPS).astype(np.float32),
                      "frame_index": np.arange(T), "episode_index": np.full(T, i), "index": np.arange(index, index + T),
                      "task_index": np.full(T, task), "annotation.human.task_description": np.full(T, task),
                      "next.done": np.arange(T) == T - 1}).to_parquet(f"{out}/data/chunk-{chunk:03d}/episode_{i:06d}.parquet")
        link(video, f"{out}/videos/chunk-{chunk:03d}/{vkey}/episode_{i:06d}.mp4")
        lines.append({"episode_index": i, "length": T, "task_index": task, "tasks": [tasks[task]], **extra})
        index += T
    with open(f"{out}/meta/episodes.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in lines)
    with open(f"{out}/meta/tasks.jsonl", "w") as f:
        f.writelines(json.dumps({"task_index": i, "task": t}) + "\n" for i, t in enumerate(tasks))
    vid = {"dtype": "video", "shape": list(video_shape), "names": ["height", "width", "channel"],
           "info": {"video.fps": FPS, "video.codec": "h264", "video.pix_fmt": "yuv420p"}}
    scalar = lambda t: {"dtype": t, "shape": [1], "names": None}
    feats = {vkey: vid, "observation.smplx": smplx_feature(), "timestamp": scalar("float32"),
             "frame_index": scalar("int64"), "episode_index": scalar("int64"), "index": scalar("int64"),
             "task_index": scalar("int64"), "annotation.human.task_description": scalar("int64"),
             "next.done": scalar("bool")}
    json.dump({"codebase_version": "v2.0", "robot_type": robot_type, "fps": FPS, "total_episodes": len(lines),
               "total_frames": index, "total_tasks": len(tasks), "total_videos": len(lines),
               "total_chunks": (len(lines) - 1) // 1000 + 1, "chunks_size": 1000, "splits": {"all": f"0:{len(lines)}"},
               "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
               "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
               "features": feats, "source": source, "smplx_layout": dict(SMPLX_PARTS)},
              open(f"{out}/meta/info.json", "w"), indent=2)
    json.dump(modality(vkey, "annotation.human.task_description"), open(f"{out}/meta/modality.json", "w"), indent=2)
    return len(lines), index


def assemble_omega(work, dst):
    units = sorted(glob.glob(f"{work}/omega/*/unit.json"))
    tasks = [json.load(open(u))["task"] for u in units]
    sentences = [t.replace("_", " ").capitalize() + "." for t in tasks]
    split_eps = {"train": [], "val": []}
    for ti, u in enumerate(units):
        d = os.path.dirname(u)
        for i in json.load(open(u))["episodes"]:
            if not os.path.exists(f"{d}/ep{i:06d}_smplx.npy"):
                continue
            src = str(np.load(f"{d}/ep{i:06d}_in.npz")["source"])
            vec = np.load(f"{d}/ep{i:06d}_smplx.npy")
            split_eps["val" if is_val(i) else "train"].append(
                (vec, f"{d}/ep{i:06d}.mp4", ti, {"source_episode": os.path.relpath(src, OMEGA)}))
    return {s: write_v2(f"{dst}/omega/{s}", e, sentences, "unitree_g1_inspire", "keycharon/omega-HOME", (360, 640, 3))
            for s, e in split_eps.items()}


def assemble_mncai(work, dst):
    d = f"{work}/mncai/all"
    eps = json.load(open(f"{d}/unit.json"))["episodes"]
    task = ["Pick up the trash bag from the floor and put it in the bin."]
    split_eps = {s: [(np.load(f"{d}/ep{ep:06d}_smplx.npy"), f"{d}/ep{ep:06d}.mp4", 0,
                      {"source_episode_index": ep, "recovery": ep >= 81}) for ep in eps if is_val(ep) == (s == "val")]
                 for s in ("train", "val")}
    return {s: write_v2(f"{dst}/mncai/{s}", e, task, "unitree_g1_dex3", "mncai/G1_Dex3_Trash_LocoManipulation", (480, 640, 3))
            for s, e in split_eps.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dst"); ap.add_argument("--model", required=True)
    ap.add_argument("--stage", default="all", choices=["extract", "fit", "assemble", "all"])
    ap.add_argument("--workers", type=int, default=40); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--pylib", default=next((p for p in sys.path if p.endswith("pylib")), ""))
    ap.add_argument("--limit", type=int, default=0, help="test: episodes per unit")
    args = ap.parse_args()
    work = f"{args.dst}/_work"
    os.makedirs(work, exist_ok=True)
    log = lambda *a: print(*a, flush=True)

    if args.stage in ("extract", "all"):
        with ProcessPoolExecutor(args.workers, mp_context=SPAWN) as pool:
            futs = [pool.submit(extract_unifolm, r, work) for r in unifolm_units()]
            futs += [pool.submit(extract_omega, t, work, args.pylib) for t in sorted(glob.glob(f"{OMEGA}/*/"))
                     if glob.glob(f"{t}/*/state_action.hdf5")]
            futs.append(pool.submit(extract_mncai, work))
            for f in as_completed(futs):
                try:
                    log("extract", *f.result())
                except Exception:
                    log("extract FAIL", traceback.format_exc(limit=3))

    if args.stage in ("fit", "all"):
        inputs = sorted(glob.glob(f"{work}/*/*/ep*_in.npz"))
        if args.limit:
            by_unit = {}
            for p in inputs:
                by_unit.setdefault(os.path.dirname(p), []).append(p)
            inputs = [p for v in by_unit.values() for p in v[: args.limit]]
        log(f"fit: {len(inputs)} episodes")
        n_ok = n_fail = 0
        with ProcessPoolExecutor(args.workers, mp_context=SPAWN) as pool:
            for i, (inp, status) in enumerate(pool.map(fit_episode, [(p, args.model, args.threads, args.iters) for p in inputs],
                                                       chunksize=1)):
                n_ok += not status.startswith("FAIL"); n_fail += status.startswith("FAIL")
                if status.startswith("FAIL") or i % 200 == 0:
                    log(f"[{i + 1}/{len(inputs)}] {os.path.relpath(inp, work)} {status} (ok {n_ok}, fail {n_fail})")
        log(f"fit done: ok {n_ok}, fail {n_fail}")

    if args.stage in ("assemble", "all"):
        mixture = {"train": [], "val": []}
        with ProcessPoolExecutor(min(args.workers, 32), mp_context=SPAWN) as pool:
            futs = {pool.submit(assemble_unifolm, os.path.basename(os.path.dirname(u)), work, args.dst): u
                    for u in sorted(glob.glob(f"{work}/unifolm/*/unit.json"))}
            for f in as_completed(futs):
                name, summary = f.result()
                log("assemble unifolm", name, summary)
                for s in summary:
                    mixture[s].append(f"unifolm/{name}/{s}")
        for src, fn in (("omega", assemble_omega), ("mncai", assemble_mncai)):
            summary = fn(work, args.dst)
            log("assemble", src, summary)
            for s, (n, _) in summary.items():
                if n:
                    mixture[s].append(f"{src}/{s}")
        mixture = {s: sorted(v) for s, v in mixture.items()}
        json.dump(mixture, open(f"{args.dst}/mixture.json", "w"), indent=1)
        log("mixture:", {s: len(v) for s, v in mixture.items()})


if __name__ == "__main__":
    main()
