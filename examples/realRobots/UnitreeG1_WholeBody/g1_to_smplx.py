"""Measured G1 (29 dof + Dex3) -> SMPL-X: retarget the robot's own joint angles to a human body.

The body pose is fitted per frame so that SMPL-X bone directions match the robot's (from g1_fk.py, MuJoCo FK of
observation.state): thighs, shins, upper arms and forearms from link positions; feet, torso, shoulders line and head
from the link rotations applied to the SMPL-X rest directions (G1's zero pose stands upright with flat feet, like
the SMPL-X rest pose); hands from the wrist->fingers direction and the middle->index spread. Directions, not
positions, so the robot's smaller size does not matter. The root rotation is the measured pelvis orientation
(observation.root_orientation, wxyz, first-frame heading removed). There is no measured translation; transl only
puts the lowest vertex on the floor. Hands follow the measured Dex3 joints (3 fingers: ring and pinky copy middle).

  python g1_to_smplx.py fit    <episode.parquet> <fk.npz> <out.npz> --model <dir with smplx/SMPLX_NEUTRAL.npz>
  python g1_to_smplx.py render <out.npz> <fk.npz> <video.mp4> <out_prefix> --model <dir>

Validation: where the dataset has the operator's SMPL (teleop.smpl_pose, zero while the planner drives), fit
prints the joint error of the retargeted body against it (the robot tracks the operator, so a few cm is expected).
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "omega_home"))
from omega_to_smplx import Z_UP, curl, forward  # noqa: E402

FPS = 50
# SMPL-X joints
PELVIS, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, L_FOOT, R_FOOT = 0, 1, 2, 4, 5, 7, 8, 10, 11
NECK, HEAD, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 12, 15, 16, 17, 18, 19, 20, 21
SPINE3 = 9
L_INDEX1, L_MIDDLE1, R_INDEX1, R_MIDDLE1 = 25, 28, 40, 43
# Dex3 joint state order in observation.state (per hand): index 0/1, middle 0/1, thumb 0/1/2; closed limits (rad)
DEX3_CLOSED = np.array([1.57, 1.75, 1.57, 1.75, 1.05, 1.05, 1.75])


def g1_targets(fk):
    """Target bone directions in the pelvis frame: list of (smplx parent, smplx child, kind, (T, 3) or link)."""
    names = [str(b) for b in fk["bodies"]]
    P = {n: fk["pos"][:, i] for i, n in enumerate(names)}
    R = {n: fk["rot"][:, i] for i, n in enumerate(names)}
    pos = []  # bones whose direction is the direction between two robot points
    for s, S in (("left", "L"), ("right", "R")):
        hip, knee, ankle = P[f"{s}_hip_roll_link"], P[f"{s}_knee_link"], P[f"{s}_ankle_roll_link"]
        sho, elb, wri = P[f"{s}_shoulder_roll_link"], P[f"{s}_elbow_link"], P[f"{s}_wrist_yaw_link"]
        fingers = (P[f"{s}_hand_index_0_link"] + P[f"{s}_hand_middle_0_link"]) / 2
        spread = P[f"{s}_hand_index_0_link"] - P[f"{s}_hand_middle_0_link"]
        J = globals()
        pos += [(J[f"{S}_HIP"], J[f"{S}_KNEE"], hip, knee), (J[f"{S}_KNEE"], J[f"{S}_ANKLE"], knee, ankle),
                (J[f"{S}_SHO"], J[f"{S}_ELB"], sho, elb), (J[f"{S}_ELB"], J[f"{S}_WRI"], elb, wri),
                (J[f"{S}_WRI"], J[f"{S}_INDEX1"], wri, fingers),  # hand pointing; index1~middle1 midpoint below
                (J[f"{S}_MIDDLE1"], J[f"{S}_INDEX1"], np.zeros_like(spread), spread)]
    rot = [  # bones that turn with a robot link from the SMPL-X rest direction
        (L_ANKLE, L_FOOT, R["left_ankle_roll_link"]), (R_ANKLE, R_FOOT, R["right_ankle_roll_link"]),
        (SPINE3, NECK, R["torso_link"]), (NECK, HEAD, R["torso_link"]), (R_SHO, L_SHO, R["torso_link"]),
    ]
    return pos, rot


class Body:
    """SMPL-X joint positions only (betas 0), in the z-up data frame, differentiable in the body pose."""

    def __init__(self, model):
        import torch
        self.torch = torch
        J = model["J_regressor"] @ model["v_template"]
        self.rest = torch.tensor(J, dtype=torch.float32)
        self.parents = torch.tensor(model["kintree_table"][0].astype(np.int64)); self.parents[0] = -1
        self.zup = torch.tensor(Z_UP, dtype=torch.float32)

    def joints(self, body_pose):  # (T, 21, 3) axis-angle -> (T, 55, 3), pelvis at its rest place, no root rotation
        from smplx.lbs import batch_rigid_transform, batch_rodrigues
        torch = self.torch
        T = len(body_pose)
        aa = torch.cat([torch.zeros(T, 1, 3), body_pose, torch.zeros(T, 33, 3)], 1)
        rots = batch_rodrigues(aa.reshape(-1, 3)).reshape(T, 55, 3, 3)
        posed, _ = batch_rigid_transform(rots, self.rest.expand(T, -1, -1).contiguous(), self.parents)
        return posed @ self.zup.T


def fit_body(fk, model, iters=600):
    """SMPL-X body_pose (T, 63) whose bone directions follow the robot's (g1_fk.py output, pelvis frame)."""
    import torch

    T = len(fk["pos"])
    body = Body(model)
    rest = body.joints(torch.zeros(1, 21, 3))[0].numpy()
    unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
    pos, rot = g1_targets(fk)
    pa, ch, tgt = [], [], []
    for p, c, a, b in pos:
        pa.append(p); ch.append(c); tgt.append(unit(b - a))
    for p, c, Rl in rot:  # rest direction of the SMPL-X bone turned by the robot link (rotation relative to zero pose)
        pa.append(p); ch.append(c); tgt.append(np.einsum("tij,j->ti", Rl, unit(rest[c] - rest[p])))
    tgt = torch.tensor(np.stack(tgt, 1), dtype=torch.float32)  # T, K, 3
    pa, ch = torch.tensor(pa), torch.tensor(ch)
    wt = torch.ones(len(pa)); wt[-5:-3] = 0.5  # feet
    # hand pointing: the robot's index/middle midpoint vs SMPL-X's index1/middle1 midpoint
    hand_k = [i for i, (p, c, *_) in enumerate(pos) if c in (L_INDEX1, R_INDEX1) and p in (L_WRI, R_WRI)]

    init = torch.zeros(T, 21, 3)
    init[:, L_SHO - 1, 2], init[:, R_SHO - 1, 2] = -1.2, 1.2  # arms down: about SMPL-X z (forward)
    x = init.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.03)
    for it in range(iters):
        J = body.joints(x)
        child = J[:, ch].clone()
        for k in hand_k:
            mid = L_MIDDLE1 if pa[k] == L_WRI else R_MIDDLE1
            child[:, k] = (J[:, ch[k]] + J[:, mid]) / 2
        d = child - J[:, pa]
        d = d / (d.norm(dim=-1, keepdim=True) + 1e-9)
        l_dir = ((1 - (d * tgt).sum(-1)) * wt).mean()
        spine = x[:, [2, 5, 8]]  # SMPL-X spine1/2/3 share the bend
        l_reg = 1e-3 * (x ** 2).mean() + 1e-2 * ((spine - spine.mean(1, keepdim=True)) ** 2).mean() \
            + 1e-2 * (x[:, [12, 13]] ** 2).mean()  # collars stay near rest
        l_smooth = 1e-1 * ((x[1:] - x[:-1]) ** 2).mean()
        loss = l_dir + l_reg + l_smooth
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0 or it == iters - 1:
            ang = np.degrees(np.arccos(np.clip((d * tgt).sum(-1).detach().numpy(), -1, 1)))
            print(f"iter {it}: loss {loss.item():.4f}  bone angle error mean {ang.mean():.1f} deg, p95 {np.percentile(ang, 95):.1f}")
    return x.detach().numpy().reshape(T, 63).astype(np.float32), body


def root_orient(quat_xyzw):
    """Pelvis orientation in the z-up world -> SMPL-X global_orient, first-frame heading removed; also that heading."""
    world = Rotation.from_quat(quat_xyzw)
    heading = Rotation.from_euler("z", -world[0].as_euler("zyx")[0])
    world = (heading * world).as_matrix()
    return Rotation.from_matrix(Z_UP.T @ world @ Z_UP).as_rotvec().astype(np.float32), heading


def assemble(body_pose, orient, hands, model_dir, xy=None):
    """SMPL-X params; transl: xy (T, 2, z-up world, optional) and the height that puts the lowest vertex on the floor."""
    T = len(body_pose)
    zeros = lambda n: np.zeros((T, n), np.float32)
    params = dict(global_orient=orient, body_pose=body_pose, transl=zeros(3), left_hand_pose=hands["left"],
                  right_hand_pose=hands["right"], jaw_pose=zeros(3), leye_pose=zeros(3), reye_pose=zeros(3),
                  expression=zeros(10), betas=np.zeros(10, np.float32))
    verts, _, _ = forward(params, model_dir, canonical=False)
    up = np.zeros((T, 3), np.float32)
    up[:, 2] = -verts[..., 2].min(1)  # lowest vertex on the floor (z-up)
    if xy is not None:
        up[:, :2] = xy
    params["transl"] = up @ Z_UP  # z-up offset -> model frame
    return params


def fit(parquet, fk_path, out, model_dir, iters=600):
    import pandas as pd
    import torch

    df = pd.read_parquet(parquet)
    T = len(df)
    col = lambda k: np.stack(df[k].values).astype(np.float64).reshape(T, -1)
    fk = dict(np.load(fk_path))
    model = dict(np.load(f"{model_dir}/smplx/SMPLX_NEUTRAL.npz", allow_pickle=True))
    body_pose, body = fit_body(fk, model, iters)
    orient, _ = root_orient(col("observation.root_orientation")[:, [1, 2, 3, 0]])  # wxyz

    state = col("observation.state")
    hands = {}
    for side, sl in (("left", slice(22, 29)), ("right", slice(36, 43))):
        c = np.clip(np.abs(state[:, sl]) / DEX3_CLOSED, 0, 1)
        idx, mid, thumb = [c[:, 0], c[:, 1], c[:, 1]], [c[:, 2], c[:, 3], c[:, 3]], [c[:, 5], c[:, 6], c[:, 6]]
        closed = np.stack(idx + mid + mid + mid + thumb, 1)  # index, middle, pinky, ring (= middle), thumb
        hands[side] = curl(closed, model, side)

    params = assemble(body_pose, orient, hands, model_dir)

    op = col("teleop.smpl_pose")
    valid = np.abs(op).sum(1) > 0
    params.update(operator_body_pose=op.astype(np.float32), operator_valid=valid,
                  operator_quat_w=col("teleop.body_quat_w").astype(np.float32), fps=FPS)
    np.savez(out, **params)
    if valid.any():
        with torch.no_grad():
            a = body.joints(torch.tensor(body_pose[valid].reshape(-1, 21, 3)))[:, :22].numpy()
            b = body.joints(torch.tensor(op[valid].reshape(-1, 21, 3), dtype=torch.float32))[:, :22].numpy()
        e = np.linalg.norm((a - a[:, :1]) - (b - b[:, :1]), axis=-1)
        names = ["pelvis", "Lhip", "Rhip", "spine1", "Lknee", "Rknee", "spine2", "Lankle", "Rankle", "spine3",
                 "Lfoot", "Rfoot", "neck", "Lcollar", "Rcollar", "head", "Lsho", "Rsho", "Lelb", "Relb", "Lwri", "Rwri"]
        print(f"vs operator SMPL ({valid.sum()} of {T} frames): joint error mean {e.mean() * 100:.1f} cm, "
              f"per-frame max p50 {np.median(e.max(1)) * 100:.1f} cm")
        print("  per joint (cm):", {n: round(float(v) * 100, 1) for n, v in zip(names, e.mean(0)) if v > 0.02})
    print(f"{out}: {T} frames")


def g1_mesh(fk, t, root):
    tris = []
    for i in range(len(fk["geom_body"])):
        b = fk["geom_body"][i]
        R, p = fk["rot"][t, b], fk["pos"][t, b]
        v = fk[f"geom_v{i}"] @ fk["geom_rot"][i].T + fk["geom_pos"][i]
        v = (v @ R.T + p) @ root.T
        tris.append(v[fk[f"geom_f{i}"]])
    tris = np.concatenate(tris)
    tris[..., 2] -= tris[..., 2].min()
    return tris


def render(npz, fk_path, video, out, model_dir, step=2, workers=16):
    import multiprocessing as mp

    import av
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    p = dict(np.load(npz)); fk = dict(np.load(fk_path))
    T = len(p["body_pose"])
    frames = [f.to_ndarray(format="rgb24") for f in av.open(video).decode(video=0)]
    T = min(T, len(frames))
    keys = ("global_orient", "body_pose", "transl", "left_hand_pose", "right_hand_pose", "jaw_pose", "leye_pose",
            "reye_pose", "expression")
    ours = {k: p[k] for k in keys} | {"betas": p["betas"]}
    v_ours, _, faces = forward(ours, model_dir, canonical=False)
    fps = int(p.get("fps", FPS))
    path = (p["transl"] @ Z_UP.T)[:, :2]  # z-up floor position of the body over time
    has_op = "operator_body_pose" in p
    if not has_op:  # no operator SMPL: the third panel shows the retargeted body from the side instead
        p["operator_valid"] = np.zeros(T, bool)
        p["operator_body_pose"] = p["body_pose"]; p["operator_quat_w"] = np.tile([1.0, 0, 0, 0], (T, 1))
    # operator: its own root (body_quat_w, heading removed), flat hands at the mean, on the floor
    q = p["operator_quat_w"].astype(np.float64)
    q[~p["operator_valid"]] = [1, 0, 0, 0]
    w = Rotation.from_quat(q[:, [1, 2, 3, 0]])
    first = np.argmax(p["operator_valid"])
    w = (Rotation.from_euler("z", -w[first].as_euler("zyx")[0]) * w).as_matrix()
    op = dict(ours, global_orient=Rotation.from_matrix(Z_UP.T @ w @ Z_UP).as_rotvec().astype(np.float32),
              body_pose=p["operator_body_pose"], transl=np.zeros_like(p["transl"]))
    v_op, _, _ = forward(op, model_dir, canonical=False)
    v_op[..., 2] -= v_op[..., 2].min(1, keepdims=True)
    roots = Rotation.from_rotvec(p["global_orient"]).as_matrix()
    roots = Z_UP @ roots @ Z_UP.T  # back to the z-up pelvis rotation
    f4 = faces

    fig = plt.figure(figsize=(19, 6.2), dpi=80)
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.0, top=0.9, wspace=0.0)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1, 1, 1])
    ax_v = fig.add_subplot(gs[0]); axes = [fig.add_subplot(gs[i], projection="3d") for i in (1, 2, 3)]
    eye = np.array([np.cos(np.radians(10)) * np.cos(np.radians(35)), np.cos(np.radians(10)) * np.sin(np.radians(35)),
                    np.sin(np.radians(10))])

    def shade(tri, rgb):
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        return (0.35 + 0.65 * np.abs(n @ eye))[:, None] * np.array(rgb)

    def draw(t):
        ax_v.clear(); ax_v.imshow(frames[t]); ax_v.axis("off"); ax_v.set_title("ego camera")
        third = (v_op[t][f4], [0.87, 0.74, 0.62],
                 "operator SMPL-X (teleop)" if p["operator_valid"][t] else "operator SMPL: none (planner)", 35, False)
        if not has_op:
            third = (v_ours[t][f4], [0.69, 0.77, 0.87], "SMPL-X retargeted, side view + floor path", 125, True)
        panels = [(g1_mesh(fk, t, roots[t]), [0.75, 0.75, 0.75], "G1 measured (observation.state)", 35, False),
                  (v_ours[t][f4], [0.69, 0.77, 0.87], "SMPL-X retargeted from G1 + floor path", 35, True), third]
        for ax, (tri, rgb, title, az, trail) in zip(axes, panels):
            ax.clear()
            show = title != "operator SMPL: none (planner)"
            if show:
                ax.add_collection3d(Poly3DCollection(tri, facecolors=shade(tri, rgb), edgecolors="none"))
            c = np.array([0.0, 0.0, 0.9]); c[:2] = tri.reshape(-1, 3)[:, :2].mean(0) if show else 0
            if trail:  # where the body has walked, drawn on the floor around the current position
                tr = path[: t + 1] - path[t] + c[:2]
                ax.plot(tr[:, 0], tr[:, 1], np.zeros(len(tr)), color="tab:red", lw=1.5)
            for setl, k in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
                setl(c[k] - 0.9, c[k] + 0.9)
            ax.set_box_aspect((1, 1, 1), zoom=1.75); ax.view_init(10, az); ax.set_axis_off()
            ax.set_title(title, color="black" if show else "gray")
        mode = ("teleop" if p["operator_valid"][t] else "planner") if has_op else f"walked {np.linalg.norm(np.diff(path[: t + 1], axis=0), axis=1).sum():.1f} m"
        fig.suptitle(f"frame {t}/{T}   t={t / fps:.1f}s   ({mode})")
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

    ts = list(range(0, T, step))
    global _DRAW
    _DRAW = draw  # forked workers inherit it
    # run with OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1 (wbt_to_smplx.py does): a worker forked while a
    # BLAS / OpenMP pool thread of this process holds a lock can wait for it forever
    with mp.get_context("fork").Pool(workers) as pool:
        images = pool.map(_draw, ts, chunksize=4)
    container = av.open(out + ".mp4", "w")
    stream = container.add_stream("libx264", rate=max(1, fps // step))
    h, w = images[0].shape[:2]
    stream.width, stream.height, stream.pix_fmt = w // 2 * 2, h // 2 * 2, "yuv420p"
    picks = set(np.linspace(0, T - 1, 6).astype(int) // step * step)
    sheet = []
    for t, img in zip(ts, images):
        img = img[: stream.height, : stream.width]
        for pkt in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            container.mux(pkt)
        if t in picks:
            sheet.append(img)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    plt.imsave(out + ".png", np.concatenate(sheet, 0))
    print("done", out)


_DRAW = None


def _draw(t):
    return _DRAW(t)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fit"); a.add_argument("parquet"); a.add_argument("fk"); a.add_argument("out")
    a.add_argument("--model", required=True); a.add_argument("--iters", type=int, default=600)
    b = sub.add_parser("render"); b.add_argument("npz"); b.add_argument("fk"); b.add_argument("video")
    b.add_argument("out"); b.add_argument("--model", required=True); b.add_argument("--step", type=int, default=2)
    b.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if args.cmd == "fit":
        fit(args.parquet, args.fk, args.out, args.model, args.iters)
    else:
        render(args.npz, args.fk, args.video, args.out, args.model, args.step, args.workers)


if __name__ == "__main__":
    main()
