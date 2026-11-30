"""Omega-HOME episode (state_action.hdf5) -> SMPL-X parameters, and an SMPL-X check / mesh render.

What the episode has (30 Hz, the SONIC VR-teleop reference):
  * action/smpl_pose   (T, 21, 3) axis-angle of the 21 body joints = the SMPL-X body_pose layout (SMPL has 23)
  * action/smpl_joints (T, 24, 3) joint positions in a pelvis frame whose orientation is fixed (z up, x forward,
    y left): the root rotation is not in it
  * action/body_quat_w (T, 4) wxyz, the operator's root orientation in the z-up world (its first-frame heading is
    removed here, so every episode starts facing +x)
What it does not have, filled here: hand pose (from the measured robot hand, hand_pose(); zeros without --model), jaw / eyes
/ expression (zeros), betas (zeros), translation (sonic/base_trans_measured relative to the first frame).

SMPL-X itself is y up, z forward, x left; Z_UP maps it to the z-up / x-forward / y-left frame of the data, and
global_orient = Z_UP^T * body_quat_w * Z_UP puts the root rotation in the model's own frame.

usage:
  python omega_to_smplx.py convert <episode_dir> <out.npz> [--model <dir>]   # --model: hands from the measured robot hand
  python omega_to_smplx.py check   <out.npz> --model <dir with smplx/SMPLX_NEUTRAL.npz>   # joints vs smpl_joints
  python omega_to_smplx.py render  <out.npz> --model <dir> --video <episode_dir> --out <stem>
"""

import argparse

import numpy as np
from scipy.spatial.transform import Rotation

Z_UP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # SMPL-X (x left, y up, z fwd) -> (x fwd, y left, z up)
FPS = 30


OPEN, FIST = 0.5, 2.2  # flexion when open / closed, as a multiple of the SMPL-X mean hand's flexion (3 x intersects)
INSPIRE_OPEN = 1000.0  # Inspire hand reading of an open finger (0 = closed)
THUMB_OPEN, THUMB_CLOSED = 1000.0, 474.0  # the thumb bend only goes down to ~474 in the data
SMPLX_FINGERS = {"index": 3, "middle": 2, "pinky": 0, "ring": 1}  # SMPL-X finger -> Inspire column
WRIST = {"left": 20, "right": 21}
FIRST_JOINT = {"left": 25, "right": 40}  # index1; then index2-3, middle1-3, pinky1-3, ring1-3, thumb1-3


def finger_axes(model, side):
    """(15, 3, 3): per hand joint the unit axes (twist, adduction, flexion) in the rest pose, where SMPL-X joint
    rotations are expressed. twist = along the bone to the next joint, adduction = the palm normal (orthogonalised),
    flexion = their cross product, signed so the mean hand's flexion is positive (curling towards the palm).
    The thumb does not curl about that axis (it opposes, across the palm): its flexion axis is the mean thumb's own
    rotation axis without the twist, so it curls the way the mean hand already does, and adduction is what is left."""
    joints = model["J_regressor"] @ model["v_template"]  # 55, 3
    wrist, first = joints[WRIST[side]], FIRST_JOINT[side]
    palm = np.cross(joints[first] - wrist, joints[first + 6] - wrist)  # index1 x pinky1
    mean = model[f"hands_mean{side[0]}"].reshape(15, 3)
    axes = np.empty((15, 3, 3))
    for k in range(15):
        j = first + k
        bone = joints[j + 1] - joints[j] if k % 3 < 2 else joints[j] - joints[j - 1]  # the last joint: its own bone
        twist = bone / np.linalg.norm(bone)
        adduction = palm - (palm @ twist) * twist
        adduction /= np.linalg.norm(adduction)
        flexion = np.cross(twist, adduction)
        if k >= 12:  # thumb
            flexion = mean[k] - (mean[k] @ twist) * twist
            flexion /= np.linalg.norm(flexion)
            adduction = np.cross(flexion, twist)
        elif mean[k - k % 3] @ flexion < 0:  # the finger's first joint decides, so all three joints curl the same way
            flexion = -flexion
        axes[k] = twist, adduction, flexion
    return axes


def hand_pose(inspire, model, side):
    """Measured robot hand (state/inspire_*_state, T x 6) -> SMPL-X hand pose (T, 45) for flat_hand_mean=False.

    The Inspire reading is [little, ring, middle, index, thumb bend, thumb rotation], 1000 = open, 0 = closed; the
    thumb bend only goes down to ~474. (The command, action/*_hand_joints, is the same per finger for all four
    fingers, 1 - controller trigger; the measured hand differs per finger when an object stops some of them.) Only
    the flexion of each joint follows it, from OPEN x (open) to FIST x (closed) the mean hand's flexion; the
    adduction (spread) and twist stay at the mean hand's. The thumb rotation is not used. SMPL-X orders the 15
    joints index, middle, pinky, ring, thumb (3 each)."""
    closed = np.empty((len(inspire), 5), np.float32)
    for i, name in enumerate(("index", "middle", "pinky", "ring")):
        closed[:, i] = 1.0 - inspire[:, SMPLX_FINGERS[name]] / INSPIRE_OPEN
    closed[:, 4] = (THUMB_OPEN - inspire[:, 4]) / (THUMB_OPEN - THUMB_CLOSED)
    return curl(np.clip(closed, 0.0, 1.0).repeat(3, axis=1), model, side)


def curl(closed, model, side):
    """Per-joint closure (T, 15) in [0, 1], SMPL-X joint order -> SMPL-X hand pose (T, 45): only the flexion of each
    joint moves, from OPEN x to FIST x the mean hand's flexion; adduction and twist stay at the mean hand's."""
    mean = model[f"hands_mean{side[0]}"].reshape(15, 3)
    axes = finger_axes(model, side)
    parts = np.einsum("kab,kb->ka", axes, mean)  # (twist, adduction, flexion) of the mean hand, per joint
    flexion = parts[:, 2] * (OPEN + (FIST - OPEN) * closed)  # T, 15
    pose = parts[:, 0, None] * axes[None, :, 0] + parts[:, 1, None] * axes[None, :, 1] + flexion[..., None] * axes[None, :, 2]
    return (pose - mean).reshape(-1, 45).astype(np.float32)  # minus the mean the model adds


def convert(episode_dir, out, model_dir=None):
    import h5py

    with h5py.File(f"{episode_dir}/state_action.hdf5") as f:
        body_pose = f["action/smpl_pose"][:].astype(np.float32)
        joints = f["action/smpl_joints"][:].astype(np.float32)
        quat = f["action/body_quat_w"][:].astype(np.float64)  # wxyz
        trans = f["sonic/base_trans_measured"][:] if "sonic/base_trans_measured" in f else np.zeros((len(quat), 3))
        inspire = {side: f[f"state/inspire_{side}_state"][:].astype(np.float32) for side in ("left", "right")}
    T = len(body_pose)
    world = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
    heading = Rotation.from_euler("z", -world[0].as_euler("zyx")[0])  # start facing +x
    world = (heading * world).as_matrix()
    orient = Rotation.from_matrix(Z_UP.T @ world @ Z_UP).as_rotvec().astype(np.float32)
    transl = (heading.apply(trans - trans[:1]) @ Z_UP).astype(np.float32)  # z-up offset in the model frame
    zeros = lambda n: np.zeros((T, n), np.float32)
    hands = {side: zeros(45) for side in ("left", "right")}
    if model_dir:
        model = dict(np.load(f"{model_dir}/smplx/SMPLX_NEUTRAL.npz", allow_pickle=True))
        hands = {side: hand_pose(inspire[side], model, side) for side in hands}
    np.savez(out, global_orient=orient, body_pose=body_pose.reshape(T, 63), transl=transl,
             left_hand_pose=hands["left"], right_hand_pose=hands["right"], jaw_pose=zeros(3), leye_pose=zeros(3),
             reye_pose=zeros(3), expression=zeros(10), betas=np.zeros(10, np.float32),
             smpl_joints=joints, fps=FPS)
    print(f"{out}: {T} frames, {T / FPS:.1f} s")


def forward(params, model_dir, canonical):
    """SMPL-X vertices / joints in the z-up frame; canonical: no root rotation / translation (the smpl_joints frame)."""
    import smplx
    import torch

    T = len(params["body_pose"])
    model = smplx.create(model_dir, model_type="smplx", gender="neutral", use_pca=False, flat_hand_mean=False,
                         num_betas=10, num_expression_coeffs=10, batch_size=T)
    tensor = lambda k: torch.as_tensor(params[k])
    with torch.no_grad():
        out = model(betas=tensor("betas")[None].expand(T, -1),
                    global_orient=torch.zeros(T, 3) if canonical else tensor("global_orient"),
                    transl=torch.zeros(T, 3) if canonical else tensor("transl"),
                    **{k: tensor(k) for k in ("body_pose", "left_hand_pose", "right_hand_pose", "jaw_pose",
                                              "leye_pose", "reye_pose", "expression")})
    return out.vertices.numpy() @ Z_UP.T, out.joints.numpy() @ Z_UP.T, model.faces


def check(npz, model_dir):
    """SMPL-X joints 0-21 vs the recorded smpl_joints 0-21 (same SMPL topology for the body), pelvis-aligned."""
    params = dict(np.load(npz))
    _, joints, _ = forward(params, model_dir, canonical=True)
    ours = joints[:, :22] - joints[:, :1]
    ref = params["smpl_joints"][:, :22] - params["smpl_joints"][:, :1]
    err = np.linalg.norm(ours - ref, axis=-1)  # T, 22
    print(f"joint error (m): mean {err.mean():.3f}, per-frame max p95 {np.percentile(err.max(1), 95):.3f}")
    print("per joint mean:", np.round(err.mean(0), 3).tolist())
    # body shape differs (betas 0 vs the operator's), so a few cm is expected; a wrong joint order / frame is ~0.3 m+
    return err


def render(npz, model_dir, video_dir, out):
    import av
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    params = dict(np.load(npz))
    verts, _, faces = forward(params, model_dir, canonical=False)
    verts -= verts[:1].reshape(-1, 3).mean(0)  # centre on the first frame
    faces = faces[::4]  # a quarter of the triangles is enough to read the pose
    frames = [fr.to_ndarray(format="rgb24") for fr in av.open(f"{video_dir}/exo.mp4").decode(video=0)]
    ego = [fr.to_ndarray(format="rgb24") for fr in av.open(f"{video_dir}/ego.mp4").decode(video=0)]
    T = min(len(verts), len(frames), len(ego))
    lo, hi = verts[:T].reshape(-1, 3).min(0), verts[:T].reshape(-1, 3).max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2 + 0.02
    fig = plt.figure(figsize=(18, 7), dpi=80)
    gs = fig.add_gridspec(1, 4, width_ratios=[2, 1, 1.3, 1.3])
    ax_ego, ax_exo = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    axes = [fig.add_subplot(gs[i], projection="3d") for i in (2, 3)]
    views = [("from the front", 10, 0), ("from the left", 10, 90)]  # camera on +x (in front) / +y (left side)
    container = av.open(out + ".mp4", "w")
    stream = None
    sheet = []
    for t in range(T):
        ax_ego.clear(); ax_ego.imshow(ego[t]); ax_ego.axis("off"); ax_ego.set_title("ego")
        ax_exo.clear(); ax_exo.imshow(frames[t]); ax_exo.axis("off"); ax_exo.set_title("exo")
        for ax, (name, el, az) in zip(axes, views):
            ax.clear()
            tri = verts[t][faces]
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
            eye = np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.5])  # light from the camera side
            light = 0.35 + 0.65 * np.abs(normal @ (eye / np.linalg.norm(eye)))
            color = np.clip(light[:, None] * [0.69, 0.77, 0.87], 0, 1)
            ax.add_collection3d(Poly3DCollection(tri, facecolors=color, edgecolors="none"))
            ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
            ax.set_box_aspect((1, 1, 1), zoom=1.5)
            ax.view_init(el, az); ax.set_axis_off(); ax.set_title(f"SMPL-X {name}")
        fig.suptitle(f"frame {t}/{T}  t={t / FPS:.1f}s  (hands from the measured robot hand, betas 0)")
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        if stream is None:
            stream = container.add_stream("libx264", rate=FPS)
            stream.width, stream.height, stream.pix_fmt = img.shape[1] // 2 * 2, img.shape[0] // 2 * 2, "yuv420p"
        img = np.ascontiguousarray(img[: stream.height, : stream.width])
        for pkt in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            container.mux(pkt)
        if t in np.linspace(0, T - 1, 4).astype(int):
            sheet.append(img.copy())
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    plt.imsave(out + ".png", np.concatenate(sheet, 0))
    print("wrote", out + ".mp4", out + ".png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["convert", "check", "render"])
    parser.add_argument("src")
    parser.add_argument("dst", nargs="?")
    parser.add_argument("--model", help="directory holding smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--video", help="episode directory with ego.mp4 / exo.mp4")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.command == "convert":
        convert(args.src, args.dst, args.model)
    elif args.command == "check":
        check(args.src, args.model)
    else:
        render(args.src, args.model, args.video, args.out)


if __name__ == "__main__":
    main()
