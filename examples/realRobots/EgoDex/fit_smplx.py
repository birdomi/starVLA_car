"""Fit SMPL-H or SMPL-X to the 3D poses of EgoDex episodes, with the legs fixed in a standing pose.

    python fit_smplx.py --episode <part>/<task>/<n>.hdf5 [...] --out <dir> [--model smplh | smplx]
        [--models <dir with smplh/SMPLH_NEUTRAL.npz, smplx/SMPLX_NEUTRAL.npz>]

The two body models share the body and hand joints (21 + 2 x 15, same names and parents); SMPL-X adds the face
(jaw, eyes, expression), which is left at rest here, and has its own mesh and shape space. --model smplh writes the
AMASS layout: 16 betas and poses [T, 156] = root 3 | body 63 | hands 90.

EgoDex (Apple Vision Pro) stores, per frame, the world transforms (y up, metres) of an upper-body skeleton -- hip, 7
spine and 4 neck joints, clavicle ("Shoulder"), shoulder ("Arm"), elbow ("Forearm"), wrist ("Hand") -- of every finger
joint, and of the camera. There are no legs. The hands are tracked; the body is the headset's own estimate on a
skeleton of fixed bone lengths.

What is fitted, per episode:
  betas [10]                one body shape for the whole episode (saved as 16 for SMPL-H, the last 6 zero)
  yaw [T], trans [T, 3]     the pelvis: rotation about the vertical axis only, so the legs stay vertical
  body pose [T, 13 joints]  spine1-3, neck, head, both collars, shoulders, elbows, wrists
  hand pose [T, 2 x 15]     every finger joint (axis-angle, flat-hand reference)
The hip, knee, ankle and foot rotations stay zero: the SMPL-X rest pose, i.e. standing with straight legs. Leaning
of the torso is therefore taken up by the three spine joints, as a robot's waist would.

Targets are joint positions only (EgoDex joint -> SMPL-X joint, see BODY / FINGERS), weighted by EgoDex's per-joint
confidence, plus the camera position for the head's orientation. The output .npz has the AMASS keys (poses, betas,
root_orient, pose_body, pose_hand [T, 90] = left 45 | right 45, trans, gender, mocap_frame_rate; GMR's
smplx_to_robot.py reads these), the fitted joints, and the per-joint error.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import smplx
import torch
from smplx.joint_names import JOINT_NAMES as SMPLX_NAMES, SMPLH_JOINT_NAMES

NAMES = {"smplx": list(SMPLX_NAMES), "smplh": list(SMPLH_JOINT_NAMES)}
# The smplx package uses at most 10 shape coefficients of a model with fewer than 300; SMPL-H has 16 (AMASS layout),
# so its last 6 stay zero and the saved betas are padded to 16.
NUM_BETAS, SAVED_BETAS = 10, {"smplx": 10, "smplh": 16}

# SMPL-X joint -> (EgoDex joint, weight). The spine rows pair the joints at the same share of the pelvis-to-chest
# length; they and the clavicle carry little weight because that part of the EgoDex skeleton is not measured.
BODY = {
    "pelvis": ("hip", 1.0), "spine1": ("spine4", 0.3), "spine2": ("spine6", 0.3), "spine3": ("spine7", 0.5),
    "neck": ("neck1", 0.5), "head": ("neck4", 1.0),
    "left_collar": ("leftShoulder", 0.3), "right_collar": ("rightShoulder", 0.3),
    "left_shoulder": ("leftArm", 1.0), "right_shoulder": ("rightArm", 1.0),
    "left_elbow": ("leftForearm", 1.0), "right_elbow": ("rightForearm", 1.0),
    "left_wrist": ("leftHand", 2.0), "right_wrist": ("rightHand", 2.0),
}
# SMPL-X finger name -> EgoDex finger name; joints 1-3 and the tip of each
FINGERS = {"thumb": "Thumb", "index": "IndexFinger", "middle": "MiddleFinger", "ring": "RingFinger", "pinky": "LittleFinger"}
FINGER_JOINTS = ("Knuckle", "IntermediateBase", "IntermediateTip", "Tip")
FINGER_WEIGHT = 2.0
LEGS = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot", "right_foot")
# the headset camera relative to the head joint of an upright head: 1.7 cm above, 15.3 cm in front (EgoDex neck4 ->
# camera); expressed per model on the directions (head -> eyes) and (neck -> head), see fit()
CAMERA_ABOVE_FRONT, CAMERA_WEIGHT = (0.017, 0.153), 0.5


def correspondences(names):
    """[(model joint index, EgoDex joint name, weight)] for the body and both hands."""
    pairs = [(names.index(name), source, weight) for name, (source, weight) in BODY.items()]
    for side in ("left", "right"):
        for finger, source in FINGERS.items():
            joints = [f"{side}_{finger}{k}" for k in (1, 2, 3)] + [f"{side}_{finger}"]
            pairs += [(names.index(name), f"{side}{source}{part}", FINGER_WEIGHT) for name, part in zip(joints, FINGER_JOINTS)]
    return pairs


def read_episode(path: Path):
    """EgoDex joint positions {name: [T, 3]}, confidences {name: [T]} and the camera position [T, 3]."""
    with h5py.File(path, "r") as h:
        positions = {name: h["transforms"][name][:, :3, 3].astype(np.float32) for name in h["transforms"]}
        confidences = {name: h["confidences"][name][:].astype(np.float32) for name in h["confidences"]}
    return positions, confidences


def fit(positions, confidences, model, kind="smplx", iterations=(150, 450), device="cpu", log=print):
    JOINT_NAMES, num_betas = NAMES[kind], NUM_BETAS
    pairs = correspondences(JOINT_NAMES)
    index = torch.tensor([i for i, _, _ in pairs], device=device)
    target = torch.tensor(np.stack([positions[source] for _, source, _ in pairs], axis=1), device=device)  # [T, N, 3]
    T = target.shape[0]
    conf = np.stack([confidences.get(source, np.ones(T, np.float32)) for _, source, _ in pairs], axis=1)
    weight = torch.tensor(conf * np.array([w for _, _, w in pairs], np.float32), device=device)  # [T, N]
    camera = torch.tensor(positions["camera"], device=device)
    head, neck = JOINT_NAMES.index("head"), JOINT_NAMES.index("neck")
    eyes = [JOINT_NAMES.index("left_eye"), JOINT_NAMES.index("right_eye")]

    free = torch.ones(21, 1, device=device)  # body-pose joints 1..21; the legs are not free
    for name in LEGS:
        free[JOINT_NAMES.index(name) - 1] = 0.0

    # start: facing where the shoulders face (SMPL-X at rest: left = +x, front = +z), pelvis on the EgoDex hip
    across = positions["leftArm"] - positions["rightArm"]
    yaw = torch.tensor(np.arctan2(-across[:, 2], across[:, 0]), device=device, requires_grad=True)
    rest = model().joints[0].detach()
    rest_pelvis = rest[0]
    # camera point = head + a * (towards the eyes) + b * (neck -> head): a, b from the rest pose (front = +z, up = +y)
    front = torch.nn.functional.normalize(rest[eyes].mean(0) - rest[head], dim=0)
    up0 = torch.nn.functional.normalize(rest[head] - rest[neck], dim=0)
    basis = torch.stack((front[1:], up0[1:]), dim=1)  # [y, z] components
    cam_a, cam_b = torch.linalg.solve(basis, torch.tensor(CAMERA_ABOVE_FRONT, device=device)).tolist()
    trans = (torch.tensor(positions["hip"], device=device) - rest_pelvis).requires_grad_(True)
    betas = torch.zeros(1, num_betas, device=device, requires_grad=True)
    body = torch.zeros(T, 21, 3, device=device, requires_grad=True)
    hands = torch.zeros(T, 2, 45, device=device, requires_grad=True)

    def forward():
        orient = torch.stack((torch.zeros_like(yaw), yaw, torch.zeros_like(yaw)), dim=1)
        out = model(betas=betas.expand(T, -1), global_orient=orient, transl=trans, body_pose=(body * free).reshape(T, 63),
                    left_hand_pose=hands[:, 0], right_hand_pose=hands[:, 1], **face)
        return out, orient

    zeros3 = torch.zeros(T, 3, device=device)
    face = {}  # SMPL-X only: jaw, eyes and expression stay at rest
    if kind == "smplx":
        face = dict(jaw_pose=zeros3, leye_pose=zeros3, reye_pose=zeros3, expression=torch.zeros(T, 10, device=device))

    def losses(out):
        joints = out.joints
        error = (joints[:, index] - target).pow(2).sum(-1)  # [T, N] squared metres
        data = (weight * error).sum() / weight.sum()
        towards_eyes = torch.nn.functional.normalize(joints[:, eyes].mean(1) - joints[:, head], dim=-1)
        up = torch.nn.functional.normalize(joints[:, head] - joints[:, neck], dim=-1)
        camera_point = joints[:, head] + cam_a * towards_eyes + cam_b * up
        view = CAMERA_WEIGHT * (camera_point - camera).pow(2).sum(-1).mean()
        prior = 1e-4 * (body * free).pow(2).mean() + 2e-5 * hands.pow(2).mean() + 2e-4 * betas.pow(2).mean()
        smooth = 0.0
        if T > 1:
            smooth = 2e-3 * ((body[1:] - body[:-1]).pow(2).mean() + (hands[1:] - hands[:-1]).pow(2).mean()
                             + (yaw[1:] - yaw[:-1]).pow(2).mean()) + 2e-2 * (trans[1:] - trans[:-1]).pow(2).mean()
        return data + view + prior + smooth, error

    # stage 1: pelvis, shape and body; stage 2: the fingers as well
    for stage, steps in enumerate(iterations):
        params = [yaw, trans, betas, body] + ([hands] if stage else [])
        optimizer = torch.optim.Adam(params, lr=0.03 if stage == 0 else 0.02)
        for step in range(steps):
            optimizer.zero_grad()
            out, _ = forward()
            loss, error = losses(out)
            loss.backward()
            optimizer.step()
        log(f"  stage {stage + 1}: {steps} steps, loss {loss.item():.6f}, mean joint error {error.sqrt().mean().item() * 100:.2f} cm")

    with torch.no_grad():
        out, orient = forward()
        error = (out.joints[:, index] - target).norm(dim=-1)  # [T, N] metres
    return {
        "poses": torch.cat((orient, (body * free).detach().reshape(T, 63), hands.detach().reshape(T, 90)), dim=1).cpu().numpy(),
        "betas": betas[0].detach().cpu().numpy(),
        "root_orient": orient.cpu().numpy(),
        "pose_body": (body * free).detach().reshape(T, 63).cpu().numpy(),
        "pose_hand": hands.detach().reshape(T, 90).cpu().numpy(),
        "trans": trans.detach().cpu().numpy(),
        "joints": out.joints.cpu().numpy(),
        "vertices": out.vertices.cpu().numpy(),
        "error": error.cpu().numpy(),
        "pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", type=Path, nargs="+", required=True, help="EgoDex .hdf5 files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=("smplh", "smplx"), default="smplh")
    parser.add_argument("--models", type=Path, default=Path("/mnt/DATA3/yyg/body_models"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    model = smplx.create(str(args.models), model_type=args.model, gender="neutral", use_pca=False, flat_hand_mean=True,
                         num_betas=NUM_BETAS, ext="npz").to(args.device)
    JOINT_NAMES = NAMES[args.model]
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.episode:
        positions, confidences = read_episode(path)
        print(f"{path}: {len(positions['hip'])} frames")
        result = fit(positions, confidences, model, kind=args.model, device=args.device)
        pairs = result.pop("pairs")
        vertices = result.pop("vertices")
        error = result["error"]
        result["betas"] = np.pad(result["betas"], (0, SAVED_BETAS[args.model] - NUM_BETAS))
        groups = {"pelvis / spine / neck": range(0, 6), "clavicle": range(6, 8), "shoulder": range(8, 10), "elbow": range(10, 12),
                  "wrist": range(12, 14), "finger joints": [i for i in range(14, len(pairs)) if (i - 14) % 4 < 3],
                  "fingertips": [i for i in range(14, len(pairs)) if (i - 14) % 4 == 3]}
        for name, columns in groups.items():
            print(f"  {name:22s} {error[:, list(columns)].mean() * 100:5.2f} cm (max {error[:, list(columns)].max() * 100:5.2f})")
        feet = vertices[..., 1].min(axis=1)
        print(f"  betas {np.round(result['betas'], 2)}  lowest point of the body: {feet.mean():+.3f} m (world y)")
        name = "__".join(path.with_suffix("").parts[-3:])
        np.savez(args.out / f"{name}.npz", gender="neutral", model=args.model, mocap_frame_rate=args.fps, source=str(path),
                 pair_smplx=[JOINT_NAMES[i] for i, _, _ in pairs], pair_egodex=[source for _, source, _ in pairs], **result)
        np.save(args.out / f"{name}.vertices.npy", vertices.astype(np.float16))


if __name__ == "__main__":
    main()
