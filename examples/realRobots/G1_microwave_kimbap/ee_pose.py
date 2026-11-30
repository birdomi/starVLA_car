"""Wrist / foot end-effector poses of the Unitree G1 (29 DoF) from measured joint positions, in numpy.

Forward kinematics of NVIDIA's GEAR-SONIC g1_29dof.xml (GR00T-WholeBodyControl gear_sonic_deploy/g1), the model the
SONIC controller runs on, with the pelvis as the fixed base: the recordings have no base position, so a pose is
the end effector's frame in the pelvis frame. Joints in Unitree hardware order (body_q 0..28 = the MJCF order).

relative_ee_window turns a window of joint positions [t, t+1, .., t+K] into the K future poses of every end effector
relative to its own pose at t: position R_t^T (p_{t+k} - p_t) and rotation R_t^T R_{t+k} as rot6d (the first two
columns, row-major, as root_rotation.quat_to_rot6d), 9 values per end effector.
"""

import numpy as np

# (body, parent row or -1 for the pelvis, position in the parent, wxyz quaternion in the parent, joint axis);
# row i carries joint i (hardware order)
CHAIN = (
    ("left_hip_pitch_link", -1, (0.0, 0.064452, -0.1027), (1.0, 0.0, 0.0, 0.0), (0, 1, 0)),
    ("left_hip_roll_link", 0, (0.0, 0.052, -0.030465), (0.996179, 0.0, -0.0873386, 0.0), (1, 0, 0)),
    ("left_hip_yaw_link", 1, (0.025001, 0.0, -0.12412), (1.0, 0.0, 0.0, 0.0), (0, 0, 1)),
    ("left_knee_link", 2, (-0.078273, 0.0021489, -0.17734), (0.996179, 0.0, 0.0873386, 0.0), (0, 1, 0)),
    ("left_ankle_pitch_link", 3, (0.0, -9.4445e-05, -0.30001), (1.0, 0.0, 0.0, 0.0), (0, 1, 0)),
    ("left_ankle_roll_link", 4, (0.0, 0.0, -0.017558), (1.0, 0.0, 0.0, 0.0), (1, 0, 0)),
    ("right_hip_pitch_link", -1, (0.0, -0.064452, -0.1027), (1.0, 0.0, 0.0, 0.0), (0, 1, 0)),
    ("right_hip_roll_link", 6, (0.0, -0.052, -0.030465), (0.996179, 0.0, -0.0873386, 0.0), (1, 0, 0)),
    ("right_hip_yaw_link", 7, (0.025001, 0.0, -0.12412), (1.0, 0.0, 0.0, 0.0), (0, 0, 1)),
    ("right_knee_link", 8, (-0.078273, -0.0021489, -0.17734), (0.996179, 0.0, 0.0873386, 0.0), (0, 1, 0)),
    ("right_ankle_pitch_link", 9, (0.0, 9.4445e-05, -0.30001), (1.0, 0.0, 0.0, 0.0), (0, 1, 0)),
    ("right_ankle_roll_link", 10, (0.0, 0.0, -0.017558), (1.0, 0.0, 0.0, 0.0), (1, 0, 0)),
    ("waist_yaw_link", -1, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0, 0, 1)),
    ("waist_roll_link", 12, (-0.0039635, 0.0, 0.035), (1.0, 0.0, 0.0, 0.0), (1, 0, 0)),
    ("torso_link", 13, (0.0, 0.0, 0.019), (1.0, 0.0, 0.0, 0.0), (0, 1, 0)),
    ("left_shoulder_pitch_link", 14, (0.0039563, 0.10022, 0.23778), (0.990264, 0.139201, 1.38722e-05, -9.86868e-05),
     (0, 1, 0)),
    ("left_shoulder_roll_link", 15, (0.0, 0.038, -0.013831), (0.990268, -0.139172, 0.0, 0.0), (1, 0, 0)),
    ("left_shoulder_yaw_link", 16, (0.0, 0.00624, -0.1032), (1.0, 0.0, 0.0, 0.0), (0, 0, 1)),
    ("left_elbow_link", 17, (0.015783, 0.0, -0.080518), (1.0, 0.0, 0.0, 0.0), (0, 1, 0)),
    ("left_wrist_roll_link", 18, (0.1, 0.00188791, -0.01), (1.0, 0.0, 0.0, 0.0), (1, 0, 0)),
    ("left_wrist_pitch_link", 19, (0.038, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0, 1, 0)),
    ("left_wrist_yaw_link", 20, (0.046, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0, 0, 1)),
    ("right_shoulder_pitch_link", 14, (0.0039563, -0.10021, 0.23778), (0.990264, -0.139201, 1.38722e-05, 9.86868e-05),
     (0, 1, 0)),
    ("right_shoulder_roll_link", 22, (0.0, -0.038, -0.013831), (0.990268, 0.139172, 0.0, 0.0), (1, 0, 0)),
    ("right_shoulder_yaw_link", 23, (0.0, -0.00624, -0.1032), (1.0, 0.0, 0.0, 0.0), (0, 0, 1)),
    ("right_elbow_link", 24, (0.015783, 0.0, -0.080518), (1.0, 0.0, 0.0, 0.0), (0, 1, 0)),
    ("right_wrist_roll_link", 25, (0.1, -0.00188791, -0.01), (1.0, 0.0, 0.0, 0.0), (1, 0, 0)),
    ("right_wrist_pitch_link", 26, (0.038, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0, 1, 0)),
    ("right_wrist_yaw_link", 27, (0.046, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0, 0, 1)),
)
END_EFFECTORS = {"left_wrist": 21, "right_wrist": 28, "left_foot": 5, "right_foot": 11}  # CHAIN rows
EE_DIM = 9 * len(END_EFFECTORS)
# Relative positions are trained in units of 0.2 m: over the 2 s chunk the merged val set spans about +-0.2 m
# (q01 / q99 per axis), the size of the rot6d entries (their q99 deviation from identity is 0.4 - 1.0)
EE_POSITION_SCALE = 5.0


def _quat_matrix(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


_OFFSET_P = np.array([row[2] for row in CHAIN])
_OFFSET_R = np.stack([_quat_matrix(row[3]) for row in CHAIN])
_AXIS = np.array([row[4] for row in CHAIN], dtype=np.float64)


def _axis_rotation(axis, angle):
    """[T] rotations about one unit coordinate axis."""
    c, s = np.cos(angle), np.sin(angle)
    out = np.zeros(angle.shape + (3, 3))
    i = int(np.argmax(axis))
    j, k = (i + 1) % 3, (i + 2) % 3
    out[:, i, i] = 1
    out[:, j, j], out[:, j, k], out[:, k, j], out[:, k, k] = c, -s, s, c
    return out


def ee_poses(body_q):
    """body_q [T, 29] (radians, hardware order) -> {name: (positions [T, 3], rotations [T, 3, 3])} in the pelvis frame."""
    q = np.asarray(body_q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 29:
        raise ValueError("expected body_q of shape [T, 29]")
    count = len(q)
    positions, rotations = [None] * len(CHAIN), [None] * len(CHAIN)
    for row, (_, parent, *_rest) in enumerate(CHAIN):
        if parent < 0:
            parent_p, parent_r = np.zeros((count, 3)), np.broadcast_to(np.eye(3), (count, 3, 3))
        else:
            parent_p, parent_r = positions[parent], rotations[parent]
        positions[row] = parent_p + parent_r @ _OFFSET_P[row]
        rotations[row] = parent_r @ _OFFSET_R[row] @ _axis_rotation(_AXIS[row], q[:, row])
    return {name: (positions[row], rotations[row]) for name, row in END_EFFECTORS.items()}


WAIST = slice(12, 15)  # waist yaw (z), roll (x), pitch (y): pelvis -> torso_link, no fixed rotations in between


def torso_rotation(body_q):
    """[T, 29] -> [T, 3, 3] torso_link orientation in the pelvis frame: Rz(yaw) Rx(roll) Ry(pitch)."""
    q = np.asarray(body_q, dtype=np.float64)
    out = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    for row in range(WAIST.start, WAIST.stop):
        out = out @ _OFFSET_R[row] @ _axis_rotation(_AXIS[row], q[:, row])
    return out


def waist_from_torso(rotations):
    """Inverse of torso_rotation: [T, 3, 3] -> [T, 3] waist yaw, roll, pitch (the ZXY Euler angles; exact while
    |roll| < 90 deg, the joint range is +-30 deg)."""
    r = np.asarray(rotations, dtype=np.float64)
    roll = np.arcsin(np.clip(r[:, 2, 1], -1, 1))
    yaw = np.arctan2(-r[:, 0, 1], r[:, 1, 1])
    pitch = np.arctan2(-r[:, 2, 0], r[:, 2, 2])
    return np.stack([yaw, roll, pitch], axis=1)


def relative_rot6d_window(window):
    """[K+1, 6] rot6d window starting at t -> [K, 6]: R_t^T R_{t+k} as rot6d (the torso_rot6d action)."""
    r = rot6d_to_matrix(np.asarray(window, dtype=np.float64))
    return matrix_to_rot6d(r[0].T @ r[1:]).astype(np.float32)


def relative_torso_window(body_q_window):
    """[K+1, 29] -> [K, 6]: torso rot6d of t+k relative to the torso at t (pelvis frame)."""
    r = torso_rotation(body_q_window)
    return matrix_to_rot6d(r[0].T @ r[1:]).astype(np.float32)


def waist_from_relative_torso(relative, waist_now):
    """[K, 6] relative torso rot6d and the measured waist [3] at t -> [K, 3] waist joints."""
    q = np.zeros((1, 29))
    q[0, WAIST] = waist_now
    return waist_from_torso(torso_rotation(q)[0] @ rot6d_to_matrix(relative))


def matrix_to_rot6d(matrices):
    return np.asarray(matrices)[..., :, :2].reshape(*np.shape(matrices)[:-2], 6)


def rot6d_to_matrix(rot6d):
    """Gram-Schmidt on the two columns (as root_rotation.restore_root_quaternions)."""
    columns = np.asarray(rot6d, dtype=np.float64).reshape(*np.shape(rot6d)[:-1], 3, 2)
    x = columns[..., 0] / np.linalg.norm(columns[..., 0], axis=-1, keepdims=True)
    y = columns[..., 1] - (x * columns[..., 1]).sum(-1, keepdims=True) * x
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def _relative(positions, rotations):
    r0t = rotations[0].T
    rel_p = (positions[1:] - positions[0]) @ r0t.T
    return np.concatenate([rel_p, matrix_to_rot6d(r0t @ rotations[1:])], axis=1)


def relative_ee_window(body_q_window):
    """[K+1, 29] joint window starting at t -> [K, 36]: per end effector (END_EFFECTORS order) position (m, 3) and
    rot6d (6) of t+k in its own frame at t."""
    return np.concatenate([_relative(p, r) for p, r in ee_poses(body_q_window).values()], axis=1).astype(np.float32)


def relative_from_absolute(window):
    """[K+1, 36] absolute ee_pose columns (add_ee_pose.py) starting at t -> [K, 36] relative to t (as
    relative_ee_window), positions in units of 1 / EE_POSITION_SCALE m."""
    window = np.asarray(window, dtype=np.float64)
    out = []
    for i in range(len(END_EFFECTORS)):
        block = window[:, 9 * i:9 * i + 9]
        rel = _relative(block[:, :3], rot6d_to_matrix(block[:, 3:]))
        rel[:, :3] *= EE_POSITION_SCALE
        out.append(rel)
    return np.concatenate(out, axis=1).astype(np.float32)


def absolute_from_relative(relative, current):
    """Inverse of relative_from_absolute: [K, 36] relative chunk and the [36] absolute pose at t -> [K, 36] absolute
    (pelvis-frame) poses, positions in m."""
    relative, current = np.asarray(relative, dtype=np.float64), np.asarray(current, dtype=np.float64)
    out = []
    for i in range(len(END_EFFECTORS)):
        rel, now = relative[:, 9 * i:9 * i + 9], current[9 * i:9 * i + 9]
        r0 = rot6d_to_matrix(now[3:])
        positions = now[:3] + (rel[:, :3] / EE_POSITION_SCALE) @ r0.T
        out.append(np.concatenate([positions, matrix_to_rot6d(r0 @ rot6d_to_matrix(rel[:, 3:]))], axis=1))
    return np.concatenate(out, axis=1).astype(np.float32)
