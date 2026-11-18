"""Root rotations for the G1 joint-reference policy."""

import numpy as np


def quat_to_rot6d(quat):
    """Convert wxyz quaternions to the first two rotation-matrix columns, row-major."""
    quat = np.asarray(quat, dtype=np.float32)
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if not np.isfinite(quat).all() or np.any(norm < 1e-6):
        raise ValueError("expected finite, nonzero wxyz quaternions")
    w, x, y, z = np.moveaxis(quat / norm, -1, 0)
    return np.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z),
        2 * (x*z - w*y), 2 * (y*z + w*x),
    ), axis=-1)


def heading_relative_rot6d(window):
    """Express each future root rotation in the heading frame of window[0]."""
    matrices = np.asarray(window, dtype=np.float32).reshape(-1, 3, 2)
    first = matrices[0]
    # For R(q), this is sin/cos of the world-Z twist [w, 0, 0, z].
    cos_yaw = first[0, 0] + first[1, 1]
    sin_yaw = first[1, 0] - first[0, 1]
    norm = np.hypot(cos_yaw, sin_yaw)
    if norm < 1e-6:
        raise ValueError("root heading is undefined at full inversion")
    cos_yaw, sin_yaw = cos_yaw / norm, sin_yaw / norm
    future = matrices[1:]
    return np.stack((
        cos_yaw * future[:, 0] + sin_yaw * future[:, 1],
        -sin_yaw * future[:, 0] + cos_yaw * future[:, 1],
        future[:, 2],
    ), axis=1).reshape(-1, 6)


def restore_root_quaternions(rot6d, observation_quat):
    """Restore world-frame wxyz targets using the heading at image capture."""
    from scipy.spatial.transform import Rotation

    observation = np.asarray(observation_quat, dtype=np.float64)
    if observation.shape != (4,) or not np.isfinite(observation).all() or np.hypot(observation[0], observation[3]) < 1e-6:
        raise ValueError("expected a finite capture quaternion with a defined heading")
    heading = 2.0 * np.arctan2(observation[3], observation[0])
    columns = np.asarray(rot6d, dtype=np.float64).reshape(-1, 3, 2)
    x_axis, y_axis = columns[..., 0], columns[..., 1]
    x_norm = np.linalg.norm(x_axis, axis=-1, keepdims=True)
    if not np.isfinite(columns).all() or np.any(x_norm < 1e-6):
        raise ValueError("invalid first axis in predicted root rotation")
    x_axis = x_axis / x_norm
    y_axis = y_axis - (x_axis * y_axis).sum(axis=-1, keepdims=True) * x_axis
    y_norm = np.linalg.norm(y_axis, axis=-1, keepdims=True)
    if np.any(y_norm < 1e-6):
        raise ValueError("collinear axes in predicted root rotation")
    y_axis = y_axis / y_norm
    matrix = np.stack((x_axis, y_axis, np.cross(x_axis, y_axis)), axis=-1)
    world = Rotation.from_euler("z", heading) * Rotation.from_matrix(matrix)
    return world.as_quat()[:, [3, 0, 1, 2]].astype(np.float32)
