"""Inverse kinematics of the G1 wrist / foot poses (ee_pose.py) back to the 29 body joints, in numpy.

Damped least squares on the 4 end-effector poses in the pelvis frame (24 residuals: position in m, rotation as the
axis-angle error in rad), a finite-difference Jacobian over the 29 joints, joint limits of g1_29dof.xml, and a small
pull toward the previous solution (the waist and arm redundancy: 29 joints for 4 x 6 constraints).
"""

import numpy as np

from examples.realRobots.G1_microwave_kimbap.ee_pose import END_EFFECTORS, WAIST, ee_poses, rot6d_to_matrix

# g1_29dof.xml joint ranges, hardware order
LOWER = np.array([-2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618, -2.5307, -2.9671, -2.7576, -0.087267,
                  -0.87267, -0.2618, -2.618, -0.52, -0.52, -3.0892, -1.5882, -2.618, -1.0472, -1.97222, -1.61443,
                  -1.61443, -3.0892, -2.2515, -2.618, -1.0472, -1.97222, -1.61443, -1.61443])
UPPER = np.array([2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618, 2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
                  2.618, 0.52, 0.52, 2.6704, 2.2515, 2.618, 2.0944, 1.97222, 1.61443, 1.61443, 2.6704, 1.5882, 2.618,
                  2.0944, 1.97222, 1.61443, 1.61443])


def _rotation_log(matrices):
    """[N, 3, 3] -> [N, 3] axis-angle."""
    cos = np.clip((np.trace(matrices, axis1=1, axis2=2) - 1) / 2, -1, 1)
    angle = np.arccos(cos)
    vec = np.stack([matrices[:, 2, 1] - matrices[:, 1, 2], matrices[:, 0, 2] - matrices[:, 2, 0],
                    matrices[:, 1, 0] - matrices[:, 0, 1]], axis=1)
    scale = np.where(angle < 1e-6, 0.5, angle / (2 * np.sin(np.maximum(angle, 1e-6))))
    return vec * scale[:, None]


def _residual(q_batch, targets):
    """q_batch [N, 29], targets {name: (p [3], R [3, 3])} -> [N, 24]."""
    poses = ee_poses(q_batch)
    parts = []
    for name, (p, r) in targets.items():
        positions, rotations = poses[name]
        parts.append(positions - p)
        parts.append(_rotation_log(np.swapaxes(rotations, 1, 2) @ r) * -1)  # error of R_q relative to the target
    return np.concatenate(parts, axis=1)


def solve(targets, q_init, iterations=8, damping=1e-3, regularization=1e-3, step=1e-5, fixed=None):
    """One frame: targets {name: (position [3], rotation [3, 3])} in the pelvis frame -> body_q [29]. fixed: joint
    indices held at q_init (e.g. the waist recovered from the torso orientation)."""
    q = np.asarray(q_init, dtype=np.float64).copy()
    anchor = q.copy()
    free = np.ones(29, dtype=bool)
    if fixed is not None:
        free[fixed] = False
    for _ in range(iterations):
        batch = np.vstack([q, q + np.eye(29) * step])
        res = _residual(batch, targets)
        error, jac = res[0], ((res[1:] - res[0]) / step).T  # [24], [24, 29]
        jac = jac[:, free]
        a = jac.T @ jac + (damping + regularization) * np.eye(free.sum())
        b = jac.T @ error + regularization * (q[free] - anchor[free])
        q[free] = np.clip(q[free] - np.linalg.solve(a, b), LOWER[free], UPPER[free])
    return q


def solve_chunk(absolute_ee, q_start, waist=None, **kwargs):
    """[K, 36] absolute pelvis-frame ee poses (ee_pose.absolute_from_relative) -> [K, 29] joints, warm-started from
    q_start and then from the previous frame. waist [K, 3]: given waist joints (held fixed), else solved too."""
    q, out = np.asarray(q_start, dtype=np.float64).copy(), []
    for k, row in enumerate(np.asarray(absolute_ee, dtype=np.float64)):
        targets = {name: (row[9 * i:9 * i + 3], rot6d_to_matrix(row[9 * i + 3:9 * i + 9]))
                   for i, name in enumerate(END_EFFECTORS)}
        if waist is not None:
            q[WAIST] = waist[k]
        q = solve(targets, q, fixed=None if waist is None else WAIST, **kwargs)
        out.append(q.copy())
    return np.stack(out)
