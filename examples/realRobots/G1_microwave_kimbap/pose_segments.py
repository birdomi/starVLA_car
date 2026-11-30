"""Rows of a G1 teleoperation episode that training leaves out, and the seams they leave.

The operator leaves the POSE stream mode once or twice per episode, for 3-4 s each time: in PLANNER the planner
moves the arms to its own pose (~0.6 rad away), in PLANNER_FROZEN the robot holds still. After the switch back the
robot returns to the operator's pose within ~0.5 s. prepare_g1_kimbap.py --pose-only drops those rows and joins
what is left, so a window of the loader runs across the join as if the detour had not happened.
"""

import numpy as np
from scipy.spatial.transform import Rotation

POSE = "POSE"


def pose_rows(mode, body_q, rejoin_frames=50):
    """Rows to keep: POSE rows, minus the return from each detour.

    After a run of non-POSE rows the robot comes back from the planner's pose; the rows up to the one closest to
    the pose before the run (largest joint difference, within `rejoin_frames`) are dropped with it. That leaves a
    join of ~0.15 rad instead of the ~0.6 rad jump to the planner's pose and back. A run at the start or the end
    of the episode has no pose to return to and is dropped alone.
    """
    pose = np.asarray(mode) == POSE
    body_q = np.asarray(body_q, dtype=np.float64)
    keep = pose.copy()
    edges = np.flatnonzero(np.diff(np.concatenate(([True], pose, [True])).astype(np.int8)))
    for start, end in zip(edges[::2], edges[1::2]):  # [start, end) is one run of non-POSE rows
        if start == 0 or end == len(pose):
            continue
        stop = end + rejoin_frames + 1
        later = np.flatnonzero(~pose[end:stop])
        if len(later):
            stop = end + later[0]  # the next detour starts inside the window
        distance = np.abs(body_q[end:stop] - body_q[start - 1]).max(axis=1)
        keep[end : end + int(distance.argmin())] = False
    return keep


def seam_rows(keep):
    """Index, among the kept rows, of the first row after each dropped run inside the episode."""
    return np.flatnonzero(np.diff(np.flatnonzero(keep)) > 1) + 1


def blend_seams(state, seams, columns, quaternion=None, fps=50.0, max_speed=1.0):
    """Take the step out of each seam: the rows after it start at the row before it and ease back to the record.

    `columns` (joint angles) get the offset `state[seam - 1] - state[seam]`, faded out with a smoothstep over as
    many rows as keep the fade below `max_speed` (rad/s) on the joint that jumps most; `quaternion` (wxyz columns
    of the root) is rotated the same way. A join is otherwise a step of 0.1-0.3 rad in one tick in every action
    chunk that crosses it, i.e. a 5-15 rad/s spike in the velocity reference of the controller.

    Returns the new state and the number of faded rows per seam.
    """
    state = np.array(state, dtype=np.float64)
    columns = np.asarray(columns)
    counts = []
    for seam in seams:
        offset = state[seam - 1, columns] - state[seam, columns]
        count = int(np.ceil(1.5 * np.abs(offset).max() * fps / max_speed))  # smoothstep peaks at 1.5 x its mean rate
        count = min(max(count, 1), len(state) - seam)
        u = np.arange(1, count + 1) / (count + 1)
        weight = 1.0 - u * u * (3.0 - 2.0 * u)
        rows = slice(seam, seam + count)
        state[rows, columns] += weight[:, None] * offset
        if quaternion is not None:
            recorded = state[rows, quaternion]
            after = Rotation.from_quat(recorded[:, [1, 2, 3, 0]])
            before = Rotation.from_quat(state[seam - 1, quaternion][[1, 2, 3, 0]])
            step = (before * after[0].inv()).as_rotvec()
            faded = (Rotation.from_rotvec(weight[:, None] * step) * after).as_quat()[:, [3, 0, 1, 2]]
            faded *= np.where((faded * recorded).sum(axis=1, keepdims=True) < 0, -1.0, 1.0)  # the recorded sign
            state[rows, quaternion] = faded
        counts.append(count)
    return state, counts


def fill_missing(values, present):
    """Rows without a recorded value keep the previous recorded one (the first one, before the first recorded row).

    A teleop dropout (every VR field missing for ~7 ticks) zeroes the hand commands; the hand itself keeps its last
    command, which is what the target should say too."""
    values = np.array(values)
    present = np.asarray(present, dtype=bool)
    if present.all() or not present.any():
        return values
    rows = np.arange(len(values))
    previous = np.maximum.accumulate(np.where(present, rows, -1))
    previous = np.maximum(previous, np.flatnonzero(present)[0])
    values[~present] = values[previous[~present]]
    return values


def interpolate_missing(values, present):
    """Rows without a valid value are interpolated linearly between the valid rows around them (held at the ends).

    The pan/tilt reading drops to (0, 0) for single ticks (valid.pantilt false) and the pan/tilt command to (0, 0)
    during teleop dropouts."""
    values = np.array(values, dtype=np.float64)
    present = np.asarray(present, dtype=bool)
    if present.all() or not present.any():
        return values
    rows = np.arange(len(values))
    for column in range(values.shape[1]):
        values[~present, column] = np.interp(rows[~present], rows[present], values[present, column])
    return values
