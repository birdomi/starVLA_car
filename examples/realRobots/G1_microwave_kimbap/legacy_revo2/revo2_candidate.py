"""Experimental 0901 hand-command conversion and its validity mask."""

import numpy as np


def convert_hand_command(legacy):
    """Map channels [grip, mode, five pose values] to six normalized targets.

    Modes 0, 1 and 2 use provisional rules based on recorded feedback.
    Unsupported or malformed rows are returned as NaN with valid=False.
    """
    legacy = np.asarray(legacy, dtype=np.float64)
    if legacy.ndim == 0 or legacy.shape[-1] != 7:
        raise ValueError("Expected seven legacy channels per hand")

    mode = legacy[..., 1]
    grip = legacy[..., 0]
    valid = (
        np.isfinite(legacy).all(axis=-1)
        & (grip >= 0)
        & (grip <= 1)
        & np.isin(mode, [0, 1, 2])
    )
    targets = np.repeat(grip[..., None], 6, axis=-1)
    targets[..., 1] = np.where(mode == 1, 0.8, grip)
    targets[..., 2] = np.where(mode == 2, 0.0, grip)
    return np.where(valid[..., None], targets, np.nan), valid
