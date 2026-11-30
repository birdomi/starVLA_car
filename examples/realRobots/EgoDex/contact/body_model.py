"""What the contact scripts need to know about the body model a fit was made with (fit_smplx.py --model)."""
import numpy as np
from smplx.joint_names import JOINT_NAMES, SMPLH_JOINT_NAMES

MODELS = "/mnt/DATA3/yyg/body_models"


def load(fit_path):
    """(kind, faces [F, 3], {"left_hand" / "right_hand": the 778 MANO vertices in the body mesh}, joint names)"""
    fit = np.load(fit_path, allow_pickle=True)
    kind = str(fit["model"]) if "model" in fit.files else "smplx"
    faces = np.load(f"{MODELS}/{kind}/{kind.upper()}_NEUTRAL.npz")["f"].astype(np.int64)
    ids = np.load(f"{MODELS}/{kind}/MANO_{kind.upper()}_vertex_ids.npz")
    names = list(SMPLH_JOINT_NAMES if kind == "smplh" else JOINT_NAMES)
    return kind, faces, {key: ids[key] for key in ids.files}, names
