"""Spawn-safe per-sample transforms for the G1 joint-reference policy."""

import numpy as np

from examples.realRobots.G1_microwave_kimbap.root_rotation import heading_relative_rot6d
from starVLA.dataloader.gr00t_lerobot.transform.base import ModalityTransform


class RelativeRootActionWindow(ModalityTransform):
    # The loader calls this on raw windows. The serving normalizer skips the
    # empty apply_to because served actions are already in heading-relative coordinates.
    action_keys: list[str]

    def apply(self, data):
        data["action.root_rot6d"] = heading_relative_rot6d(data["action.root_rot6d"])
        for key in self.action_keys:
            if key != "action.root_rot6d":
                data[key] = data[key][1:]
        return data


class RelativeActionWindow(ModalityTransform):
    """RelativeRootActionWindow for several relative groups: root_rot6d in the heading frame of the window's first
    frame, ee_pose (add_ee_pose.py) relative to each end effector's own pose at the first frame
    (ee_pose.relative_from_absolute), torso_rot6d relative to the torso orientation at the first frame; every other
    key drops the first frame."""

    action_keys: list[str]

    def apply(self, data):
        from examples.realRobots.G1_microwave_kimbap.ee_pose import relative_from_absolute, relative_rot6d_window

        for key in self.action_keys:
            if key == "action.root_rot6d":
                data[key] = heading_relative_rot6d(data[key])
            elif key == "action.ee_pose":
                data[key] = relative_from_absolute(data[key])
            elif key == "action.torso_rot6d":
                data[key] = relative_rot6d_window(data[key])
            else:
                data[key] = data[key][1:]
        return data


class ClipToRange(ModalityTransform):
    """Clip raw (unnormalized) windows of the apply_to keys per channel to [low, high]; keys absent from the sample
    (the serving normalizer) are skipped. Not invertible: unapply leaves predictions alone."""

    low: list[float]
    high: list[float]

    def apply(self, data):
        for key in self.apply_to:
            if key in data:
                data[key] = np.clip(data[key], np.asarray(self.low, dtype=np.float32), np.asarray(self.high, dtype=np.float32))
        return data
