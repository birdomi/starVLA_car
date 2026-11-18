"""Spawn-safe per-sample transforms for the G1 joint-reference policy."""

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
