"""HumanoidArena (release V3.1, Unitree G1, SONIC backend) data registry — LeRobot v3.0, 50 Hz, one front camera.

prepare_humanoidarena.py writes the training copies (train / val episode tables, meta/modality.json).
  * state 64 = root orientation 6-D (heading-canonical) + joint positions 29 + joint velocities 29 at t
  * action 40 = the benchmark's reference pose at t .. t+99: root xy step 2, root height 1, root rotation 6-D,
    joint positions 29, hand open/closed 2. Row t is the command of the step that starts at observation t (LeRobot
    convention: the evaluator executes the first row of a chunk right away), so the chunk starts at offset 0.
  * camera: front 640 x 480
"""

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor, StateActionTransform


class HumanoidArenaRefPoseDataConfig:
    """Front camera with 4 past frames (t-48 .. t-12) and 4 future frames (t+12 .. t+48, the clip of
    Cosmos3EdgePolicy's joint video + action denoising), 64-D state, 100-step chunk of the 40-D reference pose."""

    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    video_keys = ["video.front"]
    state_keys = ["state.root_rot6d", "state.dof_pos", "state.dof_vel"]
    action_keys = ["action.root_xy_delta", "action.root_z", "action.root_rot6d", "action.joint_pos", "action.hand"]
    state_key_dims = dict(zip(state_keys, (6, 29, 29)))
    action_key_dims = dict(zip(action_keys, (2, 1, 6, 29, 2)))
    language_keys = ["annotation.human.task_description"]

    video_indices = [-48, -36, -24, -12, 0, 12, 24, 36, 48]
    observation_indices = [0]
    state_indices = [0]
    action_indices = list(range(100))  # 2.0 s at 50 Hz; must match framework.action_model.action_horizon

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=self.video_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    @staticmethod
    def _mode(key: str) -> str | None:
        # 6-D rotations stay as they are (unit columns); the hands are 0 / 1; everything else q01..q99.
        if key.endswith("root_rot6d"):
            return None
        return "min_max" if key == "action.hand" else "q99"

    def transform(self):
        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=self.state_keys),
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={key: mode for key in self.state_keys if (mode := self._mode(key)) is not None},
                ),
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes={key: mode for key in self.action_keys if (mode := self._mode(key)) is not None},
                ),
            ]
        )


class HumanoidArenaRefPoseCurrentFrameDataConfig(HumanoidArenaRefPoseDataConfig):
    """The same state and 100-step chunk with the current front-camera frame only (policies without a video
    clip, e.g. QwenGR00T)."""

    video_indices = [0]


class HumanoidArenaRefPosePast3Future4DataConfig(HumanoidArenaRefPoseDataConfig):
    """The same with 4 frames up to and including the observation (t-36 .. t) and 4 future frames (t+12 .. t+48):
    the clip of VideoDiT, which predicts the future frames from the first four."""

    video_indices = [-36, -24, -12, 0, 12, 24, 36, 48]


ROBOT_TYPE_CONFIG_MAP = {
    "humanoidarena_refpose_past12x4_future12x4_chunk100": HumanoidArenaRefPoseDataConfig(),
    "humanoidarena_refpose_past12x3_future12x4_chunk100": HumanoidArenaRefPosePast3Future4DataConfig(),
    "humanoidarena_refpose_frame0_chunk100": HumanoidArenaRefPoseCurrentFrameDataConfig(),
}

DATASET_NAMED_MIXTURES = {
    "humanoidarena_open_door_sonic": [
        ("humanoidarena-open-door-sonic/train", 1.0, "humanoidarena_refpose_past12x4_future12x4_chunk100")],
    "humanoidarena_open_door_sonic_val": [
        ("humanoidarena-open-door-sonic/val", 1.0, "humanoidarena_refpose_past12x4_future12x4_chunk100")],
    "humanoidarena_open_door_sonic_frame0": [
        ("humanoidarena-open-door-sonic/train", 1.0, "humanoidarena_refpose_frame0_chunk100")],
    # the release's merged SONIC set: 8 tasks x 100 episodes, 5 of each task held out (prepare_humanoidarena.py)
    "humanoidarena_8tasks_sonic": [
        ("humanoidarena-8tasks-sonic/train", 1.0, "humanoidarena_refpose_past12x4_future12x4_chunk100")],
    "humanoidarena_8tasks_sonic_val": [
        ("humanoidarena-8tasks-sonic/val", 1.0, "humanoidarena_refpose_past12x4_future12x4_chunk100")],
    "humanoidarena_8tasks_sonic_frame0": [
        ("humanoidarena-8tasks-sonic/train", 1.0, "humanoidarena_refpose_frame0_chunk100")],
    "humanoidarena_8tasks_sonic_past12x3": [
        ("humanoidarena-8tasks-sonic/train", 1.0, "humanoidarena_refpose_past12x3_future12x4_chunk100")],
    "humanoidarena_8tasks_sonic_past12x3_val": [
        ("humanoidarena-8tasks-sonic/val", 1.0, "humanoidarena_refpose_past12x3_future12x4_chunk100")],
}
