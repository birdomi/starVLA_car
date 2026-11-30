"""RMBench (memory-dependent manipulation on RoboTwin 2.0, aloha-agilex, 15 Hz) — data config for Cosmos3EdgePolicy's
joint video + action denoising, and mixtures.

Datasets: the LeRobot v2.0 copies of the 50 demo_clean episodes per task at /mnt/DATA2/yyg/RMBench/lerobot/<task>
(three cameras cam_high / cam_left_wrist / cam_right_wrist at 240 x 320; state and action 14-D: left arm 6, left
gripper 1, right arm 6, right gripper 1). Task groups follow the RMBench paper (arXiv 2603.01229): M(1) needs one past
observation, M(n) several; place_block_mat ships with the data but is not in the paper's 9-task table.
"""

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor, StateActionTransform


class RMBenchClipDataConfig:
    """The three cameras at 4 past frames (t-16, -12, -8, -4), the observation and 4 future frames (t+4 .. t+16),
    i.e. a frame every 4 steps (3.75 fps), the state at t and the 16-step action chunk (1.07 s) from t. Joints min-max,
    grippers binary, as the RoboTwin configs."""

    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    video_keys = ["video.cam_high", "video.cam_left_wrist", "video.cam_right_wrist"]
    state_keys = ["state.left_joints", "state.right_joints", "state.left_gripper", "state.right_gripper"]
    action_keys = ["action.left_joints", "action.right_joints", "action.left_gripper", "action.right_gripper"]
    action_key_dims = {"action.left_joints": 6, "action.right_joints": 6, "action.left_gripper": 1, "action.right_gripper": 1}
    state_key_dims = {"state.left_joints": 6, "state.right_joints": 6, "state.left_gripper": 1, "state.right_gripper": 1}
    language_keys = ["annotation.human.action.task_description"]
    video_indices = [-16, -12, -8, -4, 0, 4, 8, 12, 16]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=self.video_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self):
        modes = lambda keys: {k: ("binary" if k.endswith("gripper") else "min_max") for k in keys}
        return ComposedModalityTransform(transforms=[
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys, normalization_modes=modes(self.state_keys)),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys, normalization_modes=modes(self.action_keys)),
        ])


ROBOT_TYPE_CONFIG_MAP = {"rmbench_past4x4_future4x4_chunk16": RMBenchClipDataConfig()}

M1_TASKS = ["observe_and_pickup", "rearrange_blocks", "put_back_block", "swap_blocks", "swap_T"]
MN_TASKS = ["battery_try", "blocks_ranking_try", "cover_blocks", "press_button"]


def _mix(tasks, robot_type="rmbench_past4x4_future4x4_chunk16"):
    return [(task, 1.0, robot_type) for task in tasks]


DATASET_NAMED_MIXTURES = {
    "rmbench_9_clip": _mix(M1_TASKS + MN_TASKS),  # the paper's 9 tasks x 50 demo_clean episodes
}
