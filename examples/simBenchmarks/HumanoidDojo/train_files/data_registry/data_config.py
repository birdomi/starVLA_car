"""HumanoidDojo Main (dataset v1.0, Unitree G1 + Dex3, GEAR-SONIC controller) data registry — LeRobot v2.1, 50 Hz,
one head camera (ego_view, 640 x 480).

prepare_humanoiddojo.py writes the training copies (one per task, train / val episode lists, meta/modality.json).
  * state 46 = 43 joint positions (legs, waist, arms, Dex3 hands index-first) + projected gravity 3 at t
  * action 78 = the SONIC motion token 64 + Dex3 hand targets 14 (thumb-first) at t .. t+99. Row t is the command
    of the step that starts at observation t (the evaluator's GR00T adapter reads the chunk from offset 0 too).
"""

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor, StateActionTransform

TASKS = [f"{scene}{index:02d}" for scene in "HIOR" for index in range(1, 11)]


class HumanoidDojoSonicDataConfig:
    """Head camera with 4 past frames (t-40 .. t-10) and 4 future frames (t+10 .. t+40, the clip of
    Cosmos3EdgePolicy's joint video + action denoising): 10 steps apart because the evaluator replans every 10 steps
    (execute_steps_per_replan), so the deployed history has exactly these frames. 46-D state, 100-step chunk of the
    78-D action."""

    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    video_keys = ["video.ego_view"]
    state_keys = ["state.left_leg", "state.right_leg", "state.waist", "state.left_arm", "state.right_arm",
                  "state.left_hand", "state.right_hand", "state.projected_gravity"]
    action_keys = ["action.motion_token", "action.left_hand_joints", "action.right_hand_joints"]
    state_key_dims = dict(zip(state_keys, (6, 6, 3, 7, 7, 7, 7, 3)))
    action_key_dims = dict(zip(action_keys, (64, 7, 7)))
    language_keys = ["annotation.human.task_description"]

    video_indices = [-40, -30, -20, -10, 0, 10, 20, 30, 40]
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

    def transform(self):
        # everything q01..q99 -> [-1, 1]
        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=self.state_keys),
                StateActionTransform(apply_to=self.state_keys, normalization_modes={key: "q99" for key in self.state_keys}),
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(apply_to=self.action_keys, normalization_modes={key: "q99" for key in self.action_keys}),
            ]
        )


ROBOT_TYPE_CONFIG_MAP = {
    "humanoiddojo_sonic_past10x4_future10x4_chunk100": HumanoidDojoSonicDataConfig(),
}

# prepare_humanoiddojo.py --dst <data_root_dir>/humanoiddojo-main-50hz; 48 / 2 episodes of each task
DATASET_NAMED_MIXTURES = {
    f"humanoiddojo_main{suffix}": [
        (f"humanoiddojo-main-50hz/{task}/{split}", 1.0, "humanoiddojo_sonic_past10x4_future10x4_chunk100") for task in TASKS]
    for suffix, split in (("", "train"), ("_val", "val"))
}
# all 50 episodes of each task (the paper's training set): the 48 train + 2 val copies, weighted 48 : 2 so that, as in
# humanoiddojo_main, every task weighs the same and its episodes are equally likely (trajectories are drawn uniformly
# within a dataset, datasets by weight: balance_dataset_weights off)
DATASET_NAMED_MIXTURES["humanoiddojo_main_all"] = [
    (f"humanoiddojo-main-50hz/{task}/{split}", weight, "humanoiddojo_sonic_past10x4_future10x4_chunk100")
    for task in TASKS for split, weight in (("train", 48 / 50), ("val", 2 / 50))]
