"""Unitree G1 microwave-kimbap (2026-11-16 export) data registry — LeRobot v2.0, 50 Hz.

Two tasks: put the triangular kimbap (in a mini skillet) into the microwave (105 episodes) and take it out again
(112), 217 train episodes of 54-96 s (4.2 h, 759k frames). SONIC whole-body controller (gear_sonic), BrainCo Revo2
hands (6 DoF each, 0..1), pan-tilt head. The right hand works in every episode, the left hand in 38.
prepare_g1_kimbap.py writes the training copy (slim parquets, video symlinks, meta/modality.json).

The joint-reference variants predict measured joint positions. The SONIC token
variant uses the recorded native motion token and auxiliary commands.
  * state 43 = body_q(29) + L hand(6) + R hand(6) + pantilt(2) at t
  * action 43 = the same groups at t+1 .. t+50 (1.0 s at 50 Hz); t+0 is left out because it IS the state
  * cameras: front_view (head, left image of the stereo pair), left_wrist_view, right_wrist_view
"""

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from examples.realRobots.G1_microwave_kimbap.root_action_transform import (
    ClipToRange, RelativeActionWindow, RelativeRootActionWindow,
)
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor, StateActionTransform


class G1KimbapJointDataConfig:
    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    video_keys = [
        "video.front_view",
        "video.left_wrist_view",
        "video.right_wrist_view",
    ]
    # 43 = body_q(29) + L hand(6) + R hand(6) + pantilt(2)
    state_keys = [
        "state.body_q",
        "state.left_hand",
        "state.right_hand",
        "state.pantilt",
    ]
    action_keys = [
        "action.body_q",
        "action.left_hand",
        "action.right_hand",
        "action.pantilt",
    ]
    action_key_dims = dict(zip(action_keys, (29, 6, 6, 2)))
    state_key_dims = dict(zip(state_keys, (29, 6, 6, 2)))
    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    state_indices = [0]
    # t+1 .. t+50 = 1.0 s at 50 Hz; must match framework.action_model.action_horizon.
    action_indices = list(range(1, 51))

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    @staticmethod
    def _mode(key: str) -> str | None:
        # body_q / pantilt: q99, as on the H1-2 car (one bad sensor row cannot blow out a channel's range).
        # Hands: min_max. They are bounded to 0..1 by the hand itself, and q99 erases the left hand: it rests in 83%
        # of the episodes, so its q01..q99 is 0.019..0.020 while its grasps reach 0.4-0.8, i.e. the +-2.2 clamp after
        # q99 normalization would cap every left-hand target at ~0.02 (right hand: q99 0.61 vs max 0.85 on ch 1).
        return "min_max" if key.endswith("_hand") else "q99"

    def transform(self):
        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=self.state_keys),
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={k: self._mode(k) for k in self.state_keys},
                ),
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes={key: mode for key in self.action_keys if (mode := self._mode(key)) is not None},
                ),
            ]
        )


class G1KimbapJointFrontDataConfig(G1KimbapJointDataConfig):
    """Same, head camera (front_view) only: wrist-camera ablation, and runs while the wrist videos still download."""

    video_keys = ["video.front_view"]


class G1KimbapJointFuture12x4DataConfig(G1KimbapJointDataConfig):
    """Same, plus 4 future frames per camera at t+12, +24, +36, +48 (0.24 s apart = 4.17 fps, up to 0.96 s of the
    1.0 s action chunk): the clip of Cosmos3EdgePolicy's joint video + action denoising
    (framework.world_model.predict_future_video; the VAE packs the 4 future frames into one latent frame).

    Images come camera-major: [cam0 t, cam0 t+12, .., cam0 t+48, cam1 t, ..]; datasets.vla_data.emit_frame_meta: true
    adds their offsets (frame_offsets), which the framework splits them by. Frames past the episode end are clamped
    to its last frame by the loader. framework.world_model.video_fps must be 50 / 12.
    """

    video_indices = [0, 12, 24, 36, 48]

    def modality_config(self):
        config = super().modality_config()
        config["video"] = ModalityConfig(delta_indices=self.video_indices, modality_keys=self.video_keys)
        return config


class G1KimbapJointPast12x4Future12x4DataConfig(G1KimbapJointFuture12x4DataConfig):
    """Same, plus 4 past frames per camera at t-48, -36, -24, -12 (the 0.96 s before the observation, at the same
    4.17 fps): the history of Cosmos3EdgePolicy (framework.world_model.past_frames: 4). The VAE encodes
    [past | observation | future] as one 9-frame clip: latent frames (t-48), (t-36 .. t), (t+12 .. t+48); the first
    two are clean conditioning frames. Frames before the episode start are clamped to its first frame by the loader,
    so a robot fills its frame buffer with the first frame at the start of an episode.
    """

    video_indices = [-48, -36, -24, -12, 0, 12, 24, 36, 48]


class G1KimbapJointPast12x4Future12x4Chunk100DataConfig(G1KimbapJointPast12x4Future12x4DataConfig):
    """Same, with a 100-step action chunk: t+1 .. t+100 = 2.0 s at 50 Hz (framework.action_model.action_horizon:
    100). The future clip still ends at t+48, so the second half of the chunk has no video next to it. Actions past
    the episode end repeat its last frame (the loader clamps), as before.
    """

    action_indices = list(range(1, 101))


class G1KimbapJointRoot6DChunk100DataConfig(G1KimbapJointPast12x4Future12x4Chunk100DataConfig):
    action_keys = [*G1KimbapJointDataConfig.action_keys, "action.root_rot6d"]
    action_key_dims = {**G1KimbapJointDataConfig.action_key_dims, "action.root_rot6d": 6}
    # The raw start frame provides the one heading shared by the entire chunk.
    action_indices = list(range(101))

    @staticmethod
    def _mode(key: str) -> str | None:
        return None if key == "action.root_rot6d" else G1KimbapJointDataConfig._mode(key)

    def transform(self):
        transforms = super().transform()
        transforms.transforms.insert(0, RelativeRootActionWindow(apply_to=[], action_keys=self.action_keys))
        return transforms


class G1KimbapSonicTokenDataConfig(G1KimbapJointPast12x4Future12x4DataConfig):
    """50 Hz native SONIC latent commands, followed by Revo2 and pan/tilt targets."""

    action_keys = ["action.motion_token", "action.left_hand", "action.right_hand", "action.pantilt"]
    action_key_dims = dict(zip(action_keys, (64, 6, 6, 2)))

    @staticmethod
    def _mode(key: str) -> str:
        if key == "action.motion_token":
            return "min_max"
        return G1KimbapJointDataConfig._mode(key)


class G1KimbapDualHeadChunk100DataConfig(G1KimbapJointRoot6DChunk100DataConfig):
    """Measured joint/reference targets followed by recorded native SONIC commands."""

    sonic_keys = ["action.motion_token", "action.sonic_left_hand", "action.sonic_right_hand", "action.sonic_pantilt"]
    action_keys = [*G1KimbapJointRoot6DChunk100DataConfig.action_keys, *sonic_keys]
    action_key_dims = {
        **G1KimbapJointRoot6DChunk100DataConfig.action_key_dims,
        **dict(zip(sonic_keys, (64, 6, 6, 2))),
    }

    @staticmethod
    def _mode(key: str) -> str | None:
        if key == "action.motion_token":
            return "min_max"
        return G1KimbapJointRoot6DChunk100DataConfig._mode(key)


class G1KimbapDualHeadObsChunk100DataConfig(G1KimbapDualHeadChunk100DataConfig):
    """The same 127-D targets (joint 49 + SONIC 78, t+1 .. t+100) with the observation frame t only (no past /
    future video): the input of the VLM + DiT policies (QwenGR00T), which see the three cameras at t."""

    video_indices = [0]


class G1MicrowaveDualHeadChunk100DataConfig(G1KimbapDualHeadChunk100DataConfig):
    """The dual-head targets of G1KimbapDualHeadChunk100DataConfig on the merged microwave dataset
    (merge_microwave_exports.py: all four exports deduplicated, 14 instructions: put / take x {sandwich, kimbap,
    croissant, hamburger} x {left, right} table as present, and the two start-button presses). The merged dataset names
    the cameras head_left / wrist_left / wrist_right (head_left = the 11-16 export's front_view)."""

    video_keys = ["video.head_left", "video.wrist_left", "video.wrist_right"]

    # The SONIC head's pan/tilt target is the recorded command (action[143:145]), the joint head's the measured
    # angle (observation.state[52:54]). The head stops at its range (measured min/max of the merged train set: pan
    # -0.604 .. 0.752, tilt -0.775 .. 0.187 rad) while the operator's tilt command goes on down to -1.19 (q01): 72%
    # of the frames command below -0.78. Clip the command to the measured range, so both heads learn the same
    # reachable pan/tilt (the normalization statistics stay the raw command's).
    sonic_pantilt_low = [-0.604, -0.775]
    sonic_pantilt_high = [0.752, 0.187]

    def transform(self):
        transforms = super().transform()
        transforms.transforms.insert(
            0, ClipToRange(apply_to=["action.sonic_pantilt"], low=self.sonic_pantilt_low, high=self.sonic_pantilt_high)
        )
        return transforms


class G1MicrowaveDualHeadObsChunk100DataConfig(G1MicrowaveDualHeadChunk100DataConfig):
    """The same targets with the observation frame t only: the input of the VLM + DiT policies (QwenGR00T)."""

    video_indices = [0]


class G1MicrowaveEEObsChunk100DataConfig(G1KimbapJointRoot6DChunk100DataConfig):
    """End-effector targets instead of joints, one head (add_ee_pose.py data, observation frame t only):
      * action 62-D at t+1 .. t+100 = ee_pose 36 (left wrist, right wrist, left foot, right foot: position 3 in units
        of 0.2 m + rot6d 6, each relative to its own pose at t in the pelvis frame) + torso_rot6d 6 (the torso
        orientation in the pelvis frame relative to t: the waist, which the wrist poses leave open) + hand commands
        12 + pantilt 2 + heading-relative root rot6d 6
      * state 43-D at t unchanged (body_q, hands, pantilt)
    Back to joints (ee_ik.py): the waist from torso_rot6d analytically, then arms and legs by IK on the wrist / foot
    poses. ee_pose / torso_rot6d / root_rot6d are not normalized (relative, already O(1)); hands min_max, pantilt q99."""

    video_keys = ["video.head_left", "video.wrist_left", "video.wrist_right"]
    video_indices = [0]
    action_keys = ["action.ee_pose", "action.torso_rot6d", "action.left_hand", "action.right_hand", "action.pantilt",
                   "action.root_rot6d"]
    action_key_dims = dict(zip(action_keys, (36, 6, 6, 6, 2, 6)))

    @staticmethod
    def _mode(key: str) -> str | None:
        if key in ("action.ee_pose", "action.torso_rot6d", "action.root_rot6d"):
            return None
        return G1KimbapJointDataConfig._mode(key)

    def transform(self):
        transforms = G1KimbapJointDataConfig.transform(self)
        transforms.transforms.insert(0, RelativeActionWindow(apply_to=[], action_keys=self.action_keys))
        return transforms


class G1TrashSMPLXObsChunk100DataConfig(G1KimbapJointDataConfig):
    """mncai G1 Dex3 trash (prepare_mncai_smplx.py, 50 Hz): the whole body as SMPL-X, retargeted from the robot.
      * action 178-D at t+1 .. t+100 (2 s) = observation.smplx: global_orient 3, body_pose 63, jaw / eyes 9 (0),
        hands 90, transl 3, expression 10 (0); axis-angle in radians, not normalized (already O(1); the constant
        jaw / eye / expression channels would make min_max / q99 divide by zero)
      * state 178-D at t, the same vector
      * camera: ego_view (head), frame t only"""

    video_keys = ["video.ego_view"]
    video_indices = [0]
    state_keys = ["state.smplx"]
    action_keys = ["action.smplx"]
    state_key_dims = {"state.smplx": 178}
    action_key_dims = {"action.smplx": 178}
    action_indices = list(range(1, 101))

    def modality_config(self):
        config = super().modality_config()
        config["video"] = ModalityConfig(delta_indices=self.video_indices, modality_keys=self.video_keys)
        return config

    @staticmethod
    def _mode(key: str) -> str | None:
        return None

    def transform(self):
        return ComposedModalityTransform(
            transforms=[StateActionToTensor(apply_to=self.state_keys), StateActionToTensor(apply_to=self.action_keys)]
        )


ROBOT_TYPE_CONFIG_MAP = {
    "g1_trash_smplx_obs_chunk100": G1TrashSMPLXObsChunk100DataConfig(),
    "g1_microwave_ee_root6d_obs_chunk100": G1MicrowaveEEObsChunk100DataConfig(),
    "g1_microwave_dual_head_root6d_obs_chunk100": G1MicrowaveDualHeadObsChunk100DataConfig(),
    "g1_microwave_dual_head_root6d_past12x4_future12x4_chunk100": G1MicrowaveDualHeadChunk100DataConfig(),
    "g1_kimbap_dual_head_root6d_obs_chunk100": G1KimbapDualHeadObsChunk100DataConfig(),
    "g1_kimbap_dual_head_root6d_past12x4_future12x4_chunk100": G1KimbapDualHeadChunk100DataConfig(),
    "g1_kimbap_3cam_joint_root6d_past12x4_future12x4_chunk100": G1KimbapJointRoot6DChunk100DataConfig(),
    "g1_kimbap_sonic_tokens_past12x4_future12x4": G1KimbapSonicTokenDataConfig(),
    "g1_kimbap_3cam_joint": G1KimbapJointDataConfig(),
    "g1_kimbap_front_joint": G1KimbapJointFrontDataConfig(),
    "g1_kimbap_3cam_joint_future12x4": G1KimbapJointFuture12x4DataConfig(),
    "g1_kimbap_3cam_joint_past12x4_future12x4": G1KimbapJointPast12x4Future12x4DataConfig(),
    "g1_kimbap_3cam_joint_past12x4_future12x4_chunk100": G1KimbapJointPast12x4Future12x4Chunk100DataConfig(),
}

DATASET_NAMED_MIXTURES = {
    # prepare_mncai_smplx.py: 113 train / 5 val episodes (every 20th) of mncai/G1_Dex3_Trash_LocoManipulation, SMPL-X 178-D
    "g1_trash_smplx_obs_chunk100": [("G1_Dex3_Trash-smplx/train", 1.0, "g1_trash_smplx_obs_chunk100")],
    "g1_trash_smplx_val_obs_chunk100": [("G1_Dex3_Trash-smplx/val", 1.0, "g1_trash_smplx_obs_chunk100")],
    # merge_microwave_exports.py --fix-labels --table-side, then prepare_g1_kimbap.py --sonic-tokens --root-rotation
    # --pose-only --hand-commands: 3087 train / 172 val episodes (49.8 / 2.9 h before the PLANNER rows are dropped)
    "g1_microwave_dual_head_root6d_pose_handcmd_past12x4_future12x4_chunk100": [
        ("g1-microwave-merged-dual-head-pose-handcmd/train", 1.0, "g1_microwave_dual_head_root6d_past12x4_future12x4_chunk100")],
    "g1_microwave_dual_head_val_root6d_pose_handcmd_past12x4_future12x4_chunk100": [
        ("g1-microwave-merged-dual-head-pose-handcmd/val", 1.0, "g1_microwave_dual_head_root6d_past12x4_future12x4_chunk100")],
    # add_ee_pose.py copy of the dual-head data: wrist / foot poses appended to observation.state
    "g1_microwave_ee_root6d_pose_handcmd_obs_chunk100": [
        ("g1-microwave-merged-dual-head-pose-handcmd-ee/train", 1.0, "g1_microwave_ee_root6d_obs_chunk100")],
    "g1_microwave_ee_val_root6d_pose_handcmd_obs_chunk100": [
        ("g1-microwave-merged-dual-head-pose-handcmd-ee/val", 1.0, "g1_microwave_ee_root6d_obs_chunk100")],
    "g1_microwave_dual_head_root6d_pose_handcmd_obs_chunk100": [
        ("g1-microwave-merged-dual-head-pose-handcmd/train", 1.0, "g1_microwave_dual_head_root6d_obs_chunk100")],
    "g1_microwave_dual_head_val_root6d_pose_handcmd_obs_chunk100": [
        ("g1-microwave-merged-dual-head-pose-handcmd/val", 1.0, "g1_microwave_dual_head_root6d_obs_chunk100")],
    "g1_kimbap_dual_head_root6d_past12x4_future12x4_chunk100": [
        ("g1-microwave-kimbap-dual-head/train", 1.0, "g1_kimbap_dual_head_root6d_past12x4_future12x4_chunk100")],
    "g1_kimbap_dual_head_val_root6d_past12x4_future12x4_chunk100": [
        ("g1-microwave-kimbap-dual-head/val", 1.0, "g1_kimbap_dual_head_root6d_past12x4_future12x4_chunk100")],
    "g1_kimbap_3cam_joint_root6d_past12x4_future12x4_chunk100": [
        ("g1-microwave-kimbap-root6d/train", 1.0, "g1_kimbap_3cam_joint_root6d_past12x4_future12x4_chunk100")],
    "g1_kimbap_val_3cam_joint_root6d_past12x4_future12x4_chunk100": [
        ("g1-microwave-kimbap-root6d/val", 1.0, "g1_kimbap_3cam_joint_root6d_past12x4_future12x4_chunk100")],
    # prepare_g1_kimbap.py --root-rotation --pose-only --hand-commands: no PLANNER / PLANNER_FROZEN rows, and the hand
    # action groups are the recorded hand commands (the same data config: meta/modality.json points them there)
    "g1_kimbap_3cam_joint_root6d_pose_handcmd_past12x4_future12x4_chunk100": [
        ("g1-microwave-kimbap-root6d-pose-handcmd/train", 1.0, "g1_kimbap_3cam_joint_root6d_past12x4_future12x4_chunk100")],
    "g1_kimbap_val_3cam_joint_root6d_pose_handcmd_past12x4_future12x4_chunk100": [
        ("g1-microwave-kimbap-root6d-pose-handcmd/val", 1.0, "g1_kimbap_3cam_joint_root6d_past12x4_future12x4_chunk100")],
    # the same preparation with --sonic-tokens: both heads without the PLANNER / PLANNER_FROZEN rows. The joint head's
    # hands are then the same recorded commands as the SONIC head's; the tokens are as recorded on both sides of a join
    "g1_kimbap_dual_head_root6d_pose_handcmd_past12x4_future12x4_chunk100": [
        ("g1-microwave-kimbap-dual-head-pose-handcmd/train", 1.0, "g1_kimbap_dual_head_root6d_past12x4_future12x4_chunk100")],
    "g1_kimbap_dual_head_val_root6d_pose_handcmd_past12x4_future12x4_chunk100": [
        ("g1-microwave-kimbap-dual-head-pose-handcmd/val", 1.0, "g1_kimbap_dual_head_root6d_past12x4_future12x4_chunk100")],
    "g1_kimbap_dual_head_root6d_pose_handcmd_obs_chunk100": [
        ("g1-microwave-kimbap-dual-head-pose-handcmd/train", 1.0, "g1_kimbap_dual_head_root6d_obs_chunk100")],
    "g1_kimbap_dual_head_val_root6d_pose_handcmd_obs_chunk100": [
        ("g1-microwave-kimbap-dual-head-pose-handcmd/val", 1.0, "g1_kimbap_dual_head_root6d_obs_chunk100")],
    "g1_kimbap_sonic_tokens_past12x4_future12x4": [
        ("g1-microwave-kimbap-sonic-tokens/train", 1.0, "g1_kimbap_sonic_tokens_past12x4_future12x4")],
    "g1_kimbap_sonic_tokens_val_past12x4_future12x4": [
        ("g1-microwave-kimbap-sonic-tokens/val", 1.0, "g1_kimbap_sonic_tokens_past12x4_future12x4")],
    "g1_kimbap_3cam_joint": [("g1-microwave-kimbap-ep/train", 1.0, "g1_kimbap_3cam_joint")],
    "g1_kimbap_val_3cam_joint": [("g1-microwave-kimbap-ep/val", 1.0, "g1_kimbap_3cam_joint")],
    "g1_kimbap_front_joint": [("g1-microwave-kimbap-ep/train", 1.0, "g1_kimbap_front_joint")],
    "g1_kimbap_3cam_joint_future12x4": [("g1-microwave-kimbap-ep/train", 1.0, "g1_kimbap_3cam_joint_future12x4")],
    "g1_kimbap_val_3cam_joint_future12x4": [("g1-microwave-kimbap-ep/val", 1.0, "g1_kimbap_3cam_joint_future12x4")],
    "g1_kimbap_3cam_joint_past12x4_future12x4": [
        ("g1-microwave-kimbap-ep/train", 1.0, "g1_kimbap_3cam_joint_past12x4_future12x4")],
    "g1_kimbap_val_3cam_joint_past12x4_future12x4": [
        ("g1-microwave-kimbap-ep/val", 1.0, "g1_kimbap_3cam_joint_past12x4_future12x4")],
    "g1_kimbap_3cam_joint_past12x4_future12x4_chunk100": [
        ("g1-microwave-kimbap-ep/train", 1.0, "g1_kimbap_3cam_joint_past12x4_future12x4_chunk100")],
    "g1_kimbap_val_3cam_joint_past12x4_future12x4_chunk100": [
        ("g1-microwave-kimbap-ep/val", 1.0, "g1_kimbap_3cam_joint_past12x4_future12x4_chunk100")],
}
