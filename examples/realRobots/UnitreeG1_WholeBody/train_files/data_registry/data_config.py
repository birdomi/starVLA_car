"""SMPL-X whole-body corpus at 30 fps (prepare_smplx30.py): UnifoLM_WBT + Omega-HOME + mncai G1 trash, every body
retargeted from the measured Unitree G1.

  * state  178-D SMPL-X at t (one token through a linear state encoder)
  * action 178-D SMPL-X at t+1 .. t+50 (1.67 s at 30 fps; one token per frame, a linear decoder)
  * camera ego_view (head) at t
Layout of the 178: global_orient 3, body_pose 63, jaw / leye / reye 9 (0), left / right hand 45 + 45, transl 3,
expression 10 (0); axis-angle in radians, SMPL-X frame (x left, y up, z forward).

SMPLXCurrentFrame puts every window in the observed frame's heading: the root rotation of the state and the future
frames is turned by the inverse of the state's yaw, and the horizontal translation is taken relative to the state's
(the height stays absolute: floor contact). So the state has heading 0 and x = z = 0, and the episode-start heading /
position of the stored vectors never reaches the model. Not normalized (radians and metres are O(1); the constant
jaw / eye / expression channels would divide by zero in min_max / q99).

The *_scaled configs add SMPLXScale after it: the constant channels are dropped (28 of the 178 on this corpus: jaw,
eyes, expression, and the toes and head the G1 retargeting leaves at 0 -> 150-D) and the others mapped so that their
1st .. 99th percentile is [-1, 1], with one statistic for the whole corpus measured after SMPLXCurrentFrame
(compute_smplx30_scale.py -> <data root>/smplx30/scale_q01_q99.json). smplx_unscale() gives the 178-D back.
"""
import json
import os

import numpy as np

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.transform.base import (
    ComposedModalityTransform,
    InvertibleModalityTransform,
    ModalityTransform,
)
from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor

ORIENT = slice(0, 3)
TRANSL = slice(165, 168)


def _yaw_rotation(rotvec):
    """Rotation about the SMPL-X up axis (y) that carries +z to the pelvis' horizontal forward direction."""
    from scipy.spatial.transform import Rotation

    fwd = Rotation.from_rotvec(rotvec).as_matrix()[:, 2]
    return Rotation.from_euler("y", np.arctan2(fwd[0], fwd[2]))


def current_frame(state, action=None):
    """(1, 178) state, (T, 178) future frames -> both in the state's heading frame (see the module docstring)."""
    from scipy.spatial.transform import Rotation

    frames = state if action is None else np.concatenate([state, action], 0)
    frames = frames.astype(np.float64).copy()
    head = _yaw_rotation(frames[0, ORIENT])
    inv = head.inv()
    frames[:, ORIENT] = (inv * Rotation.from_rotvec(frames[:, ORIENT])).as_rotvec()
    origin = frames[0, TRANSL].copy()
    origin[1] = 0.0  # keep the height
    frames[:, TRANSL] = inv.apply(frames[:, TRANSL] - origin)
    # continuous root rotation within the window (the 2*pi-equivalent nearest the previous frame)
    r = frames[:, ORIENT]
    for t in range(1, len(r)):
        n = np.linalg.norm(r[t])
        if n > 1e-6:
            cand = r[t][None] + (2 * np.pi * np.array([0, -1, 1]))[:, None] * (r[t] / n)[None]
            r[t] = cand[np.argmin(np.linalg.norm(cand - r[t - 1], axis=1))]
    frames = frames.astype(np.float32)
    return (frames[:1], None) if action is None else (frames[:1], frames[1:])


class SMPLXCurrentFrame(ModalityTransform):
    """state.smplx / action.smplx -> the observed frame's heading frame (current_frame); state-only at inference."""

    state_key: str = "state.smplx"
    action_key: str = "action.smplx"

    def apply(self, data):
        if self.state_key not in data:
            return data
        state = np.asarray(data[self.state_key])
        action = np.asarray(data[self.action_key]) if self.action_key in data else None
        state, action = current_frame(state.reshape(-1, state.shape[-1])[:1], action)
        data[self.state_key] = state
        if action is not None:
            data[self.action_key] = action
        return data


SCALE_FLOOR = 0.05  # smallest half range (rad / m): finger axes that barely move are not blown up
_SCALE_CACHE = {}


def smplx_scale_table(path=None):
    """(kept channel indices, centre, half range of the kept channels, the 178 constants of the dropped ones)."""
    path = path or os.environ.get("SMPLX30_SCALE", os.path.join(os.path.dirname(_MIXTURE), "scale_q01_q99.json"))
    if path not in _SCALE_CACHE:
        stats = {k: np.asarray(v, np.float64) for k, v in json.load(open(path)).items() if isinstance(v, list)}
        keep = np.flatnonzero(stats["max"] > stats["min"])
        centre = (stats["q01"] + stats["q99"]) / 2
        half = np.maximum((stats["q99"] - stats["q01"]) / 2, SCALE_FLOOR)
        constant = np.where(stats["max"] > stats["min"], 0.0, stats["mean"])
        _SCALE_CACHE[path] = (keep, centre[keep].astype(np.float32), half[keep].astype(np.float32),
                              constant.astype(np.float32))
    return _SCALE_CACHE[path]


def smplx_scale(x, path=None):
    """[..., 178] radians / metres (heading frame) -> [..., 150] scaled."""
    keep, centre, half, _ = smplx_scale_table(path)
    return ((np.asarray(x, np.float32)[..., keep] - centre) / half).astype(np.float32)


def smplx_unscale(x, path=None):
    """[..., 150] scaled -> [..., 178] radians / metres (the dropped channels at their constant)."""
    keep, centre, half, constant = smplx_scale_table(path)
    x = np.asarray(x, np.float32)
    out = np.broadcast_to(constant, (*x.shape[:-1], len(constant))).copy()
    out[..., keep] = x * half + centre
    return out


class SMPLXScale(InvertibleModalityTransform):
    """state.smplx / action.smplx (after SMPLXCurrentFrame) -> scaled, without the constant channels. unapply gives
    the 178-D radians / metres back (ComposedModalityTransform.unapply skips a transform that is not invertible, so
    a server would hand out the scaled values)."""

    def apply(self, data):
        for key in self.apply_to:
            if key in data:
                data[key] = smplx_scale(np.asarray(data[key]))
        return data

    def unapply(self, data):
        for key in self.apply_to:
            if key in data:
                data[key] = smplx_unscale(np.asarray(data[key]))
        return data


class G1SMPLX30DataConfig:
    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    video_keys = ["video.ego_view"]
    state_keys = ["state.smplx"]
    action_keys = ["action.smplx"]
    state_key_dims = {"state.smplx": 178}
    action_key_dims = {"action.smplx": 178}
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    state_indices = [0]
    action_indices = list(range(1, 51))  # t+1 .. t+50 = 1.67 s at 30 fps

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.state_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self):
        return ComposedModalityTransform(
            transforms=[
                SMPLXCurrentFrame(apply_to=[*self.state_keys, *self.action_keys]),
                StateActionToTensor(apply_to=self.state_keys),
                StateActionToTensor(apply_to=self.action_keys),
            ]
        )


class G1SMPLX30Past6x4DataConfig(G1SMPLX30DataConfig):
    """Same, plus 4 past head-camera frames at t-24, -18, -12, -6 (the 0.8 s before the observation, at 5 fps): the
    history of Cosmos3EdgePolicy (framework.world_model.past_frames: 4, video_fps: 5). The VAE encodes
    [past | observation] as one 5-frame clip: latent frames (t-24), (t-18 .. t), both clean conditioning. Frames
    before the episode start are clamped to its first frame by the loader.
    """

    video_indices = [-24, -18, -12, -6, 0]

    def modality_config(self):
        config = super().modality_config()
        config["video"] = ModalityConfig(delta_indices=self.video_indices, modality_keys=self.video_keys)
        return config


class G1SMPLX30Past6x4Future6x4DataConfig(G1SMPLX30Past6x4DataConfig):
    """Same, plus 4 future head-camera frames at t+6, +12, +18, +24 (0.8 s at 5 fps; the chunk runs on to 1.67 s
    with no video beside it): joint video + action denoising (framework.world_model.predict_future_video,
    future_frames: 4). The VAE encodes [past | observation | future] as one 9-frame clip: latent frames (t-24),
    (t-18 .. t), (t+6 .. t+24); the last one is noised and denoised with the actions. Frames past the episode end
    are clamped to its last frame.
    """

    video_indices = [-24, -18, -12, -6, 0, 6, 12, 18, 24]


class G1SMPLX30ScaledPast6x4Future6x4DataConfig(G1SMPLX30Past6x4Future6x4DataConfig):
    """Same windows, state and action scaled and without the constant channels (SMPLXScale): 150-D on this corpus."""

    state_key_dims = {"state.smplx": 150}
    action_key_dims = {"action.smplx": 150}

    def transform(self):
        return ComposedModalityTransform(
            transforms=[
                SMPLXCurrentFrame(apply_to=[*self.state_keys, *self.action_keys]),
                SMPLXScale(apply_to=[*self.state_keys, *self.action_keys]),
                StateActionToTensor(apply_to=self.state_keys),
                StateActionToTensor(apply_to=self.action_keys),
            ]
        )


ROBOT_TYPE_CONFIG_MAP = {
    "g1_smplx30": G1SMPLX30DataConfig(),
    "g1_smplx30_past6x4": G1SMPLX30Past6x4DataConfig(),
    "g1_smplx30_past6x4_future6x4": G1SMPLX30Past6x4Future6x4DataConfig(),
    "g1_smplx30_scaled_past6x4_future6x4": G1SMPLX30ScaledPast6x4Future6x4DataConfig(),
}

# The dataset lists come from prepare_smplx30.py (<data root>/smplx30/mixture.json: one entry per UnifoLM repo, Omega,
# mncai); sampled in proportion to their frames with datasets.vla_data.balance_dataset_weights: true.
_MIXTURE = os.environ.get("SMPLX30_MIXTURE", "/hrds/scratch/ygyu/data/smplx30/mixture.json")
DATASET_NAMED_MIXTURES = {}
if os.path.exists(_MIXTURE):
    _lists = json.load(open(_MIXTURE))
    DATASET_NAMED_MIXTURES["g1_smplx30"] = [(f"smplx30/{d}", 1.0, "g1_smplx30") for d in _lists["train"]]
    DATASET_NAMED_MIXTURES["g1_smplx30_val"] = [(f"smplx30/{d}", 1.0, "g1_smplx30") for d in _lists["val"]]
    DATASET_NAMED_MIXTURES["g1_smplx30_past6x4"] = [(f"smplx30/{d}", 1.0, "g1_smplx30_past6x4") for d in _lists["train"]]
    DATASET_NAMED_MIXTURES["g1_smplx30_past6x4_val"] = [
        (f"smplx30/{d}", 1.0, "g1_smplx30_past6x4") for d in _lists["val"]]
    for _split, _suffix in (("train", ""), ("val", "_val")):
        DATASET_NAMED_MIXTURES[f"g1_smplx30_past6x4_future6x4{_suffix}"] = [
            (f"smplx30/{d}", 1.0, "g1_smplx30_past6x4_future6x4") for d in _lists[_split]]
        DATASET_NAMED_MIXTURES[f"g1_smplx30_scaled_past6x4_future6x4{_suffix}"] = [
            (f"smplx30/{d}", 1.0, "g1_smplx30_scaled_past6x4_future6x4") for d in _lists[_split]]
