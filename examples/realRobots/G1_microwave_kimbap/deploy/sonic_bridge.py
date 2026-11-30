"""Microwave Cosmos policy I/O and SONIC G1 ZMQ v1 reference output."""

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json

import numpy as np
from PIL import Image


CONTROL_HZ = 50
CAMERAS = ("front_view", "left_wrist_view", "right_wrist_view")
# NVIDIA SONIC policy_parameters.hpp: gather Unitree hardware order into IsaacLab order.
HARDWARE_TO_ISAACLAB = np.array([
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
])
ISAACLAB_TO_HARDWARE = np.argsort(HARDWARE_TO_ISAACLAB)
POSE_HEADER_BYTES = 1280
RECORDED_SONIC_SHA256 = {
    "model_decoder.onnx": "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed",
    "observation_config.yaml": "466d05947c78af6c76388adfb86e3a2a77b2a1d921a64883ed3d085ebf58de1b",
}


def check_recorded_sonic_artifacts(directory):
    """Require the decoder/controller observations paired with the recorded latents."""
    for name, expected in RECORDED_SONIC_SHA256.items():
        digest = hashlib.sha256()
        with (directory / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(2**20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name} does not match the decoder used to record the microwave tokens")


def _sonic_message(topic, version, fields):
    header = json.dumps({
        "v": version, "endian": "le", "count": 1,
        "fields": [{"name": name, "dtype": dtype, "shape": value.shape} for name, dtype, value in fields],
    }, separators=(",", ":")).encode()
    return topic.encode() + header.ljust(POSE_HEADER_BYTES, b"\0") + b"".join(
        value.tobytes() for _, _, value in fields
    )


def sonic_stop_message():
    """Native zmq_manager command to release a streamed trajectory."""
    values = (("start", 0), ("stop", 1), ("planner", 0))
    fields = [(name, "u8", np.array([value], dtype=np.uint8)) for name, value in values]
    return _sonic_message("command", 1, fields)



def _vector(value, size, name):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return array


class ObservationHistory:
    """Buffer cameras by 50 Hz capture tick. State is in training feature order."""

    def __init__(self, past_frames=4, stride=12, max_camera_lag=0, image_size=(256, 256)):
        if past_frames < 0 or stride < 1 or max_camera_lag < 0:
            raise ValueError("invalid history length, stride, or camera lag")
        self.max_camera_lag = max_camera_lag
        # None / "native" (obs_image_size: native; the server reports no size): keep each camera's own resolution,
        # the model fits the views to its canvas tiles
        self.image_size = None if image_size is None or image_size == "native" else tuple(image_size)
        self.offsets = range(-past_frames * stride, 1, stride)
        self.frames = OrderedDict()
        self.first = None
        self.state = None

    def reset(self):
        self.frames.clear()
        self.first = None
        self.state = None

    def push(self, tick, images, body_q, left_hand, right_hand, pantilt):
        """Add aligned RGB arrays and raw proprioception from one capture."""
        if self.frames and tick <= next(reversed(self.frames)):
            raise ValueError("camera capture ticks must increase")
        views = tuple(np.asarray(images[name]) for name in CAMERAS)
        for view in views:
            if view.ndim != 3 or view.shape[2] != 3 or view.dtype != np.uint8:
                raise ValueError("each camera must supply an H×W×3 uint8 RGB image")
        state = np.concatenate((
            _vector(body_q, 29, "body_q"),
            _vector(left_hand, 6, "left_hand"),
            _vector(right_hand, 6, "right_hand"),
            _vector(pantilt, 2, "pantilt"),
        ))
        self.frames[tick] = tuple(
            view if self.image_size is None else np.asarray(Image.fromarray(view).resize(self.image_size)) for view in views
        )
        if self.first is None:
            self.first = tick
        self.state = state
        while next(iter(self.frames)) < tick + self.offsets[0] - self.max_camera_lag:
            self.frames.popitem(last=False)
        return state

    def example(self, instruction):
        if not self.frames:
            raise ValueError("an observation is required before predicting")
        tick = next(reversed(self.frames))
        available = list(self.frames)
        picked = []
        for offset in self.offsets:
            requested = max(self.first, tick + offset)
            index = bisect_right(available, requested) - 1
            if index < 0 or requested - available[index] > self.max_camera_lag:
                raise LookupError(f"missing camera capture at control tick {requested}")
            picked.append(available[index])
        return {
            "image": [self.frames[frame][view] for view in range(len(CAMERAS)) for frame in picked],
            "frame_offsets": list(self.offsets) * len(CAMERAS),
            "state_raw": self.state.copy(),
            "lang": instruction,
        }


@dataclass
class SonicReference:
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    body_quat: np.ndarray
    frame_index: np.ndarray
    left_hand: np.ndarray
    right_hand: np.ndarray
    pantilt: np.ndarray

    @classmethod
    def from_actions(cls, actions, capture_tick, current_body_q, reference_body_quat):
        """Convert server-denormalized [T, 43] actions into 50 Hz references.

        Body joints supplied by the policy and robot feedback are absolute
        radians in Unitree hardware order. The caller supplies the chosen root
        orientation reference in wxyz, either constant or a per-frame schedule.
        """
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 43 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("expected finite, denormalized actions with shape [T, 43]")
        count = len(actions)
        quat = np.asarray(reference_body_quat, dtype=np.float32)
        if quat.shape == (4,):
            quat = np.broadcast_to(quat, (count, 4))
        if quat.shape != (count, 4) or not np.isfinite(quat).all():
            raise ValueError("reference_body_quat must have shape [4] or [T, 4] in wxyz order")
        norm = np.linalg.norm(quat, axis=-1, keepdims=True)
        if np.any(norm < 1e-6):
            raise ValueError("reference quaternion must have nonzero norm")
        q = actions[:, :29]
        initial = _vector(current_body_q, 29, "current_body_q")
        dq = np.diff(q, axis=0, prepend=initial[None, :]) * CONTROL_HZ
        return cls(
            q[:, HARDWARE_TO_ISAACLAB], dq[:, HARDWARE_TO_ISAACLAB], quat / norm,
            np.arange(capture_tick + 1, capture_tick + 1 + count, dtype=np.int64),
            np.clip(actions[:, 29:35], 0.0, 1.0), np.clip(actions[:, 35:41], 0.0, 1.0),
            actions[:, 41:43].copy(),
        )

    def pose_message(self, first_tick=None, topic="pose"):
        """Pack one SONIC v1 message. Drop frames that expired during inference."""
        start = 0 if first_tick is None else int(np.searchsorted(self.frame_index, first_tick))
        if start == len(self.frame_index):
            raise ValueError("the reference has expired")
        fields = (
            ("joint_pos", "f32", self.joint_pos[start:].astype("<f4", copy=False)),
            ("joint_vel", "f32", self.joint_vel[start:].astype("<f4", copy=False)),
            ("body_quat", "f32", self.body_quat[start:].astype("<f4", copy=False)),
            ("frame_index", "i64", self.frame_index[start:].astype("<i8", copy=False)),
        )
        return _sonic_message(topic, 1, fields)

    def auxiliary_at(self, tick):
        """Return Revo2 left/right normalized axes and pan/tilt at a live tick."""
        index = int(tick - self.frame_index[0])
        if not 0 <= index < len(self.frame_index):
            raise ValueError("auxiliary command is outside the reference")
        return self.left_hand[index].copy(), self.right_hand[index].copy(), self.pantilt[index].copy()


@dataclass
class SonicTokenChunk:
    """Denormalized native SONIC tokens and auxiliary commands at 50 Hz."""

    motion_tokens: np.ndarray
    frame_index: np.ndarray
    auxiliary: np.ndarray

    @classmethod
    def from_actions(cls, actions, capture_tick):
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != 78 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("expected finite, denormalized SONIC actions with shape [T, 78]")
        return cls(
            actions[:, :64].copy(),
            np.arange(capture_tick + 1, capture_tick + 1 + len(actions), dtype=np.int64),
            actions[:, 64:].copy(),
        )

    def _index(self, tick):
        index = int(tick - self.frame_index[0])
        if not 0 <= index < len(self.frame_index):
            raise ValueError("token command is outside the predicted chunk")
        return index

    def pose_message(self, tick):
        index = self._index(tick)
        fields = (
            ("token_state", "f32", self.motion_tokens[index:index + 1].astype("<f4", copy=False)),
            ("frame_index", "i64", self.frame_index[index:index + 1].astype("<i8", copy=False)),
        )
        return _sonic_message("pose", 4, fields)

    def auxiliary_at(self, tick):
        aux = self.auxiliary[self._index(tick)]
        return np.clip(aux[:6], 0.0, 1.0), np.clip(aux[6:12], 0.0, 1.0), aux[12:].copy()


def request_reference(client, example, capture_tick, reference_body_quat, native_tokens=False, dual_head=False, action_head=None):
    """Use the StarVLA websocket client and its server-side normalization.

    ``action_head`` names the one head a server with separate heads samples; the other head's slice comes back NaN.
    """
    request = {"examples": [example]}
    if action_head is not None:
        request["action_head"] = action_head
    response = client.predict_action(request)
    if not response.get("ok", True):
        raise RuntimeError(f"policy inference failed: {response.get('error')}")
    data = response.get("data", response)
    actions = np.asarray(data["actions"], dtype=np.float32)
    if actions.ndim != 3 or actions.shape[0] != 1:
        raise ValueError("policy server must return one action chunk")
    actions = actions[0]
    if dual_head:
        if actions.shape[-1] != 127:
            raise ValueError("dual-head policy must return the 49-D joint and 78-D SONIC chunks")
        actions = actions[:, 49:] if native_tokens else actions[:, :49]
    if native_tokens:
        return SonicTokenChunk.from_actions(actions, capture_tick)
    if actions.shape[-1] == 49:
        from examples.realRobots.G1_microwave_kimbap.root_rotation import restore_root_quaternions

        reference_body_quat = restore_root_quaternions(actions[:, 43:], reference_body_quat)
        actions = actions[:, :43]
    return SonicReference.from_actions(actions, capture_tick, example["state_raw"][:29], reference_body_quat)
