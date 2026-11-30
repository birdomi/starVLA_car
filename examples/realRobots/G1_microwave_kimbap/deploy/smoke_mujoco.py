"""Drive NVIDIA’s floating-base G1 MuJoCo model with SONIC ONNX."""

import argparse
from collections import deque
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from sonic_bridge import (
    CONTROL_HZ, HARDWARE_TO_ISAACLAB, ISAACLAB_TO_HARDWARE, SonicReference, SonicTokenChunk,
    check_recorded_sonic_artifacts,
)


# GEAR-SONIC policy_parameters.hpp, Unitree hardware order.
DEFAULT_ANGLES = np.array([
    -.312, 0, 0, .669, -.363, 0, -.312, 0, 0, .669, -.363, 0, 0, 0, 0,
    .2, .2, 0, .6, 0, 0, 0, .2, -.2, 0, .6, 0, 0, 0,
])
motor_types = np.array([
    2, 2, 1, 2, 0, 0, 2, 2, 1, 2, 0, 0, 1, 0, 0,
    0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 3, 3,
])
armature = np.array([.003609725, .010177520, .025101925, .00425])[motor_types]
EFFORT_LIMIT = np.array([25, 88, 139, 5])[motor_types]
STIFFNESS = armature * (20 * np.pi) ** 2
ACTION_SCALE = .25 * EFFORT_LIMIT / STIFFNESS
GAIN_MULTIPLIER = np.ones(29)
GAIN_MULTIPLIER[[4, 5, 10, 11, 13, 14]] = 2
KP = STIFFNESS * GAIN_MULTIPLIER
KD = 4 * armature * (20 * np.pi) * GAIN_MULTIPLIER
# g1 encoder mode by encoder input width (GR00T-WholeBodyControl observation configs): the step of the 10 future
# reference frames at 50 Hz, whether the anchor orientation is relative to the robot heading or the full base, and
# where the 10 anchor orientations start (joint positions / velocities are always at 4:294 / 294:584)
# 1762: release (the recorded microwave tokens), motion_*_10frame_step5 + motion_anchor_orientation_10frame_step5
#       after motion_root_z_position_10frame_step5 / motion_root_z_position / motion_anchor_orientation (+0.9 s)
# 1751: sonic_v1_1, motion_*_10frame_step5 + motion_anchor_orientation_heading_10frame_step5 (+0.9 s)
# 1247: low_latency, motion_*_10frame_step1 + motion_anchor_orientation_10frame_step1 (+0.18 s)
ENCODER_G1_LAYOUT = {1762: (5, False, 601), 1751: (5, True, 584), 1247: (1, False, 584)}


def session(path, input_width, output_width):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    input_meta, = model.get_inputs()
    output_meta, = model.get_outputs()
    if input_width is not None and input_meta.shape[-1] != input_width or output_meta.shape[-1] != output_width:
        raise ValueError(f"{path} needs SONIC shapes {input_width} -> {output_width}")
    return model, input_meta.name


def rotation_matrix(quaternion):
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quaternion)
    return rotation.reshape(3, 3)


def rollout(scene, sonic_models, reference, initial_q, initial_root=None, initial_dq=None, return_positions=False):
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    if model.nu != 29 or model.nq != 36:
        raise ValueError("use NVIDIA's floating-base scene_29dof.xml")
    joints = model.actuator_trnid[:, 0]
    qpos = model.jnt_qposadr[joints]
    qvel = model.jnt_dofadr[joints]
    if not np.array_equal(qpos, np.arange(7, 36)):
        raise ValueError("expected actuators in Unitree hardware joint order")
    model.opt.timestep = .002
    substeps = round(1 / CONTROL_HZ / model.opt.timestep)
    data.qpos[qpos] = initial_q
    if initial_root is not None:
        data.qpos[3:7] = initial_root / np.linalg.norm(initial_root)
    if initial_dq is not None:
        data.qvel[qvel] = initial_dq
    mujoco.mj_forward(model, data)
    initial_rotation = rotation_matrix(data.qpos[3:7])
    initial_yaw = np.arctan2(initial_rotation[1, 0], initial_rotation[0, 0])
    native_tokens = isinstance(reference, SonicTokenChunk)
    if native_tokens:
        check_recorded_sonic_artifacts(sonic_models)
    else:
        encoder, encoder_input = session(sonic_models / "model_encoder.onnx", None, 64)
        encoder_width = encoder.get_inputs()[0].shape[-1]
        if encoder_width not in ENCODER_G1_LAYOUT:
            raise ValueError(f"unknown SONIC encoder input {encoder_width}")
        future_step, heading_only, anchor_start = ENCODER_G1_LAYOUT[encoder_width]
    decoder, decoder_input = session(sonic_models / "model_decoder.onnx", 994, 29)

    enc_obs = np.zeros((1, 1751 if native_tokens else encoder_width), dtype=np.float32)
    last_action = np.zeros(29)
    history = deque(maxlen=10)
    positions = []
    full_qpos = []
    heights = []
    tilts = []
    tokens = []
    targets = []
    auxiliary = []
    for i, tick in enumerate(reference.frame_index):
        robot_quat = data.sensor("imu_quat").data.copy()
        if native_tokens:
            token = reference.motion_tokens[i]
        else:
            if heading_only:
                h = robot_quat[[0, 3]]  # world-Z twist in NVIDIA's observation config
                heading_inv = np.array([h[0], 0, 0, -h[1]]) / max(np.linalg.norm(h), 1e-9)
            else:  # motion_anchor_orientation: relative to the full base quaternion
                heading_inv = robot_quat * np.array([1, -1, -1, -1]) / np.linalg.norm(robot_quat)
            future = np.minimum(i + np.arange(10) * future_step, len(reference.frame_index) - 1)
            enc_obs[0, 4:294] = reference.joint_pos[future].reshape(-1)
            enc_obs[0, 294:584] = reference.joint_vel[future].reshape(-1)
            anchors = []
            for ref in reference.body_quat[future]:
                relative = np.empty(4)
                mujoco.mju_mulQuat(relative, heading_inv, ref.astype(np.float64))
                anchors.append(rotation_matrix(relative)[:, :2])
            enc_obs[0, anchor_start:anchor_start + 60] = np.asarray(anchors).reshape(-1)
            token = encoder.run(None, {encoder_input: enc_obs})[0].reshape(64)

        rotation = rotation_matrix(robot_quat)
        sample = (
            data.sensor("imu_gyro").data.copy(),
            (data.qpos[qpos] - DEFAULT_ANGLES)[HARDWARE_TO_ISAACLAB],
            data.qvel[qvel][HARDWARE_TO_ISAACLAB],
            last_action,
            -rotation[2],
        )
        if not history:
            history.extend([sample] * 9)
        history.append(sample)
        dec_obs = np.concatenate([token, *(np.concatenate(block) for block in zip(*history))])
        last_action = decoder.run(None, {decoder_input: dec_obs[None].astype(np.float32)})[0].reshape(29)
        target = DEFAULT_ANGLES + last_action[ISAACLAB_TO_HARDWARE] * ACTION_SCALE
        if not np.isfinite(target).all():
            raise RuntimeError(f"non-finite SONIC response at tick {tick}")
        for _ in range(substeps):
            torque = KP * (target - data.qpos[qpos]) - KD * data.qvel[qvel]
            data.ctrl[:] = np.clip(torque, -EFFORT_LIMIT, EFFORT_LIMIT)
            mujoco.mj_step(model, data)

        positions.append(data.qpos[qpos].copy())
        full_qpos.append(data.qpos.copy())
        heights.append(float(data.qpos[2]))
        up = rotation_matrix(data.qpos[3:7])[2, 2]
        tilts.append(float(np.degrees(np.arccos(np.clip(up, -1, 1)))))
        targets.append(target)
        tokens.append(token)
        auxiliary.append(np.concatenate(reference.auxiliary_at(tick)))
        if heights[-1] < .4 or tilts[-1] > 60:
            break

    positions = np.stack(positions)
    final_rotation = rotation_matrix(data.qpos[3:7])
    final_yaw = np.arctan2(final_rotation[1, 0], final_rotation[0, 0])
    yaw_change_deg = np.degrees(np.arctan2(np.sin(final_yaw - initial_yaw), np.cos(final_yaw - initial_yaw)))
    result = {
        "frames": len(positions),
        "requested_frames": len(reference.frame_index),
        "sim_seconds": round(float(data.time), 3),
        "completed_upright": len(positions) == len(reference.frame_index) and min(heights) >= .4 and max(tilts) <= 60,
        "min_base_height_m": round(min(heights), 4),
        "max_base_tilt_deg": round(max(tilts), 2),
        "yaw_change_deg": round(float(yaw_change_deg), 2),
        "max_joint_motion_rad": round(float(np.ptp(positions, axis=0).max()), 4),
        "motion_token_shape": list(np.shape(tokens)),
        "motor_target_shape": list(np.shape(targets)),
        "auxiliary_shape": list(np.shape(auxiliary)),
    }
    if not native_tokens:
        error = positions - reference.joint_pos[:len(positions), ISAACLAB_TO_HARDWARE]
        result["reference_rmse_rad"] = round(float(np.sqrt(np.mean(error ** 2))), 4)
    if return_positions:
        result["positions"] = positions  # [T, 29] simulated joints, Unitree hardware order
        result["targets"] = np.stack(targets)  # [T, 29] decoder PD targets, Unitree hardware order
        result["qpos"] = np.stack(full_qpos)  # [T, 36] floating base + joints, for rendering
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--sonic-models", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.prediction) as prediction:
        initial_q = prediction["state"][:29]
        actions, tick = prediction["actions"], int(prediction["tick"])
        if actions.shape[-1] == 78:
            reference = SonicTokenChunk.from_actions(actions, tick)
        else:
            reference = SonicReference.from_actions(actions, tick, initial_q, [1, 0, 0, 0])
        initial_root = prediction.get("base_quat")
        initial_dq = prediction.get("body_dq")
    result = rollout(args.scene, args.sonic_models, reference, initial_q, initial_root, initial_dq)
    print(json.dumps(result, indent=2))
    if not result["completed_upright"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
