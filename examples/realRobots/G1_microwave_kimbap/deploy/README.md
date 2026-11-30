# Microwave policy with SONIC

The joint-reference checkpoint sends the body reference as NVIDIA SONIC ZMQ motion protocol v1. Cosmos predicts 43 absolute values per tick. The bridge sends body position and finite-difference velocity in IsaacLab order. A 43-D policy uses a fixed upright root reference. A root6d policy adds a root trajectory restored from its 6-D outputs and the capture heading. SONIC encodes the trajectory and runs its state-feedback decoder. Revo2 hand and pan/tilt targets go to the robot I/O driver. Coordinates on the StarVLA side follow the export in `prepare_g1_kimbap.py`.

## Native SONIC tokens

The native policy learns the same 64-D latent sent to SONIC during recording,
plus recorded Revo2 (6+6) and pan/tilt (2) targets. Missing auxiliary commands
are filled with the measured position from the same frame. The prepared split
checks the token validity and controller identity against the original export.
The native decoder uses its own real-time robot state and receives a token per
tick through SONIC ZMQ v4. The policy state stays at 43 measured axes.

Prepare a separate copy and use the native training config.

```bash
D=examples/realRobots/G1_microwave_kimbap
python "$D/prepare_g1_kimbap.py" --src "$LEROBOT_ORIGINAL" \
  --dst /mnt/DATA3/yyg/data/g1-microwave-kimbap-sonic-tokens --sonic-tokens
bash "$D/train_files/run_g1_kimbap.sh" \
  "$D/train_files/starvla_cosmos3edge_policy_video_past4_g1_kimbap_sonic_tokens.yaml"
```

Use `model_decoder.onnx` and `observation_config.yaml` from the recorded
[GEAR-SONIC revision](https://huggingface.co/nvidia/GEAR-SONIC/tree/cc80d505b7e055fd6ae26426ae8bfa0a74c26011).
The live bridge detects the native policy from server metadata. Pass
`--sonic-models "$SONIC_RECORDED"` and use SONIC's `zmq_manager` in streamed
motion mode. The bridge sends a stop command when its active native chunk
expires before a replacement arrives. The operator starts the controller
through the SONIC control interface.

To replay original latent actions around a validation turn in MuJoCo:

```bash
PYTHONPATH=. python "$D/deploy/predict_recording.py" --recorded-sonic \
  --dataset "$LEROBOT_ORIGINAL/val" --episode 2 --tick 1908 --output /tmp/sonic_turn.npz
python "$D/deploy/smoke_mujoco.py" --prediction /tmp/sonic_turn.npz \
  --scene "$SONIC_WBC/gear_sonic_deploy/g1/scene_29dof.xml" --sonic-models "$SONIC_RECORDED"
```

## Dual-head policy

Prepare a separate dataset with both `--root-rotation` and `--sonic-tokens` and
destination `/mnt/DATA3/yyg/data/g1-microwave-kimbap-dual-head`. Use
`starvla_cosmos3edge_policy_video_past4_chunk100_g1_kimbap_dual_head.yaml`.

The served 127-D chunk is ordered as 49 joint/reference dimensions followed by
78 native SONIC dimensions. Each head has its own 6+6 Revo2 and 2 pan/tilt
outputs. Run the bridge with `--action-head joint` or `--action-head sonic`.
The joint output uses the capture's `base_quat` in wxyz order from `robot_io.read()`.
The SONIC output uses the recorded decoder and its observation config.

## MuJoCo

Use NVIDIA's `gear_sonic_deploy/g1/scene_29dof.xml` and the matching [SONIC v1.1 ONNX pair](https://huggingface.co/nvidia/GEAR-SONIC/tree/main/sonic_v1_1). The rollout uses MuJoCo and ONNX Runtime. It takes a real Cosmos prediction from recorded camera and state input and runs the floating-base G1 with joint torques at 500 Hz and SONIC at 50 Hz. The bare G1 scene validates body control. Auxiliary targets are checked at the I/O boundary.

From the `starVLA_car` root, generate the input in the StarVLA environment and run the second command in an environment with `mujoco`, `onnxruntime`, `numpy` and `pillow`.

```bash
D=examples/realRobots/G1_microwave_kimbap
PYTHONPATH=. python "$D/deploy/predict_recording.py" \
  --checkpoint "$CKPT" --dataset "$LEROBOT_VAL" --output /tmp/kimbap_prediction.npz
python "$D/deploy/smoke_mujoco.py" --prediction /tmp/kimbap_prediction.npz \
  --scene "$SONIC_WBC/gear_sonic_deploy/g1/scene_29dof.xml" \
  --sonic-models "$SONIC_V11"
```

Set `CKPT` to a microwave model checkpoint and `LEROBOT_VAL` to the LeRobot validation split. The optional `--policy-host` and `--policy-port` send the recorded observation through an already running StarVLA policy server. `SONIC_V11` holds the two ONNX files.

## Robot I/O

Start the regular StarVLA WebSocket server with the microwave checkpoint. Configure the SONIC deploy binary to subscribe to the bridge's `pose` topic in ZMQ mode. Use the encoder, decoder, and observation config from the same SONIC release.

```bash
PYTHONPATH=. python "$D/deploy/run_sonic_bridge.py" \
  --policy-host "$POLICY_HOST" --policy-port 10093 \
  --sonic-bind tcp://127.0.0.1:5556 --robot-io robot_io:open_robot \
  --instruction "Pick up the Triangular Kimbap served in mini skillet from the table and put it into the microwave."
```

`robot_io:open_robot` is the site-specific context-manager factory. Its object implements two methods.

- `read()` returns `images`, `body_q`, `left_hand`, `right_hand`, and `pantilt`. `images` maps `front_view`, `left_wrist_view`, `right_wrist_view` to RGB uint8 arrays. Body feedback is in Unitree hardware order in radians. Hand feedback uses six normalized values per side. Pan/tilt follows the units and order of the original export.
- `write_auxiliary(left_hand, right_hand, pantilt)` sends those same device-level shapes and units to the installed Revo2 and pan/tilt drivers. The factory owns initialization and shutdown of those drivers.

Serve a history checkpoint with the default four past frames. Set `--past-frames 0` for a current-frame checkpoint. Keep camera and robot feedback reads fast enough for the 50 Hz loop. The bridge discards action frames that expired while Cosmos was computing.

## Deploy bundle

`make_bundle.sh <run_dir> <step> <out_dir>` assembles a self-contained folder for one checkpoint: the checkpoint with its config and normalization statistics, the Cosmos3-Edge base weights, this source tree, val episodes, and (with `SONIC_MODELS=<dir>`) the recorded SONIC models. The bundle's `README.md` (from `BUNDLE_README.md`) describes its interface; `serve_policy.sh` starts the server on the bundled weights and `verify_bundle.py` compares served chunks with the recorded ones of the bundled episodes.

```bash
SONIC_MODELS="$SONIC_RECORDED" PY=python bash "$D/deploy/make_bundle.sh" "$RUN_DIR" 15000 deploy_bundle_g1_kimbap_15k
```

A policy with separate heads (`framework.action_model.action_heads`) lists them in the server metadata; the bridge then asks for the `--action-head` alone, so the server samples one head per request.
