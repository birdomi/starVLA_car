# G1 microwave-kimbap deploy bundle: @TITLE@

starVLA policy for the Unitree G1 microwave-kimbap tasks: 3 cameras (head, left wrist, right wrist) with 4 past frames
each + 43-D measured state + instruction -> a 100-tick action chunk at 50 Hz (2.0 s).

@MODEL_BLOCK@

## Contents

| Path | What it is |
|---|---|
| `serve_policy.sh` | Starts the policy server (starVLA websocket protocol, msgpack-numpy) on the bundled checkpoint and base weights. |
| `verify_bundle.py` | Offline check on `sample/val` (no robot): queries the checkpoint the way the bridge does and compares each chunk with the recorded one; its output on the build machine is `VERIFY.txt`, if present. |
| `model/` | `config.yaml` (the run's config, read at load), `config.full.yaml`, `dataset_statistics.json` (TRAIN normalization, required), `checkpoints/*.pt` (the trained part of the backbone and the action heads). |
| `base_model/Cosmos3-Edge/` | Released NVIDIA Cosmos3-Edge weights: the frozen text tower, the VAE and the tokenizer come from here. |
| `starVLA_src/` | starVLA source as trained, with `deployment/` (server) and `examples/realRobots/G1_microwave_kimbap/` (data registry, `deploy/` bridge). |
| `sonic/` | SONIC ONNX models and `observation_config.yaml` of the revision the data was recorded with (present if they were given at build time; otherwise see `starVLA_src/examples/realRobots/G1_microwave_kimbap/deploy/README.md`). |
| `stats/` | `modality.json` (where each state / action group sits in the recorded columns), `tasks.json` (the instructions the model was trained on), `pose_only.json` (rows the val sample leaves out). |
| `sample/val/` | Val episodes in the training layout: `data/`, `videos/` (the 3 model cameras), `meta/`. |
| `train_samples/` | The training run's own validation at this step: recorded vs generated future frames of 4 fixed val samples (`.png`) and their metrics (`.json`). |
| `environment/` | `pip_freeze.txt` and versions of the training environment. |
| `MANIFEST.txt` | Source commit, uncommitted files, sha256 of the checkpoint and configs. |

## Setup

```bash
pip install -r starVLA_src/requirements.txt       # torch / diffusers as in environment/pip_freeze.txt
python verify_bundle.py                           # chunk errors on the samples + latency (add --use-bf16 to match a bf16 server)
./serve_policy.sh --port 10093                    # add --use_bf16 for bfloat16 inference
```

The source carries its own copy of the Cosmos3 transformer for diffusers versions before 0.40, so the diffusers
version of `environment/pip_freeze.txt` is enough.

## Interface

Request (`deployment/model_server/tools/websocket_policy_client.py`):

```python
client = WebsocketClientPolicy(host, 10093)
response = client.predict_action({"examples": [example], "action_head": "sonic"})   # or "joint"; leave out for both
actions = response["data"]["actions"][0]          # (100, 127), denormalised; ticks t+1 .. t+100 of the capture tick t
```

`example` (built by `sonic_bridge.ObservationHistory.example`):

- `image`: 15 RGB uint8 arrays of 256 x 256, camera-major: head at t-48, -36, -24, -12, 0 ticks, then the left wrist,
  then the right wrist. Before 48 ticks have passed, the first frame of the episode fills the missing ones.
- `frame_offsets`: `[-48, -36, -24, -12, 0] * 3`.
- `state_raw`: 43 measured values: body joints 29 (rad, Unitree hardware order), left hand 6, right hand 6 (0..1),
  pan / tilt 2 (rad).
- `lang`: one of `stats/tasks.json`, word for word.

Action columns:

| Columns | Head | Content |
|---|---|---|
| 0:29 | joint | body joint reference (rad, Unitree hardware order; trained on the measured joints) |
| 29:35, 35:41 | joint | left / right hand commands (0..1) |
| 41:43 | joint | pan / tilt (rad; trained on the measured angles) |
| 43:49 | joint | root rotation, first two matrix columns, relative to the heading at the capture tick |
| 49:113 | sonic | SONIC motion token (64 values on a 1/16 grid), one per tick |
| 113:119, 119:125 | sonic | left / right hand commands (0..1; the same recorded commands as the joint head's) |
| 125:127 | sonic | pan / tilt command (rad) |

Each head is sampled on its own: `"action_head": "joint"` or `"sonic"` returns that head's columns and NaN in the
others. Without `action_head` the server samples both (twice the batch); the two samples are independent of each
other, so they are two predictions of the motion, not one motion in two forms.

## Robot

`starVLA_src/examples/realRobots/G1_microwave_kimbap/deploy/README.md` describes the bridge (`run_sonic_bridge.py`),
its `robot_io` contract and the SONIC side. From `starVLA_src`:

```bash
D=examples/realRobots/G1_microwave_kimbap
PYTHONPATH=. python "$D/deploy/run_sonic_bridge.py" --policy-host "$POLICY_HOST" --policy-port 10093 \
  --robot-io robot_io:open_robot --action-head sonic --sonic-models ../sonic \
  --instruction "Pick up the Triangular Kimbap served in mini skillet from the table and put it into the microwave."
```

`--action-head joint` sends the joint reference (SONIC encodes it itself) and needs `base_quat` from `robot_io.read()`.

## Validation

`train_samples/` and `VERIFY.txt` are offline: single chunks against recorded ones. Closed-loop behaviour on the robot
and in simulation is unverified for this checkpoint.
