# WM4A: World Model for Action

<a href="https://huggingface.co/collections/StarVLA/world-model-to-vla"><img src="https://img.shields.io/badge/HuggingFace-WM4A%20Checkpoints-orange?style=for-the-badge&logo=huggingface" alt="WM4A Checkpoints on HuggingFace"></a>

WM4A repurposes **pretrained video-generation world models** as visual encoders for
robot action prediction. Instead of using a Vision-Language Model (VLM) backbone,
WM4A feeds images through a **Diffusion Transformer (DiT)** — the same architecture
used for video prediction — and attaches a lightweight action head on top of its
intermediate representations.

## Motivation

Video prediction models learn rich spatiotemporal representations of physics,
object permanence, and dynamics. WM4A exploits these representations directly:

```
VLM approach:  Image → VLM encoder → language-aligned features → Action Head
WM4A approach: Image → Video DiT encoder → physics-aligned features → Action Head
```

## Supported Backbones

| Backbone | Params | Layers | Hidden Dim | Source |
|----------|--------|--------|------------|--------|
| **Cosmos-Predict2-2B** | 2B | 28 | 2048 | NVIDIA Cosmos |
| **Wan2.2-T2V** | 5B | 30 | 3072 | Alibaba Wan |
| **Cosmos3-Edge** | 3.4B (1.4B generation tower) | 28 | 2048 | NVIDIA Cosmos3 (see [Cosmos3EdgePolicy](#native-action-denoising-cosmos3edgepolicy)) |

## Architecture

```
Input: {images: [PIL], instruction: str, actions: [T, action_dim]}
  │
  ├─ Text Encoder (T5 / UMT5)
  │   instruction → [B, L_text, text_hidden]
  │
  ├─ VAE Encoder
  │   images → latents [B, 16, T_latent, H/8, W/8]
  │
  └─ DiT Transformer (frozen or fine-tuned)
      latents + text_embeds → hidden_states [B, N_tokens, hidden_dim]
      │
      └─ Action Head (one of three variants below)
          → predicted actions [B, chunk_len, action_dim]
```

## Action Head Variants

Each backbone can be paired with three action head types:

| Variant | Action Head | What it uses | Speed | Frameworks |
|---------|------------|--------------|-------|------------|
| **OFT** | MLP regression | Last layer only | Fastest | `CosmoPredict2OFT`, `WanOFT` |
| **GR00T** | Flow-matching diffusion (single-layer) | Last layer only | Medium | `CosmoPredict2GR00T`, `WanGR00T` |
| **PI** | Layer-wise cross-attention DiT | All transformer layers | Slowest | `CosmoPredict2PI`, `WanPI` |

This gives **6 framework combinations**. Cosmos3-Edge is used differently, without an action head
([Cosmos3EdgePolicy](#native-action-denoising-cosmos3edgepolicy)), and `VideoDiT` predicts future frames only
([VideoDiT](#future-frames-only-videodit)).

## Quick Start: Inspect the Data Flow

Run the built-in demo to see the full forward pass (training + inference):

```bash
python starVLA/model/framework/WM4A/CosmoPredict2GR00T.py
```

This script:
1. Loads a config and instantiates the `CosmoPredict2_GR00T` model
2. Creates a synthetic batch with multi-view images and random actions
3. Runs the **training forward** and prints the action loss
4. Runs the **inference forward** and prints the predicted actions

> **Note:** You need the Cosmos-Predict2-2B weights downloaded locally.
> Set the path in the script or download via:
> ```bash
> huggingface-cli download nvidia/Cosmos-Predict2-2B-Video2World \
>     --local-dir ./playground/Pretrained_models/nvidia/Cosmos-Predict2-2B-Video2World
> ```

## Training

### Recommended: LIBERO with CosmoPredict2OFT

The simplest way to train a WM4A model is with the OFT (MLP) action head on
the LIBERO benchmark:

```bash
# From the starVLA project root
bash examples/simBenchmarks/LIBERO/train_files/run_libero_train.sh
```

Before running, edit the script to set your local paths:

```bash
Framework_name=CosmoPredict2OFT          # or CosmoPredict2GR00T, WanOFT, etc.
base_wm=nvidia/Cosmos-Predict2-2B-Video2World>  # still needed for tokenizer/processor
config_yaml=./examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml
libero_data_root=<path_to_LIBERO_dataset>
data_mix=libero_all                       # or libero_goal
```

Key training arguments:

| Argument | Description | Recommended |
|----------|-------------|-------------|
| `--framework.name` | Framework class name | `CosmoPredict2OFT` |
| `--framework.action_model.future_action_window_size` | Action prediction horizon | 7 |
| `--datasets.vla_data.per_device_batch_size` | Per-GPU batch size | 16 (OFT) / 8 (GR00T) |
| `--trainer.max_train_steps` | Total training steps | 80000 |
| `--trainer.save_interval` | Checkpoint save frequency | 10000 |

### Switching Backbones

To use Wan instead of Cosmos, simply change the framework name:

```bash
Framework_name=WanOFT       # or WanGR00T, WanPI
```

The config YAML remains the same — the framework class handles backbone loading
automatically based on its registered name.

### Native Action Denoising: Cosmos3EdgePolicy

`Cosmos3EdgePolicy` has no action head network. Cosmos3-Edge already carries per-embodiment
action projections, so the action chunk is a set of tokens inside the generation
tower and is denoised with flow matching by the backbone itself:

```
[ text prompt | past + observation latents (clean) | future latents (noisy) | state (clean) | action chunk (noisy) ]
  und tower     ------------------------------------- gen tower ----------------------------------------------
```

(the past and future latents only with `past_frames` / `predict_future_video`, below). The full structure, token
by token, is in [`starVLA/model/modules/world_model/README.md`](../starVLA/model/modules/world_model/README.md).

- Camera views are tiled into one canvas (`view_layout` `horizontal` | `grid` | `top_wide`, `view_fit` `stretch` |
  `crop`) and encoded by the Wan2.2 VAE (one token per 32x32 pixels per latent frame).
- State: one clean token, through the state row of `action_proj_in` (zero-padded to 64-D), or through its own
  linear `state_encoder` when the state is wider than 64-D.
- Actions, three encodings:
  - default: the backbone's own rows, `action_proj_in` (64 → 2048) / `action_proj_out` (2048 → 64), the action
    zero-padded to 64-D; wider actions are split into ≤64-D groups, one token per group and control step.
    `action_domain_id` picks the row (30 = unused by the release; a name such as `droid_lerobot` starts from that
    embodiment's row).
  - `action_model.action_heads: {name: width}`: one token per control step of any width, a two-layer MLP
    encoder / decoder per head; with several heads each sample trains one head at random and
    `predict_action(action_head=name)` samples one.
  - `action_heads` + `action_model.head_layers: linear`: the same with one Linear each way.
- The generation tower is fine-tuned; the text tower and the VAE stay frozen. Checkpoints hold
  the trained weights only and re-read the rest from `framework.world_model.base_wm`.
- Every denoising step is a full backbone pass (`framework.action_model.num_inference_timesteps`).
- `framework.world_model.predict_future_video: true` also denoises a short future clip next to the action
  chunk (a data config with future video frames, `datasets.vla_data.emit_frame_meta: true`);
  `predict_action(..., return_future_video=True)` returns the generated frames, and every `eval_interval`
  the trainer writes recorded vs generated future frames of fixed examples to `<run dir>/samples/`.
- `framework.world_model.past_frames: N` adds history: the N frames before the observation (a multiple of 4, at
  `video_fps`) are encoded with it as one clip and stay clean conditioning frames. At inference the examples
  carry those frames too, camera-major with `frame_offsets` (e.g. `[-48, -36, -24, -12, 0]` per camera).
- `framework.action_model.action_loss_until_step: K` (with `predict_future_video`) trains actions and video together
  for the first K steps and the future video only afterwards (action loss weight 0).
- Needs a `Cosmos3OmniTransformer` that can build the Edge variant: diffusers >= 0.40, or the
  vendored copy in `modules/world_model/_vendor/` on older installs (picked automatically).

```bash
huggingface-cli download nvidia/Cosmos3-Edge --include "transformer/*" "vae/*" "text_tokenizer/*" \
    --local-dir ./playground/Pretrained_models/nvidia/Cosmos3-Edge
PYTHONPATH=. python tests/test_cosmos3_edge.py   # batched forward vs the diffusers forward (CPU, tiny random model)
```

Example configs: `examples/realRobots/G1_microwave_kimbap/train_files/starvla_cosmos3edge_policy_g1_kimbap_3cam_joint.yaml`
(actions only), `starvla_cosmos3edge_policy_video_g1_kimbap_3cam_joint.yaml` (actions + future video) and
`starvla_cosmos3edge_policy_video_past4_g1_kimbap_3cam_joint.yaml` (history + actions + future video);
`examples/simBenchmarks/HumanoidArena/train_files/starvla_cosmos3edge_policy_video_past4_chunk100_humanoidarena_8tasks_sonic.yaml`
(MLP head) and `..._sonic_linear.yaml` (native row); `examples/simBenchmarks/RMBench/train_files/starvla_cosmos3edge_policy_video_past4_chunk16_rmbench9_act10k_video40k.yaml`
(actions + video for 10k steps, then video only); `examples/realRobots/UnitreeG1_WholeBody/train_files/starvla_cosmos3edge_policy_smplx30_scaled_ego_past4_future4_chunk50.yaml`
(SMPL-X whole body: linear heads and a linear state encoder for the 150-D action / state).

### Future Frames Only: VideoDiT

`VideoDiT` predicts future camera frames from the frames up to now and the instruction, without actions: the
Wan2.2 VAE (frozen) encodes the clip, a UMT5 encoder (frozen, cached per instruction) encodes the instruction, and a
DiT trained from scratch (self-attention over the video tokens, cross-attention to the text, the noise level per
token through adaLN: 0 for the conditioning latents, σ for the future ones) denoises the future latents with flow
matching. Checkpoints hold the DiT only. Example:
`examples/simBenchmarks/HumanoidArena/train_files/starvla_videodit_umt5_past12x4_future12x4_humanoidarena_8tasks_sonic.yaml`.

## Code Structure

```
starVLA/model/
├── framework/
│   └── WM4A/
│       ├── CosmoPredict2GR00T.py   # Cosmos + flow-matching head
│       ├── CosmoPredict2OFT.py     # Cosmos + MLP head
│       ├── CosmoPredict2PI.py      # Cosmos + layer-wise cross-DiT head
│       ├── WanGR00T.py             # Wan + flow-matching head
│       ├── WanOFT.py               # Wan + MLP head
│       ├── WanPI.py                # Wan + layer-wise cross-DiT head
│       ├── Cosmos3EdgePolicy.py    # Cosmos3-Edge, actions (and future video) denoised inside the backbone
│       └── VideoDiT.py             # future frames only: frozen VAE + UMT5, DiT trained from scratch
└── modules/
    ├── world_model/
    │   ├── CosmoPredict2.py        # Cosmos backbone wrapper (VAE + T5 + DiT)
    │   ├── Wan2.py                 # Wan2.2 backbone wrapper (VAE + UMT5 + DiT)
    │   ├── Cosmos3Edge.py          # Cosmos3-Edge wrapper (Wan2.2 VAE + und/gen transformer, batched forward)
    │   └── canvas.py               # camera views -> one canvas, frames -> one clip
    └── action_model/
        ├── MLP_ActionHeader.py             # OFT action head
        ├── flow_matching_head/             # GR00T action head (single-layer FM)
        └── LayerwiseFM_ActionHeader.py     # PI action head (layer-wise FM)
```

## Key Implementation Details

- **Precision**: DiT forward runs in `bfloat16` for speed; action head runs in
  `float32` for numerical stability.
- **Feature extraction**: Uses PyTorch hooks on selected DiT blocks to capture
  intermediate hidden states without modifying the backbone code.
- **Timestep trick**: Sets `timestep=0` during feature extraction — this extracts
  representations at the near-clean noise level rather than denoising.
- **Shape reshaping**: DiT outputs `[B, C, T, H, W]` video tensors, which are
  reshaped to `[B, T*H*W, C]` token sequences for the action head.
- **Framework registry**: All WM4A classes register themselves via
  `@FRAMEWORK_REGISTRY.register("FrameworkName")` and are auto-discovered at
  import time — no manual imports needed.
