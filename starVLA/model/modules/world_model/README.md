# World Model Module (`starVLA/model/modules/world_model/`)

## Overview

The World Model module wraps **world model** backends used for action prediction.
Unlike VLM backends, these models focus on physical-world modeling during pretraining
(e.g., video prediction, spatial reasoning), providing stronger physical-prior understanding.

## Factory Function

```python
from starVLA.model.modules.world_model import get_world_model
wm = get_world_model(config)  # dispatches on framework.world_model.base_wm (or framework.qwenvl.base_vlm)
```

| `base_wm` contains | Wrapper |
|------|------|
| `cosmos-reason2` | `modules/vlm/CosmosReason2.py` → `_CosmosReason2_Interface` (Qwen3-VL architecture, VLM interface) |
| `cosmos3` | `Cosmos3Edge.py` → `_Cosmos3Edge_Interface` |
| `cosmos-predict2` | `CosmoPredict2.py` → `_CosmoPredict2_Interface` |
| `wan2` / `ti2v` | `Wan2.py` → `_Wan2_Interface` |

## Existing Implementations

| File | Class | Supported Models | Architecture |
|------|------|-----------|------|
| `CosmoPredict2.py` | `_CosmoPredict2_Interface` | nvidia/Cosmos-Predict2-2B | DiT + T5 text encoder + VAE; hidden states for an external action head |
| `Wan2.py` | `_Wan2_Interface` | Wan2.2 (T2V / TI2V) | DiT + UMT5 text encoder + VAE; hidden states for an external action head |
| `Cosmos3Edge.py` | `_Cosmos3Edge_Interface` | nvidia/Cosmos3-Edge | Mixture-of-Transformers (text + generation tower), hidden 2048; denoises the action tokens itself (see below) |
| `canvas.py` | `CanvasLayout`, `compose_canvas`, `split_canvas` | – | camera views → one canvas, frames → one clip (numpy / PIL only, also used in dataloader workers) |

Cosmos-Reason2 shares Qwen3-VL's `Qwen3VLForConditionalGeneration` / `Qwen3VLProcessor`, so it lives with the VLM
wrappers and keeps their interface (`forward`, `generate`, `build_qwenvl_inputs`).

## Cosmos3-Edge (`Cosmos3Edge.py` + `framework/WM4A/Cosmos3EdgePolicy.py`)

The policy is the backbone itself: the action chunk is a set of tokens inside the generation tower, denoised with
flow matching, as in the official Cosmos3 post-training recipes. There is no separate action head network.

### Components

| Part | What it is | Trained |
|------|------|------|
| Understanding (und) tower | causal LM over the text prompt (the instruction in the JSON caption format Cosmos3 was trained on, `prompt_format: json`), 1.68 B parameters | frozen (`train_und_tower: false`) |
| Generation (gen) tower | 28 layers, hidden 2048, 16 query / 8 KV heads of 128, MLP 9216 (relu²); full attention over the vision, state and action tokens, every gen token also attends to the text keys / values. 1.42 B parameters | yes (`train_gen_tower: true`) |
| VAE | AutoencoderKLWan (Wan2.2): 16x spatial, 4x temporal (a clip is packed as [first frame alone \| 4 frames \| 4 frames ...]), 48 channels; 2x2 patchify → one token per 32x32 pixels per latent frame | frozen |
| Action / state projections | `action_proj_in` (64 → 2048) and `action_proj_out` (2048 → 64): per-embodiment ("domain-aware") linears with 32 rows of their own weight and bias | the rows in use |

Camera views are tiled into one canvas before the VAE (`canvas.py`): `view_layout` `horizontal` | `grid` | `top_wide`,
each view resized to `image_size` with `view_fit` `stretch` (default) or `crop`.

### Token sequence

```
[ text prompt | past + observation latents (clean) | future latents (noisy) | state (clean) | action chunk (noisy) ]
  und tower     ------------------------------------- gen tower ----------------------------------------------
```

- **Vision**: `past_frames: N` (a multiple of 4, at `video_fps`) encodes [past | observation] as one clip; all its
  latents are clean conditioning frames (N = 4 → 2 latents). `predict_future_video: true` appends the latents of
  `future_frames` (a multiple of 4) future frames, noised with the actions' noise level; the video output head
  `proj_out` predicts their velocity.
- **State**: one clean token. Up to 64-D it is zero-padded to 64 and goes through `action_proj_in` row
  `state_domain_id` (default 31); a wider state goes through its own `state_encoder` (Linear state_dim → 2048).
  `state_dropout_prob > 0` adds a learned "state masked" token.
- **Actions**, one of three encodings (`framework.action_model`):

| Mode | Config | Tokens per control step | Encoder (noisy action → token) | Decoder (token → velocity) |
|------|------|------|------|------|
| native rows (default) | no `action_heads` | one per ≤64-D group, `ceil(action_dim / 64)` (14-D or 40-D → 1, 78-D → 2) | zero-pad the group to 64, `action_proj_in` row `action_domain_id - g` (64 → 2048) | `action_proj_out`, same row (2048 → 64), first group-width dims |
| MLP heads | `action_heads: {name: width}` | 1, any width | per head: Linear(w → 2048), SiLU, Linear(2048 → 2048) | per head: Linear(2048 → 2048), SiLU, Linear(2048 → w) |
| linear heads | `action_heads` + `head_layers: linear` | 1, any width | per head: Linear(w → 2048) | per head: Linear(2048 → w) |

  Rows 21-31 of the projections are unused by the released model (random init; the defaults are
  `action_domain_id: 30`, `state_domain_id: 31`). `action_domain_id` can also name a pretrained embodiment row
  (e.g. `droid_lerobot` = 8, `agibotworld` = 15), and `action_head_init: fresh` re-initialises the rows in use. New
  head encoders are scaled at init to the token size of a native row. With several heads a training sample
  denoises one head picked at random (the other heads' slices are neither read nor predicted), and
  `predict_action(action_head=name)` samples one head alone.
- Every state / action token gets `action_modality_embed`; the noise-level (time) embedding is added to the noisy
  tokens only (action chunk, future latents).
- **Positions** (3-axis mRoPE): text at 0 .. L-1 on all axes; the vision clip starts `temporal_modality_margin`
  after the text, its latents spaced in time by `video_fps`; the state / action tokens lie on the time axis at the
  control period (`fps`), starting at the observation latent, every action group repeating the same time steps.

### Training and inference

- Flow matching: x_σ = (1 − σ) x₀ + σ ε, target velocity ε − x₀, MSE; σ logit-normal, shifted towards high noise
  by `noise_shift`; the future latents share the sample's σ.
- Loss = `action_weight` · action loss + `video_loss_weight` · video loss. `action_loss_until_step: K` sets
  `action_weight` to 0 from trainer step K on (video only; the action tokens stay in the sequence).
- Inference: Euler steps from σ = 0.999 to 0 (`num_inference_timesteps`), each a full backbone pass;
  `return_future_video=True` also decodes the generated future frames. Memory savers: `weights_dtype: bfloat16`,
  `vae_encoder_only: true`, a per-prompt text K/V cache (`enable_text_kv_cache`, then `drop_text_tower`).
- Checkpoints hold the trainable weights only (`save_frozen_weights: false`); the frozen ones are re-read from
  `base_wm`.

## Usage in Framework Layer

The World Model is consumed by frameworks under `framework/WM4A/`:

```python
# WM4A/CosmoPredict2GR00T.py
from starVLA.model.modules.world_model import get_world_model

class CosmoPredict2_GR00T(baseframework):
    def __init__(self, config):
        self.backbone = get_world_model(config=self.config)
        # hidden states of the backbone -> flow-matching action head
```

## Architecture Overview

```
starVLA/model/
├── modules/
│   ├── vlm/                # VLM backends (Qwen2.5-VL, Qwen3-VL, Qwen3.5, Cosmos-Reason2, ...)
│   ├── world_model/        # World model backends (Cosmos-Predict2, Wan2.2, Cosmos3-Edge) + canvas.py
│   ├── action_model/       # Action heads (DiT, FAST, L1Regression, ...)
│   ├── dino_model/         # DINO spatial encoder
│   └── projector/          # QFormer and other projection modules
├── framework/
│   ├── base_framework.py   # Base class + build_framework() + auto-import
│   ├── share_tools.py      # Config merge utilities
│   ├── VLM4A/              # VLM-for-Action frameworks (QwenGR00T, QwenOFT, QwenPI, ...)
│   └── WM4A/               # World-Model-for-Action frameworks
│       ├── CosmoPredict2GR00T.py / CosmoPredict2OFT.py / CosmoPredict2PI.py   # Cosmos-Predict2 + action head
│       ├── WanGR00T.py / WanOFT.py / WanPI.py                                 # Wan2.2 + action head
│       ├── Cosmos3EdgePolicy.py   # Cosmos3-Edge, actions (and future video) denoised inside the backbone
│       └── VideoDiT.py            # future frames only: frozen Wan2.2 VAE + UMT5, DiT trained from scratch
└── tools.py                # Registry, normalization utilities
```
