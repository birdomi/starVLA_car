# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
"""
Cosmos3-Edge World Model Interface.

Wraps NVIDIA Cosmos3-Edge (4B omnimodal Mixture-of-Transformers world model) as a
world-model backend for starVLA action prediction frameworks.

Architecture (diffusers ``Cosmos3OmniTransformer``, 28 layers, hidden 2048):
  - Understanding ("und") tower: causal LM over the text prompt tokens.
  - Generation ("gen") tower: full attention over VAE vision tokens and action
    tokens; every gen token also attends to all und keys/values.
  - AutoencoderKLWan (Wan2.2 VAE, 16x spatial, 48 latent channels) + 2x2 patchify
    -> one gen token per 32x32 pixels.
  - Native action I/O: ``action_proj_in`` / ``action_proj_out`` are per-embodiment
    ("domain-aware") linears over a 64-D zero-padded action vector.

Wider actions (e.g. 78-D) are split into consecutive groups of at most 64 dims; each
group gets its own token per time step and its own row of the action projections.
With ``framework.action_model.action_heads`` the action is one token per time step
instead, of any width: every head has its own MLP encoder and MLP decoder for its slice, and
a sample's tokens carry one head only (picked at random in training), so that each head can
be denoised on its own at inference.

What this wrapper adds on top of diffusers:
  - A *batched* forward. The diffusers transformer packs exactly one sample per
    call; here text is right-padded and masked so a whole batch runs at once.
    ``tests/test_cosmos3_edge.py`` checks it against the diffusers forward.
  - Sequence building for the action-policy layout used by the official
    Cosmos3 post-training recipes::

        [ text prompt | observation latent frame (clean) | state (clean) | action chunk (noisy) ]

  - Master weights are kept in float32 (compute runs under bf16 autocast), which
    is what makes fine-tuning with small learning rates work.

Key difference from the Cosmos-Predict2 / Wan wrappers:
  - There is no separate text encoder: the und tower consumes token ids directly.
  - Multiple camera views are concatenated into one canvas ("concat_view"), not
    treated as video frames.
  - No external action head: the backbone denoises the action tokens itself
    (see ``framework/WM4A/Cosmos3EdgePolicy.py``).
"""

import json
import math
from copy import deepcopy
from itertools import accumulate
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from starVLA.model.modules.world_model.canvas import CanvasLayout, compose_canvas
from starVLA.model.modules.world_model.cosmos3_side import Cosmos3SideChannel
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)


# Embodiment name -> row of the domain-aware action projections. Mirrors
# diffusers.pipelines.cosmos.pipeline_cosmos3_omni._EMBODIMENT_TO_DOMAIN_ID.
COSMOS3_EMBODIMENT_TO_DOMAIN_ID = {
    "no_action": 0,
    "av": 1,
    "camera_pose": 2,
    "hand_pose": 3,
    "pusht": 4,
    "libero": 5,
    "umi": 6,
    "bridge_orig_lerobot": 7,
    "droid_lerobot": 8,
    "robomind-franka": 8,
    "galbot": 9,
    "robomind-franka-dual": 12,
    "robomind-ur": 13,
    "agibotworld": 15,
    "agibot_gear_gripper": 15,
    "agibot_gear_gripper_ext": 15,
    "fractal": 20,
}

# Viewpoint -> framing sentence of the structured action caption the model was trained on.
COSMOS3_VIEWPOINT_TEMPLATES = {
    "ego_view": "This video is captured from a first-person perspective looking at the scene.",
    "third_person_view": "This video is captured from a third-person perspective looking towards the agent from the front.",
    "wrist_view": "This video is captured from a wrist-mounted camera.",
    "concat_view": "This video contains concatenated views from multiple camera perspectives.",
}

# Parameter-name fragments that belong to the generation tower (everything else in
# the transformer is the understanding tower: text embeddings + causal LM weights).
_GEN_TOWER_KEYS = (
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
    "norm_added_q",
    "norm_added_k",
    "k_norm_und_for_gen",
    "moe_gen",
    "proj_in",
    "proj_out",
    "time_embedder",
    "action_proj_in",
    "action_proj_out",
    "action_modality_embed",
)


def is_gen_tower_param(name: str) -> bool:
    """True if a ``Cosmos3OmniTransformer`` parameter name belongs to the generation tower."""
    return any(key in name for key in _GEN_TOWER_KEYS)


def _keep_non_linear_params_fp32(transformer: nn.Module) -> None:
    """After a bf16 load, put every parameter back in fp32 except nn.Linear weights / biases and the text embedding.

    Under bf16 autocast those two are rounded to bf16 before use anyway (the text embedding's output is cast to the
    sequence dtype), so storing them in bf16 changes no output. Norms (computed in fp32 from their fp32 weight),
    DomainAwareLinear (embedding lookups, bias added in the output dtype) and plain parameters are not autocast and
    keep fp32. The base weights are stored in bf16, so this upcast is exact and trained values load in fp32."""
    embed = getattr(transformer, "embed_tokens", None)
    for module in transformer.modules():
        if isinstance(module, nn.Linear) or module is embed:
            continue
        for param in module.parameters(recurse=False):
            if param.dtype != torch.float32:
                param.data = param.data.float()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class Cosmos3BatchedAttnProcessor:
    """Batched replacement for diffusers' ``Cosmos3AttnProcessor``.

    Same math, but sequences carry a leading batch dimension:
      und_seq [B, Lu, D] (right-padded text), gen_seq [B, Lg, D].

    ``rotary_emb`` is ``(cos_und, sin_und, cos_gen, sin_gen, und_key_mask)`` with the
    cos/sin tensors shaped [B, L, 1, head_dim] and ``und_key_mask`` a bool [B, Lu]
    (True = real token) or None.

    Padding is on the right, so the causal und pathway needs no mask (a real token
    never sees a later pad); only the gen pathway masks the padded und keys.
    """

    def __call__(self, attn, und_seq, gen_seq, rotary_emb):
        cos_und, sin_und, cos_gen, sin_gen, und_key_mask = rotary_emb
        B, Lu, _ = und_seq.shape
        Lg = gen_seq.shape[1]
        H, Hkv, hd = attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim

        q_und = attn.to_q(und_seq).view(B, Lu, H, hd)
        k_und = attn.to_k(und_seq).view(B, Lu, Hkv, hd)
        v_und = attn.to_v(und_seq).view(B, Lu, Hkv, hd)
        q_gen = attn.add_q_proj(gen_seq).view(B, Lg, H, hd)
        k_gen = attn.add_k_proj(gen_seq).view(B, Lg, Hkv, hd)
        v_gen = attn.add_v_proj(gen_seq).view(B, Lg, Hkv, hd)

        q_und = attn.norm_q(q_und)
        k_und = attn.norm_k(k_und)
        k_und_for_gen = attn.k_norm_und_for_gen(k_und) if attn.k_norm_und_for_gen is not None else k_und
        q_gen = attn.norm_added_q(q_gen)
        k_gen = attn.norm_added_k(k_gen)

        cos_und, sin_und = cos_und.to(q_und.dtype), sin_und.to(q_und.dtype)
        cos_gen, sin_gen = cos_gen.to(q_gen.dtype), sin_gen.to(q_gen.dtype)
        q_und = q_und * cos_und + _rotate_half(q_und) * sin_und
        k_und = k_und * cos_und + _rotate_half(k_und) * sin_und
        k_und_for_gen = k_und_for_gen * cos_und + _rotate_half(k_und_for_gen) * sin_und
        q_gen = q_gen * cos_gen + _rotate_half(q_gen) * sin_gen
        k_gen = k_gen * cos_gen + _rotate_half(k_gen) * sin_gen

        # Causal pathway (understanding): text tokens self-attend causally.
        causal_out = F.scaled_dot_product_attention(
            q_und.transpose(1, 2),
            k_und.transpose(1, 2),
            v_und.transpose(1, 2),
            is_causal=True,
            enable_gqa=True,
        )
        causal_out = causal_out.transpose(1, 2).reshape(B, Lu, H * hd)

        # Full pathway (generation): gen tokens attend to all und + gen keys/values.
        all_k = torch.cat([k_und_for_gen, k_gen], dim=1).transpose(1, 2)
        all_v = torch.cat([v_und, v_gen], dim=1).transpose(1, 2)
        attn_mask = None
        if und_key_mask is not None:
            gen_keys = und_key_mask.new_ones(B, Lg)
            attn_mask = torch.cat([und_key_mask, gen_keys], dim=1)[:, None, None, :]
        full_out = F.scaled_dot_product_attention(
            q_gen.transpose(1, 2),
            all_k,
            all_v,
            attn_mask=attn_mask,
            enable_gqa=True,
        )
        full_out = full_out.transpose(1, 2).reshape(B, Lg, H * hd)

        return attn.to_out(causal_out), attn.to_add_out(full_out)


class _ActionQueryLayer(nn.Module):
    """One decoder layer for action queries: the generation half of a pretrained layer (a copy of its weights) as
    cross-attention. The queries are the attention's Q; its K / V are the given memory tokens only (no text, and
    the queries do not see each other)."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        attn = layer.self_attn
        self.heads, self.kv_heads, self.head_dim = attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim
        self.norm_in = deepcopy(layer.input_layernorm_moe_gen)
        self.q, self.k, self.v = deepcopy(attn.add_q_proj), deepcopy(attn.add_k_proj), deepcopy(attn.add_v_proj)
        self.norm_q, self.norm_k = deepcopy(attn.norm_added_q), deepcopy(attn.norm_added_k)
        self.out = deepcopy(attn.to_add_out)
        self.norm_mlp = deepcopy(layer.post_attention_layernorm_moe_gen)
        self.mlp = deepcopy(layer.mlp_moe_gen)

    def forward(self, queries, memory, cos_q, sin_q, cos_m, sin_m):
        """queries [B, Lq, D], memory [B, Lm, D]; cos / sin [B, L, 1, head_dim] of each. -> queries [B, Lq, D]."""
        B, Lq, _ = queries.shape
        Lm = memory.shape[1]
        q = self.norm_q(self.q(self.norm_in(queries)).view(B, Lq, self.heads, self.head_dim))
        m = self.norm_in(memory)
        k = self.norm_k(self.k(m).view(B, Lm, self.kv_heads, self.head_dim))
        v = self.v(m).view(B, Lm, self.kv_heads, self.head_dim)
        q = q * cos_q.to(q.dtype) + _rotate_half(q) * sin_q.to(q.dtype)
        k = k * cos_m.to(k.dtype) + _rotate_half(k) * sin_m.to(k.dtype)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), enable_gqa=True)
        queries = queries + self.out(out.transpose(1, 2).reshape(B, Lq, self.heads * self.head_dim))
        return queries + self.mlp(self.norm_mlp(queries))


class Cosmos3EdgeOutput:
    """Output of :class:`_Cosmos3Edge_Interface.forward`.

    Attributes:
        action_velocity: predicted flow-matching velocity of the noisy action
            chunk [B, T_action, action_dim].
        vision_hidden: final normed vision-token hidden states [B, N_vision, D].
        und_hidden: final normed text-token hidden states [B, L_text, D] (None when
            the text keys / values came from the cache).
        und_mask: bool [B, L_text], True at real (non-pad) text tokens.
    """

    def __init__(self, action_velocity, vision_hidden, und_hidden, und_mask, video_velocity=None, action_direct=None):
        # world_model.action_query_layers: the clean action chunk [B, T, action_dim] the action queries predict
        self.action_direct = action_direct
        self.action_velocity = action_velocity
        # Joint video + action ("policy mode"): flow-matching velocity of the noisy future latents, as patch tokens
        # [B, n_future * hp * wp, p * p * C] (None without future latents).
        self.video_velocity = video_velocity
        self.vision_hidden = vision_hidden
        self.und_hidden = und_hidden
        self.und_mask = und_mask


class _Cosmos3Edge_Interface(nn.Module):
    """
    World model wrapper for Cosmos3-Edge (diffusers-based).

    ``build_inputs`` turns images + instructions into model inputs; ``forward``
    predicts the flow-matching velocity of a noisy action chunk.

    Config (``framework.world_model``):
      base_wm:                local path or HF id of ``nvidia/Cosmos3-Edge``
      image_size:             [H, W] each camera view is resized to (multiples of 32)
      view_layout:            "horizontal" | "grid" - how multiple views are tiled, each resized to image_size
                              "top_wide": the first view across the top of a canvas of ``canvas_size`` [H, W]
                              (multiples of 32), ``top_height`` rows high; the other views side by side below
                              it. image_size is not used then.
      view_fit:               "stretch" (default): a view is resized to its tile whatever its aspect ratio |
                              "crop": centre-cropped to the tile's aspect ratio first (no distortion)
      view_point:             "auto" | one of COSMOS3_VIEWPOINT_TEMPLATES
      prompt_format:          "json" (structured caption the model was trained on) | "plain"
      fps:                    control frequency of the action chunk (Hz); sets the
                              temporal positions of the action tokens
      train_und_tower:        fine-tune the understanding tower (default False)
      train_gen_tower:        fine-tune the generation tower (default True)
      gradient_checkpointing: trade compute for memory in the decoder stack
      action_domain_id:       embodiment row (int or name) of the action projections, or
                              one row per 64-D action group. Rows 21-31 are unused by the
                              released model, i.e. still at their random init; a name
                              such as "droid_lerobot" starts from that embodiment's
                              weights. With a single id and several groups, group g
                              uses row ``action_domain_id - g``.
      state_domain_id:        embodiment row (int or name) of the state projection
      action_head_init:       "keep" uses the rows as released | "fresh" re-initialises
                              them (what the official post-training recipes do)
      save_frozen_weights:    also store frozen backbone weights in checkpoints
      weights_dtype:          "float32" (default, training) | "bfloat16" (inference): store the
                              transformer's Linear layers and text embedding in bf16, the
                              tensors bf16 autocast computes with anyway, and keep norms,
                              action projections and embedding parameters in fp32. Same outputs
                              under autocast at about half the memory; not for training.
      vae_encoder_only:       drop the VAE decoder (0.55 B parameters) after loading; the policy
                              only encodes observations
      compile_vae_encoder:    torch.compile the VAE encoder (float32 as before) at the first encode in training
                              mode: 1.56 s -> 1.19 s for 64 clips of 9 x 256 x 768 on a B300, latents within
                              3e-4 (relative). The first steps wait for the compilation; never compiled at
                              inference. Default False.
      predict_future_video:   joint video + action denoising, as the base model's action "policy" mode:
                              future camera frames (a clip from the dataloader) are VAE-encoded, the
                              future latents are noised with the actions' sigma and denoised next to them
                              (the video output head ``proj_out`` is then trained). Default False.
      video_fps:              frame rate of that clip (Hz); sets the future latents' temporal positions
      past_frames:            history: this many frames per camera before the observation (a multiple of 4,
                              at video_fps) are encoded with it as one clip, [past | observation], whose latents
                              are all clean conditioning frames (the base model's video conditioning). The
                              state / action tokens and the future latents start at the observation. Default 0.
      train_video_head:       train ``proj_out`` (default: = predict_future_video); false keeps the
                              base weights, e.g. to run an action-only checkpoint in joint mode

    Inference helpers (see ``enable_text_kv_cache``): the generation tower reads the text only
    through each layer's text keys / values, which depend on the prompt alone. A cache of them
    per prompt skips the text pathway in every denoising step, and with every deployed prompt
    cached ``drop_text_tower`` frees the understanding tower (1.68 B parameters).

    Read from ``framework.action_model``: ``action_dim`` (sets the number of action
    groups), ``state_dropout_prob`` (> 0 adds a learned "state masked" embedding) and
    ``action_heads`` ({head name: width}, widths summing to ``action_dim``): one action token per
    step instead of one per group, and one head per sample: ``forward(action_head=...)`` names each
    sample's head, whose slice of the noisy action goes through its own ``action_encoders[name]``
    (Linear width -> hidden, SiLU, Linear hidden -> hidden) to become the tokens, and whose velocity
    slice is read from them by its own ``action_decoders[name]`` (Linear hidden -> hidden, SiLU,
    Linear hidden -> width). The other heads' slices of that sample are neither read nor predicted.
    The action rows of ``action_proj_in`` / ``action_proj_out`` are then unused. These layers are
    new (not in the released model). ``action_model.head_layers: linear`` makes each encoder / decoder a single
    Linear (width -> hidden, hidden -> width) instead of the two-layer MLP.
    A ``state_dim`` wider than one native token (> 64) gets its own ``state_encoder`` (one Linear state_dim ->
    hidden) in place of the state row of ``action_proj_in``.
    ``side_channel`` ({width, action_dim, state_dim}) widens the generation tower by ``width`` new channels that carry
    the last ``action_dim`` dims of the action and the last ``state_dim`` dims of the state (cosmos3_side.py); the
    rest of the action is the one ``action_heads`` head. The text tower stays frozen then (its keys / values are
    cached); with ``train_gen_tower: false`` only the side channel trains, with true the generation tower too.
    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        super().__init__()

        wm_cfg = config.framework.get("world_model", {})
        model_name = wm_cfg.get(
            "base_wm",
            config.framework.get("qwenvl", {}).get("base_vlm", "nvidia/Cosmos3-Edge"),
        )
        self.config = config

        from diffusers import AutoencoderKLWan
        from transformers import AutoTokenizer

        from ._vendor import cosmos3_transformer_cls

        # diffusers >= 0.40 has an Edge-capable Cosmos3OmniTransformer; older installs use the vendored v0.40.0 file
        Cosmos3OmniTransformer = cosmos3_transformer_cls()

        logger.info(f"Loading Cosmos3-Edge from {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, subfolder="text_tokenizer")
        # float32 master weights; the forward pass runs under bf16 autocast.
        weights_dtype = str(wm_cfg.get("weights_dtype", "float32"))
        if weights_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"world_model.weights_dtype must be 'float32' or 'bfloat16', got {weights_dtype!r}")
        self.transformer = Cosmos3OmniTransformer.from_pretrained(
            model_name, subfolder="transformer", torch_dtype=getattr(torch, weights_dtype)
        )
        if weights_dtype == "bfloat16":
            _keep_non_linear_params_fp32(self.transformer)
        # The Wan VAE was trained without AMP: keep it in float32 and outside autocast.
        self.vae = AutoencoderKLWan.from_pretrained(model_name, subfolder="vae", torch_dtype=torch.float32)
        if bool(wm_cfg.get("vae_encoder_only", False)):
            self.vae.decoder = None  # its conv count is cached at init; encode() never touches it
            self.vae.post_quant_conv = None

        tcfg = self.transformer.config
        if not tcfg.action_gen:
            raise ValueError(f"{model_name} has no action heads (action_gen=False).")

        # The LM head is only used for text generation by the Reasoner.
        self.transformer.lm_head = nn.Identity()

        for layer in self.transformer.layers:
            layer.self_attn.processor = Cosmos3BatchedAttnProcessor()

        self.vae.requires_grad_(False)
        self.vae.eval()
        self._compile_vae_encoder = bool(wm_cfg.get("compile_vae_encoder", False))
        self._vae_encoder_compiled = False
        self.register_buffer(
            "_latents_mean", torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "_latents_inv_std", (1.0 / torch.tensor(self.vae.config.latents_std)).view(1, -1, 1, 1, 1), persistent=False
        )
        self.vae_scale_factor_spatial = int(self.vae.config.scale_factor_spatial)
        self.vae_scale_factor_temporal = int(self.vae.config.scale_factor_temporal)
        self.patch_size = int(tcfg.latent_patch_size)
        self.max_action_dim = int(tcfg.action_dim)

        # ---- observation layout ----
        pixel_stride = self.vae_scale_factor_spatial * self.patch_size
        self.canvas_layout = CanvasLayout.from_config(wm_cfg, layout_key="view_layout", fit_key="view_fit")
        self.view_layout = self.canvas_layout.layout
        self.view_height, self.view_width = self.canvas_layout.view_height, self.canvas_layout.view_width
        if self.view_layout == "top_wide":
            canvas = (self.canvas_layout.canvas_height, self.canvas_layout.canvas_width)
            if any(s % pixel_stride for s in canvas):
                raise ValueError(f"world_model.canvas_size must be [H, W] with multiples of {pixel_stride}, got {canvas}")
        elif self.view_height % pixel_stride or self.view_width % pixel_stride:
            raise ValueError(
                f"world_model.image_size must be [H, W] with multiples of {pixel_stride}, "
                f"got {[self.view_height, self.view_width]}"
            )

        # ---- prompt ----
        self.prompt_format = wm_cfg.get("prompt_format", "json")
        if self.prompt_format not in ("json", "plain"):
            raise ValueError(f"world_model.prompt_format must be 'json' or 'plain', got {self.prompt_format!r}")
        self.view_point = wm_cfg.get("view_point", "auto")
        if self.view_point != "auto" and self.view_point not in COSMOS3_VIEWPOINT_TEMPLATES:
            raise ValueError(
                f"world_model.view_point must be 'auto' or one of {sorted(COSMOS3_VIEWPOINT_TEMPLATES)}, "
                f"got {self.view_point!r}"
            )
        self.fps = float(wm_cfg.get("fps", 20.0))
        # The "fps" of the JSON prompt (the video's frame rate in pretraining); default: fps, as the earlier runs.
        self.prompt_fps = float(wm_cfg.get("prompt_fps", None) or self.fps)
        # True: the state token sits at the observation (frame 0) and action i at frame i + 1, as cosmos-framework
        # packs a `use_state` sample (action_start_frame_offset 0). False (the earlier runs): both one step later.
        self.state_at_origin = bool(wm_cfg.get("state_at_origin", False))
        self._eos_token_id = self.tokenizer.eos_token_id
        self._start_of_generation_id = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self._prompt_cache = {}
        self._text_kv = None  # None: off; else {prompt token ids: (keys, values) [layers, L, kv heads, head_dim]}
        self.text_tower_dropped = False

        # ---- action / state projections ----
        am_cfg = config.framework.get("action_model", None) or {}
        # side_channel: the last side action / state dims go through the side channel, the rest as usual
        side_cfg = dict(am_cfg.get("side_channel", None) or {})
        side_action_dim, side_state_dim = int(side_cfg.get("action_dim", 0)), int(side_cfg.get("state_dim", 0))
        action_dim = int(am_cfg.get("action_dim", self.max_action_dim)) - side_action_dim
        self.action_group_dims = tuple(am_cfg.get("action_group_dims", ()))
        head_dims = dict(am_cfg.get("action_heads", None) or {})
        if head_dims and self.action_group_dims:
            raise ValueError("action_heads (one action token per step) and action_group_dims exclude each other")
        # world_model.action_extra_layers: N decoder layers past the last pretrained one (each a copy of it), for the
        # action tokens. The video velocity is still read after the pretrained depth (layer 28, unchanged); every token
        # goes on through the new layers (the action tokens keep attending to the video / state / text there) and the
        # action decoder reads the last one. The new layers' frozen text-tower halves are the base model's again at load.
        self.video_depth = len(self.transformer.layers)
        extra_layers = int(wm_cfg.get("action_extra_layers", 0) or 0)
        if extra_layers:
            if extra_layers < 0 or side_cfg:
                raise ValueError("action_extra_layers must be positive and excludes action_model.side_channel")
            last = self.transformer.layers[-1]
            self.transformer.layers.extend(deepcopy(last) for _ in range(extra_layers))
            self.transformer.register_to_config(num_hidden_layers=len(self.transformer.layers))
            logger.info(f"{extra_layers} action layers after the {self.video_depth} pretrained ones (copies of the "
                        f"last): video read at layer {self.video_depth}, actions at {len(self.transformer.layers)}")
        # world_model.action_query_layers: N cross-attention layers past the pretrained ones (each the generation half
        # of the last one, copied). The 28 layers denoise the video and the actions as without them (both velocities
        # read at layer 28); one learned query per action step then reads their video / state / action tokens of
        # layer 28 (the K / V of every query layer; no text) and the query decoder gives the clean action directly.
        self.action_query_layers, self.action_query_decoders = None, None
        query_layers = int(wm_cfg.get("action_query_layers", 0) or 0)
        if query_layers:
            if extra_layers or side_cfg or not head_dims or query_layers < 0:
                raise ValueError("action_query_layers needs action_model.action_heads and excludes action_extra_layers "
                                 "and action_model.side_channel")
            last = self.transformer.layers[-1]
            self.action_query_layers = nn.ModuleList(_ActionQueryLayer(last) for _ in range(query_layers))
            # one learned query per action step (they also differ by their rotary positions)
            self.action_query = nn.Parameter(torch.randn(int(am_cfg.action_horizon), int(tcfg.hidden_size)) * 0.02)
            self.action_query_norm = deepcopy(self.transformer.norm_moe_gen)
            logger.info(f"{query_layers} action query layers after the {self.video_depth} pretrained ones: the "
                        f"queries attend to the video / state / action tokens of layer {self.video_depth}")
        num_groups = 1 if head_dims else math.ceil(action_dim / self.max_action_dim)
        if self.action_group_dims:
            if sum(self.action_group_dims) != action_dim or any(
                not isinstance(width, int) or not 0 < width <= self.max_action_dim for width in self.action_group_dims
            ):
                raise ValueError(
                    f"action_group_dims must sum to {action_dim} with every width in [1, {self.max_action_dim}]"
                )
            num_groups = len(self.action_group_dims)
        self.state_domain_id = self._resolve_domain_id(wm_cfg.get("state_domain_id", 31))
        self.action_domain_ids = self._resolve_action_domain_ids(wm_cfg.get("action_domain_id", 30), num_groups)
        self.action_domain_id = self.action_domain_ids[0]
        if num_groups > 1:
            logger.info(
                f"{action_dim}-D actions -> {num_groups} tokens per step "
                f"(groups of <= {self.max_action_dim} dims, projection rows {self.action_domain_ids})"
            )
        action_head_init = wm_cfg.get("action_head_init", "keep")
        if action_head_init == "fresh":
            self._init_action_rows([*self.action_domain_ids, self.state_domain_id])
        elif action_head_init != "keep":
            raise ValueError(f"world_model.action_head_init must be 'keep' or 'fresh', got {action_head_init!r}")

        # One action token per step, one head per sample: the head's encoder turns its slice of the noisy action
        # into the tokens and its decoder reads the slice's velocity back from them. Replaces the per-group tokens /
        # projection rows for the actions (the state token keeps its row).
        self.action_encoders, self.action_decoders, self.action_head_slices = None, None, {}
        if head_dims:
            widths = list(head_dims.values())
            if any(not isinstance(width, int) or width <= 0 for width in widths) or sum(widths) != action_dim:
                raise ValueError(f"action_heads must list positive widths that sum to action_dim={action_dim}, got {head_dims}")
            hidden = int(tcfg.hidden_size)
            head_layers = str(am_cfg.get("head_layers", "mlp"))
            if head_layers not in ("mlp", "linear"):
                raise ValueError(f"action_model.head_layers must be 'mlp' or 'linear', got {head_layers!r}")

            def mlp(inputs: int, outputs: int) -> nn.Sequential:
                if head_layers == "linear":
                    layers = nn.Sequential(nn.Linear(inputs, outputs))
                else:
                    layers = nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))
                for layer in layers:
                    if isinstance(layer, nn.Linear):
                        nn.init.zeros_(layer.bias)  # zero biases, as the released projection rows
                return layers

            self.action_encoders = nn.ModuleDict({name: mlp(width, hidden) for name, width in head_dims.items()})
            self.action_decoders = nn.ModuleDict({name: mlp(hidden, width) for name, width in head_dims.items()})
            if self.action_query_layers is not None:
                self.action_query_decoders = nn.ModuleDict({name: mlp(hidden, width) for name, width in head_dims.items()})
            bounds = list(accumulate((0, *widths)))
            self.action_head_slices = {name: (bounds[i], bounds[i + 1]) for i, name in enumerate(head_dims)}
            self._scale_action_encoders()
            logger.info(f"{action_dim}-D actions -> 1 token per step, an encoder and a decoder per head {head_dims} "
                        f"({head_layers})")

        # action_model.state_heads ({head name: width}, the action_heads' names in their order, widths summing to
        # state_dim): the state vector holds one slice per head and a sample's state token is its own head's slice
        # (e.g. [SMPL-X | the benchmark's state] for heads [SMPL-X | reference pose]). A slice wider than one native
        # token goes through state_encoder (at most one such head), the others through the state row.
        self.state_head_widths = None
        state_dim = int(am_cfg.get("state_dim", 0) or 0) - side_state_dim
        state_heads = dict(am_cfg.get("state_heads", None) or {})
        if state_heads:
            wide = [width for width in state_heads.values() if width > self.max_action_dim]
            if list(state_heads) != list(head_dims) or sum(state_heads.values()) != state_dim or side_cfg or len(wide) > 1:
                raise ValueError("state_heads must name the action_heads in their order, sum to state_dim and have at "
                                 "most one slice wider than a native token (no side_channel)")
            self.state_head_widths = list(state_heads.values())
            state_dim = wide[0] if wide else 0
            logger.info(f"state per head {state_heads}: each sample's state token from its own head's slice")
        # A state wider than one native token: its own linear encoder (state_dim -> hidden) instead of the state row.
        self.state_encoder = None
        if am_cfg.get("use_state", True) and state_dim > self.max_action_dim:
            self.state_encoder = nn.Linear(state_dim, int(tcfg.hidden_size))
            nn.init.zeros_(self.state_encoder.bias)
            self._scale_to_native(self.state_encoder, state_dim)
            logger.info(f"{state_dim}-D state -> 1 token through a linear state encoder")

        # Learned replacement for the state token when state dropout masks it out (and
        # at inference without proprioception). Only created when it can be used.
        self.state_mask_embed = None
        if float(am_cfg.get("state_dropout_prob", 0.0)) > 0:
            self.state_mask_embed = nn.Parameter(torch.zeros(int(tcfg.hidden_size)))

        # ---- trainable parts ----
        train_und = bool(wm_cfg.get("train_und_tower", False))
        train_gen = bool(wm_cfg.get("train_gen_tower", True))
        for name, param in self.transformer.named_parameters():
            param.requires_grad = train_gen if is_gen_tower_param(name) else train_und
        if self.state_encoder is not None:
            self.state_encoder.requires_grad_(train_gen)
        if self.action_encoders is not None:
            self.action_encoders.requires_grad_(train_gen)
            self.action_decoders.requires_grad_(train_gen)
            self.transformer.action_proj_out.requires_grad_(False)  # not used: the decoders read the action tokens
        if self.action_query_layers is not None:
            self.action_query.requires_grad_(train_gen)
            for module in (self.action_query_layers, self.action_query_norm, self.action_query_decoders):
                module.requires_grad_(train_gen)
        # The video output head is only trained for joint video + action denoising.
        self.predict_future_video = bool(wm_cfg.get("predict_future_video", False))
        self.past_frames = int(wm_cfg.get("past_frames", 0))
        if self.past_frames < 0 or self.past_frames % self.vae_scale_factor_temporal:
            raise ValueError(
                f"world_model.past_frames must be a multiple of {self.vae_scale_factor_temporal} "
                f"(the VAE packs that many frames into one latent frame), got {self.past_frames}"
            )
        multi_frame = self.predict_future_video or self.past_frames > 0
        self.video_fps = float(wm_cfg.get("video_fps", self.fps)) if multi_frame else None
        # train_video_head: false keeps the base model's head (e.g. joint video inference with an action-only checkpoint).
        self.transformer.proj_out.requires_grad_(bool(wm_cfg.get("train_video_head", self.predict_future_video)) and train_gen)
        self.gradient_checkpointing = bool(wm_cfg.get("gradient_checkpointing", False))

        # Side channel: the generation tower widened by new blocks (cosmos3_side.py); the pretrained part trains with
        # train_gen_tower, the text tower never (its keys / values are cached)
        self.side = None
        if side_cfg:
            if train_und or len(head_dims) != 1 or side_action_dim <= 0:
                raise ValueError(
                    "action_model.side_channel needs the text tower frozen (world_model.train_und_tower: false), exactly "
                    "one action_heads head for the rest of the action, and side_channel.action_dim > 0"
                )
            self.side = Cosmos3SideChannel(self.transformer, int(side_cfg.get("width", 256)), side_action_dim, side_state_dim)
            self._text_kv = {}  # the frozen text tower: every prompt's keys / values are computed once, also in training
            logger.info(
                f"side channel: {self.side.width} channels next to the {tcfg.hidden_size} of the generation tower, "
                f"action {action_dim} (head) + {side_action_dim} (side), state {state_dim} + {side_state_dim}; "
                f"{sum(p.numel() for p in self.side.parameters()) / 1e6:.1f} M trainable parameters"
            )

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        return self

    def _resolve_domain_id(self, domain) -> int:
        num_domains = int(self.transformer.config.num_embodiment_domains)
        if isinstance(domain, str) and not domain.lstrip("-").isdigit():
            if domain not in COSMOS3_EMBODIMENT_TO_DOMAIN_ID:
                raise ValueError(
                    f"Unknown Cosmos3 embodiment {domain!r}; expected an int in [0, {num_domains}) "
                    f"or one of {sorted(COSMOS3_EMBODIMENT_TO_DOMAIN_ID)}."
                )
            return COSMOS3_EMBODIMENT_TO_DOMAIN_ID[domain]
        domain = int(domain)
        if not 0 <= domain < num_domains:
            raise ValueError(f"Cosmos3 domain id must be in [0, {num_domains}), got {domain}.")
        return domain

    def _resolve_action_domain_ids(self, domain, num_groups: int) -> List[int]:
        if isinstance(domain, (list, tuple)) or (hasattr(domain, "__len__") and not isinstance(domain, str)):
            ids = [self._resolve_domain_id(d) for d in domain]
            if len(ids) != num_groups:
                raise ValueError(
                    f"world_model.action_domain_id lists {len(ids)} rows but the action needs {num_groups} "
                    f"token groups (<= {self.max_action_dim} dims each)."
                )
        else:
            first = self._resolve_domain_id(domain)
            ids = [first - g for g in range(num_groups)]
            if ids[-1] < 0:
                raise ValueError(f"action_domain_id={first} leaves no room for {num_groups} action groups; list the rows.")
        if len(set(ids)) != len(ids) or self.state_domain_id in ids:
            raise ValueError(
                f"Action projection rows {ids} and the state row {self.state_domain_id} must all be different."
            )
        return ids

    def _action_groups(self, action_dim: int) -> List[Tuple[int, int, int]]:
        """(start, end, domain_id) of each <= 64-D slice of an ``action_dim`` action."""
        if self.action_group_dims:
            if sum(self.action_group_dims) != action_dim:
                raise ValueError(f"action_group_dims={self.action_group_dims} does not match a {action_dim}-D action")
            bounds = list(accumulate((0, *self.action_group_dims)))
        else:
            bounds = list(range(0, action_dim, self.max_action_dim)) + [action_dim]
        if len(bounds) - 1 > len(self.action_domain_ids):
            raise ValueError(
                f"A {action_dim}-D action needs {len(bounds) - 1} token groups but only "
                f"{len(self.action_domain_ids)} projection rows are configured "
                "(framework.action_model.action_dim sets the number of rows)."
            )
        return [(bounds[g], bounds[g + 1], self.action_domain_ids[g]) for g in range(len(bounds) - 1)]

    @torch.no_grad()
    def _scale_action_encoders(self):
        """Give a fresh action token the scale the backbone was trained with.

        The output layer of every encoder is scaled so that its encoding of a unit-variance action has the rms of a
        native projection row's token (0.6 in Cosmos3-Edge; the default init of the two-layer encoders gives 0.2).
        The action then keeps its weight next to the time embedding added to the token.
        """
        row = self.transformer.action_proj_in.fc.weight[self.action_domain_id].float()
        target = float(row.std()) * math.sqrt(self.max_action_dim)
        for encoder in self.action_encoders.values():
            tokens = encoder(torch.randn(4096, encoder[0].in_features))
            encoder[-1].weight.mul_(target / tokens.pow(2).mean().sqrt())

    @torch.no_grad()
    def _scale_to_native(self, layer: nn.Linear, inputs: int):
        """As _scale_action_encoders, for one Linear: a unit-variance input gives a native token's rms."""
        row = self.transformer.action_proj_in.fc.weight[self.action_domain_id].float()
        target = float(row.std()) * math.sqrt(self.max_action_dim)
        tokens = layer(torch.randn(4096, inputs))
        layer.weight.mul_(target / tokens.pow(2).mean().sqrt())

    @torch.no_grad()
    def _init_action_rows(self, domain_ids: Sequence[int]):
        """Re-initialise the action projection rows of ``domain_ids``.

        Same init as cosmos-framework's ``DomainAwareLinear``: truncated normal with
        std = 1/sqrt(fan_in) for the weights, zeros for the bias.
        """
        for proj in (self.transformer.action_proj_in, self.transformer.action_proj_out):
            std = 1.0 / math.sqrt(proj.input_size)
            for domain_id in set(domain_ids):
                nn.init.trunc_normal_(proj.fc.weight[domain_id], std=std, a=-3 * std, b=3 * std)
                proj.bias.weight[domain_id].zero_()

    # ------------------------------------------------------------------
    # Text
    # ------------------------------------------------------------------

    def build_prompt(self, instruction: str, num_frames: int, height: int, width: int, view_point: str) -> str:
        """Build the text prompt for one instruction.

        ``prompt_format == "json"`` reproduces the structured action caption used by
        the Cosmos3 action models (diffusers ``_build_action_json_prompt``).
        """
        desc = instruction.strip()
        if self.prompt_format == "plain":
            return desc
        if desc and not desc.endswith((".", "!", "?")):
            desc = f"{desc}."
        duration_seconds = num_frames / self.fps if self.fps > 0 else 0.0
        minutes, seconds = divmod(round(duration_seconds), 60)
        ratio = width / height if height > 0 else 1.0
        aspect_ratio = min(
            ("1,1", "4,3", "3,4", "16,9", "9,16"),
            key=lambda r: abs(int(r.split(",")[0]) / int(r.split(",")[1]) - ratio),
        )
        prompt = {
            "cinematography": {"framing": COSMOS3_VIEWPOINT_TEMPLATES[view_point]},
            "actions": [{"time": f"0:00-{minutes}:{seconds:02d}", "description": desc}],
            "duration": f"{int(duration_seconds)}s",
            "fps": float(self.prompt_fps),
            "resolution": {"H": int(height), "W": int(width)},
            "aspect_ratio": aspect_ratio,
        }
        return json.dumps(prompt)

    def _tokenize(self, text: str) -> List[int]:
        cached = self._prompt_cache.get(text)
        if cached is None:
            encoding = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                add_vision_id=False,
                return_dict=True,
            )
            cached = list(encoding["input_ids"]) + [self._eos_token_id, self._start_of_generation_id]
            if len(self._prompt_cache) < 4096:
                self._prompt_cache[text] = cached
        return cached

    def _encode_text(self, prompts: Sequence[str], device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenise prompts and right-pad. Returns (input_ids [B, Lu], mask [B, Lu] bool)."""
        ids = [self._tokenize(p) for p in prompts]
        max_len = max(len(x) for x in ids)
        input_ids = torch.zeros(len(ids), max_len, dtype=torch.long)
        mask = torch.zeros(len(ids), max_len, dtype=torch.bool)
        for i, x in enumerate(ids):
            input_ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
            mask[i, : len(x)] = True
        return input_ids.to(device), mask.to(device)

    # ------------------------------------------------------------------
    # Vision
    # ------------------------------------------------------------------

    def _compose_canvas(self, views) -> np.ndarray:
        """Fit each camera view to its tile and tile them into one uint8 canvas [H, W, 3]."""
        return compose_canvas(views, self.canvas_layout)

    @torch.no_grad()
    def _encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """uint8 canvases [B, T, H, W, 3] (T = 1 + a multiple of 4) -> normalised VAE latents
        [B, C, 1 + (T-1)/4, H/16, W/16], float32."""
        device = self._latents_mean.device
        if self._compile_vae_encoder and self.training and not self._vae_encoder_compiled:
            # the bound forward, not the module: the state dict keeps its keys
            self.vae.encoder.forward = torch.compile(self.vae.encoder.forward)
            self._vae_encoder_compiled = True
            logger.info("VAE encoder: torch.compile at the first call (and again for a new batch size)")
        video = video.to(device).permute(0, 4, 1, 2, 3).float().div_(127.5).sub_(1.0)  # [B, 3, T, H, W] in [-1, 1]
        with torch.autocast(device_type=device.type, enabled=False):
            raw_mu = self.vae.encode(video).latent_dist.mode()
            latents = (raw_mu - self._latents_mean) * self._latents_inv_std
        return latents.float()

    def _encode_images(self, images) -> torch.Tensor:
        """Encode a batch of multi-view observations to normalised VAE latents.

        Args:
            images: list (batch) of lists (views) of PIL images / uint8 arrays.

        Returns:
            latents [B, C, 1, H/16, W/16], float32.
        """
        canvases = [self._compose_canvas(sample) for sample in images]
        shapes = {c.shape for c in canvases}
        if len(shapes) != 1:
            raise ValueError(f"All samples in a batch must have the same number of views; got canvases {shapes}")
        return self._encode_video(torch.from_numpy(np.stack(canvases)).unsqueeze(1))  # [B, 1, H, W, 3] uint8

    def _encode_clips(self, images, future_images=None, past_images=None) -> torch.Tensor:
        """[past frames | current frame | future frames] per sample -> normalised VAE latents [B, C, 1 + (T-1)/4, h, w].

        Args:
            images: list (batch) of lists (views) of the current frame.
            future_images: list (batch) of lists (future time steps) of lists (views), or None.
            past_images: the same for the frames before the current one, oldest first, or None.
                The past and the future frame counts are each a multiple of the VAE's temporal factor (4), so the
                current frame closes a latent frame: latents [: 1 + past / 4] hold the past and the observation.
        """
        clips = []
        for b, now in enumerate(images):
            past = past_images[b] if past_images is not None else []
            future = future_images[b] if future_images is not None else []
            if len(past) % self.vae_scale_factor_temporal or len(future) % self.vae_scale_factor_temporal:
                raise ValueError(
                    f"{len(past)} past / {len(future)} future frames: each needs a multiple of {self.vae_scale_factor_temporal}"
                )
            frames = [self._compose_canvas(f) for f in past] + [self._compose_canvas(now)]
            frames += [self._compose_canvas(f) for f in future]
            clips.append(np.stack(frames))  # [T, H, W, 3]
        return self._encode_video(torch.from_numpy(np.stack(clips)))  # [B, T, H, W, 3] uint8

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Normalised latents [B, C, T, h, w] -> RGB uint8 frames [B, 1 + 4 (T-1), H, W, 3] (the tiled views)."""
        if getattr(self.vae, "decoder", None) is None:
            raise RuntimeError("the VAE decoder was dropped (vae_encoder_only)")
        with torch.autocast(device_type=latents.device.type, enabled=False):
            raw = latents.float() / self._latents_inv_std + self._latents_mean
            video = self.vae.decode(raw).sample  # [B, 3, T', H, W] in [-1, 1]
        return ((video.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 4, 1)

    def unpatchify(self, tokens: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        """Inverse of _patchify: [B, T*hp*wp, p*p*C] -> [B, C, T, hp*p, wp*p]."""
        p = self.patch_size
        T, hp, wp = grid
        B = tokens.shape[0]
        C = tokens.shape[-1] // (p * p)
        x = tokens.reshape(B, T, hp, wp, p, p, C)
        return torch.einsum("bthwpqc->bcthpwq", x).reshape(B, C, T, hp * p, wp * p)

    def _patchify(self, latents: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        """[B, C, T, H, W] -> tokens [B, T*hp*wp, p*p*C] in the transformer's (p, q, c) layout."""
        p = self.patch_size
        B, C, T, H, W = latents.shape
        if H % p or W % p:
            raise ValueError(f"Latent size {H}x{W} is not divisible by the patch size {p}.")
        hp, wp = H // p, W // p
        tokens = latents.reshape(B, C, T, hp, p, wp, p)
        tokens = torch.einsum("bcthpwq->bthwpqc", tokens).reshape(B, T * hp * wp, p * p * C)
        return tokens, (T, hp, wp)

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    def _position_ids(
        self,
        und_mask: torch.Tensor,
        grid: Tuple[int, int, int],
        num_state_tokens: int = 0,
        num_action_steps: int = 0,
        num_action_groups: int = 1,
        num_past_latents: int = 0,
    ) -> torch.Tensor:
        """3D mRoPE position ids [3, B, Lu + Nv + Ts + G*Ta] (float32) for the joint sequence.

        Mirrors the diffusers pipeline: text positions are 0..L-1 on all three axes;
        the vision frame sits ``temporal_modality_margin`` after the text; the state
        and action tokens share that temporal origin, are spaced by the control period
        expressed in latent-frame units, and are shifted by one frame (the token at
        index i leads to frame i + 1). Every action group repeats the same time steps.

        With history (``num_past_latents`` latent frames before the observation's) the vision clip still starts at
        the temporal origin, as a conditioning video does in the base model, and the state / action tokens start at
        the observation: the last clean latent frame.
        """
        tcfg = self.transformer.config
        device = und_mask.device
        B, Lu = und_mask.shape
        T, hp, wp = grid

        text_pos = torch.arange(Lu, device=device, dtype=torch.float32).expand(B, Lu)
        text_ids = text_pos.unsqueeze(0).expand(3, B, Lu)

        text_len = und_mask.sum(dim=1).to(torch.float32)  # [B]
        offset = text_len + float(tcfg.unified_3d_mrope_temporal_modality_margin)  # [B]

        if T == 1:
            vis_t = offset[:, None].expand(B, hp * wp)
        else:  # current frame + future latents (joint video + action): latent j at video frame 4 j, in seconds
            if not tcfg.enable_fps_modulation or not self.video_fps:
                raise NotImplementedError("multi-frame vision needs fps modulation and world_model.video_fps")
            base_tps = float(tcfg.base_fps) / self.vae_scale_factor_temporal
            tps = self.video_fps / self.vae_scale_factor_temporal
            lat = torch.arange(T, device=device, dtype=torch.float32).repeat_interleave(hp * wp)
            vis_t = lat[None, :] / tps * base_tps + offset[:, None]
        vis_h = torch.arange(hp, device=device, dtype=torch.float32).view(hp, 1).expand(hp, wp).reshape(1, -1)
        vis_w = torch.arange(wp, device=device, dtype=torch.float32).view(1, wp).expand(hp, wp).reshape(1, -1)
        if not tcfg.unified_3d_mrope_reset_spatial_ids:
            vis_h = vis_h + offset[:, None]
            vis_w = vis_w + offset[:, None]
        if T > 1:
            vis_h, vis_w = vis_h.repeat(1, T), vis_w.repeat(1, T)
        vis_ids = torch.stack([vis_t, vis_h.expand(B, -1), vis_w.expand(B, -1)], dim=0)

        segments = [text_ids, vis_ids]
        num_frames = num_state_tokens + num_action_steps
        if num_frames > 0:
            start = 0.0 if (self.state_at_origin and num_state_tokens) else 1.0  # start_frame_offset
            frame = torch.arange(num_frames, device=device, dtype=torch.float32) + start
            frame = torch.cat([frame[:num_state_tokens], frame[num_state_tokens:].repeat(num_action_groups)])
            if tcfg.enable_fps_modulation and num_frames > 1:
                base_tps = float(tcfg.base_fps) / self.vae_scale_factor_temporal
                act_t = frame[None, :] / self.fps * base_tps + offset[:, None]
            else:
                act_t = frame[None, :] + offset[:, None]
            if num_past_latents:  # the observation is latent frame `num_past_latents` of the clip
                act_t = act_t + num_past_latents / (self.video_fps / self.vae_scale_factor_temporal) * (
                    float(tcfg.base_fps) / self.vae_scale_factor_temporal
                )
            act_hw = torch.zeros_like(act_t)
            if not tcfg.unified_3d_mrope_reset_spatial_ids:
                act_hw = act_hw + offset[:, None]
            segments.append(torch.stack([act_t, act_hw, act_hw], dim=0))
        return torch.cat(segments, dim=2)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_inputs(
        self, images, instructions, num_action_frames: int = 16, future_images=None, past_images=None,
        clips=None, num_past_frames: int = 0, num_views: Optional[int] = None, **kwargs
    ):
        """Encode a batch of observations + instructions.

        Args:
            images: list (batch) of lists (camera views) of PIL images.
            instructions: list of task strings.
            num_action_frames: length of the action chunk that will be predicted;
                only used to fill the duration field of the JSON prompt.

            future_images / past_images: the frames after / before ``images`` per sample ([B][n][views], oldest
                first), see :meth:`_encode_clips`.
            clips: instead of the three image arguments (``images=None``), the canvases the dataloader composed
                (datasets.vla_data.clip_canvas): uint8 [B, T, H, W, 3] = [past | observation | future] of
                ``num_views`` tiled views, the first ``num_past_frames`` of them before the observation.

        Returns:
            dict for :meth:`forward`: ``input_ids`` [B, Lu], ``und_mask`` [B, Lu],
            ``vision_latents`` [B, C, 1 + past / 4, h, w] (the clean frames: past and observation), and
            ``future_latents`` [B, C, future / 4, h, w] with ``future_images``.
        """
        future_latents = None
        if clips is not None:
            if images is not None or future_images is not None or past_images is not None:
                raise ValueError("build_inputs takes `clips` or images, not both")
            expected = self.canvas_layout.size(int(num_views))
            num_future = clips.shape[1] - 1 - num_past_frames
            if len(clips) != len(instructions) or tuple(clips.shape[2:]) != (*expected, 3):
                raise ValueError(
                    f"clips {tuple(clips.shape)} for {len(instructions)} instructions: {num_views} views of "
                    f"the world_model canvas (image_size / view_layout / canvas_size) are {expected}"
                )
            temporal = self.vae_scale_factor_temporal
            if num_future < 0 or num_past_frames % temporal or num_future % temporal:
                raise ValueError(
                    f"{num_past_frames} past / {num_future} future frames: each needs a multiple of {temporal}"
                )
            clip = self._encode_video(clips)
            num_clean = 1 + num_past_frames // temporal
            vision_latents = clip[:, :, :num_clean]
            if num_future:
                future_latents = clip[:, :, num_clean:]
        elif future_images is not None or past_images is not None:
            # one VAE pass over [past | current | future] (causal: the latents up to the observation's do not see the future)
            clip = self._encode_clips(images, future_images, past_images)
            num_clean = 1 + (len(past_images[0]) // self.vae_scale_factor_temporal if past_images is not None else 0)
            vision_latents = clip[:, :, :num_clean]
            if future_images is not None:
                future_latents = clip[:, :, num_clean:]
        else:
            vision_latents = self._encode_images(images)
        device = vision_latents.device

        if clips is None:
            assert len(images) == len(instructions)
            num_views = len(images[0]) if isinstance(images[0], (list, tuple)) else 1
        view_point = self.view_point
        if view_point == "auto":
            view_point = "concat_view" if num_views > 1 else "third_person_view"
        height = vision_latents.shape[-2] * self.vae_scale_factor_spatial
        width = vision_latents.shape[-1] * self.vae_scale_factor_spatial
        prompts = [
            self.build_prompt(ins, num_frames=num_action_frames + 1, height=height, width=width, view_point=view_point)
            for ins in instructions
        ]
        input_ids, und_mask = self._encode_text(prompts, device)
        out = {"input_ids": input_ids, "und_mask": und_mask, "vision_latents": vision_latents}
        if future_latents is not None:
            out["future_latents"] = future_latents
        return out

    # ------------------------------------------------------------------
    # Text key / value cache (inference)
    # ------------------------------------------------------------------

    def enable_text_kv_cache(self, entries: Optional[dict] = None, device=None):
        """Cache every prompt's per-layer text keys / values (computed on first use, then reused by every later
        denoising step and call). ``entries`` (from :meth:`text_kv_cache`, e.g. loaded from disk) start the cache;
        they are moved to ``device`` (default: the model's)."""
        device = device or self._latents_mean.device
        self._text_kv = {tuple(key): (k.to(device), v.to(device)) for key, (k, v) in (entries or {}).items()}

    def text_kv_cache(self) -> dict:
        """CPU copies of the cache: {prompt token ids: (keys, values)}, each [layers, L, kv heads, head_dim]."""
        return {key: (k.cpu(), v.cpu()) for key, (k, v) in (self._text_kv or {}).items()}

    def drop_text_tower(self):
        """Free the understanding tower (text embedding, causal attention projections, text MLPs and norms).
        Afterwards only prompts in the text K/V cache can be used, and only for inference."""
        tr = self.transformer
        for layer in tr.layers:
            attn = layer.self_attn
            for name in ("to_q", "to_k", "to_v", "to_out", "norm_q", "norm_k", "k_norm_und_for_gen"):
                setattr(attn, name, None)
            layer.mlp = None
            layer.input_layernorm = None
            layer.post_attention_layernorm = None
        tr.embed_tokens = None
        tr.norm = None
        self.text_tower_dropped = True
        if self._text_kv is None:
            self._text_kv = {}

    def _compute_text_kv(self, ids: torch.Tensor, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """One prompt's text keys (normed for the generation pathway, rotated) and values per layer, each
        [layers, L, kv heads, head_dim]: the text half of :class:`Cosmos3BatchedAttnProcessor` and the decoder layer."""
        tr = self.transformer
        L = ids.shape[1]
        und_seq = tr.embed_tokens(ids).to(dtype)
        pos = torch.arange(L, device=ids.device, dtype=torch.float32).view(1, 1, L).expand(3, 1, L)
        cos, sin = tr.rotary_emb(position_ids=pos, device=ids.device, dtype=torch.float32)
        cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
        keys, values = [], []
        for i, layer in enumerate(tr.layers):
            attn = layer.self_attn
            H, Hkv, hd = attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim
            x = layer.input_layernorm(und_seq)
            q = attn.norm_q(attn.to_q(x).view(1, L, H, hd))
            k = attn.norm_k(attn.to_k(x).view(1, L, Hkv, hd))
            v = attn.to_v(x).view(1, L, Hkv, hd)
            k_gen = attn.k_norm_und_for_gen(k) if attn.k_norm_und_for_gen is not None else k
            c, s = cos.to(q.dtype), sin.to(q.dtype)
            keys.append((k_gen * c + _rotate_half(k_gen) * s)[0])
            values.append(v[0])
            if i == len(tr.layers) - 1:
                break  # the last layer's text output feeds nothing the generation tower reads
            q = q * c + _rotate_half(q) * s
            k = k * c + _rotate_half(k) * s
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True, enable_gqa=True
            )
            und_seq = und_seq + attn.to_out(out.transpose(1, 2).reshape(1, L, H * hd))
            und_seq = und_seq + layer.mlp(layer.post_attention_layernorm(und_seq))
        return torch.stack(keys), torch.stack(values)

    def _text_kv_for(self, input_ids: torch.Tensor, und_mask: torch.Tensor, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Text keys / values of the batch from the cache (missing prompts computed and added), right-padded to
        ``input_ids``' length like the text sequence: [layers, B, Lu, kv heads, head_dim] each."""
        rows = []
        for b, n in enumerate(und_mask.sum(dim=1).tolist()):
            key = tuple(input_ids[b, :n].tolist())
            entry = self._text_kv.get(key)
            if entry is None:
                if self.text_tower_dropped:
                    raise KeyError(
                        f"prompt not in the text K/V cache ({len(self._text_kv)} cached) and the text tower was "
                        "dropped: use one of the cached instructions"
                    )
                with torch.no_grad():  # the text tower is frozen whenever the cache is used
                    entry = self._compute_text_kv(input_ids[b : b + 1, :n], dtype)
                self._text_kv[key] = entry
            rows.append(entry)
        Lu = input_ids.shape[1]
        keys = torch.stack([F.pad(k, (0, 0, 0, 0, 0, Lu - k.shape[1])) for k, _ in rows], dim=1)
        values = torch.stack([F.pad(v, (0, 0, 0, 0, 0, Lu - v.shape[1])) for _, v in rows], dim=1)
        return keys.to(dtype), values.to(dtype)

    @staticmethod
    def _gen_layer(layer, gen_seq, text_k, text_v, cos_gen, sin_gen, key_mask):
        """One decoder layer for the generation tokens only, the text keys / values given: the generation half of
        :class:`Cosmos3BatchedAttnProcessor` and ``Cosmos3VLTextMoTDecoderLayer.forward``."""
        attn = layer.self_attn
        B, Lg, _ = gen_seq.shape
        H, Hkv, hd = attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim
        x = layer.input_layernorm_moe_gen(gen_seq)
        q = attn.norm_added_q(attn.add_q_proj(x).view(B, Lg, H, hd))
        k = attn.norm_added_k(attn.add_k_proj(x).view(B, Lg, Hkv, hd))
        v = attn.add_v_proj(x).view(B, Lg, Hkv, hd)
        c, s = cos_gen.to(q.dtype), sin_gen.to(q.dtype)
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s
        all_k = torch.cat([text_k.to(k.dtype), k], dim=1).transpose(1, 2)
        all_v = torch.cat([text_v.to(v.dtype), v], dim=1).transpose(1, 2)
        attn_mask = None
        if key_mask is not None:
            attn_mask = torch.cat([key_mask, key_mask.new_ones(B, Lg)], dim=1)[:, None, None, :]
        out = F.scaled_dot_product_attention(q.transpose(1, 2), all_k, all_v, attn_mask=attn_mask, enable_gqa=True)
        gen_seq = gen_seq + attn.to_add_out(out.transpose(1, 2).reshape(B, Lg, H * hd))
        return gen_seq + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(gen_seq))

    def _pad_to_action_dim(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] > self.max_action_dim:
            raise ValueError(
                f"Cosmos3 action tokens are {self.max_action_dim}-D; got a {x.shape[-1]}-D state vector "
                "(states wider than one token are not supported)."
            )
        return F.pad(x, (0, self.max_action_dim - x.shape[-1]))

    def forward(
        self,
        input_ids: torch.Tensor,
        und_mask: torch.Tensor,
        vision_latents: torch.Tensor,
        noisy_actions: torch.Tensor,
        sigma: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        state_mask: Optional[torch.Tensor] = None,
        noisy_future_latents: Optional[torch.Tensor] = None,
        action_head: Optional[torch.Tensor] = None,
    ) -> Cosmos3EdgeOutput:
        """Batched forward through the joint und/gen decoder stack.

        Args:
            input_ids, und_mask, vision_latents: from :meth:`build_inputs`.
            noisy_actions: [B, T, action_dim] noisy action chunk
                ``x_sigma = (1 - sigma) * x0 + sigma * noise``.
            sigma: [B] flow-matching noise level in [0, 1] of ``noisy_actions``.
            state: [B, state_dim] proprioception, fed as one clean token in front of
                the action chunk (optional).
            state_mask: bool [B]; True replaces that row's state token with the
                learned mask embedding (state dropout / no proprioception).
            noisy_future_latents: [B, C, n, h, w] noisy future video latents at the actions' ``sigma``
                (joint video + action denoising, ``predict_future_video``); they follow the clean
                current frame in the vision segment, carry the time embedding, and their velocity is
                returned as ``video_velocity``.

            action_head: long [B], with ``framework.action_model.action_heads`` only (and required then): the
                index of each sample's head, in the order of the config. Its slice of ``noisy_actions`` makes
                the sample's action tokens; only that slice of ``action_velocity`` is a prediction.

        Returns:
            :class:`Cosmos3EdgeOutput`. ``action_velocity`` approximates
            ``noise - x0`` on the first ``action_dim`` channels.
        """
        if self.side is not None:
            return self._forward_side(
                input_ids, und_mask, vision_latents, noisy_actions, sigma, state, state_mask, noisy_future_latents
            )
        tr = self.transformer
        B = input_ids.shape[0]
        device = input_ids.device
        # Text keys / values from the cache (inference only): the text pathway is skipped.
        use_text_kv = self._text_kv is not None and not (self.training and torch.is_grad_enabled())
        if self.text_tower_dropped and not use_text_kv:
            raise RuntimeError("the text tower was dropped: inference with the text K/V cache only")

        # ---- und sequence: text embeddings ----
        und_seq = None if use_text_kv else tr.embed_tokens(input_ids)

        time_dtype = next(tr.time_embedder.parameters()).dtype
        timesteps = sigma.reshape(B).float() * 1000.0 * tr.config.timestep_scale
        time_embeds = tr.time_embedder(tr.time_proj(timesteps).to(time_dtype))

        # ---- gen sequence: [vision (current frame | noisy future latents) | state | action] ----
        num_cond_vision = vision_latents.shape[2] * (vision_latents.shape[3] // self.patch_size) * (vision_latents.shape[4] // self.patch_size)
        num_past_latents = vision_latents.shape[2] - 1  # clean latent frames before the observation's (history)
        if noisy_future_latents is not None:
            vision_latents = torch.cat([vision_latents, noisy_future_latents.to(vision_latents.dtype)], dim=2)
        vision_tokens, grid = self._patchify(vision_latents)
        vision_in = tr.proj_in(vision_tokens.to(tr.proj_in.weight.dtype))
        if noisy_future_latents is not None:  # time embedding on the noisy tokens only (as the base pipeline)
            is_noisy = torch.zeros(1, vision_in.shape[1], 1, device=device, dtype=vision_in.dtype)
            is_noisy[:, num_cond_vision:] = 1
            vision_in = vision_in + is_noisy * time_embeds.to(vision_in.dtype).unsqueeze(1)
        gen_parts = [vision_in]
        num_vision = vision_tokens.shape[1]

        proj_dtype = tr.action_proj_in.fc.weight.dtype
        num_state_tokens = 0
        if state is not None and self.state_head_widths is not None:  # each sample's own head's slice of the state
            if action_head is None:
                raise ValueError("state_heads needs `action_head`")
            tokens = []
            for part in state.reshape(B, 1, -1).split(self.state_head_widths, dim=-1):
                if part.shape[-1] > self.max_action_dim:
                    tokens.append(self.state_encoder(part.to(self.state_encoder.weight.dtype)).to(proj_dtype))
                else:
                    domain = torch.full((B,), self.state_domain_id, device=device, dtype=torch.long)
                    tokens.append(tr.action_proj_in(self._pad_to_action_dim(part).to(proj_dtype), domain))
            state_token = torch.stack(tokens)[action_head.to(device), torch.arange(B, device=device)]
        elif state is not None and self.state_encoder is not None:
            state_token = self.state_encoder(state.reshape(B, 1, -1).to(self.state_encoder.weight.dtype)).to(proj_dtype)
        elif state is not None:
            state = self._pad_to_action_dim(state.reshape(B, 1, -1)).to(proj_dtype)
            state_domain = torch.full((B,), self.state_domain_id, device=device, dtype=torch.long)
            state_token = tr.action_proj_in(state, state_domain)
        if state is not None:
            if state_mask is not None:
                if self.state_mask_embed is None:
                    raise ValueError("`state_mask` needs framework.action_model.state_dropout_prob > 0.")
                mask_token = self.state_mask_embed.view(1, 1, -1).to(state_token.dtype)
                state_token = torch.where(state_mask.view(B, 1, 1), mask_token, state_token)
            gen_parts.append(state_token + tr.action_modality_embed)
            num_state_tokens = 1
        elif state_mask is not None:
            raise ValueError("`state_mask` needs `state` (pass zeros where the state is unknown).")

        action_dim = noisy_actions.shape[-1]
        num_action_steps = noisy_actions.shape[1]
        if self.action_encoders is not None:
            widths = [encoder[0].in_features for encoder in self.action_encoders.values()]
            if action_dim != sum(widths):
                raise ValueError(f"the action heads take {sum(widths)}-D actions, got {action_dim}-D")
            groups = []
            head_dtype = next(self.action_encoders.parameters()).dtype
            if action_head is None or action_head.shape != (B,) or int(action_head.min()) < 0 or int(action_head.max()) >= len(widths):
                raise ValueError(f"`action_head` must give one head index in [0, {len(widths)}) per sample")
            head_inputs = noisy_actions.to(head_dtype).split(widths, dim=-1)
            encodings = torch.stack([encoder(part) for encoder, part in zip(self.action_encoders.values(), head_inputs)])
            action_tokens = encodings[action_head.to(device), torch.arange(B, device=device)]  # each sample's own head
            action_tokens = action_tokens + tr.action_modality_embed  # [B, T, D]
        else:
            groups = self._action_groups(action_dim)
            group_tokens = []
            for start, end, domain_id in groups:
                domain = torch.full((B,), domain_id, device=device, dtype=torch.long)
                group_input = self._pad_to_action_dim(noisy_actions[..., start:end]).to(proj_dtype)
                group_tokens.append(tr.action_proj_in(group_input, domain))
            action_tokens = torch.cat(group_tokens, dim=1) + tr.action_modality_embed  # [B, G*T, D]

        gen_parts.append(action_tokens + time_embeds.to(action_tokens.dtype).unsqueeze(1))

        gen_seq = torch.cat([part.to(gen_parts[0].dtype) for part in gen_parts], dim=1)
        if und_seq is not None:
            und_seq = und_seq.to(gen_seq.dtype)

        # ---- rotary embeddings ----
        position_ids = self._position_ids(
            und_mask, grid, num_state_tokens, num_action_steps, max(len(groups), 1), num_past_latents
        )
        cos, sin = tr.rotary_emb(position_ids=position_ids, device=device, dtype=torch.float32)  # [B, L, head_dim]
        Lu = input_ids.shape[1]
        cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
        key_mask = None if bool(und_mask.all()) else und_mask
        rotary_emb = (cos[:, :Lu], sin[:, :Lu], cos[:, Lu:], sin[:, Lu:], key_mask)

        # ---- decoder stack ----
        use_checkpoint = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        if use_text_kv:
            text_k, text_v = self._text_kv_for(input_ids, und_mask, gen_seq.dtype)
            for i, layer in enumerate(tr.layers):
                gen_seq = self._gen_layer(layer, gen_seq, text_k[i], text_v[i], cos[:, Lu:], sin[:, Lu:], key_mask)
                if i + 1 == self.video_depth:
                    video_seq = gen_seq[:, :num_vision]  # [B, N_video, 2048] at the pretrained depth
            und_out = None
        else:
            for i, layer in enumerate(tr.layers):
                if use_checkpoint:
                    und_seq, gen_seq = torch.utils.checkpoint.checkpoint(
                        layer, und_seq, gen_seq, rotary_emb, use_reentrant=False
                    )
                else:
                    und_seq, gen_seq = layer(und_seq, gen_seq, rotary_emb)
                if i + 1 == self.video_depth:
                    video_seq = gen_seq[:, :num_vision]  # [B, N_video, 2048] at the pretrained depth
            und_out = tr.norm(und_seq)
        action_direct = None
        if self.action_query_layers is not None:
            cos_m, sin_m = cos[:, Lu:], sin[:, Lu:]  # the queries sit at their action tokens' positions
            cos_q, sin_q = cos_m[:, num_vision + num_state_tokens :], sin_m[:, num_vision + num_state_tokens :]
            if num_action_steps != self.action_query.shape[0]:
                raise ValueError(f"{self.action_query.shape[0]} action queries for {num_action_steps} action steps")
            queries = (self.action_query.unsqueeze(0) + tr.action_modality_embed).to(gen_seq.dtype)
            queries = queries.expand(B, -1, -1)
            for layer in self.action_query_layers:
                if use_checkpoint:
                    queries = torch.utils.checkpoint.checkpoint(
                        layer, queries, gen_seq, cos_q, sin_q, cos_m, sin_m, use_reentrant=False)
                else:
                    queries = layer(queries, gen_seq, cos_q, sin_q, cos_m, sin_m)
            query_dtype = next(self.action_query_decoders.parameters()).dtype
            hidden = self.action_query_norm(queries).to(query_dtype)
            action_direct = torch.cat([decoder(hidden) for decoder in self.action_query_decoders.values()], dim=-1)
        gen_out = tr.norm_moe_gen(gen_seq)

        action_hidden = gen_out[:, num_vision + num_state_tokens :]
        if self.action_decoders is not None:
            action_hidden = action_hidden.to(head_dtype)
            velocities = [decoder(action_hidden) for decoder in self.action_decoders.values()]
        else:
            velocities = []
            for g, (start, end, domain_id) in enumerate(groups):
                domain = torch.full((B,), domain_id, device=device, dtype=torch.long)
                group_hidden = action_hidden[:, g * num_action_steps : (g + 1) * num_action_steps]
                velocities.append(tr.action_proj_out(group_hidden, domain)[..., : end - start])
        action_velocity = torch.cat(velocities, dim=-1)
        # the video at the pretrained depth (the same tensor as gen_out[:, :num_vision] without action_extra_layers)
        vision_out = tr.norm_moe_gen(video_seq) if len(tr.layers) > self.video_depth else gen_out[:, :num_vision]
        video_velocity = None
        if noisy_future_latents is not None:
            video_velocity = tr.proj_out(vision_out[:, num_cond_vision:])

        return Cosmos3EdgeOutput(
            action_velocity=action_velocity,
            vision_hidden=vision_out,
            und_hidden=und_out,
            und_mask=und_mask,
            video_velocity=video_velocity,
            action_direct=action_direct,
        )


    def _forward_side(self, input_ids, und_mask, vision_latents, noisy_actions, sigma, state, state_mask,
                      noisy_future_latents) -> Cosmos3EdgeOutput:
        """:meth:`forward` with the side channel: every generation token is [pretrained D | side W] (cosmos3_side.py).
        The action is [head slice | side slice] and the state [head state | side state]; ``action_velocity`` is the
        head's velocity followed by the side's. The text keys / values come from the per-prompt cache."""
        tr, side = self.transformer, self.side
        B = input_ids.shape[0]
        device = input_ids.device
        if state_mask is not None:
            raise ValueError("state dropout is not supported with the side channel")
        time_dtype = next(tr.time_embedder.parameters()).dtype
        timesteps = sigma.reshape(B).float() * 1000.0 * tr.config.timestep_scale
        time_embeds = tr.time_embedder(tr.time_proj(timesteps).to(time_dtype))

        # ---- vision: as in forward; their side channels start at 0 ----
        num_cond_vision = vision_latents.shape[2] * (vision_latents.shape[3] // self.patch_size) * (vision_latents.shape[4] // self.patch_size)
        num_past_latents = vision_latents.shape[2] - 1
        if noisy_future_latents is not None:
            vision_latents = torch.cat([vision_latents, noisy_future_latents.to(vision_latents.dtype)], dim=2)
        vision_tokens, grid = self._patchify(vision_latents)
        vision_in = tr.proj_in(vision_tokens.to(tr.proj_in.weight.dtype))
        if noisy_future_latents is not None:
            is_noisy = torch.zeros(1, vision_in.shape[1], 1, device=device, dtype=vision_in.dtype)
            is_noisy[:, num_cond_vision:] = 1
            vision_in = vision_in + is_noisy * time_embeds.to(vision_in.dtype).unsqueeze(1)
        num_vision = vision_tokens.shape[1]
        gen_parts = [vision_in]
        side_parts = [vision_in.new_zeros(B, num_vision, side.width)]

        # ---- state: [head state -> its token | side state -> side.state_encoder] ----
        num_state_tokens = 0
        if state is not None:
            state = state.reshape(B, -1)
            main_state = state[:, : state.shape[1] - side.state_dim]
            if self.state_encoder is not None:
                state_token = self.state_encoder(main_state.unsqueeze(1).to(self.state_encoder.weight.dtype))
            else:
                domain = torch.full((B,), self.state_domain_id, device=device, dtype=torch.long)
                state_token = tr.action_proj_in(self._pad_to_action_dim(main_state.unsqueeze(1)).to(tr.action_proj_in.fc.weight.dtype), domain)
            gen_parts.append(state_token + tr.action_modality_embed)
            side_state = side.state_encoder(state[:, state.shape[1] - side.state_dim :].unsqueeze(1)) if side.state_encoder is not None else None
            side_parts.append(side_state if side_state is not None else vision_in.new_zeros(B, 1, side.width))
            num_state_tokens = 1

        # ---- actions: [head slice -> the head's encoder | side slice -> side.action_encoder], one token per step ----
        encoder = next(iter(self.action_encoders.values()))
        decoder = next(iter(self.action_decoders.values()))
        head_dtype = next(self.action_encoders.parameters()).dtype
        main_actions, side_actions = noisy_actions[..., : -side.action_dim], noisy_actions[..., -side.action_dim :]
        num_action_steps = noisy_actions.shape[1]
        action_tokens = encoder(main_actions.to(head_dtype)) + tr.action_modality_embed
        gen_parts.append(action_tokens + time_embeds.to(action_tokens.dtype).unsqueeze(1))
        side_parts.append(side.action_encoder(side_actions) + side.modality_embed + side.time_proj(time_embeds).unsqueeze(1))

        dtype = gen_parts[0].dtype
        gen_seq = torch.cat([part.to(dtype) for part in gen_parts], dim=1)
        side_seq = torch.cat([part.to(dtype) for part in side_parts], dim=1)

        position_ids = self._position_ids(und_mask, grid, num_state_tokens, num_action_steps, 1, num_past_latents)
        cos, sin = tr.rotary_emb(position_ids=position_ids, device=device, dtype=torch.float32)
        Lu = input_ids.shape[1]
        cos_gen, sin_gen = cos[:, Lu:].unsqueeze(2), sin[:, Lu:].unsqueeze(2)
        key_mask = None if bool(und_mask.all()) else und_mask
        text_k, text_v = self._text_kv_for(input_ids, und_mask, dtype)

        use_checkpoint = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for i, layer in enumerate(tr.layers):
            args = (layer, side.layers[i], gen_seq, side_seq, text_k[i], text_v[i], cos_gen, sin_gen, key_mask)
            if use_checkpoint:
                gen_seq, side_seq = torch.utils.checkpoint.checkpoint(side.layer_forward, *args, use_reentrant=False)
            else:
                gen_seq, side_seq = side.layer_forward(*args)
        gen_out, side_out = tr.norm_moe_gen(gen_seq), side.final_norm(side_seq)

        action_hidden = gen_out[:, num_vision + num_state_tokens :]
        head_velocity = decoder(action_hidden.to(head_dtype))
        side_velocity = side.action_decoder(torch.cat([action_hidden, side_out[:, num_vision + num_state_tokens :]], dim=-1))
        video_velocity = None
        if noisy_future_latents is not None:
            video_velocity = tr.proj_out(gen_out[:, num_cond_vision:num_vision])
        return Cosmos3EdgeOutput(
            action_velocity=torch.cat([head_velocity.float(), side_velocity.float()], dim=-1),
            vision_hidden=gen_out[:, :num_vision],
            und_hidden=None,
            und_mask=und_mask,
            video_velocity=video_velocity,
        )


class Cosmos3EdgeCheckpointMixin:
    """Slim checkpoints for frameworks built on :class:`_Cosmos3Edge_Interface`.

    A full float32 state dict of Cosmos3-Edge + VAE is ~15 GB. Weights that are
    frozen during training are identical to the base model at
    ``framework.world_model.base_wm``, so they are left out of saved checkpoints
    and re-read from the base model at load time.

    Mix in *before* ``baseframework`` and name the backbone attribute ``backbone``.
    Set ``framework.world_model.save_frozen_weights: true`` to save everything.
    """

    _backbone_prefix = "backbone."

    def _save_frozen_backbone_weights(self) -> bool:
        wm_cfg = self.config.framework.get("world_model", {})
        return bool(wm_cfg.get("save_frozen_weights", False))

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        if self._save_frozen_backbone_weights():
            return state
        prefix = kwargs.get("prefix", "") + self._backbone_prefix
        trainable = {prefix + name for name, param in self.backbone.named_parameters() if param.requires_grad}
        for key in [k for k in state if k.startswith(prefix) and k not in trainable]:
            del state[key]
        return state

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        result = super().load_state_dict(state_dict, strict=False, **kwargs)
        # Frozen backbone weights may be absent (slim checkpoint); trainable ones may not.
        frozen = {
            self._backbone_prefix + name for name, param in self.backbone.named_parameters() if not param.requires_grad
        }
        frozen |= {self._backbone_prefix + name for name, _ in self.backbone.named_buffers()}
        missing = [k for k in result.missing_keys if k not in frozen]
        if strict and (missing or result.unexpected_keys):
            raise RuntimeError(
                f"Error(s) in loading state_dict for {type(self).__name__}: "
                f"missing keys {missing}, unexpected keys {list(result.unexpected_keys)}"
            )
        kept_from_base = len(result.missing_keys) - len(missing)
        if kept_from_base:
            logger.info(
                f"{kept_from_base} frozen backbone tensors are not in the checkpoint; "
                "keeping the base Cosmos3-Edge weights for them."
            )
        return result
