# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
"""
VideoDiT Framework — future frames from the frames up to now and the instruction. No actions.

    frames up to now (cond_frames, the last one is the observation) ─ VAE ─→ clean latent tokens ─┐
    instruction ─ (U)MT5 encoder (frozen) ─→ text embeddings ── cross-attention ──────────────────┤
    noise ─────────────────────────────────→ noisy latent tokens of the future frames ───────────┴→ DiT → velocity
                                                                                                         │
    future frames ← VAE decoder ← [clean latents | denoised future latents] ←── Euler steps ←────────────┘

Components:
  - VAE: AutoencoderKLWan (Wan2.2: 16x spatial, 4x temporal, 48 channels), frozen. It packs a clip as
    [first frame alone | 4 frames | 4 frames | ...]. With cond_frames = 1 + 4k (e.g. 5) the clip is
        [the cond_frames conditioning frames | the future frames]
    and its first 1 + k latents are the conditioning ones: latent 0 the oldest frame, then 4 frames each. With
    cond_frames = 4k the oldest conditioning frame is repeated once in front, so that latent 0 is a still of it
    and the next k latents hold the conditioning frames. future_frames is a multiple of 4. The encoder is causal
    in time, so the conditioning latents do not see the future. One token per 2 x 2 latent cells = 32 x 32
    pixels. With world_model.still_latent_to_dit: false the DiT is not given latent 0 (the VAE decoder still is).
  - Text encoder: a T5-family encoder (UMT5-XXL of Wan2.2 by default), frozen. Its output per instruction is
    cached, and the encoder is taken off the GPU once no new instruction has come for a while.
  - DiT, trained from scratch: blocks of [self-attention over all video tokens | cross-attention to the text
    embeddings | MLP]. The noise level enters every block through the scale / shift of its normalisations, per
    token: 0 for the clean conditioning tokens, sigma for the future tokens.
  - Flow matching on the future latents only: x_sigma = (1 - sigma) x0 + sigma noise, target noise - x0.

Checkpoints hold the DiT only (the VAE and the text encoder are re-read from their base models).
"""

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_workspace_root = Path(__file__).parent.parent.parent.parent.parent
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import merge_framework_config
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)


@dataclass
class VideoDiTDefaultConfig:
    """VideoDiT default parameters."""

    name: str = "VideoDiT"

    world_model: dict = field(
        default_factory=lambda: {
            # the VAE is read from <base_vae>/<vae_subfolder>
            "base_vae": "./playground/Pretrained_models/nvidia/Cosmos3-Edge",
            "vae_subfolder": "vae",
            "image_size": [256, 320],  # [H, W], multiples of 32; several camera views are tiled side by side
            "cond_frames": 5,  # frames up to and including the observation: 1 + 4k, or 4k (oldest one repeated)
            "future_frames": 4,  # frames after it (a multiple of 4)
            # give the DiT latent 0 (the oldest conditioning frame alone) next to the latents of the 4-frame groups
            "still_latent_to_dit": True,
            "eval_samples": 8,  # fixed examples of trainer_eval_hook
        }
    )
    text_encoder: dict = field(
        default_factory=lambda: {
            # tokenizer at <path>/<tokenizer_subfolder>, encoder weights at <path>/<encoder_subfolder>
            "path": "./playground/Pretrained_models/Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "tokenizer_subfolder": "tokenizer",
            "encoder_subfolder": "text_encoder",
            "max_length": 128,
            # forward calls without a new instruction after which the encoder is freed (0: keep it loaded)
            "unload_after_calls": 200,
        }
    )
    dit: dict = field(
        default_factory=lambda: {
            "hidden_size": 768,
            "num_layers": 12,
            "num_heads": 12,
            "mlp_ratio": 4.0,
            # sigma ~ shift(logit-normal): shift > 1 puts more weight on high noise
            "noise_shift": 1.0,
            "num_inference_timesteps": 10,
        }
    )


def _sincos(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """[N] positions -> [N, dim] sine / cosine features (dim even)."""
    freqs = torch.exp(-math.log(10000.0) * torch.arange(dim // 2, dtype=torch.float32) / (dim // 2))
    angles = positions.float()[:, None] * freqs[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class _Attention(nn.Module):
    """Multi-head attention with normalised queries and keys; keys / values from `context` (default: x itself)."""

    def __init__(self, dim: int, num_heads: int, context_dim: Optional[int] = None):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(context_dim or dim, dim)
        self.to_v = nn.Linear(context_dim or dim, dim)
        self.to_out = nn.Linear(dim, dim)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=1e-6)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None, key_mask: Optional[torch.Tensor] = None):
        context = x if context is None else context
        B, N, _ = x.shape
        split = lambda t: t.view(B, t.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        q, k, v = split(self.to_q(x)), split(self.to_k(context)), split(self.to_v(context))
        mask = None if key_mask is None else key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(self.norm_q(q), self.norm_k(k), v, attn_mask=mask)
        return self.to_out(out.transpose(1, 2).reshape(B, N, -1))


class _Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.attn = _Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.cross = _Attention(dim, num_heads)
        self.norm3 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        # (shift, scale, gate) of the self-attention and of the MLP, added to the noise level's own
        self.modulation = nn.Parameter(torch.randn(6, dim) / dim**0.5)
        nn.init.zeros_(self.cross.to_out.weight)  # the text enters from zero
        nn.init.zeros_(self.cross.to_out.bias)

    def forward(self, x, level, text, text_mask):
        """x [B, N, D]; level [B, N, 6, D] from the noise level of each token; text [B, L, D]; text_mask [B, L]."""
        shift1, scale1, gate1, shift2, scale2, gate2 = (self.modulation + level).unbind(dim=2)
        x = x + gate1 * self.attn(self.norm1(x) * (1 + scale1) + shift1)
        x = x + self.cross(self.norm2(x), text, text_mask)
        return x + gate2 * self.mlp(self.norm3(x) * (1 + scale2) + shift2)


class VideoDiTModel(nn.Module):
    """Video tokens [B, N, token_dim] with a noise level per token + text embeddings -> velocity [B, N, token_dim]."""

    def __init__(self, token_dim: int, text_dim: int, hidden_size: int, num_layers: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        if hidden_size % num_heads or hidden_size % 16:
            raise ValueError("dit.hidden_size must be a multiple of dit.num_heads and of 16")
        self.hidden_size = hidden_size
        self.proj_in = nn.Linear(token_dim, hidden_size)
        self.time_embed = nn.Sequential(nn.Linear(256, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))
        self.text_embed = nn.Sequential(
            nn.Linear(text_dim, hidden_size), nn.GELU(approximate="tanh"), nn.Linear(hidden_size, hidden_size)
        )
        self.blocks = nn.ModuleList([_Block(hidden_size, num_heads, mlp_ratio) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
        self.out_modulation = nn.Parameter(torch.randn(2, hidden_size) / hidden_size**0.5)
        self.proj_out = nn.Linear(hidden_size, token_dim)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def positions(self, grid: Tuple[int, int, int], device) -> torch.Tensor:
        """Fixed sine / cosine embedding of (latent frame, row, column): [1, T * hp * wp, D]."""
        T, hp, wp = grid
        d_t = self.hidden_size // 4
        d_hw = (self.hidden_size - d_t) // 2
        t, h, w = torch.meshgrid(torch.arange(T), torch.arange(hp), torch.arange(wp), indexing="ij")
        emb = torch.cat([_sincos(t.reshape(-1), d_t), _sincos(h.reshape(-1), d_hw), _sincos(w.reshape(-1), d_hw)], dim=1)
        return emb[None].to(device)

    def forward(self, tokens, sigma, text, text_mask, grid):
        """tokens [B, N, token_dim]; sigma [B, N] in [0, 1] (0: clean); text [B, L, text_dim]; text_mask bool [B, L]."""
        x = self.proj_in(tokens) + self.positions(grid, tokens.device).to(tokens.dtype)
        t = self.time_embed(_sincos_batch(sigma * 1000.0).to(x.dtype))  # [B, N, D]
        level = self.time_proj(t).unflatten(2, (6, -1))  # [B, N, 6, D]
        text = self.text_embed(text.to(x.dtype))
        for block in self.blocks:
            x = block(x, level, text, text_mask)
        shift, scale = (self.out_modulation + t.unsqueeze(2)).unbind(dim=2)
        return self.proj_out(self.norm_out(x) * (1 + scale) + shift)


def _sincos_batch(values: torch.Tensor, dim: int = 256) -> torch.Tensor:
    """[B, N] -> [B, N, dim] sine / cosine features."""
    freqs = torch.exp(-math.log(10000.0) * torch.arange(dim // 2, dtype=torch.float32, device=values.device) / (dim // 2))
    angles = values.float()[..., None] * freqs
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


@FRAMEWORK_REGISTRY.register("VideoDiT")
class VideoDiT(baseframework):
    """Frozen VAE + frozen text encoder + a DiT that denoises the latents of the future frames."""

    use_action_head = False  # the trainer skips its action evaluation
    _frozen_prefixes = ("vae.",)

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__()
        self.config = merge_framework_config(VideoDiTDefaultConfig, config)
        wm_cfg, text_cfg, dit_cfg = self.config.framework.world_model, self.config.framework.text_encoder, self.config.framework.dit

        from diffusers import AutoencoderKLWan
        from transformers import AutoConfig, AutoTokenizer

        # The Wan VAE was trained without AMP: float32, outside autocast.
        self.vae = AutoencoderKLWan.from_pretrained(
            wm_cfg.base_vae, subfolder=wm_cfg.get("vae_subfolder", "vae"), torch_dtype=torch.float32
        )
        self.vae.requires_grad_(False)
        self.vae.eval()
        self.register_buffer("_latents_mean", torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer(
            "_latents_inv_std", (1.0 / torch.tensor(self.vae.config.latents_std)).view(1, -1, 1, 1, 1), persistent=False
        )
        self.temporal = int(self.vae.config.scale_factor_temporal)
        self.patch_size = 2
        stride = int(self.vae.config.scale_factor_spatial) * self.patch_size
        self.view_height, self.view_width = (int(s) for s in wm_cfg.image_size)
        if self.view_height % stride or self.view_width % stride:
            raise ValueError(f"world_model.image_size must be [H, W] with multiples of {stride}, got {list(wm_cfg.image_size)}")
        self.cond_frames, self.future_frames = int(wm_cfg.cond_frames), int(wm_cfg.future_frames)
        if min(self.cond_frames, self.future_frames) <= 0 or self.cond_frames % self.temporal > 1 or self.future_frames % self.temporal:
            raise ValueError(
                f"world_model.cond_frames must be 1 + {self.temporal}k or {self.temporal}k and future_frames {self.temporal}k"
            )
        self.repeat_oldest = self.cond_frames % self.temporal == 0  # fill the VAE's single first frame with a copy
        self.num_cond_latents = 1 + (self.cond_frames - (0 if self.repeat_oldest else 1)) // self.temporal
        self.num_future_latents = self.future_frames // self.temporal
        self.dit_cond_start = 0 if bool(wm_cfg.get("still_latent_to_dit", True)) else 1  # first conditioning latent the DiT sees

        # Text encoder: loaded on first use, outside the module tree (not in state_dict, not moved by .to()).
        self.tokenizer = AutoTokenizer.from_pretrained(text_cfg.path, subfolder=text_cfg.get("tokenizer_subfolder", "tokenizer"))
        text_dim = int(AutoConfig.from_pretrained(text_cfg.path, subfolder=text_cfg.get("encoder_subfolder", "text_encoder")).d_model)
        self._text_encoder = []  # [] or [the loaded encoder]
        self._text_cache = {}  # instruction -> embeddings [L, text_dim] (bf16, on the model's device)
        self._calls_without_new_text = 0

        token_dim = int(self.vae.config.z_dim) * self.patch_size**2
        self.dit = VideoDiTModel(
            token_dim, text_dim, int(dit_cfg.hidden_size), int(dit_cfg.num_layers), int(dit_cfg.num_heads), float(dit_cfg.mlp_ratio)
        )
        self.noise_shift = float(dit_cfg.get("noise_shift", 1.0))
        self.num_inference_timesteps = int(dit_cfg.get("num_inference_timesteps", 10))
        self._eval_examples = None
        logger.info(
            f"VideoDiT: {self.cond_frames} frames -> {self.num_cond_latents - self.dit_cond_start} clean latent frames, {self.future_frames} future "
            f"frames -> {self.num_future_latents} denoised; DiT {sum(p.numel() for p in self.dit.parameters()) / 1e6:.1f} M parameters, "
            f"text embeddings {text_dim}-D"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        return self

    # ------------------------------------------------------------------
    # Checkpoints: the DiT only
    # ------------------------------------------------------------------

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        prefix = kwargs.get("prefix", "")
        for key in [k for k in state if k.startswith(tuple(prefix + p for p in self._frozen_prefixes))]:
            del state[key]
        return state

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        result = super().load_state_dict(state_dict, strict=False, **kwargs)
        missing = [k for k in result.missing_keys if not k.startswith(self._frozen_prefixes)]
        if strict and (missing or result.unexpected_keys):
            raise RuntimeError(
                f"Error(s) in loading state_dict for {type(self).__name__}: missing keys {missing}, "
                f"unexpected keys {list(result.unexpected_keys)}"
            )
        return result

    # ------------------------------------------------------------------
    # Text
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_text(self, instructions: List[str], device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Instructions -> (embeddings [B, L, text_dim] right-padded with zeros, mask bool [B, L])."""
        text_cfg = self.config.framework.text_encoder
        new = sorted({text for text in instructions if text not in self._text_cache})
        if new:
            if not self._text_encoder:
                from transformers import AutoConfig, T5EncoderModel, UMT5EncoderModel

                logger.info(f"Loading the text encoder from {text_cfg.path}")
                subfolder = text_cfg.get("encoder_subfolder", "text_encoder")
                is_umt5 = AutoConfig.from_pretrained(text_cfg.path, subfolder=subfolder).model_type == "umt5"
                encoder = (UMT5EncoderModel if is_umt5 else T5EncoderModel).from_pretrained(
                    text_cfg.path, subfolder=subfolder, torch_dtype=torch.bfloat16
                )
                self._text_encoder.append(encoder.eval().requires_grad_(False).to(device))
            encoder = self._text_encoder[0]
            batch = self.tokenizer(
                new, padding=True, truncation=True, max_length=int(text_cfg.get("max_length", 128)), return_tensors="pt"
            ).to(encoder.device)
            hidden = encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask).last_hidden_state
            for text, states, mask in zip(new, hidden, batch.attention_mask.bool()):
                self._text_cache[text] = states[mask].to(device)
            self._calls_without_new_text = 0
        else:
            self._calls_without_new_text += 1
            limit = int(text_cfg.get("unload_after_calls", 0))
            if self._text_encoder and limit and self._calls_without_new_text >= limit:
                self._text_encoder.clear()
                torch.cuda.empty_cache()
                logger.info(f"Text encoder freed: {len(self._text_cache)} instructions cached")
        states = [self._text_cache[text].to(device) for text in instructions]
        length = max(len(s) for s in states)
        embeddings = states[0].new_zeros(len(states), length, states[0].shape[-1])
        mask = torch.zeros(len(states), length, dtype=torch.bool, device=device)
        for i, s in enumerate(states):
            embeddings[i, : len(s)], mask[i, : len(s)] = s, True
        return embeddings, mask

    # ------------------------------------------------------------------
    # Frames and latents
    # ------------------------------------------------------------------

    def _canvas(self, views) -> np.ndarray:
        """The camera views of one time step, each resized to [H, W], side by side: uint8 [H, W * views, 3]."""
        if not isinstance(views, (list, tuple)):
            views = [views]
        tiles = []
        for view in views:
            if not isinstance(view, Image.Image):
                view = Image.fromarray(np.asarray(view).astype(np.uint8))
            tiles.append(np.asarray(view.convert("RGB").resize((self.view_width, self.view_height), Image.BILINEAR)))
        return np.concatenate(tiles, axis=1)

    def _split_frames(self, examples: List[dict], need_future: bool) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Examples -> (conditioning frames uint8 [B, cond_frames, H, W, 3], future frames [B, future_frames, H, W, 3]
        or None). Every example holds its frames camera-major in ``image`` with ``frame_offsets`` (control steps from
        the observation; datasets.vla_data.emit_frame_meta: true): offsets <= 0 condition, offsets > 0 are the future."""
        cond, future = [], []
        for example in examples:
            images, offsets = example["image"], [int(offset) for offset in example.get("frame_offsets", [])]
            if len(offsets) != len(images):
                raise ValueError("VideoDiT needs `frame_offsets` for the images of every example (emit_frame_meta: true)")
            steps = sorted(set(offsets))
            at = lambda step: [image for image, offset in zip(images, offsets) if offset == step]
            before, after = [s for s in steps if s <= 0], [s for s in steps if s > 0]
            if len(before) != self.cond_frames or 0 not in before or (need_future and len(after) != self.future_frames):
                raise ValueError(
                    f"frames at offsets {steps}: the model takes {self.cond_frames} up to the observation at 0"
                    + (f" and {self.future_frames} after it" if need_future else "")
                )
            cond.append(np.stack([self._canvas(at(step)) for step in before]))
            if need_future:
                future.append(np.stack([self._canvas(at(step)) for step in after]))
        return np.stack(cond), (np.stack(future) if need_future else None)

    @torch.no_grad()
    def encode_clip(self, cond: np.ndarray, future: Optional[np.ndarray] = None) -> torch.Tensor:
        """[conditioning frames (after a copy of the oldest one with cond_frames = 4k) | future frames] -> normalised
        latents [B, C, n, h, w]: the first num_cond_latents are the conditioning ones, the rest the future."""
        parts = ([cond[:, :1]] if self.repeat_oldest else []) + [cond] + ([future] if future is not None else [])
        frames = np.concatenate(parts, axis=1)
        video = torch.from_numpy(frames).to(self._latents_mean.device).permute(0, 4, 1, 2, 3).float().div_(127.5).sub_(1.0)
        with torch.autocast(device_type=video.device.type, enabled=False):
            latents = (self.vae.encode(video).latent_dist.mode() - self._latents_mean) * self._latents_inv_std
        return latents.float()

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Normalised latents [B, C, n, h, w] of a whole clip -> uint8 frames [B, 1 + 4 (n - 1), H, W, 3]."""
        with torch.autocast(device_type=latents.device.type, enabled=False):
            video = self.vae.decode(latents.float() / self._latents_inv_std + self._latents_mean).sample
        return ((video.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 4, 1)

    def _patchify(self, latents: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        """[B, C, T, H, W] -> tokens [B, T * hp * wp, p * p * C], grid (T, hp, wp)."""
        p = self.patch_size
        B, C, T, H, W = latents.shape
        tokens = latents.reshape(B, C, T, H // p, p, W // p, p)
        return torch.einsum("bcthpwq->bthwpqc", tokens).reshape(B, T * (H // p) * (W // p), p * p * C), (T, H // p, W // p)

    def _unpatchify(self, tokens: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        p = self.patch_size
        T, hp, wp = grid
        x = tokens.reshape(tokens.shape[0], T, hp, wp, p, p, -1)
        return torch.einsum("bthwpqc->bcthpwq", x).reshape(tokens.shape[0], -1, T, hp * p, wp * p)

    def _velocity(self, cond_latents, noisy_future, sigma, text, text_mask) -> torch.Tensor:
        """Velocity of the future latents [B, C, n_future, h, w] at noise level sigma [B]; cond_latents are all the
        conditioning latents of the clip (the DiT takes them from dit_cond_start on)."""
        tokens, grid = self._patchify(torch.cat([cond_latents[:, :, self.dit_cond_start :], noisy_future], dim=2))
        num_future = tokens.shape[1] * noisy_future.shape[2] // grid[0]
        levels = torch.zeros(tokens.shape[:2], device=tokens.device)
        levels[:, -num_future:] = sigma.float()[:, None]
        velocity = self.dit(tokens, levels, text, text_mask, grid)[:, -num_future:]
        return self._unpatchify(velocity, (noisy_future.shape[2], grid[1], grid[2]))

    # ------------------------------------------------------------------
    # Training / sampling
    # ------------------------------------------------------------------

    def _sample_sigma(self, batch_size: int, device) -> torch.Tensor:
        sigma = torch.sigmoid(torch.randn(batch_size, device=device))
        return self.noise_shift * sigma / (1.0 + (self.noise_shift - 1.0) * sigma)

    def forward(self, examples: List[dict] = None, **kwargs) -> dict:
        cond, future = self._split_frames(examples, need_future=True)
        latents = self.encode_clip(cond, future)
        device = latents.device
        text, text_mask = self.encode_text([example["lang"] for example in examples], device)
        cond_latents, target = latents[:, :, : self.num_cond_latents], latents[:, :, self.num_cond_latents :]

        noise = torch.randn_like(target)
        sigma = self._sample_sigma(target.shape[0], device)
        level = sigma.view(-1, 1, 1, 1, 1)
        noisy = (1.0 - level) * target + level * noise
        with torch.autocast("cuda", dtype=torch.bfloat16):
            velocity = self._velocity(cond_latents, noisy, sigma, text, text_mask)
        loss = F.mse_loss(velocity.float(), noise - target)
        return {"loss": loss, "video_loss": float(loss.detach())}

    @torch.inference_mode()
    def predict_future(self, examples: List[dict], num_inference_timesteps: Optional[int] = None) -> dict:
        """Sample the future frames: {"future_video": uint8 [B, future_frames, H, W, 3], "future_latents": [B, C, n, h, w]}."""
        if type(examples) is not list:
            examples = [examples]
        cond, _ = self._split_frames(examples, need_future=False)
        cond_latents = self.encode_clip(cond)
        device = cond_latents.device
        text, text_mask = self.encode_text([example["lang"] for example in examples], device)
        steps = int(num_inference_timesteps or self.num_inference_timesteps)
        sigmas = torch.linspace(1.0, 0.0, steps + 1, device=device)
        future = torch.randn(len(examples), cond_latents.shape[1], self.num_future_latents, *cond_latents.shape[3:], device=device)
        for i in range(steps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                velocity = self._velocity(cond_latents, future, sigmas[i].expand(len(examples)), text, text_mask)
            future = future + (sigmas[i + 1] - sigmas[i]) * velocity.float()
        frames = self.decode_latents(torch.cat([cond_latents, future], dim=2))[:, -self.future_frames :]
        return {"future_video": frames.cpu().numpy(), "future_latents": future.cpu().numpy()}

    def predict_action(self, examples: List[dict], **kwargs) -> dict:
        raise NotImplementedError("VideoDiT predicts future frames only: use predict_future")

    # ------------------------------------------------------------------
    # Samples during training
    # ------------------------------------------------------------------

    def _load_eval_examples(self, get_batch, is_main: bool) -> List[dict]:
        """Fixed examples of trainer_eval_hook: datasets.val_data (normalised with the training statistics) when
        configured, else the first training batch. The datasets are built on every rank (their constructor has a
        barrier); the frames are only decoded on the main process."""
        if self._eval_examples is not None:
            return self._eval_examples
        num = int(self.config.framework.world_model.get("eval_samples", 8))
        val_cfg = self.config.datasets.get("val_data", None) if hasattr(self.config.datasets, "get") else None
        if val_cfg is not None:
            from starVLA.dataloader.lerobot_datasets import get_vla_dataset

            train = get_vla_dataset(data_cfg=self.config.datasets.vla_data)
            val = get_vla_dataset(data_cfg=val_cfg)
            for dataset in val.datasets:
                dataset.set_transforms_metadata(train.merged_metadata[dataset.tag])
            picks = np.random.default_rng(0).choice(len(val), size=num, replace=False)
            self._eval_examples = [val[int(i)] for i in picks] if is_main else []
        else:
            self._eval_examples = list(get_batch())[:num]
        return self._eval_examples

    @torch.inference_mode()
    def evaluate_future_video(self, examples: List[dict], seed: int = 0, num_inference_timesteps: Optional[int] = None) -> dict:
        """Generated against recorded future frames of dataloader examples.

        Returns {"metrics", "grid"}: PSNR of the generated frames (``video_psnr``), of the observation held still
        (``video_psnr_copy``: no motion predicted) and of the VAE's reconstruction of the recorded clip
        (``video_psnr_vae``: the ceiling), and an image with, per example, the recorded [conditioning frames | future
        frames] over [conditioning frames | generated frames]."""
        cond, recorded = self._split_frames(examples, need_future=True)
        cpu_rng = torch.random.get_rng_state()  # fixed sampling noise without touching the training's random stream
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(seed)
        try:
            generated = self.predict_future(examples, num_inference_timesteps)["future_video"]
        finally:
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
        reconstructed = self.decode_latents(self.encode_clip(cond, recorded))[:, -self.future_frames :].cpu().numpy()

        def psnr(a, b):
            mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
            return float(10.0 * np.log10(255.0**2 / max(mse, 1e-8)))

        metrics = {
            "video_psnr": psnr(generated, recorded),
            "video_psnr_copy": psnr(np.repeat(cond[:, -1:], recorded.shape[1], axis=1), recorded),
            "video_psnr_vae": psnr(reconstructed, recorded),
        }
        rows = []
        for i in range(len(examples)):
            rows.append(np.concatenate([*cond[i], *recorded[i]], axis=1))
            rows.append(np.concatenate([*cond[i], *generated[i]], axis=1))
        return {"metrics": metrics, "grid": np.concatenate(rows, axis=0)}

    def trainer_eval_hook(self, get_batch, step: int, output_dir: str, is_main: bool = True) -> Dict[str, float]:
        """Called by the trainer on every rank each eval_interval: writes <output_dir>/samples/step_<step>.png
        (recorded over generated frames of fixed examples, half size) and returns the PSNRs (main process)."""
        examples = self._load_eval_examples(get_batch, is_main)
        if not is_main:
            return {}
        was_training = self.training
        self.eval()
        try:
            result = self.evaluate_future_video(examples)
        finally:
            self.train(was_training)
        out_dir = Path(output_dir) / "samples"
        out_dir.mkdir(parents=True, exist_ok=True)
        grid = Image.fromarray(result["grid"])
        grid.resize((grid.width // 2, grid.height // 2), Image.BILINEAR).save(out_dir / f"step_{step:07d}.png")
        with open(out_dir / f"step_{step:07d}.json", "w") as f:
            json.dump({"metrics": result["metrics"], "lang": [example["lang"] for example in examples]}, f, indent=1)
        return {f"eval/{key}": value for key, value in result["metrics"].items()}
