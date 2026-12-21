# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
"""
Cosmos3Edge-Policy Framework — native action denoising in a world model.

Fine-tunes NVIDIA Cosmos3-Edge into a policy the way the official Cosmos3
post-training recipes do: the action chunk is a set of tokens *inside* the
generation tower, denoised with flow matching. There is no separate action head;
the pretrained (domain-aware) action projections of the backbone are reused.

Sequence seen by the backbone:

    [ text prompt | observation latent frame (clean) | state (clean) | action chunk (noisy) ]
      und tower     ----------------------- gen tower -----------------------------------

Architecture:
  images (multi-view, tiled) → Wan2.2 VAE → vision tokens ─┐
  instruction → JSON caption → text tokens (und tower)     ├→ Cosmos3 MoT (28 layers)
  state / noisy actions → action_proj_in → action tokens ──┘        │
                                             action_proj_out ← action token states
                                                    │
                                          velocity  v ≈ noise − action

Key differences from the other WM4A frameworks (e.g. CosmoPredict2GR00T):
  - No extra action-head parameters: actions go through the backbone itself.
  - Every denoising step is a full backbone pass (inference cost scales with
    ``num_inference_timesteps``).
  - By default only the action chunk is denoised. With ``framework.world_model.predict_future_video``
    a short future clip is denoised next to it (the base model's action "policy" mode)::

        [ text prompt | observation latent (clean) | future latents (noisy) | state (clean) | action chunk (noisy) ]

    and ``predict_action(..., return_future_video=True)`` also returns the generated frames.
  - With ``framework.world_model.past_frames`` the frames before the observation are encoded with it as one clip
    and condition the model as further clean latent frames (history).
  - With ``framework.action_model.action_loss_until_step`` (and predict_future_video) the action loss counts only
    in the first that many trainer steps; afterwards the action chunk stays in the sequence (noised as before) but
    its loss weight is 0, so the model trains on the future video only, as for samples without actions.
  - With ``framework.action_model.side_channel`` ({width, action_dim, state_dim, loss_weight, head_loss_weight}) the
    generation tower is widened by ``width`` channels (modules/world_model/cosmos3_side.py): one token per step holds
    the one ``action_heads`` head (e.g. SMPL-X, from ``world_model.init_checkpoint``, frozen) and the last
    ``action_dim`` dims of the action (e.g. the robot command) in the new channels; only the new blocks train, with
    the head's and the side action's losses.
  - With ``framework.action_model.action_heads`` ({name: width}) the action vector is several alternative outputs
    (e.g. joint targets | native controller tokens). Each head has its own encoder / decoder around the shared
    backbone, a training sample denoises one head picked at random, and ``predict_action(action_head=name)``
    samples that head alone (default: every head, each on its own).
"""

import time
import json
import sys
from pathlib import Path

_workspace_root = Path(__file__).parent.parent.parent.parent.parent
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import merge_framework_config
from starVLA.model.modules.world_model import get_world_model
from starVLA.model.modules.world_model.Cosmos3Edge import Cosmos3EdgeCheckpointMixin
from starVLA.model.modules.world_model.canvas import split_canvas
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils.trainer_tools import resize_images


@dataclass
class Cosmos3EdgePolicyDefaultConfig:
    """Cosmos3Edge-Policy default parameters."""

    name: str = "Cosmos3EdgePolicy"

    # === World Model backbone (Cosmos3-Edge) ===
    world_model: dict = field(
        default_factory=lambda: {
            "base_wm": "./playground/Pretrained_models/nvidia/Cosmos3-Edge",
            # Each camera view is resized to [H, W] (multiples of 32) and the views are
            # tiled into one canvas. One token per 32x32 pixels: 256x256 -> 64 tokens/view.
            "image_size": [256, 256],
            "view_layout": "horizontal",  # "horizontal" | "grid" | "top_wide" (+ canvas_size, top_height, view_fit)
            "view_point": "auto",  # "auto" | ego_view | third_person_view | wrist_view | concat_view
            "prompt_format": "json",  # "json": structured caption Cosmos3 was trained on | "plain"
            # Control frequency (Hz) of the action chunk; sets the temporal spacing of action tokens.
            "fps": 20,
            "train_und_tower": False,  # text tower stays frozen in the official recipes
            "train_gen_tower": True,
            "gradient_checkpointing": False,
            # Rows of the per-embodiment action projections. 30/31 are unused by the released
            # model; use e.g. "droid_lerobot" to start from a pretrained embodiment instead.
            "action_domain_id": 30,
            "state_domain_id": 31,
            "action_head_init": "keep",  # "keep" | "fresh"
            "save_frozen_weights": False,  # checkpoints hold trainable weights only
            # Joint video + action denoising: the dataloader's future clip (future_frames per camera, a multiple
            # of 4, at world_model.video_fps; datasets.vla_data.emit_frame_meta: true) is denoised next to the
            # action chunk at the same noise level.
            "predict_future_video": False,
            "future_frames": 4,
            # History: this many frames per camera before the observation (a multiple of 4, at video_fps) are
            # clean conditioning frames. The examples then carry them with `frame_offsets` (also at inference).
            "past_frames": 0,
            "video_loss_weight": 1.0,  # loss = action_loss + video_loss_weight * video_loss
            "eval_samples": 4,  # fixed examples of trainer_eval_hook (recorded vs generated future frames)
        }
    )

    # === Action denoising (flow matching on the backbone's own action tokens) ===
    action_model: dict = field(
        default_factory=lambda: {
            "action_dim": 7,
            "state_dim": 7,
            "action_horizon": 16,
            "future_action_window_size": 15,
            "past_action_window_size": 0,
            # Feed proprioception as one clean token in front of the action chunk.
            "use_state": True,
            # Noise levels drawn per observation in one training step.
            "repeated_diffusion_steps": 1,
            # sigma ~ shift(logit-normal): shift > 1 puts more weight on high noise.
            "noise_shift": 3.0,
            "num_inference_timesteps": 8,
            # Sampling grid sigma -> shift*sigma / (1 + (shift-1)*sigma) at inference (the Cosmos3 pipeline's `shift`);
            # 1.0 = the plain linear grid of the earlier runs.
            "inference_shift": 1.0,
            # trainer steps during which the action loss counts (None: always); after them video loss only
            "action_loss_until_step": None,
        }
    )


@FRAMEWORK_REGISTRY.register("Cosmos3EdgePolicy")
class Cosmos3Edge_Policy(Cosmos3EdgeCheckpointMixin, baseframework):
    """
    World-Model-for-Action framework using Cosmos3-Edge's native action tokens.

    Components:
      - Cosmos3-Edge MoT backbone (VAE + text tokenizer + joint und/gen transformer)
      - Flow matching on the action chunk, read out by the backbone's own
        domain-aware action projection
    """

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__()
        self.config = merge_framework_config(Cosmos3EdgePolicyDefaultConfig, config)

        self.backbone = get_world_model(config=self.config)
        # world_model.init_checkpoint: a trained checkpoint of this framework whose weights the model starts from (and,
        # when frozen, keeps: the slim checkpoints of this run leave them out and re-read them from here);
        # world_model.init_checkpoint_exclude: key prefixes not taken from it (e.g. heads this model replaces)
        init_checkpoint = self.config.framework.world_model.get("init_checkpoint", None)
        if init_checkpoint:
            state = torch.load(init_checkpoint, map_location="cpu", mmap=True)
            exclude = tuple(self.config.framework.world_model.get("init_checkpoint_exclude", None) or ())
            if exclude:
                state = {key: value for key, value in state.items() if not key.startswith(exclude)}
            result = torch.nn.Module.load_state_dict(self, state, strict=False)
            if result.unexpected_keys:
                raise RuntimeError(f"init_checkpoint {init_checkpoint} has weights this model lacks: {result.unexpected_keys[:5]}")
            logger.info(f"{len(state)} tensors from init_checkpoint {init_checkpoint}")

        am_cfg = self.config.framework.action_model
        # `action_horizon` is the single source of truth for chunk length.
        self.action_horizon = int(am_cfg.action_horizon)
        self.action_dim = int(am_cfg.action_dim)
        self.use_state = bool(am_cfg.get("use_state", True))
        self.repeated_diffusion_steps = int(am_cfg.get("repeated_diffusion_steps", 1))
        self.noise_shift = float(am_cfg.get("noise_shift", 3.0))
        self.num_inference_timesteps = int(am_cfg.get("num_inference_timesteps", 8))
        self.inference_shift = float(am_cfg.get("inference_shift", 1.0))
        # world_model.action_query_layers: the weight of the queries' L1 loss, and which chunk predict_action returns
        # ("direct": the queries' at the last denoising step; "flow": the denoised one). Both are in its result.
        self.direct_loss_weight = float(am_cfg.get("direct_loss_weight", 1.0))
        self.action_output = str(am_cfg.get("action_output", "direct"))
        if self.action_output not in ("direct", "flow"):
            raise ValueError(f"action_model.action_output must be 'direct' or 'flow', got {self.action_output!r}")

        if self.action_dim <= 0:
            raise ValueError("framework.action_model.action_dim must be positive")
        # Ordered slices of the action vector can have separately weighted losses.
        self.action_loss_heads = []
        start = 0
        for name, head in am_cfg.get("action_loss_heads", {}).items():
            width, weight = int(head["dim"]), float(head.get("weight", 1.0))
            if width <= 0 or not weight >= 0 or weight == float("inf"):
                raise ValueError(f"Invalid action loss head {name!r}")
            self.action_loss_heads.append((name, start, start + width, weight))
            start += width
        if self.action_loss_heads and (start != self.action_dim or not any(h[3] for h in self.action_loss_heads)):
            raise ValueError("action_loss_heads must cover the action vector and have at least one positive weight")
        # framework.action_model.action_heads: a sample carries one head (see forward); the loss heads are those heads.
        self.action_heads = list(self.backbone.action_head_slices)
        self.side_channel = self.backbone.side is not None
        if self.side_channel:  # one token per step: [the head's slice | the side slice], every sample both
            side_cfg = am_cfg.side_channel
            (name, (start, end)), = self.backbone.action_head_slices.items()
            self.action_loss_heads = [
                (name, start, end, float(side_cfg.get("head_loss_weight", 1.0))),
                (str(side_cfg.get("name", "side")), end, self.action_dim, float(side_cfg.get("loss_weight", 1.0))),
            ]
        elif self.action_heads:
            slices = [(name, *self.backbone.action_head_slices[name]) for name in self.action_heads]
            if not self.action_loss_heads:
                self.action_loss_heads = [(*head, 1.0) for head in slices]
            elif [head[:3] for head in self.action_loss_heads] != slices:
                raise ValueError("action_loss_heads must name the action_heads, with their widths, in their order")

        wm_cfg = self.config.framework.world_model
        self.predict_future_video = bool(self.backbone.predict_future_video)
        self.future_frames = int(wm_cfg.get("future_frames", 4))
        self.video_loss_weight = float(wm_cfg.get("video_loss_weight", 1.0))
        temporal = self.backbone.vae_scale_factor_temporal
        if self.predict_future_video and (self.future_frames <= 0 or self.future_frames % temporal):
            raise ValueError(
                f"framework.world_model.future_frames must be a positive multiple of {temporal} "
                f"(the VAE packs {temporal} frames into one latent frame), got {self.future_frames}."
            )
        self.past_frames = int(self.backbone.past_frames)
        self._eval_examples = None
        until = am_cfg.get("action_loss_until_step", None)
        self.action_loss_until_step = None if until is None else int(until)
        if self.action_loss_until_step is not None and not self.predict_future_video:
            raise ValueError("framework.action_model.action_loss_until_step needs framework.world_model.predict_future_video")
        self._trainer_step = 0

    def set_training_step(self, step: int) -> None:
        """Called by the trainer before every training step (completed optimizer steps, resume-safe)."""
        self._trainer_step = int(step)

    def _split_frames(self, examples: List[dict]) -> Tuple[Optional[list], list, Optional[list]]:
        """Images of the examples -> (past frames [B][p][V] or None, current views [B][V], future frames [B][n][V]
        or None), the past and the future oldest first.

        Examples with ``frame_offsets`` hold several frames per camera, camera-major, each at its offset in control
        steps from the observation: negative = history, 0 = the observation, positive = the future clip. Dataloader
        samples have them with datasets.vla_data.emit_frame_meta: true; a robot that serves a model with history
        sends its frame buffer the same way. Examples without ``frame_offsets`` hold the current frame of every
        camera only.
        """
        if "clip" in examples[0]:
            # canvases from the dataloader (datasets.vla_data.clip_canvas; the training step takes them whole, see
            # _stack_clips): back to the views, for the paths that take images (predict_action, the eval hook)
            past, current, future = [], [], []
            for example in examples:
                frames = {
                    int(step): [Image.fromarray(view) for view in split_canvas(
                        np.asarray(canvas), int(example["clip_views"]), self.backbone.canvas_layout)]
                    for step, canvas in zip(example["clip_offsets"], example["clip"])
                }
                past.append([frames[step] for step in sorted(frames) if step < 0])
                current.append(frames[0])
                future.append([frames[step] for step in sorted(frames) if step > 0])
            return (past if past[0] else None), current, (future if future[0] else None)
        if "frame_offsets" not in examples[0]:
            return None, [example["image"] for example in examples], None
        past, current, future = [], [], []
        for example in examples:
            images = example["image"]
            offsets = [int(offset) for offset in example["frame_offsets"]]
            steps = sorted(set(offsets))
            if len(offsets) != len(images) or 0 not in steps:
                raise ValueError(
                    f"`frame_offsets` {offsets} do not describe the {len(images)} images of the example as "
                    "frames around the observation at offset 0, per camera."
                )
            at = lambda step: [image for image, offset in zip(images, offsets) if offset == step]
            past.append([at(step) for step in steps if step < 0])
            current.append(at(0))
            future.append([at(step) for step in steps if step > 0])
        return (past if past[0] else None), current, (future if future[0] else None)

    def _check_clip(self, example: dict, need_future: bool) -> None:
        """The frames around the observation must be the clip the model is configured for."""
        steps = sorted({int(offset) for offset in example["frame_offsets"]})
        before, after = [-step for step in steps if step < 0][::-1], [step for step in steps if step > 0]
        stride = (before or after or [0])[0]
        even = lambda offsets: all(step == stride * (i + 1) for i, step in enumerate(offsets))
        if len(before) != self.past_frames or not even(before):
            raise ValueError(
                f"The examples' past frames are at offsets {[-step for step in before]}; "
                f"framework.world_model.past_frames={self.past_frames} needs that many evenly spaced ones."
            )
        if need_future and (len(after) != self.future_frames or not even(after)):
            raise ValueError(
                f"The dataloader's future frames are at offsets {after}; framework.world_model.future_frames="
                f"{self.future_frames} needs that many, evenly spaced like the past ones."
            )
        if stride:
            clip_fps = self.backbone.fps / stride
            if abs(clip_fps - self.backbone.video_fps) > 1e-3 * clip_fps:
                raise ValueError(
                    f"Frames every {stride} steps of a {self.backbone.fps:g} Hz action chunk are {clip_fps:.4f} fps, "
                    f"but framework.world_model.video_fps is {self.backbone.video_fps:g}."
                )

    def _clip_frames(self, examples: List[dict], need_future: bool) -> Tuple[Optional[list], list, Optional[list]]:
        """_split_frames + the checks: (past, current, future) as the model takes them (None where it takes none)."""
        past, current, future = self._split_frames(examples)
        if self.past_frames and past is None:
            raise ValueError(
                f"framework.world_model.past_frames={self.past_frames}: the examples need the {self.past_frames} "
                "frames before the observation and `frame_offsets` (datasets.vla_data.emit_frame_meta: true)."
            )
        if need_future and future is None:
            raise ValueError(
                "framework.world_model.predict_future_video needs the future clip: a data config with future video "
                "frames and datasets.vla_data.emit_frame_meta: true."
            )
        if self.past_frames or need_future:
            self._check_clip(examples[0], need_future)
        return (past if self.past_frames else None), current, (future if need_future else None)

    def _stack_clips(self, examples: List[dict], need_future: bool) -> Tuple[torch.Tensor, int, int]:
        """Examples with the canvases composed by the dataloader (datasets.vla_data.clip_canvas) ->
        (clips uint8 [B, T, H, W, 3] = the frames the model takes, oldest first; the number of them before the
        observation; the number of views in a canvas)."""
        self._check_clip(examples[0], need_future)
        steps = [int(step) for step in examples[0]["clip_offsets"]]
        keep = [
            index for index, step in enumerate(steps)
            if step == 0 or (step < 0 and self.past_frames) or (step > 0 and need_future)
        ]
        if any([int(step) for step in example["clip_offsets"]] != steps for example in examples):
            raise ValueError("the examples of a batch hold clips at different frame offsets")
        clips = torch.from_numpy(np.stack([np.asarray(example["clip"]) for example in examples]))
        if len(keep) != len(steps):
            clips = clips[:, keep]
        return clips, sum(steps[index] < 0 for index in keep), int(examples[0]["clip_views"])

    @staticmethod
    @torch.no_grad()
    def _jitter_clips(clips: torch.Tensor, examples: List[dict]) -> torch.Tensor:
        """The examples' ColorJitter draws (datasets.vla_data.color_jitter_in_model: one per example, for all its
        frames and views) applied to the clips uint8 [B, T, H, W, 3] on their device: torchvision's operations, as
        the dataloader applies them per PIL image otherwise (within 1 / 255 per operation)."""
        import torchvision.transforms.functional as TF

        operations = (TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue)
        frames = clips.permute(0, 1, 4, 2, 3).float().div_(255.0)  # [B, T, 3, H, W] in [0, 1]
        jittered = []
        for clip, example in zip(frames, examples):
            draw = example["color_jitter"]
            for index in draw["order"]:
                if draw["factors"][index] is not None:
                    clip = operations[index](clip, float(draw["factors"][index]))
            jittered.append(clip)
        frames = torch.stack(jittered).mul_(255.0).round_().clamp_(0, 255).to(torch.uint8)
        return frames.permute(0, 1, 3, 4, 2)

    def _stack_state(self, examples: List[dict], device) -> Optional[torch.Tensor]:
        if not self.use_state:
            return None
        if "state" not in examples[0]:
            # A policy trained with a state token must also get one at inference (and vice versa).
            raise ValueError(
                "framework.action_model.use_state is true but the examples carry no `state`. "
                "Set datasets.vla_data.include_state: true, or framework.action_model.use_state: false."
            )
        state = np.array([np.asarray(example["state"]) for example in examples], dtype=np.float32)
        return torch.from_numpy(state.reshape(len(examples), -1)).to(device)

    def _sample_sigma(self, batch_size: int, device) -> torch.Tensor:
        """Noise level in (0, 1): logit-normal, then shifted towards high noise."""
        sigma = torch.sigmoid(torch.randn(batch_size, device=device))
        return self.noise_shift * sigma / (1.0 + (self.noise_shift - 1.0) * sigma)

    def forward(self, examples: List[dict] = None, **kwargs) -> Tuple:
        instructions = [example["lang"] for example in examples]
        actions = [example["action"] for example in examples]

        # Step 1: World model input encoding (VAE latents + prompt tokens)
        encode_start = time.perf_counter()
        if "clip" in examples[0]:  # canvases from the dataloader workers
            clips, num_past, num_views = self._stack_clips(examples, need_future=self.predict_future_video)
            if "color_jitter" in examples[0]:  # the dataloader left the augmentation to the GPU
                clips = self._jitter_clips(clips.to(self.backbone._latents_mean.device), examples)
            wm_inputs = self.backbone.build_inputs(
                images=None,
                instructions=instructions,
                num_action_frames=self.action_horizon,
                clips=clips,
                num_past_frames=num_past,
                num_views=num_views,
            )
        else:
            past_images, batch_images, future_images = self._clip_frames(
                examples, need_future=self.predict_future_video
            )
            wm_inputs = self.backbone.build_inputs(
                images=batch_images,
                instructions=instructions,
                num_action_frames=self.action_horizon,
                future_images=future_images,
                past_images=past_images,
            )
        future_latents = wm_inputs.pop("future_latents", None)  # [B, C, future_frames / 4, h, w]
        device = wm_inputs["input_ids"].device
        if device.type == "cuda":
            torch.cuda.synchronize(device)  # timing/encode: stacking the clips, the color jitter, the VAE, the tokenizer
        encode_seconds = time.perf_counter() - encode_start

        actions = torch.from_numpy(np.array(actions, dtype=np.float32)).to(device)
        if actions.ndim != 3 or actions.shape[-1] != self.action_dim:
            raise ValueError(f"Expected [batch, ticks, {self.action_dim}] actions, got {tuple(actions.shape)}")
        if actions.shape[1] < self.action_horizon:
            raise ValueError(
                f"The dataloader provides {actions.shape[1]} action steps per sample but "
                f"framework.action_model.action_horizon is {self.action_horizon}."
            )
        actions_target = actions[:, -self.action_horizon :, :]
        state = self._stack_state(examples, device)
        # datasets.<split>.sample_weights: each sample's action loss is weighted by its "loss_weight" (data quality);
        # the losses below are then weighted means over the batch (the video loss stays unweighted)
        loss_weight = None
        if "loss_weight" in examples[0]:
            loss_weight = torch.tensor([float(example["loss_weight"]) for example in examples], dtype=torch.float32,
                                       device=device)

        repeats = self.repeated_diffusion_steps
        if repeats > 1:
            wm_inputs = {key: value.repeat(repeats, *([1] * (value.dim() - 1))) for key, value in wm_inputs.items()}
            actions_target = actions_target.repeat(repeats, 1, 1)
            state = state.repeat(repeats, 1) if state is not None else None
            loss_weight = loss_weight.repeat(repeats) if loss_weight is not None else None
            if future_latents is not None:
                future_latents = future_latents.repeat(repeats, 1, 1, 1, 1)

        # Step 2: Noise the action chunk: x_sigma = (1 - sigma) * x0 + sigma * noise
        noise = torch.randn_like(actions_target)
        sigma = self._sample_sigma(actions_target.shape[0], device)
        sigma_ = sigma.view(-1, 1, 1)
        noisy_actions = (1.0 - sigma_) * actions_target + sigma_ * noise
        velocity_target = noise - actions_target

        # The future latents get the actions' noise level (one sigma per sample, as in the base model)
        noisy_future, video_target = None, None
        if future_latents is not None:
            video_noise = torch.randn_like(future_latents)
            video_sigma = sigma.view(-1, 1, 1, 1, 1)
            noisy_future = (1.0 - video_sigma) * future_latents + video_sigma * video_noise
            video_target = video_noise - future_latents

        # action_heads: one head per sample, at random, every head equally often in the batch
        action_head = None
        if self.action_heads and not self.side_channel:
            action_head = torch.randperm(actions_target.shape[0], device=device) % len(self.action_heads)

        # Step 3: Joint und/gen forward; the backbone predicts the action (and video) velocity
        with torch.autocast("cuda", dtype=torch.bfloat16):
            wm_outputs = self.backbone(
                **wm_inputs, noisy_actions=noisy_actions, sigma=sigma, state=state, noisy_future_latents=noisy_future,
                action_head=action_head,
            )

        velocity = wm_outputs.action_velocity.float()
        metrics = {}

        def batch_mean(per_sample, own=None):
            # mean over the samples a loss term covers (own: the samples of one action head), weighted by loss_weight
            weight = torch.ones_like(per_sample) if own is None else own
            if loss_weight is None:
                return (per_sample * weight).sum() / weight.sum().clamp(min=1.0)
            weight = weight * loss_weight
            return (per_sample * weight).sum() / weight.sum().clamp(min=1e-6)

        if loss_weight is not None:
            metrics["mean_loss_weight"] = float(loss_weight.mean())
        if action_head is not None:  # a sample counts for its own head only
            error = (velocity - velocity_target).pow(2)
            head_losses = []
            for index, (_, start, end, _) in enumerate(self.action_loss_heads):
                own = (action_head == index).float()
                head_losses.append(batch_mean(error[..., start:end].mean(dim=(1, 2)), own))
        elif self.action_loss_heads:
            error = (velocity - velocity_target).pow(2)
            head_losses = [batch_mean(error[..., start:end].mean(dim=(1, 2))) for _, start, end, _ in self.action_loss_heads]
        if self.action_loss_heads:
            action_loss = sum(head[3] * loss for head, loss in zip(self.action_loss_heads, head_losses))
            metrics.update({f"{head[0]}_action_loss": float(loss.detach()) for head, loss in zip(self.action_loss_heads, head_losses)})
        else:
            action_loss = batch_mean((velocity - velocity_target).pow(2).mean(dim=(1, 2)))
        metrics["action_loss"] = action_loss
        metrics["timing/encode"] = encode_seconds
        if wm_outputs.action_direct is not None:  # world_model.action_query_layers: the clean chunk, L1
            error = (wm_outputs.action_direct.float() - actions_target).abs()
            direct_loss = 0.0
            for index, (name, start, end, weight) in enumerate(self.action_loss_heads):
                own = (action_head == index).float()
                head_loss = batch_mean(error[..., start:end].mean(dim=(1, 2)), own)
                metrics[f"{name}_direct_loss"] = float(head_loss.detach())
                direct_loss = direct_loss + weight * head_loss
            action_loss = action_loss + self.direct_loss_weight * direct_loss  # flow + direct, as one action term
            metrics["loss"] = action_loss
        if video_target is not None:
            video_loss = F.mse_loss(wm_outputs.video_velocity.float(), self.backbone._patchify(video_target)[0])
            metrics["video_loss"] = float(video_loss.detach())
            action_weight = 1.0
            if self.action_loss_until_step is not None and self._trainer_step >= self.action_loss_until_step:
                action_weight = 0.0  # video only; the zero-weighted term keeps every parameter in the graph (DDP)
            metrics["action_loss_weight"] = action_weight
            metrics["loss"] = action_weight * action_loss + self.video_loss_weight * video_loss
        return metrics

    @torch.inference_mode()
    def predict_action(self, examples: List[dict], **kwargs) -> np.ndarray:
        """Sample the action chunk. With ``predict_future_video`` the future latents are denoised with it, and
        ``return_future_video=True`` adds ``future_video`` (uint8 [B, future_frames, H, W, 3], the tiled views) and
        ``future_latents`` to the result.

        With ``framework.action_model.action_heads``, ``action_head=name`` samples that head alone: the other
        heads' slices of ``normalized_actions`` are NaN. Without it every head is sampled, each on its own (the
        batch is repeated per head), and the future video is the one generated next to the first head."""
        if type(examples) is not list:
            examples = [examples]
        past_images, current_images, _ = self._clip_frames(examples, need_future=False)
        batch_images = [to_pil_preserve(views) for views in current_images]
        if past_images is not None:
            past_images = to_pil_preserve(past_images)
        instructions = [example["lang"] for example in examples]

        # "native": the training frames reach the canvas at the cameras' own resolution (view_fit crops / resizes)
        train_obs_image_size = getattr(self.config.datasets.vla_data, "obs_image_size", None)
        if train_obs_image_size and train_obs_image_size != "native":
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)
            if past_images is not None:
                past_images = resize_images(past_images, target_size=train_obs_image_size)

        wm_inputs = self.backbone.build_inputs(
            images=batch_images,
            instructions=instructions,
            num_action_frames=self.action_horizon,
            past_images=past_images,
        )
        device = wm_inputs["input_ids"].device
        state = self._stack_state(examples, device)

        batch_size = len(examples)
        action_head, head_names = None, []
        if self.action_heads and not self.side_channel:
            head_names = [kwargs["action_head"]] if kwargs.get("action_head") else self.action_heads
            if any(name not in self.action_heads for name in head_names):
                raise ValueError(f"action_head must be one of {self.action_heads}, got {kwargs['action_head']!r}")
            action_head = torch.tensor([self.action_heads.index(name) for name in head_names], device=device)
            action_head = action_head.repeat_interleave(batch_size)  # [samples of the first head | of the second | ...]
            repeats = len(head_names)
            wm_inputs = {key: value.repeat(repeats, *([1] * (value.dim() - 1))) for key, value in wm_inputs.items()}
            state = state.repeat(repeats, 1) if state is not None else None
            batch_size *= repeats
        elif kwargs.get("action_head"):
            raise ValueError("action_head needs framework.action_model.action_heads")
        num_steps = int(kwargs.get("num_inference_timesteps") or self.num_inference_timesteps)
        # Same grid as the Cosmos3 pipeline's native flow schedule: 1 - 1/1000 → 0.
        sigmas = torch.linspace(1.0 - 1.0 / 1000.0, 0.0, num_steps + 1, device=device)
        shift = self.inference_shift
        sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)  # identity at shift 1
        if kwargs.get("sigmas") is not None:  # an explicit noise schedule: [first, ..., 0]
            sigmas = torch.as_tensor(kwargs["sigmas"], dtype=torch.float32, device=device)
            num_steps = len(sigmas) - 1
        # action_feedback: each step moves the noisy chunk towards the queries' direct chunk instead of along the
        # flow velocity (the direct chunk as the clean estimate), so the next pass refines the queries' own output
        action_feedback = bool(kwargs.get("action_feedback", False))
        # direct_after_flow: denoise the chunk (and the future latents) with the flow over all the steps, then one more
        # pass at the schedule's last noise level (0) whose query chunk is the result
        direct_after_flow = bool(kwargs.get("direct_after_flow", False))

        actions = torch.randn(batch_size, self.action_horizon, self.action_dim, device=device)
        future, grid = None, None
        if self.predict_future_video:
            latents = wm_inputs["vision_latents"]
            num_latents = self.future_frames // self.backbone.vae_scale_factor_temporal
            future = torch.randn(batch_size, latents.shape[1], num_latents, *latents.shape[3:], device=device)
            patch = self.backbone.patch_size
            grid = (num_latents, latents.shape[3] // patch, latents.shape[4] // patch)
        for i in range(num_steps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                wm_outputs = self.backbone(
                    **wm_inputs,
                    noisy_actions=actions,
                    sigma=sigmas[i].expand(batch_size),
                    state=state,
                    noisy_future_latents=future,
                    action_head=action_head,
                )
            velocity = wm_outputs.action_velocity.float()
            direct = wm_outputs.action_direct  # the queries' chunk at this step's noise level
            if action_feedback:
                if direct is None:
                    raise ValueError("action_feedback needs world_model.action_query_layers")
                velocity = (actions - direct.float()) / sigmas[i]
            actions = actions + (sigmas[i + 1] - sigmas[i]) * velocity
            if future is not None:
                video_velocity = self.backbone.unpatchify(wm_outputs.video_velocity.float(), grid)
                future = future + (sigmas[i + 1] - sigmas[i]) * video_velocity
        if direct_after_flow:
            if direct is None:
                raise ValueError("direct_after_flow needs world_model.action_query_layers")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                direct = self.backbone(
                    **wm_inputs,
                    noisy_actions=actions,
                    sigma=sigmas[-1].expand(batch_size),
                    state=state,
                    noisy_future_latents=future,
                    action_head=action_head,
                ).action_direct

        if head_names:  # every sampled head's slice from its own run
            batch_size = len(examples)
            merged = torch.full((batch_size, *actions.shape[1:]), float("nan"), device=device)
            for run, name in enumerate(head_names):
                start, end = self.backbone.action_head_slices[name]
                merged[..., start:end] = actions[run * batch_size : (run + 1) * batch_size, :, start:end]
            actions = merged
            if direct is not None:
                merged = torch.full_like(actions, float("nan"))
                for run, name in enumerate(head_names):
                    start, end = self.backbone.action_head_slices[name]
                    merged[..., start:end] = direct[run * batch_size : (run + 1) * batch_size, :, start:end].float()
                direct = merged
            wm_inputs["vision_latents"] = wm_inputs["vision_latents"][:batch_size]
            future = future[:batch_size] if future is not None else None

        normalized_actions = actions.detach().cpu().numpy()
        outputs = {"normalized_actions": normalized_actions}
        if direct is not None:
            outputs["flow_actions"] = normalized_actions
            outputs["direct_actions"] = direct.detach().float().cpu().numpy()
            normalized_actions = outputs["normalized_actions"] = outputs[f"{self.action_output}_actions"]
        if future is not None and kwargs.get("return_future_video", False):
            # the causal VAE decodes the clip from its first latent frame: [past | observation | future]
            frames = self.backbone.decode_latents(torch.cat([wm_inputs["vision_latents"], future], dim=2))
            outputs["future_video"] = frames[:, -self.future_frames :].cpu().numpy()
            outputs["future_latents"] = future.cpu().numpy()
        return outputs

    # ------------------------------------------------------------------
    # Future-video samples during training
    # ------------------------------------------------------------------

    def _load_eval_examples(self, get_batch, is_main: bool) -> List[dict]:
        """Fixed examples of trainer_eval_hook: datasets.val_data (normalised with the training statistics) when
        configured, else the first training batch. The datasets are built on every rank (their constructor has a
        barrier); the frames are only decoded on the main process."""
        if self._eval_examples is not None:
            return self._eval_examples
        num = int(self.config.framework.world_model.get("eval_samples", 4))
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
    def evaluate_future_video(self, examples: List[dict], seed: int = 0) -> dict:
        """Sample actions + future frames for dataloader examples and compare them with the recorded ones.

        Returns {"metrics", "grid"}: PSNR of the generated future frames (``video_psnr``), of the observation held
        still (``video_psnr_copy``: no motion predicted) and of the VAE's reconstruction of the recorded clip
        (``video_psnr_vae``: the ceiling), the action RMSE in normalised units, and an image with, per example, the
        recorded [observation | future frames] over the generated ones (the tiled views).
        """
        if not self.predict_future_video:
            raise ValueError("evaluate_future_video needs framework.world_model.predict_future_video.")
        past, current, future = self._clip_frames(examples, need_future=True)
        backbone = self.backbone
        cpu_rng = torch.random.get_rng_state()  # fixed sampling noise without touching the training's random stream
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(seed)
        try:
            outputs = self.predict_action(examples, return_future_video=True)
        finally:
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

        generated = outputs["future_video"]  # [B, n, H, W, 3]
        recorded = np.stack([[backbone._compose_canvas(views) for views in clip] for clip in future])
        observed = np.stack([backbone._compose_canvas(views) for views in current])
        clip = backbone.decode_latents(backbone._encode_clips(current, future, past))
        reconstructed = clip[:, -self.future_frames :].cpu().numpy()
        actions = np.stack([np.asarray(example["action"], dtype=np.float32)[-self.action_horizon :] for example in examples])

        def psnr(a, b):
            mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
            return float(10.0 * np.log10(255.0**2 / max(mse, 1e-8)))

        metrics = {
            "video_psnr": psnr(generated, recorded),
            "video_psnr_copy": psnr(np.repeat(observed[:, None], recorded.shape[1], axis=1), recorded),
            "video_psnr_vae": psnr(reconstructed, recorded),
            "action_rmse": float(np.sqrt(np.mean((outputs["normalized_actions"] - actions) ** 2))),
        }
        for name, start, end, _ in self.action_loss_heads:
            error = (outputs["normalized_actions"] - actions)[..., start:end]
            metrics[f"action_rmse_{name}"] = float(np.sqrt(np.mean(error**2)))
        for kind in ("flow", "direct"):  # world_model.action_query_layers: both chunks
            if f"{kind}_actions" in outputs:
                metrics[f"action_rmse_{kind}"] = float(np.sqrt(np.mean((outputs[f"{kind}_actions"] - actions) ** 2)))
        rows = []
        for i in range(len(examples)):
            rows.append(np.concatenate([observed[i], *recorded[i]], axis=1))
            rows.append(np.concatenate([observed[i], *generated[i]], axis=1))
        return {
            "metrics": metrics, "grid": np.concatenate(rows, axis=0),
            "actions": {"predicted": np.asarray(outputs["normalized_actions"], dtype=np.float32), "recorded": actions},
        }

    def trainer_eval_hook(self, get_batch, step: int, output_dir: str, is_main: bool = True) -> Dict[str, float]:
        """Called by the trainer on every rank each eval_interval. Joint video + action models write
        <output_dir>/samples/step_<step>.png (recorded vs generated future frames of fixed examples, half size)
        and return the metrics of :meth:`evaluate_future_video` (main process)."""
        if not self.predict_future_video:
            return {}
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
        # the action chunks (normalised, [B, horizon, action_dim]) and what identifies each example, to draw them later
        arrays = dict(result["actions"])
        if "state" in examples[0]:
            arrays["state"] = np.stack([np.asarray(example["state"], dtype=np.float32) for example in examples])
        for key in ("robot_tag", "sample_key", "lang"):
            if key in examples[0]:
                arrays[key] = np.array([str(example[key]) for example in examples])
        np.savez(out_dir / f"step_{step:07d}_actions.npz", **arrays)
        return {f"eval/{key}": value for key, value in result["metrics"].items()}


if __name__ == "__main__":
    import argparse
    import os

    from omegaconf import OmegaConf
    from PIL import Image

    if os.getenv("DEBUGPY_ENABLE", "0") == "1":
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        print("Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/modelExtensions/Cosmos3Edge/train_files/starvla_cosmos3edge_libero.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    cfg.framework.name = "Cosmos3EdgePolicy"

    model: Cosmos3Edge_Policy = Cosmos3Edge_Policy(cfg)
    print(model)

    action_dim = int(cfg.framework.action_model.action_dim)
    state_dim = int(cfg.framework.action_model.state_dim)
    horizon = int(cfg.framework.action_model.action_horizon)

    image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    sample = {
        "action": np.random.uniform(-1, 1, size=(horizon, action_dim)).astype(np.float16),
        "image": [image, image],
        "lang": "This is a fake instruction for testing.",
        "state": np.random.uniform(-1, 1, size=(1, state_dim)).astype(np.float16),
    }
    sample2 = sample.copy()
    sample2["lang"] = "Another fake instruction for testing."

    batch = [sample, sample2]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    forward_output = model(batch)
    action_loss = forward_output["action_loss"]
    print(f"Action Loss: {action_loss.item()}")

    predict_output = model.predict_action(examples=[sample])
    normalized_actions = predict_output["normalized_actions"]
    print(f"Predicted Action: {normalized_actions}")

    print("Finished")
