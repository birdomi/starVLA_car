# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
"""
QwenGR00T_MomentTCL: HAMLET's time-contrastive pre-stage for the moment tokens of QwenGR00T_Memory
(Koo et al., "HAMLET: Switch your Vision-Language-Action Model into a History-Aware Policy", arXiv 2510.00695, Sec. 3.2),
following the authors' code (github.com/myungkyuKoo/HAMLET-Isaac-GR00T: gr00t/model/gr00t_n1d6/tcl_head.py,
processing_gr00t_n1d6.py _tcl_augment_pil, sharded_single_step_dataset.py's -999 far negative).

The model is QwenGR00T_Memory (same VLM, moment tokens, memory module and DiT, so the checkpoint loads into
QwenGR00T_Memory as is) plus the TCL head. Only the moment tokens and the head train (trainer.freeze_modules freezes the
rest); the frozen VLM back-propagates into the moment tokens through their own positions (framework.memory.moment_pass:
kv_cache keeps that cheap).

Per sample (data config video_offsets [0, -999] per camera, camera-major: the step t and the loader's far negative,
datasets.FAR_NEGATIVE: a frame of the same episode >= datasets.vla_data.far_negative_min_distance frames away, uniform):
  anchor    frame t, all framework.num_views cameras, not augmented
  positive  frame t, every image through _tcl_augment (the official _tcl_augment_pil: mild jitter / blur / grayscale /
            gamma / black cutout / pixel noise)
  negative  the far frame, not augmented
z = L2-normalize(moment_to_repr(mean over the N moment outputs)), moment_to_repr = Linear(d, d) -> SiLU -> Linear(d, d)
(normal(0, 0.02) weights, zero biases); loss = CE([z_a . z_p, z_a . z_n] / tau, positive first), tau 0.07.
tcl.in_batch_negatives: true adds every other sample's positive and negative to the logits (off in the official code).

No action loss: use_action_head = False (the trainer then skips its action eval) and "loss" is the TCL loss.
"""

import random
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.VLM4A.QwenGR00T_Memory import Qwen_GR00T_Memory
from starVLA.model.tools import FRAMEWORK_REGISTRY

_TCL_DEFAULTS = {"temperature": 0.07, "in_batch_negatives": False}


def _tcl_augment(img, rnd: random.Random, nrng: np.random.Generator):
    """The official _tcl_augment_pil, step for step (its gates, ranges and order), on local RNGs."""
    pil = to_pil_preserve(img).convert("RGB")
    if rnd.random() > 0.5:
        pil = ImageEnhance.Brightness(pil).enhance(rnd.uniform(0.9, 1.1))
        pil = ImageEnhance.Contrast(pil).enhance(rnd.uniform(0.9, 1.1))
        pil = ImageEnhance.Color(pil).enhance(rnd.uniform(0.9, 1.1))
    if rnd.random() < 0.1:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=1))
    if rnd.random() < 0.05:
        pil = pil.convert("L").convert("RGB")
    if rnd.random() < 0.3:
        gamma = rnd.uniform(0.95, 1.05)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma) * 255.0
        pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rnd.random() < 0.1:
        arr = np.asarray(pil).copy()
        h, w = arr.shape[:2]
        eh = rnd.randint(int(0.05 * h), int(0.15 * h) + 1)
        ew = rnd.randint(int(0.05 * w), int(0.15 * w) + 1)
        y0 = rnd.randint(0, h - eh)
        x0 = rnd.randint(0, w - ew)
        arr[y0:y0 + eh, x0:x0 + ew] = 0
        pil = Image.fromarray(arr)
    if rnd.random() < 0.3:
        arr = np.asarray(pil, dtype=np.float32)
        noise = nrng.normal(0.0, 4.0, size=arr.shape).astype(np.float32)
        pil = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    return pil


@FRAMEWORK_REGISTRY.register("QwenGR00T_MomentTCL")
class Qwen_GR00T_MomentTCL(Qwen_GR00T_Memory):
    use_action_head = False

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__(config)
        tc = {**_TCL_DEFAULTS, **dict(self.config.framework.get("tcl", None) or {})}
        self.temperature = float(tc["temperature"])
        self.in_batch_negatives = bool(tc["in_batch_negatives"])
        d = self.qwen_vl_interface.model.config.hidden_size
        self.tcl_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))  # the official moment_to_repr
        for m in self.tcl_head:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, examples: List[dict] = None, **kwargs):
        if isinstance(examples, dict):
            raise ValueError("QwenGR00T_MomentTCL does not support datasets.vla_data.preprocess_in_workers")
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item())  # the trainer seeds torch per rank
        rnd, nrng = random.Random(seed), np.random.default_rng(seed)
        anchors, positives, negatives, langs = [], [], [], []
        for ex in examples:
            frames = self._frames(ex["image"])
            if len(frames) != 2:
                raise ValueError(f"QwenGR00T_MomentTCL needs 2 frames per camera (video_offsets [0, -999]), got {len(frames)}")
            anchors.append(frames[0])
            positives.append([_tcl_augment(im, rnd, nrng) for im in frames[0]])
            negatives.append(frames[1])
            langs.append(ex["lang"])

        _, _, moments = self._vlm_encode(anchors + positives + negatives, langs * 3, moment_grad=True, need_context=False)
        with torch.autocast("cuda", dtype=torch.float32):
            z = F.normalize(self.tcl_head(moments.float().mean(1)), dim=-1, eps=1e-8)
            za, zp, zn = z.chunk(3)
            b = za.shape[0]
            sim_ap = (za * zp).sum(-1, keepdim=True)
            sim_an = (za * zn).sum(-1, keepdim=True)
            if self.in_batch_negatives:
                cand = torch.cat([zp, zn], 0)                           # [2B, D]
                others = za @ cand.T                                    # [B, 2B]
                keep = torch.ones_like(others, dtype=torch.bool)
                idx = torch.arange(b, device=za.device)
                keep[idx, idx] = False
                keep[idx, b + idx] = False
                logits = torch.cat([sim_ap, sim_an, others[keep].view(b, -1)], 1) / self.temperature
            else:
                logits = torch.cat([sim_ap, sim_an], 1) / self.temperature  # [B, 2]: positive first
            labels = torch.zeros(b, dtype=torch.long, device=za.device)
            loss = F.cross_entropy(logits, labels)
        with torch.no_grad():
            return {
                "loss": loss,
                "tcl_loss": float(loss.item()),
                "tcl_acc": float((logits.argmax(1) == 0).float().mean().item()),
                "tcl_pos_sim": float(sim_ap.mean().item()),
                "tcl_neg_sim": float(sim_an.mean().item()),
            }

    def predict_action(self, examples: List[dict], **kwargs):
        raise NotImplementedError("QwenGR00T_MomentTCL only pre-trains the moment tokens; load its checkpoint into "
                                  "QwenGR00T_Memory to predict actions")
