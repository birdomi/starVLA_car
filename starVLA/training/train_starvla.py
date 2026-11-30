# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).
"""

# Standard Library
import argparse
import json
import contextlib
import os
import time
from pathlib import Path
from typing import Tuple

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist

# NPU support: import torch_npu and enable automatic CUDA→NPU mapping.
# On GPU-only environments this is a no-op (ImportError is silently ignored).
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    pass

import wandb
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import DistributedType, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, get_scheduler

# Local Modules
from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups, setup_optimizer_and_scheduler, normalize_dotlist_args

def _preset_grad_accum_env():
    """Accelerator and DeepSpeedPlugin read the accumulation factor from
    ACCELERATE_GRADIENT_ACCUMULATION_STEPS when they are constructed (module
    import, before the yaml is parsed), so mirror cfg.trainer.gradient_accumulation_steps
    into that env var here. Without this the yaml value was silently ignored
    (global batch = per_device x world only)."""
    import sys

    if os.environ.get("ACCELERATE_GRADIENT_ACCUMULATION_STEPS"):
        return
    try:
        if "--config_yaml" in sys.argv:
            _cfg = OmegaConf.load(sys.argv[sys.argv.index("--config_yaml") + 1])
            gas = int(_cfg.trainer.get("gradient_accumulation_steps", 1) or 1)
            if gas > 1:
                os.environ["ACCELERATE_GRADIENT_ACCUMULATION_STEPS"] = str(gas)
    except Exception as e:  # never block training on this convenience
        print(f"[train_starvla] could not preset ACCELERATE_GRADIENT_ACCUMULATION_STEPS: {e}")


_preset_grad_accum_env()
deepspeed_plugin = DeepSpeedPlugin()
# Long process-group timeout: rank 0 may spend >30 min computing dataset
# statistics while the other ranks wait at a barrier (default 30 min killed them).
from datetime import timedelta
from accelerate.utils import InitProcessGroupKwargs
accelerator = Accelerator(
    deepspeed_plugin=deepspeed_plugin,
    kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(hours=int(os.environ.get("STARVLA_PG_TIMEOUT_HOURS", "3"))))],
)
accelerator.print(accelerator.state)

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


def load_fast_tokenizer():
    return AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

    return output_dir


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    if dist.is_initialized():
        dist.barrier()
    return vla_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler.

    cfg.trainer.optimizer.name selects the optimizer:
      - "AdamW" (default): fused AdamW over the lr groups.
      - "Muon": 2D matrix (non-embedding) params get torch.optim.Muon updates
        at cfg.trainer.optimizer.muon_lr; embeddings/non-2D params get AdamW
        at the group lr (single facade object, see trainer_utils/muon.py).
        Muon needs FULL per-matrix grads on every rank — run with DeepSpeed
        ZeRO stage 0 (ACCELERATE_DEEPSPEED_ZERO_STAGE=0), not ZeRO 1/2/3.
    """
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer_name = str(cfg.trainer.optimizer.get("name", "AdamW")).lower()

    if optimizer_name == "muon":
        from starVLA.training.trainer_utils.muon import MuonAdamW

        muon_lr = float(cfg.trainer.optimizer.get("muon_lr", 0.02))
        muon_wd = float(cfg.trainer.optimizer.get("muon_weight_decay", 0.0))
        # Restrict Muon to these lr groups (by group name); every other group is
        # pure AdamW at its group lr. Unset/empty -> Muon on all groups (legacy).
        muon_modules = cfg.trainer.optimizer.get("muon_modules", None)
        muon_modules = set(muon_modules) if muon_modules else None
        embedding_param_ids = {
            id(p) for m in model.modules() if isinstance(m, torch.nn.Embedding) for p in m.parameters()
        }
        split_groups = []
        for group in param_groups:
            group_uses_muon = muon_modules is None or group.get("name", "base") in muon_modules
            if group_uses_muon:
                muon_params = [p for p in group["params"] if p.ndim == 2 and id(p) not in embedding_param_ids]
                adam_params = [p for p in group["params"] if p.ndim != 2 or id(p) in embedding_param_ids]
            else:
                muon_params, adam_params = [], list(group["params"])
            if muon_params:
                split_groups.append(
                    {"params": muon_params, "lr": muon_lr, "weight_decay": muon_wd,
                     "use_muon": True, "name": f"{group.get('name', 'base')}_muon"}
                )
            if adam_params:
                split_groups.append(
                    {"params": adam_params, "lr": group["lr"], "use_muon": False,
                     "betas": tuple(cfg.trainer.optimizer.betas),
                     "eps": cfg.trainer.optimizer.eps,
                     "weight_decay": cfg.trainer.optimizer.weight_decay,
                     "name": f"{group.get('name', 'base')}_adam"}
                )
        optimizer = MuonAdamW(split_groups)
    else:
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=cfg.trainer.learning_rate.base,
            betas=tuple(cfg.trainer.optimizer.betas),
            weight_decay=cfg.trainer.optimizer.weight_decay,
            eps=cfg.trainer.optimizer.eps,
            fused=True,
        )

    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    # Strip keys unknown to transformers' get_scheduler before passing kwargs.
    sched_kwargs = {k: v for k, v in cfg.trainer.scheduler_specific_kwargs.items()}
    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=sched_kwargs,
    )

    return optimizer, lr_scheduler


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        # Save config snapshots upfront so that even if a later setup step
        # (ckpt load / DeepSpeed init / dataloader build) crashes, the
        # produced run dir is still introspectable / from_pretrained-able.
        self._save_initial_configs()

        self._init_checkpointing()
        self._adjust_lr_scheduler_for_resume()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)
        self.print_trainable_parameters(self.model)

        self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
        )

        self._install_grad_norm_probe()
        self._install_nonfinite_guard()
        self._unpin_cpu_affinity()
        self._init_wandb()

    def _unpin_cpu_affinity(self):
        """Widen this rank's CPU affinity back to all CPUs.

        Something in the distributed init pins each rank to its GPU's NUMA
        node (e.g. cpus 16-31,48-63 for GPUs 4-7). Fork-based dataloader
        workers inherit that mask, so 4 ranks x N workers end up crammed on
        16 physical cores while the other half idles, starving the rank's
        Python/launch thread (VLM forward went 1.4s -> 8s). Must run AFTER
        distributed init and BEFORE the dataloader workers are forked.
        """
        try:
            n = os.cpu_count()
            before = os.sched_getaffinity(0)
            if len(before) < n:
                os.sched_setaffinity(0, set(range(n)))
                logger.info(f"CPU affinity widened from {len(before)} to {n} cpus (workers inherit)")
        except Exception as e:
            logger.warning(f"could not reset CPU affinity: {e}")
        # Rank-process-only intra-op threads. Keep OMP_NUM_THREADS=1 in the
        # environment so forked dataloader workers stay single-threaded
        # (64 workers x 8 OMP threads previously pushed load avg to ~170).
        main_threads = int(os.environ.get("STARVLA_MAIN_TORCH_THREADS", "0") or 0)
        if main_threads > 0:
            torch.set_num_threads(main_threads)
            logger.info(f"torch intra-op threads for this rank set to {main_threads}")

    def _install_grad_norm_probe(self):
        """Accumulate the squared grad norm during backward via hooks.

        Needed because with DeepSpeed accelerator.backward() also runs
        engine.step(), which zeroes p.grad before the trainer can read it.
        Hooks fire per-parameter as its grad is finalized, so the sum is
        complete when backward returns. Norm is pre-clip; at ZeRO-0/DDP the
        hooked grads are the local (pre/mid-allreduce) grads, which is a
        fine monitoring signal.
        """
        self._grad_sq = None

        def _hook(p):
            if p.grad is not None:
                v = p.grad.detach().float().pow(2).sum()
                self._grad_sq = v if self._grad_sq is None else self._grad_sq + v

        n = 0
        for p in self.model.parameters():
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(_hook)
                n += 1
        logger.info(f"grad-norm probe installed on {n} trainable tensors")

    def _install_nonfinite_guard(self):
        """trainer.skip_nonfinite_steps: skip the optimizer step whenever a gradient is inf / NaN.

        DeepSpeed ZeRO-1/2 checks the gradients for overflow only under fp16 (loss scaling). Under bf16 a single inf /
        NaN gradient goes straight into AdamW and every parameter stays NaN from then on (car_v3_b1024, 10-29: NaN
        from step ~2450 on). The guard runs ZeRO's own overflow check before each step (all-reduced over the
        data-parallel group, so every rank skips together); on overflow ZeRO zeroes the gradients and returns without
        updating, exactly as for an fp16 overflow. Note accelerator.backward() already calls engine.step()."""
        self._nonfinite_skips = None
        if not getattr(self.config.trainer, "skip_nonfinite_steps", False):
            return
        wrapped = getattr(self.accelerator, "deepspeed_engine_wrapped", None)
        zero_opt = getattr(getattr(wrapped, "engine", None), "optimizer", None)
        if zero_opt is None or not hasattr(zero_opt, "check_overflow"):
            logger.warning("trainer.skip_nonfinite_steps: no DeepSpeed ZeRO optimizer, guard not installed")
            return
        self._nonfinite_skips = 0
        step = zero_opt.step

        def guarded_step(*args, **kwargs):
            zero_opt.check_overflow()
            if zero_opt.overflow:
                self._nonfinite_skips += 1
                if self.accelerator.is_main_process:
                    logger.warning(f"non-finite gradient at step {self.completed_steps + 1}: optimizer step skipped "
                                   f"({self._nonfinite_skips} so far)")
            return step(*args, **kwargs)

        zero_opt.step = guarded_step
        logger.info("trainer.skip_nonfinite_steps: the ZeRO optimizer step skips inf / NaN gradients")

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """Initialize Weights & Biases (best-effort; must not block training)."""
        self._wandb_enabled = False
        if os.environ.get("WANDB_MODE") == "disabled" or os.environ.get("WANDB_DISABLED", "").lower() in {
            "1",
            "true",
            "yes",
        }:
            self.accelerator.wait_for_everyone()
            return
        if self.accelerator.is_main_process:
            try:
                wandb.init(
                    name=self.config.run_id,
                    dir=os.path.join(self.config.output_dir, "wandb"),
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    group="vla-train",
                )
                self._wandb_enabled = True
            except Exception as exc:
                logger.warning(f"W&B init failed; continuing without W&B: {exc}")
                self._wandb_enabled = False
        # Rendezvous after rank-0 W&B init. Otherwise a slow or failing init on
        # rank 0 lets the other ranks reach the first collective alone and
        # eventually hit an NCCL watchdog timeout.
        self.accelerator.wait_for_everyone()

    def _save_initial_configs(self):
        """Save full config and training script at the very start of training."""
        if not self.accelerator.is_main_process:
            return

        output_dir = Path(self.config.output_dir)

        # 1. Save config.full.yaml — the complete merged config (all parameters)
        if isinstance(self.config, AccessTrackedConfig):
            full_cfg = self.config.unwrap()
        else:
            full_cfg = self.config
        full_yaml_path = output_dir / "config.full.yaml"
        OmegaConf.save(full_cfg, full_yaml_path, resolve=True)
        logger.info(f"📝 Full config saved at {full_yaml_path}")

        # 2. Save config.yaml — accessed-only snapshot (will be updated at checkpoints)
        if isinstance(self.config, AccessTrackedConfig):
            self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
            logger.info(f"📊 Accessed config snapshot saved at {output_dir / 'config.yaml'}")

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint

        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self):
        """Save current training state."""
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")

            state_dict = self.accelerator.get_state_dict(self.model)
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, checkpoint_path + "_model.safetensors")
            elif save_format == "pt":
                torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()

    def _log_metrics(self, metrics):
        """Record training metrics."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        if self.completed_steps % self.config.trainer.logging_frequency == 0 and rank == 0:
            last_lrs = self.lr_scheduler.get_last_lr()
            for i, group in enumerate(self.optimizer.param_groups):
                group_name = group.get("name", str(i))
                metrics[f"learning_rate/{group_name}"] = last_lrs[i] if i < len(last_lrs) else last_lrs[-1]
            metrics["epoch"] = round(self.completed_steps / len(self.vla_train_dataloader), 2)
            if getattr(self, "_wandb_enabled", False):
                try:
                    wandb.log(metrics, step=self.completed_steps)
                except Exception as exc:
                    self._wandb_enabled = False
                    logger.warning(f"W&B log failed; disabling W&B: {exc}")
            logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """Create data iterators."""
        self.vla_iter = iter(self.vla_train_dataloader)

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            batch_vla = next(self.vla_iter)

        return batch_vla

    def train(self):
        """Execute training loop."""
        self._log_training_config()
        self._create_data_iterators()
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()

            t_start_model = time.perf_counter()
            # step-dependent loss schedules (e.g. QwenLatentWorldAction's action-loss warmup); resume-safe
            _core = self.accelerator.unwrap_model(self.model)
            if hasattr(_core, "set_training_step"):
                _core.set_training_step(self.completed_steps)
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1
                # Adaptive action heads (e.g. ActionSplatHead densify/prune)
                # rewrite their point population between optimizer steps.
                _am = getattr(self.accelerator.unwrap_model(self.model), "action_model", None)
                if hasattr(_am, "adaptive_step"):
                    _adaptive_stats = _am.adaptive_step(self.completed_steps, self.optimizer)
                    if _adaptive_stats and self.completed_steps % self.config.trainer.logging_frequency == 0:
                        step_metrics.update(_adaptive_stats)

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{t_end_data - t_start_data:.3f}",
                        "model_times": f"{t_end_model - t_start_model:.3f}",
                    }
                )

            if self.completed_steps % self.config.trainer.eval_interval == 0:
                step_metrics = self.eval_action_model(step_metrics)

            step_metrics["timing/data_load"] = t_end_data - t_start_data
            # timing/preprocess (input building on CPU) is reported by the
            # framework's forward when available; model time excludes it.
            step_metrics["timing/model"] = (t_end_model - t_start_model) - step_metrics.get("timing/preprocess", 0.0)

            if os.environ.get("STARVLA_TIMING_DEBUG") == "1" and dist.is_initialized():
                local_timing = torch.tensor(
                    [
                        step_metrics["timing/data_load"],
                        step_metrics["timing/model"],
                        step_metrics["timing/backward"],
                    ],
                    device=self.accelerator.device,
                    dtype=torch.float64,
                )
                rank_timings = [torch.empty_like(local_timing) for _ in range(dist.get_world_size())]
                dist.all_gather(rank_timings, local_timing)
                if self.accelerator.is_main_process:
                    timing_rows = [tensor.cpu().tolist() for tensor in rank_timings]
                    log_interval = max(1, int(os.environ.get("STARVLA_TIMING_LOG_INTERVAL", "100")))
                    if self.completed_steps % log_interval == 0 or any(row[0] >= 2.0 for row in timing_rows):
                        timing_text = " ".join(
                            f"r{rank}:data={values[0]:.3f},model={values[1]:.3f},backward={values[2]:.3f}"
                            for rank, values in enumerate(timing_rows)
                        )
                        logger.info(f"RANK_TIMING step={self.completed_steps} {timing_text}")

            self._log_metrics(step_metrics)

            if self.completed_steps % self.config.trainer.save_interval == 0 and self.completed_steps > 0:
                self._save_checkpoint()

            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        self._finalize_training()

    def eval_action_model(self, step_metrics: dict = None) -> float:
        """Run simple action-eval on current batch and attach score to metrics.

        Frameworks without an action head set `use_action_head = False`; frameworks may also define
        `trainer_eval_hook(get_batch, step, output_dir, is_main) -> dict`, e.g. the world-model metrics /
        sample images of QwenGR00T_TriSystem. Every rank enters the hook (building a validation dataset runs
        collectives such as the steps-index barrier); only the main process evaluates.
        """
        core = self.accelerator.unwrap_model(self.model)
        hook = getattr(core, "trainer_eval_hook", None)
        if hook is not None:
            hook_metrics = hook(self._get_next_batch, self.completed_steps, self.config.output_dir,
                                is_main=self.accelerator.is_main_process)
            if self.accelerator.is_main_process:
                step_metrics.update(hook_metrics)
            self.accelerator.wait_for_everyone()
        if not getattr(core, "use_action_head", True):
            return step_metrics
        examples = self._get_next_batch()
        if isinstance(examples, dict) and "examples" in examples:  # prebuilt collate
            examples = getattr(examples["examples"], "items", examples["examples"])
        actions = [example["action"] for example in examples]
        output_dict = self.accelerator.unwrap_model(self.model).predict_action(
            examples=examples, use_ddim=True, num_ddim_steps=20
        )

        if self.accelerator.is_main_process:
            normalized_actions = output_dict["normalized_actions"]
            actions = np.array(actions)
            if actions.shape[1] > normalized_actions.shape[1]:  # past+future dataset windows: score the future part
                actions = actions[:, -normalized_actions.shape[1]:]
            num_pots = np.prod(actions.shape)
            score = TrainerUtils.euclidean_distance(normalized_actions, actions)
            step_metrics["mse_score"] = score / num_pots

        del examples
        if dist.is_initialized():
            dist.barrier()
        return step_metrics

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.accelerator.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    def _accumulation_context(self):
        """Gradient-accumulation context for one micro-step.

        DeepSpeed accumulates inside the engine (loss / gas, optimizer step only
        at the boundary), but accelerate's accumulate() wraps non-boundary
        micro-steps in engine.no_sync(), and DeepSpeed refuses engine.step()
        inside that context ("It is illegal to call Engine.step() inside no_sync")
        on multi-GPU runs. Keep accelerate's step / sync_gradients bookkeeping
        (_do_sync) and skip the no_sync wrapper for DeepSpeed.
        """
        if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
            self.accelerator._do_sync()
            return contextlib.nullcontext()
        return self.accelerator.accumulate(self.model)

    def _train_step(self, batch_vla, batch_vlm=None):
        """Execute single training step."""
        with self._accumulation_context():
            self.optimizer.zero_grad()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla)
                # Multi-loss frameworks return the weighted total as "loss"; action-only ones just "action_loss".
                action_loss = output_dict.get("action_loss")
                total_loss = output_dict["loss"] if "loss" in output_dict else action_loss

            if self._nonfinite_skips is not None and not torch.isfinite(total_loss.detach()):
                logger.warning(f"rank {self.accelerator.process_index}: non-finite loss {float(total_loss)} at step "
                               f"{self.completed_steps + 1}, instructions {[ex.get('lang') for ex in (getattr(batch_vla['examples'], 'items', []) if isinstance(batch_vla, dict) else batch_vla)][:8]}",
                               main_process_only=False)

            # Grad-norm probe: under DeepSpeed, accelerator.backward() runs
            # engine.backward AND engine.step (which zeroes grads), so grads
            # must be captured DURING backward by the hooks installed in
            # _install_grad_norm_probe(). Reset the accumulator first.
            self._grad_sq = None
            _t_bwd = time.perf_counter()
            self.accelerator.backward(total_loss)
            torch.cuda.synchronize()
            _bwd_time = time.perf_counter() - _t_bwd

            # completed_steps increments AFTER this returns, so +1 aligns
            # with the step number _log_metrics sees. Pre-clip norm.
            grad_norm = None
            if (self.completed_steps + 1) % self.config.trainer.logging_frequency == 0 and self._grad_sq is not None:
                grad_norm = float(self._grad_sq.sqrt())

            _t_opt = time.perf_counter()
            if self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

            self.optimizer.step()
            torch.cuda.synchronize()
            _opt_time = time.perf_counter() - _t_opt
            # Only step the LR scheduler when gradients are actually synced
            # (i.e., not mid-accumulation). Without this guard the scheduler
            # runs gradient_accumulation_steps times faster than intended,
            # causing warmup to end too early and cosine decay to bottom out
            # at min_lr well before max_train_steps is reached.
            if self.accelerator.sync_gradients:
                self.lr_scheduler.step()

        metrics = {}
        if action_loss is not None:
            metrics["action_dit_loss"] = action_loss.item()
        if "loss" in output_dict:
            metrics["total_loss"] = total_loss.item()
        if grad_norm is not None:
            metrics["grad_norm"] = grad_norm
        if self._nonfinite_skips is not None:
            metrics["nonfinite_skips"] = self._nonfinite_skips
        metrics["timing/backward"] = _bwd_time
        metrics["timing/optimizer"] = _opt_time
        # pass through extra scalar stats from the framework (e.g. wta/*)
        for k, v in output_dict.items():
            if k not in ("action_loss", "loss") and isinstance(v, (int, float)):
                metrics[k] = v
        return metrics

    def _shutdown_data_workers(self):
        """Kill the dataloader worker processes. On long RoboCasa runs the per-user thread limit is exhausted by the
        end, so NCCL could not start its shutdown thread in destroy_process_group (pthread_create: Resource
        temporarily unavailable) and finished runs ended FAILED. SIGTERM needs no new thread, unlike
        DataLoader._shutdown_workers(), whose queue feeder thread cannot start then either ("can't start new thread")."""
        import multiprocessing

        # persistent workers' iterator lives in DataLoader._iterator (on the accelerate wrapper's base_dataloader);
        # mark it shut down so its __del__ does not retry the graceful path
        for dl in (self.vla_train_dataloader, getattr(self.vla_train_dataloader, "base_dataloader", None)):
            it = getattr(dl, "_iterator", None)
            if hasattr(it, "_shutdown"):
                it._shutdown = True
        for p in multiprocessing.active_children():
            p.terminate()
        for p in multiprocessing.active_children():
            p.join(timeout=10)
        self.vla_iter = None

    def _finalize_training(self):
        """Training end processing."""
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            state_dict = self.accelerator.get_state_dict(self.model)
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, os.path.join(final_checkpoint, "model.safetensors"))
            elif save_format == "pt":
                torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process and getattr(self, "_wandb_enabled", False):
            try:
                wandb.finish()
            except Exception:
                pass

        # after the final save: nothing below may stand between a finished run and its final_model
        try:
            self._shutdown_data_workers()
        except Exception as e:
            logger.warning(f"dataloader worker shutdown failed (ignored): {e}", main_process_only=False)
        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    logger.info("VLA Training :: Warming Up")

    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    output_dir = setup_directories(cfg=cfg)
    vla = build_framework(cfg)
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.prepare_training()
    trainer.train()

    logger.info("... and that's all, folks!")
    if dist.is_initialized():
        dist.barrier()
        try:
            dist.destroy_process_group()
        except Exception as e:  # everything is saved by now; a teardown hiccup must not mark the job FAILED
            logger.warning(f"destroy_process_group failed after training finished (ignored): {e}", main_process_only=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/SimplerEnv/train_files/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # Normalise legacy YAML keys into the current `version_id == "0.21"` schema.
    # This is idempotent and does not modify framework class signatures.
    # See bar/config_tighten.md for the rationale.
    cfg = apply_config_compat(cfg)

    # Store source config path for later copying to output dir
    cfg.config_yaml = args.config_yaml

    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        print("🔍 Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    main(cfg)
