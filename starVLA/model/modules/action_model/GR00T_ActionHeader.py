# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025].
# Modification: [rm and add some connect adapter to match with starVLA, e.g., "rm "].
# Action repeat is inspired by CogACT


from dataclasses import dataclass, field
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from starVLA.model.modules.action_model.flow_matching_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)
from starVLA.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT

# TODO try to meger DiT Modules with follow_match_head, they are just the same arch, but diff loss, use diffusers package will be simple


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        # import ipdb; ipdb.set_trace()
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError("Expected `timesteps` to have shape (B,) so we can replicate across T.")

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError("Expected `timesteps` to have shape (B,) so we can replicate across T.")

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(default=True, metadata={"help": "Whether to add positional embedding"})
    diffusion_model_cfg: dict = field(default=None, metadata={"help": "Diffusion model configuration."})
    input_embedding_dim: int = field(default=1536, metadata={"help": "Input embedding channel dimension."})

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(default=0.999, metadata={"help": "Flow matching noise Beta distribution s."})
    num_timestep_buckets: int = field(default=1000, metadata={"help": "Number of timestep discretization buckets."})
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(default=True, metadata={"help": "Whether to tune the diffusion model."})
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(default=32, metadata={"help": "Number of target vision tokens."})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


DiTConfig = {
    "DiT-B": {"input_embedding_dim": 768, "attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-L": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
}


class FlowmatchingActionHead(nn.Module):
    def __init__(
        self,
        full_config,
    ):
        super().__init__()
        config = full_config.framework.action_model
        self.full_config = full_config

        # ------------------------------------------------------------------
        # DiT architecture selection
        #   action_model_type: "DiT-B" | "DiT-L"
        #     DiT-B → input_embedding_dim=768,  heads=12, head_dim=64
        #     DiT-L → input_embedding_dim=1536, heads=32, head_dim=48
        #   diffusion_model_cfg overrides/extends the base DiT shape.
        #   In particular, diffusion_model_cfg.cross_attention_dim MUST be
        #   set by the framework to match the VLM hidden size BEFORE calling
        #   get_action_model(), e.g.:
        #       cfg.framework.action_model.diffusion_model_cfg.cross_attention_dim
        #           = vlm.model.config.hidden_size
        # ------------------------------------------------------------------
        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]
        self.input_embedding_dim = action_model_cfg["input_embedding_dim"]

        diffusion_model_cfg = config.diffusion_model_cfg
        diffusion_model_cfg = {**action_model_cfg, **diffusion_model_cfg}
        self.model = DiT(**diffusion_model_cfg)

        # ------------------------------------------------------------------
        # Action horizon (chunk length sent to the DiT)
        #   Single source of truth: `action_horizon` (e.g. 8).
        #   Legacy YAMLs that only provide `future_action_window_size` are
        #   normalised to `action_horizon` upstream by
        #   `share_tools.apply_config_compat`, so this code never touches
        #   the legacy alias.
        # ------------------------------------------------------------------
        self.action_horizon = int(config.action_horizon)

        # ------------------------------------------------------------------
        # Action / state dimensions
        #   action_dim: DoF of the robot action (e.g. 7 for 6-DoF + gripper)
        #   state_dim:  proprioception dimension; set to 0/None to disable
        #               the state_encoder branch entirely.
        # ------------------------------------------------------------------
        self.action_dim = config.action_dim

        # ------------------------------------------------------------------
        # Inference denoising steps
        #   num_inference_timesteps: Euler steps during predict_action().
        #   Typically 4–10; fewer = faster but less accurate.
        # ------------------------------------------------------------------
        self.num_inference_timesteps = config.num_inference_timesteps

        # ------------------------------------------------------------------
        # hidden_size: intermediate MLP width for state_encoder / action_decoder.
        #   Decoupled from input_embedding_dim so you can use a smaller hidden
        #   for the MLP without changing the DiT latent size.
        # ------------------------------------------------------------------
        self.hidden_size = config.hidden_size

        self.state_encoder = (
            MLP(
                input_dim=config.state_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.input_embedding_dim,
            )
            if config.state_dim
            else None
        )

        # ------------------------------------------------------------------
        # action_heads ({name: width}, widths summing to action_dim): the action vector is several alternative
        #   outputs (e.g. joint targets | SONIC commands). Each head has its own ActionEncoder (its noisy slice ->
        #   DiT tokens) and decoder (DiT output -> its velocity slice); the DiT, state encoder and position
        #   embedding are shared. A training sample denoises one head (forward(action_head=...)), so the heads
        #   never see each other; predict_action(action_head=name) samples one head, the default every head, each
        #   in its own run. action_head_weights ({name: weight}, default 1.0) weigh the per-head losses.
        #   Without action_heads: one encoder / decoder over the whole vector, as before.
        # ------------------------------------------------------------------
        head_dims = {str(k): int(v) for k, v in dict(config.get("action_heads", None) or {}).items()}
        self.action_heads, self.action_head_slices, self.action_head_weights = [], {}, []
        if head_dims:
            if any(width <= 0 for width in head_dims.values()) or sum(head_dims.values()) != self.action_dim:
                raise ValueError(f"action_heads must list positive widths that sum to action_dim={self.action_dim}, "
                                 f"got {head_dims}")
            weights = dict(config.get("action_head_weights", None) or {})
            if set(weights) - set(head_dims):
                raise ValueError(f"action_head_weights names heads not in action_heads: {sorted(set(weights) - set(head_dims))}")
            start = 0
            for name, width in head_dims.items():
                self.action_heads.append(name)
                self.action_head_slices[name] = (start, start + width)
                self.action_head_weights.append(float(weights.get(name, 1.0)))
                start += width
            self.action_encoders = nn.ModuleDict(
                {name: ActionEncoder(action_dim=width, hidden_size=self.input_embedding_dim) for name, width in head_dims.items()}
            )
            self.action_decoders = nn.ModuleDict(
                {name: MLP(input_dim=self.model.config.output_dim, hidden_dim=self.hidden_size, output_dim=width)
                 for name, width in head_dims.items()}
            )
        else:
            self.action_encoder = ActionEncoder(
                action_dim=config.action_dim,
                hidden_size=self.input_embedding_dim,
            )
            self.action_decoder = MLP(
                input_dim=self.model.config.output_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.action_dim,
            )
        self.last_head_losses = {}

        # ------------------------------------------------------------------
        # token_fsq ({levels: L, predict: x1, min_one_minus_t: 0.05}): finite scalar quantization of the DiT output
        #   tokens (one per action step, output_dim wide) before the action decoder, per dimension as SONIC's
        #   motion token: tanh(h + shift) * (L - 1)(1 + 1e-3) / 2 - offset, rounded (straight-through gradient),
        #   / (L // 2) -> L levels per dimension (L = 32: k / 16, k = -16 .. 15, offset 0.5 for an even L).
        #   predict x1: the decoder reads the quantized token as the clean action chunk x1 (a discrete action code,
        #   the same at every denoising step once converged) and the velocity is (x1_hat - x_t) / (1 - t), 1 - t
        #   clamped at min_one_minus_t; the loss stays the velocity MSE against x1 - noise.
        # ------------------------------------------------------------------
        fsq = dict(config.get("token_fsq", None) or {})
        self.token_fsq_levels = int(fsq.get("levels", 0) or 0)
        self.token_fsq_x1 = bool(self.token_fsq_levels) and str(fsq.get("predict", "x1")) == "x1"
        self.token_fsq_min_one_minus_t = float(fsq.get("min_one_minus_t", 0.05))
        if self.token_fsq_levels == 1 or self.token_fsq_levels < 0:
            raise ValueError("token_fsq.levels must be >= 2")
        self.last_token_stats = {}

        # ------------------------------------------------------------------
        # future_tokens: learnable query tokens prepended before the action
        #   sequence so the DiT has dedicated "planning" slots.
        #   num_target_vision_tokens controls how many such tokens are added.
        # ------------------------------------------------------------------
        #   0 disables them (no zero-sized parameter, which DDP would flag as never receiving a grad).
        if int(config.num_target_vision_tokens or 0) > 0:
            self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
            nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)
        else:
            self.future_tokens = None

        # ------------------------------------------------------------------
        # Positional embedding over the action sequence
        #   add_pos_embed: whether to add sinusoidal-style learned PE
        #   max_seq_len:   max supported action sequence length
        # ------------------------------------------------------------------
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # ------------------------------------------------------------------
        # Flow-matching noise schedule (Beta distribution)
        #   noise_beta_alpha / noise_beta_beta: Beta(α, β) shape params.
        #   noise_s: upper-clip of the sampled value so t ∈ [0, noise_s].
        #   num_timestep_buckets: discretise continuous t into N buckets for
        #     the timestep encoder inside DiT.
        # ------------------------------------------------------------------
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype).clamp(max=self.config.noise_s)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def _encode_actions(self, actions, timesteps, action_head=None):
        """Noisy actions [B, T, action_dim] -> DiT tokens [B, T, D]; with action_heads, row b through the encoder of
        head action_head[b], which reads that head's slice only."""
        if not self.action_heads:
            return self.action_encoder(actions, timesteps)
        features = None
        for index, name in enumerate(self.action_heads):
            rows = (action_head == index).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            start, end = self.action_head_slices[name]
            encoded = self.action_encoders[name](actions[rows, :, start:end], timesteps[rows])
            if features is None:
                features = encoded.new_zeros(actions.shape[0], actions.shape[1], encoded.shape[-1])
            features = features.index_copy(0, rows, encoded)
        return features

    def _quantize_tokens(self, tokens):
        """token_fsq: [B, L, D] DiT output -> the same shape on the L-level grid of every dimension (fp32 math)."""
        levels = self.token_fsq_levels
        half_l = (levels - 1) * (1 + 1e-3) / 2
        offset = 0.5 if levels % 2 == 0 else 0.0
        shift = math.atanh(offset / half_l)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            bounded = torch.tanh(tokens.float() + shift) * half_l - offset
            codes = bounded + (torch.round(bounded) - bounded).detach()
            if self.training:
                with torch.no_grad():
                    rounded = torch.round(bounded)
                    self.last_token_stats = {
                        "token_fsq/edge_fraction": float(((rounded <= -(levels // 2)) | (rounded >= levels - 1 - levels // 2)).float().mean()),
                        "token_fsq/mean_abs_code": float(rounded.abs().mean()),
                        "token_fsq/round_error": float((bounded - rounded).abs().mean()),
                    }
            return (codes / (levels // 2)).to(tokens.dtype)

    def _x1_to_velocity(self, x1_hat, x_t, t):
        """token_fsq predict x1: v = (x1_hat - x_t) / (1 - t), t a scalar or [B, 1, 1]."""
        one_minus_t = (1 - t).clamp(min=self.token_fsq_min_one_minus_t) if torch.is_tensor(t) \
            else max(1 - t, self.token_fsq_min_one_minus_t)
        return (x1_hat - x_t) / one_minus_t

    def _decode_actions(self, model_output, action_head=None):
        """DiT output [B, L, D] -> velocity [B, L, action_dim] (with token_fsq predict x1: the clean action);
        with action_heads, row b holds head action_head[b]'s slice only (zeros elsewhere)."""
        if self.token_fsq_levels:
            model_output = self._quantize_tokens(model_output)
        if not self.action_heads:
            return self.action_decoder(model_output)
        out = None
        for index, name in enumerate(self.action_heads):
            rows = (action_head == index).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            start, end = self.action_head_slices[name]
            decoded = F.pad(self.action_decoders[name](model_output[rows]), (start, self.action_dim - end))
            if out is None:
                out = decoded.new_zeros(model_output.shape[0], model_output.shape[1], self.action_dim)
            out = out.index_copy(0, rows, decoded)
        return out

    def forward(
        self,
        vl_embs: torch.Tensor,
        actions: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask=None,
        progress: torch.Tensor = None,
        memory_states: torch.Tensor = None,
        action_head: torch.Tensor = None,
    ):
        """
        vl_embs: shape (B, seq_length, feature_dim)
        actions: shape (B, action_horizon, action_dim)
        progress: shape (B,) episode progress t / T_episode; required iff the DiT has progress_cond
        memory_states: shape (B, N_mem, memory_dim) history memory; required iff the DiT has memory_cond
        action_head: long (B,) index into action_heads of the head each sample denoises; with action_heads and
            None, every head equally often in the batch, at random. The per-head losses land in last_head_losses.
        """
        device = vl_embs.device
        if self.action_heads and action_head is None:
            action_head = torch.randperm(actions.shape[0], device=device) % len(self.action_heads)

        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self._encode_actions(noisy_trajectory, t_discretized, action_head)

        # embed state
        state_features = self.state_encoder(state) if state is not None else None

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # state and action embedding along sequence dimension.
        parts = [] if state_features is None else [state_features]
        if self.future_tokens is not None:
            parts.append(self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1))
        sa_embs = torch.cat(parts + [action_features], dim=1)

        # Join VLM features with state and action embedding along sequence dimension.
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
            progress=progress,
            memory_states=memory_states,
        )
        pred = self._decode_actions(model_output, action_head)
        pred_actions = pred[:, -actions.shape[1] :]
        if self.token_fsq_x1:
            pred_actions = self._x1_to_velocity(pred_actions, noisy_trajectory, t)

        # Slice out only the action portion of pred and target.
        if not self.action_heads:
            return ((pred_actions - velocity) ** 2).mean()
        # a sample counts for its own head only: per head, the mean over its samples and its slice
        error = (pred_actions - velocity) ** 2
        head_losses = []
        for index, name in enumerate(self.action_heads):
            start, end = self.action_head_slices[name]
            own = (action_head == index).to(error.dtype)
            head_losses.append((error[..., start:end].mean(dim=(1, 2)) * own).sum() / own.sum().clamp(min=1.0))
        self.last_head_losses = {name: float(loss.detach()) for name, loss in zip(self.action_heads, head_losses)}
        return sum(weight * loss for weight, loss in zip(self.action_head_weights, head_losses))

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask=None,
        progress: torch.Tensor = None,
        memory_states: torch.Tensor = None,
        action_head: str = None,
    ) -> torch.Tensor:
        """With action_heads: action_head=name samples that head alone (the other slices of the result are NaN);
        None samples every head, each in its own run (the batch repeated once per head) -> [B, T, action_dim]."""
        if not self.action_heads:
            if action_head:
                raise ValueError("action_head needs framework.action_model.action_heads")
            return self._sample(vl_embs, state, encoder_attention_mask, progress, memory_states)
        head_names = [action_head] if action_head else self.action_heads
        if any(name not in self.action_heads for name in head_names):
            raise ValueError(f"action_head must be one of {self.action_heads}, got {action_head!r}")
        batch_size, repeats = vl_embs.shape[0], len(head_names)

        def repeat(x):
            return None if x is None else x.repeat(repeats, *([1] * (x.dim() - 1)))

        heads = torch.tensor([self.action_heads.index(name) for name in head_names], device=vl_embs.device)
        actions = self._sample(
            repeat(vl_embs), repeat(state), repeat(encoder_attention_mask), repeat(progress), repeat(memory_states),
            action_head=heads.repeat_interleave(batch_size),  # [samples of the first head | of the second | ...]
        )
        merged = torch.full((batch_size, *actions.shape[1:]), float("nan"), dtype=actions.dtype, device=actions.device)
        for run, name in enumerate(head_names):
            start, end = self.action_head_slices[name]
            merged[..., start:end] = actions[run * batch_size : (run + 1) * batch_size, :, start:end]
        return merged

    def _sample(self, vl_embs, state=None, encoder_attention_mask=None, progress=None, memory_states=None,
                action_head=None):
        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        actions = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        state_features = self.state_encoder(state) if state is not None else None

        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(size=(batch_size,), fill_value=t_discretized, device=device)
            action_features = self._encode_actions(actions, timesteps_tensor, action_head)
            # Maybe add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            parts = [] if state_features is None else [state_features]
            if self.future_tokens is not None:
                parts.append(self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1))
            sa_embs = torch.cat(parts + [action_features], dim=1)

            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                encoder_attention_mask=encoder_attention_mask,
                timestep=timesteps_tensor,
                progress=progress,
                memory_states=memory_states,
            )
            pred = self._decode_actions(model_output, action_head)

            pred_velocity = pred[:, -self.action_horizon :]
            if self.token_fsq_x1:
                pred_velocity = self._x1_to_velocity(pred_velocity, actions, t_cont)

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.

    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return FlowmatchingActionHead(full_config=config)


if __name__ == "__main__":
    # TODO make each backbone.py can be debug independently

    pass
