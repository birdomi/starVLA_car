"""Side channel for Cosmos3-Edge: the generation tower widened from its hidden size D (2048) to D + W.

Every generation-token vector becomes [x (D, the pretrained stream) | s (W, new)]. In each decoder layer the matrices
that read the token vector get W new input columns and the matrices that write it get W new output rows; the
pretrained blocks stay frozen, only the new ones train:

    Q / K / V:  [Wq | Aq] [x̂; ŝ] = Wq x̂ + Aq ŝ           attention output:  [Wo; Bo] O  -> x += Wo O,  s += Bo O
    MLP up:     [Wu | Au] [x̂; ŝ] = Wu x̂ + Au ŝ           MLP down:          [Wd; Bd] m  -> x += Wd m,  s += Bd m

(x̂ / ŝ: the two parts normalized each with its own RMSNorm, so that s does not change the scale of x.) The heads
(16 x 128) and the MLP width (9216) stay as they are. A and B start at zero: the pretrained stream then computes
exactly as before, and s only carries its input encoding until training opens the paths.

Inputs of s: the action token takes `action_encoder(noisy side action) + modality_embed + time_proj(time
embedding)`, the state token `state_encoder(side state)`, the vision tokens 0. Output: the side action's velocity
from `action_decoder([normed x | normed s])`.
"""

import torch
import torch.nn as nn


class SideRMSNorm(nn.Module):
    """Cosmos3-Edge's (Nemotron) RMSNorm: computed in float32, weight initialised to 1."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * x).to(dtype)


def _zero_linear(inputs: int, outputs: int) -> nn.Linear:
    layer = nn.Linear(inputs, outputs, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


class SideLayer(nn.Module):
    """The new blocks of one decoder layer (see the module docstring)."""

    def __init__(self, width: int, q_dim: int, kv_dim: int, mlp_dim: int, hidden_out: int, eps: float):
        super().__init__()
        self.norm_attn = SideRMSNorm(width, eps)
        self.norm_mlp = SideRMSNorm(width, eps)
        self.a_q = _zero_linear(width, q_dim)
        self.a_k = _zero_linear(width, kv_dim)
        self.a_v = _zero_linear(width, kv_dim)
        self.b_out = _zero_linear(hidden_out, width)
        self.a_up = _zero_linear(width, mlp_dim)
        self.b_down = _zero_linear(mlp_dim, width)


class Cosmos3SideChannel(nn.Module):
    def __init__(self, transformer, width: int, action_dim: int, state_dim: int):
        super().__init__()
        tcfg = transformer.config
        if str(getattr(tcfg, "hidden_act", "relu2")) != "relu2":
            raise ValueError("the side channel is written for the relu2 MLP of Cosmos3-Edge")
        attn = transformer.layers[0].self_attn
        hidden = int(tcfg.hidden_size)
        q_dim = attn.num_attention_heads * attn.head_dim
        kv_dim = attn.num_key_value_heads * attn.head_dim
        mlp_dim = int(tcfg.intermediate_size)
        eps = float(tcfg.rms_norm_eps)
        self.width, self.action_dim, self.state_dim = int(width), int(action_dim), int(state_dim)
        self.layers = nn.ModuleList(
            SideLayer(self.width, q_dim, kv_dim, mlp_dim, q_dim, eps) for _ in range(len(transformer.layers))
        )
        self.final_norm = SideRMSNorm(self.width, eps)
        self.action_encoder = nn.Linear(self.action_dim, self.width)
        self.state_encoder = nn.Linear(self.state_dim, self.width) if self.state_dim else None
        self.modality_embed = nn.Parameter(torch.zeros(self.width))
        self.time_proj = _zero_linear(hidden, self.width)
        self.action_decoder = nn.Linear(hidden + self.width, self.action_dim)

    @staticmethod
    def layer_forward(layer, side, gen_seq, side_seq, text_k, text_v, cos_gen, sin_gen, key_mask):
        """One decoder layer for the generation tokens, widened by the side channel (text keys / values given).
        The pretrained half is :meth:`_Cosmos3Edge_Interface._gen_layer`."""
        from .Cosmos3Edge import _rotate_half

        attn, mlp = layer.self_attn, layer.mlp_moe_gen
        B, Lg, _ = gen_seq.shape
        H, Hkv, hd = attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim
        x, s = layer.input_layernorm_moe_gen(gen_seq), side.norm_attn(side_seq)
        q = attn.norm_added_q((attn.add_q_proj(x) + side.a_q(s)).view(B, Lg, H, hd))
        k = attn.norm_added_k((attn.add_k_proj(x) + side.a_k(s)).view(B, Lg, Hkv, hd))
        v = (attn.add_v_proj(x) + side.a_v(s)).view(B, Lg, Hkv, hd)
        c, sn = cos_gen.to(q.dtype), sin_gen.to(q.dtype)
        q = q * c + _rotate_half(q) * sn
        k = k * c + _rotate_half(k) * sn
        all_k = torch.cat([text_k.to(k.dtype), k], dim=1).transpose(1, 2)
        all_v = torch.cat([text_v.to(v.dtype), v], dim=1).transpose(1, 2)
        attn_mask = None
        if key_mask is not None:
            attn_mask = torch.cat([key_mask, key_mask.new_ones(B, Lg)], dim=1)[:, None, None, :]
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), all_k, all_v, attn_mask=attn_mask, enable_gqa=True
        ).transpose(1, 2).reshape(B, Lg, H * hd)
        gen_seq = gen_seq + attn.to_add_out(out)
        side_seq = side_seq + side.b_out(out)
        x, s = layer.post_attention_layernorm_moe_gen(gen_seq), side.norm_mlp(side_seq)
        m = torch.relu(mlp.up_proj(x) + side.a_up(s)).square()
        return gen_seq + mlp.down_proj(m), side_seq + side.b_down(m)
