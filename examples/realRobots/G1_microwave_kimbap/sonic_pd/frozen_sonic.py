"""Differentiable G1 branch of the pinned 1762-D SONIC ONNX release."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ORDER = np.array([
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
    16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
])
DEFAULT_Q = np.array([
    -.312, 0, 0, .669, -.363, 0, -.312, 0, 0, .669, -.363, 0, 0, 0, 0,
    .2, .2, 0, .6, 0, 0, 0, .2, -.2, 0, .6, 0, 0, 0,
])
MOTOR_TYPES = np.array([
    2, 2, 1, 2, 0, 0, 2, 2, 1, 2, 0, 0, 1, 0, 0,
    0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 3, 3,
])
ACTION_SCALE = (
    .25 * np.array([25, 88, 139, 5])[MOTOR_TYPES]
    / (np.array([.003609725, .010177520, .025101925, .00425])[MOTOR_TYPES] * (20 * np.pi)**2)
)
REF_OFFSETS = np.arange(10) * 5


def export_weights(encoder_path, decoder_path, output):
    """Read the weights once. Training only needs the resulting Torch file."""
    import onnx
    from onnx import numpy_helper

    def tensor(value):
        return torch.from_numpy(numpy_helper.to_array(value).copy())

    def initializers(graph):
        return {x.name: tensor(x) for x in graph.initializer}

    graph = onnx.load(encoder_path).graph
    if graph.input[0].type.tensor_type.shape.dim[-1].dim_value != 1762:
        raise ValueError("Expected the 1762-D SONIC encoder used in the microwave rollouts")
    weights = initializers(graph)
    key = "module.encoders.g1.module."
    encoder = [(weights[f"{key}{i}.weight"], weights[f"{key}{i}.bias"]) for i in range(0, 10, 2)]
    constants = {node.name: tensor(node.attribute[0].t) for node in graph.node
                 if node.name in {f"/quantizer/Constant_{i}" for i in range(1, 5)}}
    fsq = [constants[f"/quantizer/Constant_{i}"].reshape(32) for i in range(1, 5)]

    graph = onnx.load(decoder_path).graph
    if graph.input[0].type.tensor_type.shape.dim[-1].dim_value != 994:
        raise ValueError("Expected the 994-D SONIC low-level decoder")
    weights = initializers(graph)
    key = "module.decoders.g1_dyn.module."
    decoder = [(weights[node.input[1]].T, weights[f"{key}{2*i}.bias"])
               for i, node in enumerate(node for node in graph.node if node.op_type == "MatMul")]
    torch.save({"encoder": encoder, "decoder": decoder, "fsq": fsq}, output)


def _mlp(layers):
    modules = []
    for index, (weight, bias) in enumerate(layers):
        if index:
            modules.append(nn.SiLU())
        layer = nn.Linear(weight.shape[1], weight.shape[0])
        layer.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        layer.bias = nn.Parameter(bias, requires_grad=False)
        modules.append(layer)
    return nn.Sequential(*modules)


def rot6d_to_matrix(rot6d):
    cols = rot6d.reshape(*rot6d.shape[:-1], 3, 2)
    x = F.normalize(cols[..., 0], dim=-1, eps=1e-6)
    y = cols[..., 1]
    y = F.normalize(y - (x*y).sum(-1, keepdim=True)*x, dim=-1, eps=1e-6)
    z = torch.linalg.cross(x, y, dim=-1)
    return torch.stack((x, y, z), dim=-1)


class FrozenSonic(nn.Module):
    def __init__(self, path):
        super().__init__()
        weights = torch.load(path, weights_only=True, map_location="cpu")
        self.encoder = _mlp(weights["encoder"])
        self.decoder = _mlp(weights["decoder"])
        for key, value in zip(("shift", "bound", "offset", "divisor"), weights["fsq"]):
            self.register_buffer(key, value)
        self.register_buffer("order", torch.from_numpy(ORDER))
        self.register_buffer("inverse_order", torch.from_numpy(np.argsort(ORDER)))
        self.register_buffer("default_q", torch.from_numpy(DEFAULT_Q).float())
        self.register_buffer("action_scale", torch.from_numpy(ACTION_SCALE).float())

    def forward(self, reference, initial_q, anchor, feedback, ticks):
        """Map Unitree q + heading-relative rot6d references to Unitree PD targets.

        anchor is R_feedback.T @ R_capture_heading for each loss tick.
        ticks index the starts of windows in the predicted reference chunk.
        """
        q = reference[..., :29]
        dq = 50 * torch.diff(q, dim=1, prepend=initial_q[:, None])
        root = rot6d_to_matrix(reference[..., 29:])
        future = ticks[:, None] + ticks.new_tensor(REF_OFFSETS)
        q = q[:, future][..., self.order].flatten(-2)
        dq = dq[:, future][..., self.order].flatten(-2)
        joint = torch.cat((q, dq), dim=-1).reshape(*q.shape[:-1], 10, 58)
        relative = (anchor.unsqueeze(-3) @ root[:, future])[..., :2].flatten(-2)
        encoded = self.encoder(torch.cat((joint, relative), dim=-1).flatten(-2))
        bounded = torch.tanh(encoded.reshape(*encoded.shape[:-1], 2, 32) + self.shift)
        bounded = bounded*self.bound - self.offset
        quantized = bounded + (bounded.round() - bounded).detach()
        token = (quantized/self.divisor).flatten(-2)
        raw = self.decoder(torch.cat((token, feedback), dim=-1))
        return self.default_q + raw[..., self.inverse_order]*self.action_scale


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_weights(args.encoder, args.decoder, args.output)
