from torch import nn
import torch

from .chart_base import build_mlp


class MultiScaleField(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        slow_hidden_units=(256, 256),
        fast_hidden_units=(128, 128),
        gate_hidden_units=(128,),
        gate_temperature=1.0,
        gate_floor=0.0,
    ):
        super().__init__()
        self.slow = build_mlp(input_dim, output_dim, slow_hidden_units)
        self.fast = build_mlp(input_dim, output_dim, fast_hidden_units)
        self.gate = build_mlp(input_dim, 2, gate_hidden_units)
        self.gate_temperature = gate_temperature
        self.gate_floor = gate_floor

    def forward(self, inputs):
        logits = self.gate(inputs) / max(self.gate_temperature, 1.0e-6)
        gates = torch.softmax(logits, dim=-1)
        if self.gate_floor > 0:
            gates = self.gate_floor / 2.0 + (1.0 - self.gate_floor) * gates
        slow = self.slow(inputs)
        fast = self.fast(inputs)
        outputs = gates[:, :1] * slow + gates[:, 1:] * fast
        entropy = -(gates * gates.clamp_min(1.0e-8).log()).sum(dim=-1).mean()
        stats = {
            "slow_gate": gates[:, 0].mean(),
            "fast_gate": gates[:, 1].mean(),
            "gate_entropy": entropy,
        }
        return outputs, stats
