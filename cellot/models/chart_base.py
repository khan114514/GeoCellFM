from dataclasses import dataclass

import torch
from torch import nn


def build_mlp(dinput, doutput, hidden_units, activation=nn.SiLU):
    layers = []
    prev = dinput
    for width in hidden_units:
        layers.append(nn.Linear(prev, width))
        layers.append(activation())
        prev = width
    layers.append(nn.Linear(prev, doutput))
    return nn.Sequential(*layers)


@dataclass
class ChartGeometry:
    weights: torch.Tensor
    bases: torch.Tensor
    anchors: torch.Tensor
    latent_shift: torch.Tensor


class ChartConditionalBase(nn.Module):
    def __init__(
        self,
        input_dim,
        condition_dim,
        num_charts=8,
        chart_dim=16,
        hidden_units=(256, 256),
    ):
        super().__init__()
        if chart_dim > input_dim:
            raise ValueError("chart_dim must be <= input_dim")

        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.num_charts = num_charts
        self.chart_dim = chart_dim

        gate_dim = input_dim + condition_dim
        self.gating_net = build_mlp(gate_dim, num_charts, hidden_units)
        self.shift_net = build_mlp(gate_dim, num_charts * chart_dim, hidden_units)

        self.centers = nn.Parameter(torch.zeros(num_charts, input_dim))
        self.raw_bases = nn.Parameter(
            0.05 * torch.randn(num_charts, input_dim, chart_dim)
        )

    def orthonormal_bases(self):
        bases, _ = torch.linalg.qr(self.raw_bases, mode="reduced")
        return bases

    def geometry(self, source, condition):
        if condition is None:
            features = source
        else:
            features = torch.cat([source, condition], dim=-1)

        weights = torch.softmax(self.gating_net(features), dim=-1)
        shift = self.shift_net(features).view(-1, self.num_charts, self.chart_dim)
        bases = self.orthonormal_bases()
        offsets = torch.einsum("bkr,kdr->bkd", shift, bases)
        anchors = source.unsqueeze(1) + self.centers.unsqueeze(0) + offsets
        return ChartGeometry(
            weights=weights,
            bases=bases,
            anchors=anchors,
            latent_shift=shift,
        )

    def forward(self, source, condition):
        geometry = self.geometry(source, condition)
        base = (geometry.weights.unsqueeze(-1) * geometry.anchors).sum(dim=1)
        return base, geometry
