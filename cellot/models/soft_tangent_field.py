import torch
from torch import nn


class SoftTangentDynamics(nn.Module):
    def __init__(self, normal_scale=0.25, restoration_scale=0.1):
        super().__init__()
        self.normal_scale = normal_scale
        self.restoration_scale = restoration_scale

    def project(self, vector, weights, bases):
        coeffs = torch.einsum("bd,kdr->bkr", vector, bases)
        chart_proj = torch.einsum("bkr,kdr->bkd", coeffs, bases)
        return (weights.unsqueeze(-1) * chart_proj).sum(dim=1)

    def restore(self, state, weights, anchors, bases):
        diff = state.unsqueeze(1) - anchors
        coeffs = torch.einsum("bkd,kdr->bkr", diff, bases)
        chart_recon = anchors + torch.einsum("bkr,kdr->bkd", coeffs, bases)
        recon = (weights.unsqueeze(-1) * chart_recon).sum(dim=1)
        return recon - state

    def forward(self, state, tangent_raw, normal_raw, geometry):
        tangent = self.project(tangent_raw, geometry.weights, geometry.bases)
        normal_proj = self.project(normal_raw, geometry.weights, geometry.bases)
        normal = normal_raw - normal_proj
        restoration = self.restore(
            state,
            geometry.weights,
            geometry.anchors,
            geometry.bases,
        )
        velocity = tangent + self.normal_scale * normal
        velocity = velocity + self.restoration_scale * restoration

        components = {
            "tangent_norm": tangent.norm(dim=-1).mean(),
            "normal_norm": normal.norm(dim=-1).mean(),
            "restoration_norm": restoration.norm(dim=-1).mean(),
        }
        return velocity, components
