import torch

from .base import BaseCoupling, CouplingOutput


class SinkhornCoupling(BaseCoupling):
    def __init__(self, epsilon=0.05, n_iters=50, cost_scale=1.0, min_mass=1.0e-8):
        self.epsilon = epsilon
        self.n_iters = n_iters
        self.cost_scale = cost_scale
        self.min_mass = min_mass

    def _cost(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cost = torch.cdist(source, target, p=2).pow(2)
        scale = cost.detach().mean().clamp_min(self.min_mass)
        return self.cost_scale * cost / scale

    def _sinkhorn(self, cost: torch.Tensor) -> torch.Tensor:
        n_source, n_target = cost.shape
        device = cost.device
        dtype = cost.dtype

        log_a = -torch.log(torch.tensor(float(n_source), device=device, dtype=dtype))
        log_b = -torch.log(torch.tensor(float(n_target), device=device, dtype=dtype))
        log_a = log_a.expand(n_source).clone()
        log_b = log_b.expand(n_target).clone()

        log_kernel = -cost / self.epsilon
        u = torch.zeros_like(log_a)
        v = torch.zeros_like(log_b)

        for _ in range(self.n_iters):
            u = log_a - torch.logsumexp(log_kernel + v.unsqueeze(0), dim=1)
            v = log_b - torch.logsumexp(log_kernel + u.unsqueeze(1), dim=0)

        return torch.exp(log_kernel + u.unsqueeze(1) + v.unsqueeze(0))

    def pair(self, source: torch.Tensor, target: torch.Tensor) -> CouplingOutput:
        cost = self._cost(source, target)
        plan = self._sinkhorn(cost)
        row_plan = plan / plan.sum(dim=1, keepdim=True).clamp_min(self.min_mass)
        matched_target = row_plan @ target
        return CouplingOutput(matched_target=matched_target, plan=plan)
