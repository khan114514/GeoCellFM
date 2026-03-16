import torch

from .base import BaseCoupling, CouplingOutput


class RandomCoupling(BaseCoupling):
    def __init__(self, replacement=False):
        self.replacement = replacement

    def pair(self, source: torch.Tensor, target: torch.Tensor) -> CouplingOutput:
        n_source = source.shape[0]
        n_target = target.shape[0]

        if n_target >= n_source and not self.replacement:
            indices = torch.randperm(n_target, device=target.device)[:n_source]
        else:
            indices = torch.randint(
                low=0, high=n_target, size=(n_source,), device=target.device
            )

        return CouplingOutput(matched_target=target[indices], indices=indices)

