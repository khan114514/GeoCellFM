from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class CouplingOutput:
    matched_target: torch.Tensor
    plan: Optional[torch.Tensor] = None
    indices: Optional[torch.Tensor] = None


class BaseCoupling:
    def pair(self, source: torch.Tensor, target: torch.Tensor) -> CouplingOutput:
        raise NotImplementedError

