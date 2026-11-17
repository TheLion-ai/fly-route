"""Fly-inspired modules of the exploratory follow-up arms (docs/decisions.md, 16 Nov).

None of them copies measured wiring; each takes one computation of the fly brain and is judged
by whether it trains better than the plain backbone at the same budget.

- `GlobalInhibition`: a wide-field inhibitory neuron pools a population and divides every
  channel's gain (as APL does for Kenyon cells). Global average pool, two linear layers, gain
  1 / (1 + softplus(z)) in (0, 1]. Close to squeeze-and-excitation, with inhibition only.
- `LateralNorm`: lateral inhibition in the medulla as divisive normalization by the activity
  pooled over channels and a 3x3 neighbourhood, with a learned floor.
- `OnOff`: half-wave split of a signed response into ON and OFF channels (L1 and L2 pathways).
- `MushroomHead`: Kenyon-cell readout. A fixed sparse random expansion (each unit reads
  `fan_in` inputs), winner-take-all keeping the top `keep` fraction, then the linear classifier.
"""

import torch
import torch.nn.functional as F
from torch import nn


class GlobalInhibition(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(ch, max(4, ch // reduction))
        self.fc2 = nn.Linear(max(4, ch // reduction), ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.fc2(F.relu(self.fc1(x.mean(dim=(2, 3)))))
        return x / (1 + F.softplus(z))[:, :, None, None]


class LateralNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = nn.Parameter(torch.tensor(0.5413))  # softplus(b) = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = F.avg_pool2d(x.abs().mean(dim=1, keepdim=True), 3, 1, 1)
        return x / (F.softplus(self.b) + pooled)


class OnOff(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([F.relu(x), F.relu(-x)], 1)


class MushroomHead(nn.Module):
    def __init__(
        self,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        units: int = 1024,
        fan_in: int = 6,
        keep: float = 0.1,
    ):
        super().__init__()
        w = torch.zeros(units, in_ch)
        for i in range(units):
            w[i, torch.randperm(in_ch, generator=gen)[:fan_in]] = 1.0 / fan_in
        self.register_buffer("expand", w)
        self.norm = nn.BatchNorm1d(units)
        self.k = max(1, round(keep * units))
        self.fc = nn.Linear(units, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(F.linear(x.mean(dim=(2, 3)), self.expand.to(x.dtype)))
        kth = h.float().topk(self.k, dim=1).values[:, -1:]
        return self.fc(F.relu(h - kth.to(h.dtype)))
