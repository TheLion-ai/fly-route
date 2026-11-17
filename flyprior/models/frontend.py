"""Fixed front ends for the exploratory follow-up arms (docs/decisions.md, 16 Nov).

`FlyFront` copies the first stages of fly vision as fixed, parameter-free image operations:

1. Luminance adaptation (photoreceptors and lamina): local Weber contrast
   w = (i - L) / (L + eps), with L a Gaussian-blurred copy of the intensity i.
2. Contrast normalization (medulla; Drews et al. 2020): n = w / (sigma + pool(|w|)), with
   pool a wider Gaussian.
3. ON/OFF split (L1 and L2 pathways): relu(n) and relu(-n).
4. A luminance channel (L3 pathway), kept beside the contrast channels: the blurred
   normalized input, or with `log_luminance` the log of the blurred intensity (compressive, as
   L3 is), standardized roughly by fixed constants.

Each step runs per colour channel, so an RGB image gives 6 contrast channels and, with
`luminance=True`, 3 luminance channels. `RandomFront` is its null: the same number of fixed
output channels from random 5x5 filters and a ReLU, with no adaptation, normalization or
opponency. `Standardize` is the non-biological control: each image's channels are shifted and
scaled to zero mean and unit variance, which removes global brightness and contrast. Inputs
are the harness's normalized images; `mean` and `std` undo the normalization.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def gaussian_kernel(sigma: float) -> torch.Tensor:
    r = math.ceil(2.5 * sigma)
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def blur(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Separable Gaussian blur per channel, reflect padding."""
    c, r = x.shape[1], k.numel() // 2
    k = k.to(x.dtype)
    x = F.pad(x, (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


class FlyFront(nn.Module):
    def __init__(
        self,
        mean: tuple[float, ...],
        std: tuple[float, ...],
        luminance: bool = True,
        log_luminance: bool = False,
        sigma: float = 0.03,
        surround: float = 2.0,
        pool: float = 3.0,
        eps: float = 0.05,
    ):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))
        self.register_buffer("k_surround", gaussian_kernel(surround))
        self.register_buffer("k_pool", gaussian_kernel(pool))
        self.luminance, self.log_luminance = luminance, log_luminance
        self.sigma, self.eps = sigma, eps
        self.out_ch = len(mean) * (3 if luminance else 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        i = (x * self.std + self.mean).clamp(min=0.0)
        local = blur(i, self.k_surround)
        w = (i - local) / (local + self.eps)
        n = w / (self.sigma + blur(w.abs(), self.k_pool))
        out = [F.relu(n), F.relu(-n)]
        if self.luminance:
            # log(0.45 + eps) is about -0.7 and the log intensity of images has sd near 0.6
            lum = (torch.log(local + self.eps) + 0.7) / 0.6 if self.log_luminance else None
            out.append(blur(x, self.k_surround) if lum is None else lum)
        return torch.cat(out, 1)


class RandomFront(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, gen: torch.Generator):
        super().__init__()
        w = torch.randn(out_ch, in_ch, 5, 5, generator=gen)
        w = w - w.mean(dim=(1, 2, 3), keepdim=True)
        self.register_buffer("weight", w / w.flatten(1).norm(dim=1).view(-1, 1, 1, 1))
        self.out_ch = out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x.float(), (2, 2, 2, 2), mode="reflect")
        return F.relu(F.conv2d(x, self.weight))


class Standardize(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.out_ch = in_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True) + 1e-3)


def build_front(kind: str, stats, gen: torch.Generator, **kw) -> nn.Module:
    """`fly`, `fly-nolum` (no luminance channel), `random` (as many channels as `fly`) or
    `standardize` (per-image standardization)."""
    mean, std = stats
    if kind == "fly":
        return FlyFront(mean, std, True, **kw)
    if kind == "fly-nolum":
        return FlyFront(mean, std, False, **kw)
    if kind == "random":
        return RandomFront(len(mean), 3 * len(mean), gen)
    if kind == "standardize":
        return Standardize(len(mean))
    raise KeyError(kind)
