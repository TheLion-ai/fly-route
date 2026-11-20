"""Dm9-like shared feedback across the colour towers (exploratory option, docs/decisions.md 20 Nov).

In the fly, Dm9 pools the R7/R8 colour channels over a wide field and inhibits all of them.
Here: m_k is the channel mean of tower k's stage-1 output; the shared pool is a fixed Gaussian
blur of the mean over towers of m_k; every tower subtracts a learned per-channel multiple of it.
`pool` picks the control variants: "self" blurs the tower's own m_k (same parameters, no
sharing), "shuffled" takes the shared pool from the next image of the batch (rolled by one, also
at evaluation). `mode="divisive"` divides by 1 + softplus(b * pool) instead (screen only; at
b = 0 it is a constant gain of 1 / (1 + ln 2), not the identity).
"""

import torch
import torch.nn.functional as F
from torch import nn

POOLS = ("shared", "self", "shuffled")
MODES = ("subtractive", "divisive")
KERNEL = 5
SIGMA = 1.0


def gaussian_kernel(size: int = KERNEL, sigma: float = SIGMA) -> torch.Tensor:
    ax = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-(ax**2) / (2 * sigma**2))
    k = g[:, None] * g[None, :]
    return (k / k.sum()).view(1, 1, size, size)


class Dm9Pool(nn.Module):
    """Applied to the list of stage-1 tower outputs; returns the list of modified outputs."""

    def __init__(self, widths: list[int], pool: str = "shared", mode: str = "subtractive"):
        super().__init__()
        assert pool in POOLS and mode in MODES, (pool, mode)
        self.pool, self.mode = pool, mode
        # One-dimensional so that weight decay (weights only) does not act on them.
        self.coef = nn.ParameterList([nn.Parameter(torch.zeros(w)) for w in widths])
        self.register_buffer("kernel", gaussian_kernel(), persistent=False)

    def blur(self, m: torch.Tensor) -> torch.Tensor:
        pad = KERNEL // 2
        return F.conv2d(F.pad(m, (pad,) * 4, mode="reflect"), self.kernel.to(m.dtype))

    def pools(self, s1: list[torch.Tensor]) -> list[torch.Tensor]:
        m = [t.mean(dim=1, keepdim=True) for t in s1]
        if self.pool == "self":
            return [self.blur(mk) for mk in m]
        shared = self.blur(torch.stack(m).mean(dim=0))
        if self.pool == "shuffled":
            shared = shared.roll(1, dims=0)
        return [shared] * len(s1)

    def forward(self, s1: list[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for t, a, p in zip(s1, self.coef, self.pools(s1)):
            a = a.view(1, -1, 1, 1).to(t.dtype)
            if self.mode == "subtractive":
                out.append(t - a * p.to(t.dtype))
            else:
                out.append(t / (1 + F.softplus(a * p.to(t.dtype))))
        return out
