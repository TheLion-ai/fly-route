"""Sign gates for Principle A (SPEC section 8.3).

A gate combines a block output `f` with the target pre-activation `u`, channel by channel.
Magnitudes pass through softplus, so a channel's sign is structural, not learned. Channel kinds:
0 additive (u + f), 1 subtractive (u - f), 2 divisive (u / (1 + f + beta), with beta a learned
non-negative floor initialized at 0.5).

Follow-up option (docs/decisions.md, 16 Nov), off in every SPEC arm: a learned non-negative
strength alpha, one scalar per gate, scales the gate's action: u + alpha * f, u - alpha * f,
u / (1 + alpha * (f + beta)). At alpha = 1 this is the gate above; at alpha = 0 it returns u.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

ADD, SUB, DIV = 0, 1, 2
BETA_INIT = 0.5


def fixed_kinds(n: int, inhibitory: float, divisive: bool, gen: torch.Generator) -> list[int]:
    """Exact counts: round((1 - inhibitory) * n) additive; the rest subtractive, or split
    equally subtractive/divisive (subtractive gets the odd channel). Channels placed at random."""
    n_add = round((1 - inhibitory) * n)
    n_inh = n - n_add
    n_div = n_inh // 2 if divisive else 0
    kinds = [ADD] * n_add + [SUB] * (n_inh - n_div) + [DIV] * n_div
    order = torch.randperm(n, generator=gen, device="cpu").tolist()
    return [kinds[i] for i in order]


def bernoulli_kinds(n: int, divisive: bool, gen: torch.Generator) -> list[int]:
    """Additive with probability 0.5, else inhibitory (equal odds subtractive/divisive)."""
    u = torch.rand(n, generator=gen, device="cpu").tolist()
    if divisive:
        return [ADD if x < 0.5 else (SUB if x < 0.75 else DIV) for x in u]
    return [ADD if x < 0.5 else SUB for x in u]


class SignGate(nn.Module):
    def __init__(self, kinds: list[int], alpha: float | None = None):
        super().__init__()
        # Index lists come from the Python list, so the gate also builds on the meta device.
        self._counts = {"add": kinds.count(ADD), "sub": kinds.count(SUB), "div": kinds.count(DIV)}
        sign = [1.0 if k == ADD else -1.0 if k == SUB else 0.0 for k in kinds]
        self.register_buffer("kinds", torch.tensor(kinds))
        self.register_buffer("sign", torch.tensor(sign).view(1, -1, 1, 1))
        self.register_buffer("is_div", torch.tensor([k == DIV for k in kinds]).view(1, -1, 1, 1))
        self.register_buffer("div_idx", torch.tensor([i for i, k in enumerate(kinds) if k == DIV]))
        self.b = None
        if self._counts["div"]:  # softplus(b) starts at BETA_INIT
            init = math.log(math.expm1(BETA_INIT))
            self.b = nn.Parameter(torch.full((self._counts["div"],), init))
        self.a = None
        if alpha is not None:  # softplus(a) starts at alpha; 1-d, so no weight decay
            self.a = nn.Parameter(torch.full((1,), math.log(math.expm1(alpha))))

    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def forward(self, u: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        f = F.softplus(f)
        alpha = 1.0 if self.a is None else F.softplus(self.a).to(f.dtype)
        if self.a is not None:
            f = alpha * f
        out = u + self.sign * f
        if self.b is None:
            return out
        beta = torch.zeros(self.kinds.numel(), device=u.device, dtype=f.dtype)
        beta = beta.index_put((self.div_idx,), F.softplus(self.b).to(f.dtype))
        return torch.where(self.is_div, u / (1 + f + alpha * beta.view(1, -1, 1, 1)), out)
