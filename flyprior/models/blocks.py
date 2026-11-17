"""The one block primitive and the one plain backbone built from it."""

import torch
from torch import nn

from flyprior.models.flymods import GlobalInhibition


def conv_bn(in_ch: int, out_ch: int, stride: int = 1, relu: bool = True) -> nn.Sequential:
    layers = [nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False), nn.BatchNorm2d(out_ch)]
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ConvBlock(nn.Module):
    """`depth` repetitions of 3x3 conv, BatchNorm, ReLU, plus a residual connection.

    The first repetition carries the stride. `hidden` is the width of the inner repetitions
    (default `out_ch`); Principle A uses it to set each connection kind's parameter share.
    The shortcut is the identity when shapes allow and a 1x1 projection otherwise.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        depth: int = 2,
        hidden: int | None = None,
        inhibition: bool = False,
    ):
        super().__init__()
        hidden = hidden or out_ch
        widths = [in_ch] + [hidden] * (depth - 1) + [out_ch]
        self.body = nn.Sequential(
            *[conv_bn(widths[i], widths[i + 1], stride if i == 0 else 1) for i in range(depth)]
        )
        if inhibition:  # follow-up arms only (flyprior/models/flymods.py)
            self.body.append(GlobalInhibition(out_ch))
        if in_ch == out_ch and stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1, stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + self.shortcut(x)
