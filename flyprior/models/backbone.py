"""The conventional backbone: a stem plus a pyramid of ConvBlock stages."""

import torch
from torch import nn

from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.heads import ClassifierHead


def stage(in_ch: int, out_ch: int, stride: int, blocks: int, depth: int = 2) -> nn.Sequential:
    return nn.Sequential(
        *[
            ConvBlock(in_ch if i == 0 else out_ch, out_ch, stride if i == 0 else 1, depth)
            for i in range(blocks)
        ]
    )


class Pyramid(nn.Module):
    """Stem plus one stage per width, at full resolution and then halving: the conventional
    backbone. Three stages for A-ff and C-dense-early (and per tower for C-dense-late); four
    for B-null, spanning B-fly's 64/32/16/8 (decided 4 Nov). `features` returns the last map.
    """

    def __init__(self, in_ch: int, widths: list[int], blocks_per_stage: int, depth: int = 2):
        super().__init__()
        self.stem = conv_bn(in_ch, widths[0])
        self.stages = nn.ModuleList(
            [
                stage(widths[max(i - 1, 0)], widths[i], 1 if i == 0 else 2, blocks_per_stage, depth)
                for i in range(len(widths))
            ]
        )
        self.out_ch = widths[-1]

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for s in self.stages:
            x = s(x)
        return x


def stage_widths(base_width: int, width_ratio: float = 2.0, n_stages: int = 3) -> list[int]:
    """Stage widths C, rC, r^2 C, ... rounded to even numbers."""
    return [base_width] + [2 * round(base_width * width_ratio**i / 2) for i in range(1, n_stages)]


class PlainNet(nn.Module):
    """A-ff, B-null, C-dense-early: the conventional pyramid with a GAP head."""

    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int,
        blocks_per_stage: int,
        width_ratio: float = 2.0,
        n_stages: int = 3,
        depth: int = 2,
    ):
        super().__init__()
        widths = stage_widths(base_width, width_ratio, n_stages)
        self.body = Pyramid(in_ch, widths, blocks_per_stage, depth)
        self.head = ClassifierHead(self.body.out_ch, num_classes)
        self.realization = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body.features(x))

    def seg_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.body.features(x)

    @property
    def seg_channels(self) -> int:
        return self.body.out_ch
