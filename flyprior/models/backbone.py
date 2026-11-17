"""The conventional backbone: a stem plus a pyramid of ConvBlock stages."""

import torch
from torch import nn

from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.flymods import LateralNorm, MushroomHead, OnOff
from flyprior.models.frontend import build_front
from flyprior.models.heads import ClassifierHead, cat_at_first


def stage(
    in_ch: int, out_ch: int, stride: int, blocks: int, depth: int = 2, mods: tuple = ()
) -> nn.Sequential:
    """`mods` (follow-up arms only): "inhibition" inside every block, "lateral" after the stage."""
    layers = [
        ConvBlock(
            in_ch if i == 0 else out_ch,
            out_ch,
            stride if i == 0 else 1,
            depth,
            inhibition="inhibition" in mods,
        )
        for i in range(blocks)
    ]
    if "lateral" in mods:
        layers.append(LateralNorm())
    return nn.Sequential(*layers)


class Pyramid(nn.Module):
    """Stem plus one stage per width, at full resolution and then halving: the conventional
    backbone. Three stages for A-ff and C-dense-early (and per tower for C-dense-late); four
    for B-null, spanning B-fly's 64/32/16/8 (decided 4 Nov). `features` returns the last map.
    """

    def __init__(
        self,
        in_ch: int,
        widths: list[int],
        blocks_per_stage: int,
        depth: int = 2,
        mods: tuple = (),
    ):
        super().__init__()
        if "onoff" in mods:  # half as many stem filters, each split into ON and OFF
            stem = conv_bn(in_ch, widths[0] // 2, relu=False)
            self.stem = nn.Sequential(*stem, OnOff())
        else:
            self.stem = conv_bn(in_ch, widths[0])
        self.stages = nn.ModuleList(
            [
                stage(
                    widths[max(i - 1, 0)],
                    widths[i],
                    1 if i == 0 else 2,
                    blocks_per_stage,
                    depth,
                    mods,
                )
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
        front: str | None = None,
        front_stats: tuple | None = None,
        front_args: dict | None = None,
        mods: list[str] | None = None,
        seg_all: bool = False,
    ):
        super().__init__()
        widths = stage_widths(base_width, width_ratio, n_stages)
        # Follow-up option (docs/decisions.md, 16 Nov): the segmentation head reads every
        # stage's output, upsampled to the first stage's resolution, as MultiRes does with it.
        self.seg_all = seg_all
        self.widths = widths
        # Fixed front end of the follow-up arms (flyprior/models/frontend.py); None for SPEC arms.
        self.front = build_front(front, front_stats, gen, **(front_args or {})) if front else None
        mods = tuple(mods or ())  # fly-inspired modules of the follow-up arms (flymods.py)
        self.body = Pyramid(
            self.front.out_ch if front else in_ch, widths, blocks_per_stage, depth, mods
        )
        if "mushroom" in mods:
            self.head = MushroomHead(self.body.out_ch, num_classes, gen)
        else:
            self.head = ClassifierHead(self.body.out_ch, num_classes)
        self.realization = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.front is not None:
            x = self.front(x)
        return self.head(self.body.features(x))

    def seg_features(self, x: torch.Tensor) -> torch.Tensor:
        if not self.seg_all:
            return self.body.features(x)
        x = self.body.stem(x)
        maps = []
        for s in self.body.stages:
            x = s(x)
            maps.append(x)
        return cat_at_first(maps)

    @property
    def seg_channels(self) -> int:
        return sum(self.widths) if self.seg_all else self.body.out_ch
