"""Principle B: abundance sets resolution (SPEC section 9).

B-fly and B-shuffle hold four resolution groups in every stage (1, 1/2, 1/4, 1/8 of the
input) with an HRNet-style exchange after every block. B-fly gives the groups C, 2C, 4C, 8C
channels from full to lowest resolution, so unit count (channels x positions) halves with each
halving of resolution. B-shuffle permutes that channel vector across the resolutions.
"""

import itertools

import torch
import torch.nn.functional as F
from torch import nn

from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.heads import SegHead

N_GROUPS = 4
NON_IDENTITY_PERMS = [p for p in itertools.permutations(range(N_GROUPS)) if p != (0, 1, 2, 3)]


def draw_permutation(gen: torch.Generator, draws: int = 1) -> list[int]:
    """The `draws`-th non-identity permutation drawn from the structure RNG (1-based); later
    draws replace earlier ones the matcher could not match (SPEC section 20 item 9)."""
    for _ in range(draws):
        i = int(torch.randint(len(NON_IDENTITY_PERMS), (1,), generator=gen, device="cpu"))
    return list(NON_IDENTITY_PERMS[i])


class Exchange(nn.Module):
    """Every group receives the sum over groups of a resampled projection of their outputs."""

    def __init__(self, widths: list[int]):
        super().__init__()
        self.paths = nn.ModuleList()
        for j, wj in enumerate(widths):
            row = nn.ModuleList()
            for i, wi in enumerate(widths):
                if i == j:
                    row.append(nn.Identity())
                elif i > j:  # lower resolution source: 1x1 projection, then upsample
                    row.append(nn.Sequential(nn.Conv2d(wi, wj, 1, bias=False), nn.BatchNorm2d(wj)))
                else:  # higher resolution source: chain of stride-2 3x3 convs
                    steps = [conv_bn(wi, wi, 2) for _ in range(j - i - 1)]
                    steps.append(conv_bn(wi, wj, 2, relu=False))
                    row.append(nn.Sequential(*steps))
            self.paths.append(row)

    def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for j, row in enumerate(self.paths):
            acc = xs[j]
            for i, path in enumerate(row):
                if i == j:
                    continue
                y = path(xs[i])
                if i > j:
                    y = F.interpolate(
                        y, size=xs[j].shape[-2:], mode="bilinear", align_corners=False
                    )
                acc = acc + y
            out.append(F.relu(acc))
        return out


class MultiRes(nn.Module):
    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int,
        blocks_per_stage: int,
        shuffle: bool = False,
        permutation: list[int] | None = None,
        draws: int = 1,
        depth: int = 2,
    ):
        super().__init__()
        drawn = draw_permutation(gen, draws) if shuffle else None
        perm = permutation if permutation is not None else drawn
        levels = perm if perm is not None else list(range(N_GROUPS))
        # Group g sits at resolution 1/2^g and gets C * 2^levels[g] channels.
        w = [base_width * 2 ** levels[g] for g in range(N_GROUPS)]
        self.widths = w

        self.stem = conv_bn(in_ch, w[0])
        self.down = nn.ModuleList([conv_bn(w[g - 1], w[g], 2) for g in range(1, N_GROUPS)])
        self.stages = nn.ModuleList()
        for _ in range(3):
            reps = nn.ModuleList()
            for _ in range(blocks_per_stage):
                reps.append(
                    nn.ModuleList(
                        [
                            nn.ModuleList([ConvBlock(c, c, 1, depth) for c in w]),
                            Exchange(w),
                        ]
                    )
                )
            self.stages.append(reps)
        self.final = Exchange(w)
        self.fc = nn.Linear(sum(w), num_classes)
        self.realization = {
            "group_permutation": perm,
            "permutation_draws": draws if shuffle else None,
            "widths": w,
        }

    def groups(self, x: torch.Tensor) -> list[torch.Tensor]:
        xs = [self.stem(x)]
        for d in self.down:
            xs.append(d(xs[-1]))
        for reps in self.stages:
            for blocks, exchange in reps:
                xs = exchange([b(t) for b, t in zip(blocks, xs)])
        return self.final(xs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.cat([g.mean(dim=(2, 3)) for g in self.groups(x)], dim=1))

    def seg_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.groups(x)[0]

    @property
    def seg_channels(self) -> int:
        return self.widths[0]

    def unit_counts(self, input_hw: int = 64) -> dict[tuple[int, int], int]:
        """Units (channels x positions) per (stage, group); identical across stages."""
        return {
            (s, g): self.widths[g] * (input_hw // 2**g) ** 2
            for s in (1, 2, 3)
            for g in range(N_GROUPS)
        }


class SegModel(nn.Module):
    """A trained backbone with its classifier replaced by SegHead (SPEC section 6.4)."""

    def __init__(self, backbone: nn.Module, num_classes: int = 3):
        super().__init__()
        self.backbone = backbone
        self.head = SegHead(backbone.seg_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone.seg_features(x), x.shape[-2:])
