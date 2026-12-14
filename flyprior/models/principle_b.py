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

from flyprior.models.backbone import stage_widths
from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.heads import SegHead, cat_at_first

N_GROUPS = 4
NON_IDENTITY_PERMS = [p for p in itertools.permutations(range(N_GROUPS)) if p != (0, 1, 2, 3)]


def draw_permutation(gen: torch.Generator, draws: int = 1) -> list[int]:
    """The `draws`-th non-identity permutation drawn from the structure RNG (1-based); later
    draws replace earlier ones the matcher could not match (SPEC section 20 item 9)."""
    for _ in range(draws):
        i = int(torch.randint(len(NON_IDENTITY_PERMS), (1,), generator=gen, device="cpu"))
    return list(NON_IDENTITY_PERMS[i])


class Exchange(nn.Module):
    """Every group receives the sum over groups of a resampled projection of their outputs.

    `pool_down` (follow-up option, docs/decisions.md, 16 Nov): a path to a lower resolution is
    average pooling by the resolution ratio, a 1x1 projection and BatchNorm instead of the chain
    of stride-2 3x3 convolutions; paths to a higher resolution are unchanged. The fly's
    wide-field neurons work this way: one neuron sums the inputs of many columns.
    """

    def __init__(
        self,
        widths: list[int],
        neighbours: bool = False,
        pool_down: bool = False,
        fine_gate: str = "none",
    ):
        super().__init__()
        if fine_gate not in ("none", "global", "spatial"):
            raise ValueError(f"Unknown fine-scale gate: {fine_gate}")
        self.fine_gate = fine_gate
        self.paths = nn.ModuleList()
        for j, wj in enumerate(widths):
            row = nn.ModuleList()
            for i, wi in enumerate(widths):
                if i == j or (neighbours and abs(i - j) > 1):
                    row.append(nn.Identity())
                elif i > j:  # lower resolution source: 1x1 projection, then upsample
                    row.append(nn.Sequential(nn.Conv2d(wi, wj, 1, bias=False), nn.BatchNorm2d(wj)))
                elif pool_down:  # higher resolution source: average over the pooled columns
                    row.append(
                        nn.Sequential(
                            nn.AvgPool2d(2 ** (j - i)),
                            nn.Conv2d(wi, wj, 1, bias=False),
                            nn.BatchNorm2d(wj),
                        )
                    )
                else:  # higher resolution source: chain of stride-2 3x3 convs
                    steps = [conv_bn(wi, wi, 2) for _ in range(j - i - 1)]
                    steps.append(conv_bn(wi, wj, 2, relu=False))
                    row.append(nn.Sequential(*steps))
            self.paths.append(row)
        if fine_gate != "none":
            # Keep initialization of all shared backbone/head weights paired across arms.
            with torch.random.fork_rng(devices=[]):
                self.gate = nn.Conv2d(2 * widths[0], 1, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        else:
            self.gate = None

    def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for j, row in enumerate(self.paths):
            acc = xs[j]
            for i, path in enumerate(row):
                if isinstance(path, nn.Identity):
                    continue
                y = path(xs[i])
                if i > j:
                    y = F.interpolate(
                        y, size=xs[j].shape[-2:], mode="bilinear", align_corners=False
                    )
                if self.gate is not None and (i, j) == (1, 0):
                    gain = 2 * torch.sigmoid(self.gate(torch.cat((xs[j], y), dim=1)))
                    if self.fine_gate == "global":
                        gain = gain.mean(dim=(2, 3), keepdim=True)
                    y = gain * y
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
        neighbours: bool = False,
        group_blocks: list[int] | None = None,
        pool_down: bool = False,
        gradual: bool = False,
        width_ratio: float = 2.0,
        seg_all: bool = False,
    ):
        super().__init__()
        # Follow-up options (docs/decisions.md, 16 Nov), off in every SPEC arm. `neighbours`: a
        # group exchanges only with the next higher and lower resolution. `group_blocks`:
        # ConvBlocks per group in every repetition (default one each), so that the cheap
        # low-resolution groups can be deeper. `pool_down`: see Exchange. `gradual`: stage 1
        # holds the 64 and 32 groups, stage 2 adds 16 and stage 3 adds 8, each new group made by
        # the stride-2 convolution in `self.down` from the lowest group after the stage's last
        # exchange; in the fly the lamina is purely columnar and wide-field types come in with
        # depth (receptive-field size correlates with layer at r = 0.30, not zero).
        # `width_ratio`: channels C, rC, r^2 C, r^3 C instead of doubling, rounded as in
        # `stage_widths`; unit count still falls with resolution for r < 4. Not used with
        # `shuffle`. `seg_all`: the segmentation head reads all four groups, upsampled to full
        # resolution, instead of the full-resolution group alone.
        group_blocks = list(group_blocks or [1] * N_GROUPS)
        drawn = draw_permutation(gen, draws) if shuffle else None
        perm = permutation if permutation is not None else drawn
        levels = perm if perm is not None else list(range(N_GROUPS))
        # Group g sits at resolution 1/2^g and gets C * r^levels[g] channels (r = 2: C * 2^level).
        by_level = stage_widths(base_width, width_ratio, N_GROUPS)
        w = [by_level[levels[g]] for g in range(N_GROUPS)]
        self.widths = w
        self.gradual = gradual
        self.seg_all = seg_all

        self.stem = conv_bn(in_ch, w[0])
        self.down = nn.ModuleList([conv_bn(w[g - 1], w[g], 2) for g in range(1, N_GROUPS)])
        self.stages = nn.ModuleList()
        for s in range(3):
            n = s + 2 if gradual else N_GROUPS  # groups present in this stage
            reps = nn.ModuleList()
            for _ in range(blocks_per_stage):
                reps.append(
                    nn.ModuleList(
                        [
                            nn.ModuleList(
                                [
                                    ConvBlock(c, c, 1, depth)
                                    if k == 1
                                    else nn.Sequential(
                                        *[ConvBlock(c, c, 1, depth) for _ in range(k)]
                                    )
                                    for c, k in zip(w[:n], group_blocks)
                                ]
                            ),
                            Exchange(w[:n], neighbours, pool_down),
                        ]
                    )
                )
            self.stages.append(reps)
        self.final = Exchange(w, neighbours, pool_down)
        self.fc = nn.Linear(sum(w), num_classes)
        self.realization = {
            "group_permutation": perm,
            "permutation_draws": draws if shuffle else None,
            "widths": w,
        }

    def groups(self, x: torch.Tensor) -> list[torch.Tensor]:
        xs = [self.stem(x)]
        for d in self.down[: 1 if self.gradual else None]:
            xs.append(d(xs[-1]))
        for reps in self.stages:
            for blocks, exchange in reps:
                xs = exchange([b(t) for b, t in zip(blocks, xs)])
            if len(xs) < N_GROUPS:  # gradual: the next stage adds a group
                xs.append(self.down[len(xs) - 1](xs[-1]))
        return self.final(xs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.cat([g.mean(dim=(2, 3)) for g in self.groups(x)], dim=1))

    def seg_features(self, x: torch.Tensor) -> torch.Tensor:
        groups = self.groups(x)
        return cat_at_first(groups) if self.seg_all else groups[0]

    @property
    def seg_channels(self) -> int:
        return sum(self.widths) if self.seg_all else self.widths[0]

    def unit_counts(self, input_hw: int = 64) -> dict[tuple[int, int], int]:
        """Units (channels x positions) per (stage, group); identical across stages. With
        `gradual`, only the groups a stage holds."""
        return {
            (s, g): self.widths[g] * (input_hw // 2**g) ** 2
            for s in (1, 2, 3)
            for g in range(s + 1 if self.gradual else N_GROUPS)
        }


class SegModel(nn.Module):
    """A trained backbone with its classifier replaced by SegHead (SPEC section 6.4)."""

    def __init__(self, backbone: nn.Module, num_classes: int = 3):
        super().__init__()
        self.backbone = backbone
        self.head = SegHead(backbone.seg_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone.seg_features(x), x.shape[-2:])
