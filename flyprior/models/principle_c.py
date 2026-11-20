"""Principle C: channel reliance narrows with depth (SPEC section 10).

Five physical band groups (configs/eurosat_groups.yaml). C-fly: channel-pure stage-1 towers; a
fixed sparse gate G (5 x 5, at most two ones per row) choosing which towers each stage-2 block
reads; two pure routes to the head; the three mixed towers share a 4-channel bottleneck in
stage 3. C-null keeps the pattern and draws which two groups are pure.
"""

import itertools

import torch
from torch import nn

from flyprior.models.backbone import Pyramid, stage, stage_widths
from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.dm9 import Dm9Pool

GROUP_NAMES = ("visible", "red_edge", "nir", "swir", "coastal_atmos")
BOTTLENECK = 4


def gate_matrix(pure: list[str]) -> list[list[int]]:
    """Rows: the two pure groups, then the three pairs of the other three groups."""
    idx = [GROUP_NAMES.index(g) for g in pure]
    rest = [i for i in range(5) if i not in idx]
    rows = [[i] for i in sorted(idx)] + [list(p) for p in itertools.combinations(rest, 2)]
    return [[int(j in r) for j in range(5)] for r in rows]


def draw_pure(gen: torch.Generator, fly_pure: list[str]) -> list[str]:
    """C-null: a random pair of pure groups, rejecting C-fly's pair."""
    pairs = [p for p in itertools.combinations(GROUP_NAMES, 2) if set(p) != set(fly_pure)]
    return list(pairs[int(torch.randint(len(pairs), (1,), generator=gen, device="cpu"))])


def with_aux(model: nn.Module, feats: list[torch.Tensor]):
    """Logits; in training with `aux_weight` also the per-tower logits (towers, batch, classes)."""
    out = model.fc(torch.cat(feats, dim=1))
    if model.training and model.aux_weight:
        return out, torch.stack([a(f) for a, f in zip(model.aux, feats)])
    return out


class BandTowers(nn.Module):
    """C-fly and C-null."""

    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int,
        blocks_per_stage: int,
        bands: dict[str, list[int]],
        pure: list[str],
        random_pure: bool = False,
        depth: int = 2,
        aux_weight: float = 0.0,
        bottleneck: int = BOTTLENECK,
        dm9: str = "off",
        dm9_mode: str = "subtractive",
        mix_stage: int = 2,
        width_ratio: float = 2.0,
    ):
        super().__init__()
        assert in_ch == 13
        # Follow-up option (docs/decisions.md, 20 Nov, late mixing): the stage at which the gate
        # matrix pairs the towers. 2 is C-fly; 3 runs stage 2 per tower and pairs them at the
        # start of stage 3. `width_ratio` (2.0 = C-fly) is a width knob for matching that case.
        assert mix_stage in (2, 3)
        self.mix_stage = mix_stage
        # Follow-up option (docs/decisions.md, 17 Nov): channels of the shared stage-3 message.
        self.bottleneck = bottleneck
        if random_pure:
            pure = draw_pure(gen, pure)
        G = gate_matrix(pure)
        w1, w2, w3 = stage_widths(base_width, width_ratio)
        self.band_idx = [bands[g] for g in GROUP_NAMES]
        self.rows = [[j for j in range(5) if r[j]] for r in G]
        self.mixed = [len(r) == 2 for r in self.rows]

        self.stage1 = nn.ModuleList(
            [
                nn.Sequential(conv_bn(len(b), w1), stage(w1, w1, 1, blocks_per_stage, depth))
                for b in self.band_idx
            ]
        )
        if mix_stage == 2:
            self.stage2 = nn.ModuleList(
                [stage(len(r) * w1, w2, 2, blocks_per_stage, depth) for r in self.rows]
            )
            self.transition = nn.ModuleList([ConvBlock(w2, w3, 2, depth) for _ in self.rows])
        else:  # one stage-2 block per tower; the rows then pair their outputs in the transition
            self.stage2 = nn.ModuleList(
                [stage(w1, w2, 2, blocks_per_stage, depth) for _ in self.band_idx]
            )
            self.transition = nn.ModuleList(
                [ConvBlock(len(r) * w2, w3, 2, depth) for r in self.rows]
            )
        self.stage3 = nn.ModuleList()
        self.proj = nn.ModuleList()
        for _ in range(blocks_per_stage):
            self.stage3.append(
                nn.ModuleList(
                    [ConvBlock(w3 + bottleneck if m else w3, w3, 1, depth) for m in self.mixed]
                )
            )
            self.proj.append(
                nn.ModuleList(
                    [
                        nn.Conv2d(w3, bottleneck, 1, bias=False) if m else nn.Identity()
                        for m in self.mixed
                    ]
                )
            )
        self.fc = nn.Linear(5 * w3, num_classes)
        # Follow-up option (docs/decisions.md, 17 Nov): per-tower classifiers for training only.
        self.aux_weight = aux_weight
        if aux_weight:
            self.aux = nn.ModuleList([nn.Linear(w3, num_classes) for _ in self.rows])
        self.realization = {"gate_matrix": G, "pure_groups": sorted(pure)}
        # Follow-up option (docs/decisions.md, 20 Nov): Dm9-like feedback between stage 1 and 2.
        # Built last, so that off or on, every other parameter draws the same random numbers.
        self.dm9 = None if dm9 == "off" else Dm9Pool([w1] * 5, dm9, dm9_mode)

    def pre_mix(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Maps still channel-pure, one per band group, just before the gate matrix pairs them:
        stage 1 for mix_stage 2, stage 2 for mix_stage 3."""
        s1 = [tower(x[:, idx]) for tower, idx in zip(self.stage1, self.band_idx)]
        if self.dm9 is not None:
            s1 = self.dm9(s1)
        if self.mix_stage == 3:
            return [blk(s) for blk, s in zip(self.stage2, s1)]
        return s1

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """One pooled feature vector per tower, in the order of the gate matrix's rows."""
        s = self.pre_mix(x)
        if self.mix_stage == 3:
            h = [t(torch.cat([s[j] for j in r], dim=1)) for t, r in zip(self.transition, self.rows)]
        else:
            h = [blk(torch.cat([s[j] for j in r], dim=1)) for blk, r in zip(self.stage2, self.rows)]
            h = [t(y) for t, y in zip(self.transition, h)]
        z = torch.zeros_like(h[0][:, : self.bottleneck])
        for blocks, projs in zip(self.stage3, self.proj):
            z = z + sum(p(t) for p, t, m in zip(projs, h, self.mixed) if m)
            h = [
                b(torch.cat([t, z], dim=1)) if m else b(t) for b, t, m in zip(blocks, h, self.mixed)
            ]
        return [t.mean(dim=(2, 3)) for t in h]

    def forward(self, x: torch.Tensor):
        return with_aux(self, self.features(x))


class LateFusion(nn.Module):
    """C-dense-late: one plain three-stage tower per group, concatenated at the head."""

    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int,
        blocks_per_stage: int,
        bands: dict[str, list[int]],
        depth: int = 2,
        width_ratio: float = 2.0,
        aux_weight: float = 0.0,
    ):
        super().__init__()
        widths = stage_widths(base_width, width_ratio)
        self.band_idx = [bands[g] for g in GROUP_NAMES]
        self.towers = nn.ModuleList(
            [Pyramid(len(b), widths, blocks_per_stage, depth) for b in self.band_idx]
        )
        self.fc = nn.Linear(5 * widths[2], num_classes)
        self.aux_weight = aux_weight
        if aux_weight:
            self.aux = nn.ModuleList([nn.Linear(widths[2], num_classes) for _ in self.towers])
        self.realization = {}

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """One pooled feature vector per tower, in the order of `GROUP_NAMES`."""
        return [
            t.features(x[:, idx]).mean(dim=(2, 3)) for t, idx in zip(self.towers, self.band_idx)
        ]

    def forward(self, x: torch.Tensor):
        return with_aux(self, self.features(x))
