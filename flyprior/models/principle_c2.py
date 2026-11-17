"""Principle C, second implementation (exploratory follow-up, docs/decisions.md 16 Nov).

Hoeller's eight input channels are of two kinds: separate sensors (R7, R8, R7d, R8d, HB eyelet)
and three branches of one sensor's signal after its first synapse (L1, L2, L3). Three routes stay
largely unmixed: one sensor (R7d) and two branches (L2, L3). C2 has both kinds. Stage 1 is
C-fly's: one channel-pure tower per band group. The `branch` group's stage-1 output is then split
by channel into `private` branches that run alone to the head and one branch that joins every
mixed tower. The other pure group runs alone as in C-fly, and the remaining three groups mix in
pairs and share C-fly's stage-3 bottleneck.

Options of the third round (docs/decisions.md, 17 Nov), all off by default; with them off the
state dict, the initial weights and the outputs are those of the model above.

- `mix_into`: which of the three mixed towers (in the order of `realization["towers"]`) read the
  shared branch; `mix_gain` adds one learned non-negative strength per allowed connection.
- `branch_ops`: one fixed, parameter-free operator per branch at its entry (`OPS`).
- `recv_gate`, `msg_norm`, `msg_decay`: how a mixed tower reads the bottleneck message.
  `stage3_blocks` sets the number of stage-3 blocks (message rounds) apart from the other stages.
- `aux_weight`: one linear classifier per tower, used in training only (the loop adds their mean
  cross-entropy with this weight).
"""

import itertools

import torch
import torch.nn.functional as F
from torch import nn

from flyprior.models.backbone import stage, stage_widths
from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.principle_c import BOTTLENECK, GROUP_NAMES, with_aux


def lowpass(x: torch.Tensor) -> torch.Tensor:
    """5x5 local mean: keeps the signal level and the low spatial frequencies."""
    return F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)


def contrast(x: torch.Tensor) -> torch.Tensor:
    """Local contrast: deviation from the 5x5 local mean over the local mean absolute
    deviation. The local level and the local gain of the signal are removed."""
    x = x.float()
    d = x - lowpass(x)
    return d / (lowpass(d.abs()) + 0.1)


OPS = {"identity": lambda x: x, "lowpass": lowpass, "contrast": contrast}


class BranchTowers(nn.Module):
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
        branch: str,
        private: int = 2,
        depth: int = 2,
        width_ratio: float = 2.0,
        mix_into: list[int] | None = None,
        mix_gain: bool = False,
        branch_ops: list[str] | None = None,
        recv_gate: bool = False,
        msg_norm: bool = False,
        msg_decay: float | str | None = None,
        stage3_blocks: int | None = None,
        aux_weight: float = 0.0,
    ):
        super().__init__()
        assert in_ch == 13 and branch in pure
        assert branch_ops is None or len(branch_ops) == private + 1
        assert msg_decay is None or msg_decay == "learned" or 0.0 <= msg_decay <= 1.0
        mix_into = [0, 1, 2] if mix_into is None else list(mix_into)
        w1, w2, w3 = stage_widths(base_width, width_ratio)
        self.band_idx = [bands[g] for g in GROUP_NAMES]
        self.branch = GROUP_NAMES.index(branch)
        sensor = [GROUP_NAMES.index(g) for g in pure if g != branch]
        rest = [i for i in range(5) if GROUP_NAMES[i] not in pure]
        # Channel slices of the branch group's stage-1 output; the last one joins the mixed towers.
        cuts = [round(k * w1 / (private + 1)) for k in range(private + 2)]
        self.slices = [slice(a, b) for a, b in zip(cuts, cuts[1:])]
        mix = self.slices[-1]
        # Every tower's stage-2 input: (stage-1 tower, channel slice) sources and whether it mixes.
        self.sources = (
            [([(i, slice(0, w1))], False) for i in sensor]
            + [([(self.branch, s)], False) for s in self.slices[:-1]]
            + [
                (
                    [(i, slice(0, w1)), (j, slice(0, w1))]
                    + ([(self.branch, mix)] if k in mix_into else []),
                    True,
                )
                for k, (i, j) in enumerate(itertools.combinations(rest, 2))
            ]
        )
        self.mixed = [m for _, m in self.sources]
        self.ops = branch_ops
        self.msg_decay = msg_decay
        self.aux_weight = aux_weight
        # Interventions and traces for diagnostics (scripts/dev_c.py); never set in training.
        # "mix": shared branch zeroed; "bottleneck": message zeroed; "recv": reception gates open
        self.cut: set[str] = set()
        self.trace: dict | None = None

        self.stage1 = nn.ModuleList(
            [
                nn.Sequential(conv_bn(len(b), w1), stage(w1, w1, 1, blocks_per_stage, depth))
                for b in self.band_idx
            ]
        )
        self.stage2 = nn.ModuleList(
            [
                stage(sum(s.stop - s.start for _, s in src), w2, 2, blocks_per_stage, depth)
                for src, _ in self.sources
            ]
        )
        self.transition = nn.ModuleList([ConvBlock(w2, w3, 2, depth) for _ in self.sources])
        self.stage3 = nn.ModuleList()
        self.proj = nn.ModuleList()
        for _ in range(stage3_blocks or blocks_per_stage):
            self.stage3.append(
                nn.ModuleList(
                    [ConvBlock(w3 + BOTTLENECK if m else w3, w3, 1, depth) for m in self.mixed]
                )
            )
            self.proj.append(
                nn.ModuleList(
                    [
                        nn.Conv2d(w3, BOTTLENECK, 1, bias=False) if m else nn.Identity()
                        for m in self.mixed
                    ]
                )
            )
        self.fc = nn.Linear(len(self.sources) * w3, num_classes)
        n_mixed, n3 = sum(self.mixed), len(self.stage3)
        if mix_gain:  # softplus(0.5413) = 1; 1-d, so no weight decay
            self.mix_a = nn.Parameter(torch.full((len(mix_into),), 0.5413))
        if recv_gate:  # per block and mixed tower; starts open (sigmoid(2) = 0.88) for any input
            self.recv = nn.ModuleList(
                [
                    nn.ModuleList([nn.Linear(w3, BOTTLENECK) for _ in range(n_mixed)])
                    for _ in range(n3)
                ]
            )
            for lin in (m for row in self.recv for m in row):
                nn.init.zeros_(lin.weight)
                nn.init.constant_(lin.bias, 2.0)
        if msg_norm:
            self.msg_bn = nn.ModuleList([nn.BatchNorm2d(BOTTLENECK) for _ in range(n3)])
        if msg_decay == "learned":  # keep = sigmoid(a) before every block after the first
            self.decay_a = nn.Parameter(torch.full((n3 - 1,), 2.0))
        if aux_weight:
            self.aux = nn.ModuleList([nn.Linear(w3, num_classes) for _ in self.sources])
        self.realization = {
            "branch_group": branch,
            "towers": [[GROUP_NAMES[i] for i, _ in src] for src, _ in self.sources],
        }

    def gate_values(self) -> dict:
        """Learned connection strengths and message retention, as plain numbers."""
        out = {}
        if hasattr(self, "mix_a"):
            out["mix_gain"] = F.softplus(self.mix_a).tolist()
        if hasattr(self, "decay_a"):
            out["msg_keep"] = torch.sigmoid(self.decay_a).tolist()
        return out

    def _source(self, s1: list[torch.Tensor], k: int, i: int, s: slice) -> torch.Tensor:
        x = s1[i][:, s]
        if i != self.branch:
            return x
        if self.ops:
            x = OPS[self.ops[self.slices.index(s)]](x).to(s1[i].dtype)
        if self.mixed[k]:  # the shared branch entering mixed tower k
            if "mix" in self.cut:
                x = torch.zeros_like(x)
            if hasattr(self, "mix_a"):
                n = sum(len(src) == 3 for src, _ in self.sources[:k])
                x = x * F.softplus(self.mix_a[n]).to(x.dtype)
        return x

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """One pooled feature vector per tower, in the order of `realization["towers"]`."""
        s1 = [tower(x[:, idx]) for tower, idx in zip(self.stage1, self.band_idx)]
        h = [
            blk(torch.cat([self._source(s1, k, i, s) for i, s in src], dim=1))
            for k, (blk, (src, _)) in enumerate(zip(self.stage2, self.sources))
        ]
        h = [t(y) for t, y in zip(self.transition, h)]
        z = torch.zeros_like(h[0][:, :BOTTLENECK])
        first = self.mixed.index(True)
        for n, (blocks, projs) in enumerate(zip(self.stage3, self.proj)):
            msg = sum(p(t) for p, t, m in zip(projs, h, self.mixed) if m)
            if hasattr(self, "msg_bn"):
                msg = self.msg_bn[n](msg)
            if n and self.msg_decay is not None:
                keep = self.msg_decay
                z = z * (torch.sigmoid(self.decay_a[n - 1]) if keep == "learned" else keep)
            z = z + msg
            if "bottleneck" in self.cut:
                z = torch.zeros_like(z)
            zs = [z if m else None for m in self.mixed]
            if hasattr(self, "recv"):
                gates = [
                    torch.sigmoid(lin(h[first + j].mean(dim=(2, 3)).float()))
                    for j, lin in enumerate(self.recv[n])
                ]
                if "recv" not in self.cut:
                    zs[first:] = [z * g[:, :, None, None].to(z.dtype) for g in gates]
            if self.trace is not None:
                self.trace.setdefault("z_rms", []).append(z.float().pow(2).mean().sqrt().item())
                self.trace.setdefault("h_rms", []).append(
                    torch.stack([t.float().pow(2).mean().sqrt() for t in h[first:]]).tolist()
                )
                if hasattr(self, "recv"):
                    self.trace.setdefault("recv_gate", []).append(
                        torch.stack([g.mean(0) for g in gates]).tolist()
                    )
            h = [
                b(t) if zk is None else b(torch.cat([t, zk], dim=1))
                for b, t, zk in zip(blocks, h, zs)
            ]
        return [t.mean(dim=(2, 3)) for t in h]

    def forward(self, x: torch.Tensor):
        return with_aux(self, self.features(x))
