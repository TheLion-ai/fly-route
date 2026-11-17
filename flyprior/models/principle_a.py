"""Principle A: recurrence budget with sign structure (SPEC section 8).

Three stages hold states h_s(t). For t = 1..T:
    u_s(t) = FF_s(ff slice of h_{s-1}(t))
             (lateral gate) Lat_s(h_s(t-1))
             (feedback gate) upsample(FB_s(fb slice of h_{s+1}(t-1)))
    h_s(t) = ReLU(BN_{s,t}(u_s(t)))
Lateral and feedback terms are skipped at t = 1, where their inputs are zero. The readout is
the classifier head on h_3(T).

The FF, lateral and feedback blocks are reused at every timestep, but their inputs differ by
timestep, so each BatchNorm inside them keeps running statistics per timestep (`StepBatchNorm`;
weight and bias are shared, so parameters and FLOPs are those of a plain BatchNorm).

Parameters of the FF, lateral and feedback blocks follow `split` within `kind_split_tol`:
each kind's ConvBlocks get an inner width `hidden = m_k * out_ch`, with m = 1 for the kind
holding the largest share and the other multipliers solved to hit the split.
"""

import itertools

import torch
import torch.nn.functional as F
from torch import nn

from flyprior.models.backbone import stage_widths
from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.gates import SignGate, bernoulli_kinds, fixed_kinds
from flyprior.models.heads import ClassifierHead

KINDS = ("ff", "lat", "fb")
NON_IDENTITY_PERMS = [p for p in itertools.permutations(range(3)) if p != (0, 1, 2)]


def block_params(in_ch: int, out_ch: int, hidden: int, depth: int, stride: int) -> int:
    conv = 9 * (in_ch * hidden + hidden * hidden * (depth - 2) + hidden * out_ch)
    bn = 2 * hidden * (depth - 1) + 2 * out_ch
    short = in_ch * out_ch if (in_ch != out_ch or stride != 1) else 0
    return conv + bn + short


class StepBatchNorm(nn.BatchNorm2d):
    """BatchNorm with one weight and bias and separate running statistics per timestep `t`."""

    def __init__(self, bn: nn.BatchNorm2d, steps: int):
        super().__init__(bn.num_features)
        self.register_buffer("running_mean", torch.zeros(steps, bn.num_features))
        self.register_buffer("running_var", torch.ones(steps, bn.num_features))
        self.t = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.batch_norm(
            x,
            self.running_mean[self.t],
            self.running_var[self.t],
            self.weight,
            self.bias,
            self.training,
            self.momentum,
            self.eps,
        )


def per_step(blocks: nn.ModuleList, steps: int) -> list[StepBatchNorm]:
    """Replace every BatchNorm of the blocks' bodies by a StepBatchNorm; returns them."""
    out = []
    for blk in blocks:
        for layer in blk.body:
            layer[1] = StepBatchNorm(layer[1], steps)
            out.append(layer[1])
    return out


class PrincipleA(nn.Module):
    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int,
        split: list[float],
        gates: str,
        rho: float,
        timesteps: int,
        permute_split: bool = False,
        fb_inhibitory: float = 0.69,
        lat_inhibitory: float = 0.5,
        depth: int = 2,
        width_ratio: float = 2.0,
        kind_split_tol: float = 0.01,
        cache_ff1: bool = False,
        step_loss: bool = False,
        lateral_now: bool = False,
        fb_after_bn: bool = False,
        fb_alpha: float | None = None,
        lat_alpha: float | None = None,
        carry: bool = False,
        feedback: bool = True,
        cache_lat1: bool = False,
    ):
        super().__init__()
        # Follow-up options (docs/decisions.md, 16 Nov), off in every SPEC arm. `cache_ff1`: the
        # stage-1 feedforward block sees the same input at every step, so it runs once.
        # `step_loss`: in training mode return the logits of every step, (steps, batch, classes).
        # `lateral_now`: the lateral block reads the stage's own feedforward drive of the same
        # step (ReLU of it) instead of the previous state, so it also runs at the first step.
        # `fb_after_bn`: the feedback gate acts on the BatchNorm output, where a divisive or
        # subtractive term is not rescaled away.
        # Second set (same entry, "Gate strength, state carry"): `fb_alpha`, `lat_alpha`: the
        # feedback or lateral gates get a learned non-negative strength starting at this value
        # (gates.py). `carry`: from the second step on the state is kept through an identity,
        # h_s(t) = ReLU(h_s(t-1) + BN_{s,t}(u_s(t))), and BN_{s,t} starts at zero, so the step
        # starts as a no-op. It needs `lateral_now`: a lateral block reading h_s(t-1) would add
        # that state a second time through its own shortcut. `feedback=False`: no feedback
        # blocks or gates, and the split is renormalized over feedforward and lateral.
        # `fb_off` (attribute, not a config key) skips the feedback term of a trained model.
        # `cache_lat1`: with `cache_ff1` and `lateral_now` the stage-1 lateral block reads the
        # same drive at every step, so it and its gate run once.
        assert not cache_lat1 or (cache_ff1 and lateral_now)
        self.cache_lat1 = cache_lat1
        assert not carry or lateral_now
        assert gates != "none" or (fb_alpha is None and lat_alpha is None)
        self.carry, self.feedback, self.fb_off = carry, feedback, False
        if not feedback:
            split = [split[0] / (split[0] + split[1]), split[1] / (split[0] + split[1]), 0.0]
        self.cache_ff1, self.step_loss = cache_ff1, step_loss
        self.lateral_now, self.fb_after_bn = lateral_now, fb_after_bn
        assert gates in ("fly", "bernoulli", "none"), gates
        perm = None
        if permute_split:
            perm = NON_IDENTITY_PERMS[int(torch.randint(5, (1,), generator=gen, device="cpu"))]
            split = [split[perm[i]] for i in range(3)]
        self.timesteps = timesteps
        w = stage_widths(base_width, width_ratio)
        self.widths = w

        # Disjoint populations: the last fb_ch[s] channels of stage s feed feedback only.
        if rho > 0:
            fb_ch = [0] + [max(1, round(rho * c)) for c in w[1:]]
            ff_in = [w[0]] + [w[s - 1] - fb_ch[s - 1] for s in (1, 2)]
            fb_in = [fb_ch[1], fb_ch[2]]
        else:
            fb_ch = [0, 0, 0]
            ff_in = [w[0], w[0], w[1]]
            fb_in = [w[1], w[2]]
        self.fb_ch = fb_ch

        # Gates: lateral per stage, feedback into stages 1 and 2. Drawn before widths are solved
        # because the divisive floors count toward the feedback share.
        if gates == "none":
            lat_kinds, fb_kinds = None, None
        elif gates == "fly":
            lat_kinds = [fixed_kinds(c, lat_inhibitory, False, gen) for c in w]
            fb_kinds = [fixed_kinds(c, fb_inhibitory, True, gen) for c in w[:2]]
        else:
            lat_kinds = [bernoulli_kinds(c, False, gen) for c in w]
            fb_kinds = [bernoulli_kinds(c, True, gen) for c in w[:2]]
        if not feedback:
            fb_kinds = None
        fb_gate_params = sum(k.count(2) for k in fb_kinds) if fb_kinds else 0

        specs = {  # (in, out, stride) per block of each kind
            "ff": [(ff_in[0], w[0], 1), (ff_in[1], w[1], 2), (ff_in[2], w[2], 2)],
            "lat": [(c, c, 1) for c in w],
            "fb": [(fb_in[0], w[0], 1), (fb_in[1], w[1], 1)] if feedback else [],
        }
        hidden = self._solve_hidden(specs, split, depth, fb_gate_params, kind_split_tol)

        self.stem = conv_bn(in_ch, w[0])
        self.ff = nn.ModuleList(
            [ConvBlock(i, o, s, depth, h) for (i, o, s), h in zip(specs["ff"], hidden["ff"])]
        )
        self.lat = nn.ModuleList(
            [ConvBlock(i, o, s, depth, h) for (i, o, s), h in zip(specs["lat"], hidden["lat"])]
        )
        self.fb = nn.ModuleList(
            [ConvBlock(i, o, s, depth, h) for (i, o, s), h in zip(specs["fb"], hidden["fb"])]
        )
        # Lateral and feedback blocks first run at the second timestep.
        self.step_bns = [
            (per_step(self.ff, timesteps), 0),
            (per_step(self.lat, timesteps if lateral_now else max(1, timesteps - 1)), 0)
            if lateral_now
            else (per_step(self.lat, max(1, timesteps - 1)), 1),
            (per_step(self.fb, max(1, timesteps - 1)), 1),
        ]
        self.lat_gate = (
            nn.ModuleList([SignGate(k, lat_alpha) for k in lat_kinds]) if lat_kinds else None
        )
        self.fb_gate = (
            nn.ModuleList([SignGate(k, fb_alpha) for k in fb_kinds]) if fb_kinds else None
        )
        self.bn = nn.ModuleList(
            [nn.ModuleList([nn.BatchNorm2d(c) for _ in range(timesteps)]) for c in w]
        )
        if carry:
            for bns in self.bn:
                for bn in bns[1:]:
                    nn.init.zeros_(bn.weight)
        self.head = ClassifierHead(w[2], num_classes)

        shares = self.kind_split()
        self.realization = {
            "kind_permutation": list(perm) if perm else None,
            "kind_split": shares,
            "hidden": hidden,
            "widths": w,
            "fb_slice": fb_ch,
            "lat_mask_counts": [g.counts() for g in self.lat_gate] if self.lat_gate else None,
            "fb_mask_counts": [g.counts() for g in self.fb_gate] if self.fb_gate else None,
        }

    @staticmethod
    def _solve_hidden(specs, split, depth, fb_extra, tol) -> dict[str, list[int]]:
        anchor = max(range(3), key=lambda i: split[i])
        m = [1.0, 1.0, 1.0]

        def realize(m):
            hid = {
                k: [max(1, round(m[i] * o)) for (_, o, _) in specs[k]] for i, k in enumerate(KINDS)
            }
            p = [
                sum(block_params(a, o, h, depth, s) for (a, o, s), h in zip(specs[k], hid[k]))
                for k in KINDS
            ]
            p[2] += fb_extra
            return hid, [x / sum(p) for x in p]

        for _ in range(50):
            hid, shares = realize(m)
            if max(abs(a - b) for a, b in zip(shares, split)) <= tol / 2:
                break
            for i in range(3):
                if i != anchor and shares[i] > 0:
                    m[i] *= (split[i] / split[anchor]) / (shares[i] / shares[anchor])
        hid, shares = realize(m)
        err = max(abs(a - b) for a, b in zip(shares, split))
        if err > tol:
            raise ValueError(f"kind split {shares} misses {split} by {err:.3f} > {tol}")
        return hid

    def kind_split(self) -> list[float]:
        p = [
            sum(x.numel() for x in self.ff.parameters()),
            sum(x.numel() for x in self.lat.parameters()),
            sum(x.numel() for x in self.fb.parameters()),
        ]
        if self.fb_gate is not None:
            p[2] += sum(x.numel() for x in self.fb_gate.parameters())
        return [x / sum(p) for x in p]

    def gate_strengths(self) -> dict[str, list[float]]:
        """Learned gate strengths per gate, lowest stage first; empty without them."""
        named = {"lat": self.lat_gate or [], "fb": self.fb_gate or []}
        return {
            k: [F.softplus(g.a).item() for g in gates]
            for k, gates in named.items()
            if any(g.a is not None for g in gates)
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.stem(x)
        h, drive1, lat1, logits = None, None, None, []
        for t in range(self.timesteps):
            for bns, first in self.step_bns:
                for bn in bns:
                    bn.t = max(0, t - first)
            new = []
            for s in range(3):
                src = x0 if s == 0 else new[s - 1]
                if s > 0 and self.fb_ch[s - 1]:
                    src = src[:, : src.shape[1] - self.fb_ch[s - 1]]
                if s == 0 and self.cache_ff1:
                    drive1 = self.ff[0](src) if drive1 is None else drive1
                    u = drive1
                else:
                    u = self.ff[s](src)
                if s == 0 and lat1 is not None:
                    u = lat1
                elif t > 0 or self.lateral_now:
                    lat = self.lat[s](F.relu(u) if self.lateral_now else h[s])
                    u = self.lat_gate[s](u, lat) if self.lat_gate else u + lat
                    if s == 0 and self.cache_lat1:
                        lat1 = u
                fb = None
                if t > 0 and s < 2 and self.feedback and not self.fb_off:
                    above = h[s + 1]
                    if self.fb_ch[s + 1]:
                        above = above[:, above.shape[1] - self.fb_ch[s + 1] :]
                    fb = F.interpolate(
                        self.fb[s](above), scale_factor=2, mode="bilinear", align_corners=False
                    )
                    if not self.fb_after_bn:
                        u = self.fb_gate[s](u, fb) if self.fb_gate else u + fb
                u = self.bn[s][t](u)
                if fb is not None and self.fb_after_bn:
                    u = self.fb_gate[s](u, fb) if self.fb_gate else u + fb
                if self.carry and t > 0:
                    u = h[s] + u
                new.append(F.relu(u))
            h = new
            if self.step_loss and self.training:
                logits.append(self.head(h[2]))
        return torch.stack(logits) if logits else self.head(h[2])
