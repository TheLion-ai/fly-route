"""Principle A, second implementation (exploratory follow-up; docs/decisions.md, 16 Nov).

The idea of Principle A is kept: feedforward, lateral and feedback connections between three
stages, with inhibitory feedback. The parameter budget and the hard sign gates are dropped, and
five costs of the first implementation are removed:

- The stage-1 feedforward block sees the same input at every step, so it runs once.
- Lateral connections are a depthwise 3x3 and a 1x1 convolution inside a stage, not a ConvBlock.
- Feedback is a 1x1 convolution from the stage above that divides the state below, with a gain
  1 / (1 + softplus(z)) in (0, 1], applied after BatchNorm so that it is not rescaled away.
- Lateral and feedback paths start with no effect (zero-initialized last BatchNorm weight), so
  training starts from the feedforward network.
- In training mode `forward` returns the logits of every step, (steps, batch, classes), and the
  loss is averaged over steps; in eval mode it returns the last step. Every channel feeds
  forward (no disjoint populations).

    drive_1 = FF_1(stem(x))                                        once
    u_s(t)  = FF_s(h_{s-1}(t)) + Lat_s(h_s(t-1))
    h_s(t)  = ReLU(BN_{s,t}(u_s(t))) / (1 + softplus(FB_s(h_{s+1}(t-1))))
"""

import torch
import torch.nn.functional as F
from torch import nn

from flyprior.models.backbone import stage_widths
from flyprior.models.blocks import ConvBlock, conv_bn
from flyprior.models.heads import ClassifierHead
from flyprior.models.principle_a import per_step


class Lateral(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, 1, 1, groups=ch, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.pw = nn.Conv2d(ch, ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        nn.init.zeros_(self.bn2.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.bn2(self.pw(F.relu(self.bn1(self.dw(h)))))


class Feedback(nn.Module):
    def __init__(self, above: int, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(above, ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(ch)
        nn.init.zeros_(self.bn.weight)
        nn.init.constant_(self.bn.bias, -3.0)  # gain starts near 1

    def forward(self, h: torch.Tensor, above: torch.Tensor) -> torch.Tensor:
        z = F.interpolate(self.bn(self.conv(above)), size=h.shape[-2:], mode="nearest")
        return h / (1 + F.softplus(z))


class PrincipleA2(nn.Module):
    def __init__(
        self,
        *,
        in_ch: int,
        num_classes: int,
        gen: torch.Generator,
        base_width: int,
        steps: int = 3,
        lateral: bool = True,
        feedback: bool = True,
        every_step_loss: bool = True,
        blocks_per_stage: int = 1,  # unused; lets the A-ff arm config be the base of dev runs
    ):
        super().__init__()
        w = stage_widths(base_width)
        self.steps, self.every_step_loss = steps, every_step_loss
        self.stem = conv_bn(in_ch, w[0])
        self.ff1 = ConvBlock(w[0], w[0])
        self.ff = nn.ModuleList([ConvBlock(w[0], w[1], 2), ConvBlock(w[1], w[2], 2)])
        self.ff_bns = per_step(self.ff, steps)
        self.lat = nn.ModuleList([Lateral(c) for c in w]) if lateral else None
        self.fb = nn.ModuleList([Feedback(w[1], w[0]), Feedback(w[2], w[1])]) if feedback else None
        self.bn = nn.ModuleList(
            [nn.ModuleList([nn.BatchNorm2d(c) for _ in range(steps)]) for c in w]
        )
        self.head = ClassifierHead(w[2], num_classes)
        self.realization = {"widths": w, "steps": steps}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        drive1 = self.ff1(self.stem(x))
        h, logits = None, []
        for t in range(self.steps):
            for bn in self.ff_bns:
                bn.t = t
            new = []
            for s in range(3):
                u = drive1 if s == 0 else self.ff[s - 1](new[s - 1])
                if t > 0 and self.lat is not None:
                    u = u + self.lat[s](h[s])
                state = F.relu(self.bn[s][t](u))
                if t > 0 and s < 2 and self.fb is not None:
                    state = self.fb[s](state, h[s + 1])
                new.append(state)
            h = new
            if self.training and self.every_step_loss:
                logits.append(self.head(h[2]))
        return torch.stack(logits) if logits else self.head(h[2])
