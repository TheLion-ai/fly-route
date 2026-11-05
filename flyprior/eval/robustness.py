"""Test-time robustness protocols (SPEC section 12).

- A: mean accuracy drop on CIFAR-100-C at severity 3 over the 15 corruptions.
- B: top-1 on test images downsampled 2x (bilinear to 32 x 32) and upsampled back.
- C: top-1 with one band group (or two) set to zero after normalization, i.e. to its
  training mean; averaged over the five one-group and the ten two-group conditions.
"""

import itertools

import torch
import torch.nn.functional as F

from flyprior.data.datasets import CIFAR100C, load_cifar100c
from flyprior.eval.classify import top1


def cifar100c(model, pipe, clean: float, device, bs: int, bf16: bool, *, final, record) -> dict:
    per = {}
    for name in CIFAR100C:
        s = load_cifar100c(name, device, final=final, record=record)
        acc = top1(model, s.x, s.y, pipe, bs, bf16)
        per[name] = {"top1": acc, "drop": clean - acc}
    return {"mean_drop": sum(v["drop"] for v in per.values()) / len(per), "per_corruption": per}


def downsample_2x(x: torch.Tensor) -> torch.Tensor:
    size = x.shape[-2:]
    small = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
    return F.interpolate(small, size=size, mode="bilinear", align_corners=False)


def band_dropout(model, test, pipe, groups: dict[str, list[int]], bs: int, bf16: bool) -> dict:
    def drop(idx):
        def f(x):
            x = x.clone()
            x[:, idx] = 0.0
            return x

        return f

    one = {g: top1(model, test.x, test.y, pipe, bs, bf16, drop(groups[g])) for g in groups}
    two = {
        f"{a}+{b}": top1(model, test.x, test.y, pipe, bs, bf16, drop(groups[a] + groups[b]))
        for a, b in itertools.combinations(groups, 2)
    }
    return {
        "one_group": {"mean": sum(one.values()) / len(one), "per_group": one},
        "two_groups": {"mean": sum(two.values()) / len(two), "per_pair": two},
    }
