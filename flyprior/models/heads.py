"""The one classifier head and the one segmentation head."""

import torch
import torch.nn.functional as F
from torch import nn


def cat_at_first(maps: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate feature maps along channels after bilinear upsampling to the first one's
    size: the all-scales segmentation readout (`seg_all`), shared by MultiRes and PlainNet."""
    size = maps[0].shape[-2:]
    up = [F.interpolate(m, size=size, mode="bilinear", align_corners=False) for m in maps[1:]]
    return torch.cat([maps[0], *up], dim=1)


class ClassifierHead(nn.Module):
    """Global average pool, dropout 0, linear."""

    def __init__(self, in_ch: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.mean(dim=(2, 3)))


class SegHead(nn.Module):
    """1x1 conv to class logits, bilinear upsample to the input size."""

    def __init__(self, in_ch: int, num_classes: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, num_classes, 1)

    def forward(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        x = self.conv(x)
        if x.shape[-2:] != size:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return x
