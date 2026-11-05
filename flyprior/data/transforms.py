"""Augmentation and normalization on device, identical across arms of a principle (SPEC 5).

Every random draw comes from the generator passed in, which the trainer seeds per (seed,
epoch), so data order and augmentation do not depend on where a run was resumed.

- CIFAR-100: random crop 32 with 4 px zero padding, horizontal flip, per-channel normalization.
- Tiny-ImageNet: random crop 64 with 8 px padding, horizontal flip, per-channel normalization.
- Oxford-IIIT Pet: horizontal flip of image and mask together; Tiny-ImageNet normalization
  (the backbone was trained on it).
- EuroSAT: horizontal and vertical flips, 90-degree rotations, per-band normalization from
  train-split statistics.
"""

import torch
import torch.nn.functional as F

from flyprior.data.datasets import eurosat_band_stats

RGB_STATS = {
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "tiny_imagenet": ((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)),
}
RGB_STATS["oxford_pet"] = RGB_STATS["tiny_imagenet"]
CROP_PAD = {"cifar100": 4, "tiny_imagenet": 8}


def _rand(n: int, gen: torch.Generator, device) -> torch.Tensor:
    return torch.rand(n, generator=gen, device=device)


def random_crop(x: torch.Tensor, pad: int, gen: torch.Generator) -> torch.Tensor:
    b, _, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    dy = torch.randint(0, 2 * pad + 1, (b,), generator=gen, device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (b,), generator=gen, device=x.device)
    rows = (dy[:, None] + torch.arange(h, device=x.device))[:, :, None]
    cols = (dx[:, None] + torch.arange(w, device=x.device))[:, None, :]
    bi = torch.arange(b, device=x.device)[:, None, None]
    return xp.permute(0, 2, 3, 1)[bi, rows, cols].permute(0, 3, 1, 2)


def hflip(x: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
    return torch.where(flip.view(-1, *[1] * (x.dim() - 1)), x.flip(-1), x)


def rot90(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    for r in (1, 2, 3):
        sel = k == r
        if sel.any():
            out[sel] = torch.rot90(x[sel], r, dims=(2, 3))
    return out


class Pipeline:
    """`augment` (training only) then `normalize`, for one dataset on one device."""

    def __init__(self, dataset: str, device):
        self.dataset = dataset
        if dataset == "eurosat":
            mean, std = eurosat_band_stats()
        else:
            mean, std = RGB_STATS[dataset]
            mean, std = [m * 255 for m in mean], [s * 255 for s in std]
        self.mean = torch.tensor(mean, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, -1, 1, 1)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mean) / self.std

    def augment(self, x: torch.Tensor, gen: torch.Generator, mask: torch.Tensor | None = None):
        n, dev = x.shape[0], x.device
        if self.dataset in CROP_PAD:
            x = random_crop(x, CROP_PAD[self.dataset], gen)
            return hflip(x, _rand(n, gen, dev) < 0.5)
        if self.dataset == "eurosat":
            x = hflip(x, _rand(n, gen, dev) < 0.5)
            x = hflip(x.transpose(2, 3), _rand(n, gen, dev) < 0.5).transpose(2, 3)  # vflip
            return rot90(x, torch.randint(0, 4, (n,), generator=gen, device=dev))
        if self.dataset == "oxford_pet":
            flip = _rand(n, gen, dev) < 0.5
            return hflip(x, flip), hflip(mask, flip)
        raise KeyError(self.dataset)


def batches(
    n: int, batch_size: int, device, gen: torch.Generator | None = None, drop_last: bool = False
):
    """Index tensors for each batch; shuffled when a generator is given."""
    order = (
        torch.randperm(n, generator=gen, device=device)
        if gen is not None
        else torch.arange(n, device=device)
    )
    stop = n - n % batch_size if drop_last else n
    for i in range(0, stop, batch_size):
        yield order[i : i + batch_size]
