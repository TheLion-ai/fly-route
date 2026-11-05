"""Decoded array caches and device-resident splits.

Each dataset is decoded once (scripts/download_data.py) into a pool of arrays under
$FLYPRIOR_DATA/cache/: <name>_x.npy (N, C, H, W) and <name>_y.npy (N,), plus <name>_mask.npy
for Oxford-IIIT Pet. Split files index into that pool. Training moves a whole split to the
GPU once; batching and augmentation then happen on the device (flyprior.data.transforms).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from flyprior.data.heldout import TestGuard
from flyprior.data.splits import data_root, load_split

POOLS = ("cifar100", "tiny_imagenet", "oxford_pet", "eurosat")
PET_SIDE = 64  # SPEC section 20 item 8
CIFAR100C = (  # the 15 standard corruptions; the four "extra" ones are excluded
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
)  # fmt: skip


def _cifar100(root: Path) -> dict:
    from torchvision.datasets import CIFAR100

    parts = [CIFAR100(str(root / "cifar100"), train=t, download=False) for t in (True, False)]
    x = np.concatenate([p.data for p in parts]).transpose(0, 3, 1, 2)
    y = np.concatenate([np.asarray(p.targets) for p in parts])
    return {"x": np.ascontiguousarray(x), "y": y}


def _tiny_imagenet(root: Path) -> dict:
    base = root / "tiny-imagenet-200"
    files = load_split("tiny_imagenet", root)["files"]
    wnids = sorted((base / "wnids.txt").read_text().split())
    label = {w: i for i, w in enumerate(wnids)}
    val_ann = dict(
        line.split()[:2] for line in (base / "val/val_annotations.txt").read_text().splitlines()
    )
    x = np.zeros((len(files), 3, 64, 64), np.uint8)
    y = np.zeros(len(files), np.int64)
    for i, f in enumerate(tqdm(files, desc="tiny_imagenet")):
        x[i] = np.asarray(Image.open(base / f).convert("RGB")).transpose(2, 0, 1)
        wnid = f.split("/")[1] if f.startswith("train/") else val_ann[Path(f).name]
        y[i] = label[wnid]
    return {"x": x, "y": y}


def _oxford_pet(root: Path) -> dict:
    """Images resized bilinearly and trimaps by nearest neighbour to 64 x 64. Trimap values
    1 (pet), 2 (background), 3 (border) become classes 0, 1, 2. `y` is the breed id."""
    base = root / "oxford_pet" / "oxford-iiit-pet"
    files = load_split("oxford_pet", root)["files"]
    breeds = {}
    for name in ("trainval.txt", "test.txt"):
        for line in (base / "annotations" / name).read_text().splitlines():
            row = line.split()
            breeds[row[0]] = int(row[1]) - 1
    n, s = len(files), PET_SIDE
    x, m = np.zeros((n, 3, s, s), np.uint8), np.zeros((n, s, s), np.uint8)
    for i, f in enumerate(tqdm(files, desc="oxford_pet")):
        img = Image.open(base / "images" / f"{f}.jpg").convert("RGB").resize((s, s), Image.BILINEAR)
        tri = Image.open(base / "annotations" / "trimaps" / f"{f}.png").resize(
            (s, s), Image.NEAREST
        )
        x[i] = np.asarray(img).transpose(2, 0, 1)
        m[i] = np.asarray(tri) - 1
    return {"x": x, "y": np.array([breeds[f] for f in files]), "mask": m}


def _eurosat(root: Path) -> dict:
    """Raw band values as float16 (Sentinel-2 L1C, roughly 0 to 28000), file band order."""
    import tifffile

    split = load_split("eurosat", root)
    files, classes = split["files"], split["classes"]
    x = np.zeros((len(files), 13, 64, 64), np.float16)
    for i, f in enumerate(tqdm(files, desc="eurosat")):
        a = tifffile.imread(root / "eurosat" / f)
        x[i] = np.moveaxis(a, -1, 0) if a.shape[-1] == 13 else a
    y = np.array([classes.index(Path(f).parent.name) for f in files])
    return {"x": x, "y": y}


BUILDERS = {
    "cifar100": _cifar100,
    "tiny_imagenet": _tiny_imagenet,
    "oxford_pet": _oxford_pet,
    "eurosat": _eurosat,
}


def cache_path(name: str, part: str, root: Path) -> Path:
    return root / "cache" / f"{name}_{part}.npy"


def build_cache(name: str, root: Path | None = None) -> None:
    root = root or data_root()
    if cache_path(name, "y", root).exists():
        return
    arrays = BUILDERS[name](root)
    cache_path(name, "y", root).parent.mkdir(parents=True, exist_ok=True)
    for part, a in sorted(arrays.items(), key=lambda kv: kv[0] == "y"):  # y last marks done
        np.save(cache_path(name, part, root), a)


@dataclass
class Split:
    x: torch.Tensor  # (N, C, H, W) uint8 or float16, on device
    y: torch.Tensor  # (N,) int64 labels, or (N, H, W) int64 masks for segmentation

    def __len__(self) -> int:
        return self.y.shape[0]


def load(
    name: str,
    part: str,
    device: torch.device | str,
    *,
    target: str = "y",
    final: bool = False,
    record=None,
    root: Path | None = None,
) -> Split:
    """One split (train, val or test) of a dataset on `device`. Test needs the guard."""
    root = root or data_root()
    if part == "test":
        TestGuard.check(final, record, "pet_miou" if target == "mask" else "test")
    idx = np.asarray(load_split(name, root)[part])
    x = np.load(cache_path(name, "x", root), mmap_mode="r")[idx]
    y = np.load(cache_path(name, target, root), mmap_mode="r")[idx]
    return Split(
        torch.from_numpy(np.ascontiguousarray(x)).to(device),
        torch.from_numpy(y.astype(np.int64)).to(device),
    )


def load_cifar100c(
    corruption: str, device, *, final: bool, record, severity: int = 3, root: Path | None = None
) -> Split:
    """CIFAR-100-C test images of one corruption at one severity."""
    root = root or data_root()
    TestGuard.check(final, record, "test")
    base = root / "CIFAR-100-C"
    images = np.load(base / f"{corruption}.npy", mmap_mode="r")
    n = images.shape[0] // 5  # five severities stacked, 10,000 images each
    rows = slice((severity - 1) * n, severity * n)
    x = np.array(images[rows].transpose(0, 3, 1, 2))
    y = np.load(base / "labels.npy")[rows]
    return Split(torch.from_numpy(x).to(device), torch.from_numpy(y.astype(np.int64)).to(device))


def eurosat_band_stats(root: Path | None = None) -> tuple[list[float], list[float]]:
    stats = json.loads(((root or data_root()) / "eurosat" / "band_stats.json").read_text())
    return stats["mean"], stats["std"]
