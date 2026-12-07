"""FlyPrior v3 array caches, fixed partitions, and dataset provenance.

Builders publish a complete cache directory atomically under `cache/v3`. The
loaders work offline. RGB inputs and masks are uint8, EuroSAT preserves its
integer samples, and resized BigEarthNet inputs and multi-label targets are float32.
"""

import fcntl
import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from flyprior.data.datasets import CIFAR100C, Split
from flyprior.data.heldout import TestGuard
from flyprior.data.splits import stratified

DATASETS = (
    "cifar100", "m_eurosat", "tiny_imagenet", "ade20k", "cityscapes", "cifar100c",
    "m_bigearthnet",
)  # fmt: skip
CACHE_VERSION = 1
CIFAR100C_FAMILIES = {
    "Noise": CIFAR100C[:3],
    "Blur": CIFAR100C[3:7],
    "Weather": CIFAR100C[7:11],
    "Digital": CIFAR100C[11:],
}
CIFAR100C_FAMILY = {
    corruption: family
    for family, corruptions in CIFAR100C_FAMILIES.items()
    for corruption in corruptions
}
CIFAR100C_SEVERITIES = (1, 2, 3, 4, 5)
IGNORE_INDEX = 255
SEGMENTATION_SIZE = (128, 256)
BOUNDARY_WIDTHS = (2, 3)

# ADE20K SceneParse150 IDs are converted from 1-based source IDs to 0-based targets.
SEGMENTATION_GROUPS = {
    "ade20k": {
        "thin": (93, 136, 43, 12, 127),  # pole, traffic light, signboard, person, bicycle
        "large": (6, 1, 2, 4, 9, 17, 20),  # road, building, sky, tree, grass, plant, car
    },
    "cityscapes": {
        "thin": (5, 6, 7, 11, 12, 18),  # pole, traffic light/sign, person, rider, bicycle
        "large": (0, 2, 10, 8, 13),  # road, building, sky, vegetation, car
    },
}
PHYSICAL_BAND_GROUPS = {
    "visible": ("B02", "B03", "B04"),
    "red_edge": ("B05", "B06", "B07"),
    "nir": ("B08", "B8A"),
    "swir": ("B11", "B12"),
    "coastal_atmos": ("B01", "B09", "B10"),
}
BAND_ORDERS = {
    "m_eurosat": (
        "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10",
        "B11", "B12", "B8A",
    ),
    "m_bigearthnet": (
        "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09",
        "B11", "B12",
    ),
}  # fmt: skip

GEO_REPO = "calebrob6/geobenchv1-webdataset"
GEO_REVISION = "18c293d3a963c73e8e055a2fef6fca9e029c6e95"
GEO_SPLITS = {"m_eurosat": (2000, 1000, 1000), "m_bigearthnet": (20_000, 1000, 1000)}
ADE_URL = "https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"
ADE_SHA1 = "219e1696abb36c8ba3a3afe7fb2f4b4606a897c7"
TINY_URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"
TINY_MD5 = "90528d7ca1a48142e341f4ef8d21d0de"
CIFAR100C_URL = "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1"
EUROSAT_URL = (
    "https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
    "68508cef507a0dca26a913adda91d5fc60b28d89/EuroSATallBands.zip?download=true"
)


def data_root() -> Path:
    return Path(os.environ.get("FLYPRIOR_DATA", "/Users/barbaraklaudel/.cache/flyprior-data"))


def band_groups(name: str) -> dict[str, tuple[int, ...]]:
    """Map physical groups to zero-based channels in the cached band order."""
    order = BAND_ORDERS[name]
    return {
        group: tuple(order.index(band) for band in bands if band in order)
        for group, bands in PHYSICAL_BAND_GROUPS.items()
    }


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _hash_file(path: Path, algorithm: str) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def _download(
    url: str,
    path: Path,
    *,
    size: int | None = None,
    checksum: tuple[str, str] | None = None,
) -> dict:
    """Verify existing archives, or download to a temporary file and publish on success."""
    algorithm, expected = checksum or ("sha256", None)

    def receive(destination: Path) -> None:
        with urllib.request.urlopen(url, timeout=90) as response, destination.open("wb") as out:
            total = size or int(response.headers.get("Content-Length", 0)) or None
            with tqdm.wrapattr(
                response,
                "read",
                total=total,
                unit="B",
                unit_scale=True,
                desc=path.name,
                mininterval=2,
            ) as stream:
                shutil.copyfileobj(stream, out, length=1 << 20)
            if total is not None and out.tell() != total:
                raise OSError(f"{path.name}: expected {total} bytes, received {out.tell()}")

    def verify(archive: Path) -> dict:
        n = archive.stat().st_size
        if size is not None and n != size:
            raise ValueError(f"{archive}: expected {size} bytes, found {n}")
        digest = _hash_file(archive, algorithm)
        if expected is not None and digest != expected:
            raise ValueError(f"{archive}: {algorithm} checksum mismatch")
        return {"url": url, "bytes": n, algorithm: digest}

    if path.exists():
        return verify(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        destination = Path(stage) / path.name
        for attempt in range(3):
            try:
                receive(destination)
                break
            except (OSError, urllib.error.URLError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        info = verify(destination)
        destination.replace(path)
        return info


def _archive_path(root: Path, filename: str) -> Path:
    legacy = root / filename
    return legacy if legacy.is_file() else root / "downloads" / "v3" / filename


def _allocate(path: Path, shape: tuple[int, ...], dtype) -> np.memmap:
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _save_indices(path: Path, splits: dict[str, np.ndarray]) -> None:
    np.savez(path / "splits.npz", **{k: np.asarray(v, dtype=np.int64) for k, v in splits.items()})


def _contiguous_splits(counts: tuple[int, ...]) -> dict[str, np.ndarray]:
    edges = np.cumsum((0, *counts))
    return {
        part: np.arange(start, end)
        for part, start, end in zip(("train", "val", "test"), edges[:-1], edges[1:])
    }


def _build_cifar100(root: Path, path: Path) -> dict:
    from torchvision.datasets import CIFAR100

    legacy_x = root / "cache" / "cifar100_x.npy"
    legacy_y = root / "cache" / "cifar100_y.npy"
    if legacy_x.is_file() and legacy_y.is_file():
        x = np.load(legacy_x, mmap_mode="r")
        y = np.load(legacy_y, mmap_mode="r")
        if x.shape != (60_000, 3, 32, 32) or y.shape != (60_000,):
            raise ValueError("Unexpected shape in the existing CIFAR-100 cache")
        np.save(path / "x.npy", x)
        np.save(path / "y.npy", y.astype(np.int64))
        source = {"reused": str(legacy_x)}
    else:
        base = root / "cifar100"
        train = CIFAR100(base, train=True, download=True)
        test = CIFAR100(base, train=False, download=True)
        x = _allocate(path / "x.npy", (60_000, 3, 32, 32), np.uint8)
        x[:50_000] = train.data.transpose(0, 3, 1, 2)
        x[50_000:] = test.data.transpose(0, 3, 1, 2)
        x.flush()
        y = np.asarray(train.targets + test.targets, dtype=np.int64)
        np.save(path / "y.npy", y)
        archive = base / train.filename
        source = {"url": train.url, "md5": train.tgz_md5}
        if archive.is_file():
            source["bytes"] = archive.stat().st_size
    train_idx, val_idx = stratified(y[:50_000], 5000)
    _save_indices(path, {"train": train_idx, "val": val_idx, "test": np.arange(50_000, 60_000)})
    return {"source": source, "num_classes": 100}


def _resize_segmentation(
    image: Image.Image,
    mask: np.ndarray,
    thin: tuple[int, ...],
    *,
    quarter_crop: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize aligned RGB/masks and recover thin classes missed by nearest sampling.

    A thin source pixel votes for its destination pixel. The strongest thin
    class fills destinations that nearest sampling assigned to a non-thin class.
    """
    height, width = SEGMENTATION_SIZE
    source_h, source_w = mask.shape
    if image.size != (source_w, source_h):
        raise ValueError("Image and segmentation mask sizes differ")
    if quarter_crop:
        if source_h < height * 4 or source_w < width * 4:
            raise ValueError("Cityscapes image is too small for the quarter-scale crop")
        top, left = (source_h - height * 4) // 2, (source_w - width * 4) // 2
        image = image.crop((left, top, left + width * 4, top + height * 4))
        mask = mask[top : top + height * 4, left : left + width * 4]
        source_h, source_w = mask.shape
    rgb = np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS))
    target = np.array(Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST))
    lookup = np.full(256, -1, dtype=np.int16)
    lookup[list(thin)] = np.arange(len(thin))
    classes = lookup[mask]
    rows, cols = np.nonzero(classes >= 0)
    if len(rows):
        dy = ((2 * rows + 1) * height) // (2 * source_h)
        dx = ((2 * cols + 1) * width) // (2 * source_w)
        votes = np.bincount(
            (dy * width + dx) * len(thin) + classes[rows, cols],
            minlength=height * width * len(thin),
        ).reshape(height, width, len(thin))
        preserve = (lookup[target] < 0) & (target != IGNORE_INDEX) & votes.any(axis=-1)
        target[preserve] = np.asarray(thin)[votes[preserve].argmax(axis=-1)]
    return rgb.transpose(2, 0, 1), target


def _write_segmentation(
    path: Path,
    name: str,
    samples: Iterator[tuple[bytes, bytes]],
    counts: tuple[int, int],
    label_map: np.ndarray,
) -> None:
    x = _allocate(path / "x.npy", (sum(counts), 3, *SEGMENTATION_SIZE), np.uint8)
    y = _allocate(path / "y.npy", (sum(counts), *SEGMENTATION_SIZE), np.uint8)
    seen = 0
    for i, (image, mask) in enumerate(tqdm(samples, total=sum(counts), desc=name, mininterval=2)):
        with Image.open(io.BytesIO(image)) as rgb, Image.open(io.BytesIO(mask)) as labels:
            raw = np.asarray(labels)
            if raw.ndim != 2 or raw.dtype != np.uint8:
                raise ValueError(f"{name}: expected an 8-bit label image")
            x[i], y[i] = _resize_segmentation(
                rgb,
                label_map[raw],
                SEGMENTATION_GROUPS[name]["thin"],
                quarter_crop=name == "cityscapes",
            )
        seen += 1
    if seen != sum(counts):
        raise ValueError(f"{name}: expected {sum(counts)} labeled samples, found {seen}")
    x.flush()
    y.flush()
    _save_indices(path, _contiguous_splits(counts))


def _build_ade20k(root: Path, path: Path) -> dict:
    archive = next(
        (
            p
            for p in (
                root / "ade20k" / "ADEChallengeData2016.zip",
                _archive_path(root, "ADEChallengeData2016.zip"),
            )
            if p.is_file()
        ),
        _archive_path(root, "ADEChallengeData2016.zip"),
    )
    source = _download(ADE_URL, archive, size=967_382_037, checksum=("sha1", ADE_SHA1))
    counts = (20_210, 2000)
    label_map = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    label_map[1:151] = np.arange(150)
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        pairs = []
        for split, count in zip(("training", "validation"), counts):
            prefix = f"ADEChallengeData2016/images/{split}/"
            images = sorted(n for n in names if n.startswith(prefix) and n.endswith(".jpg"))
            masks = [
                n.replace("/images/", "/annotations/").removesuffix(".jpg") + ".png" for n in images
            ]
            if len(images) != count or not set(masks) <= names:
                raise ValueError(f"ADE20K {split}: expected {count} image/mask pairs")
            pairs.extend(zip(images, masks))
        _write_segmentation(
            path,
            "ade20k",
            ((z.read(image), z.read(mask)) for image, mask in pairs),
            counts,
            label_map,
        )
    return {"source": source, **_segmentation_metadata("ade20k", 150)}


def _segmentation_metadata(name: str, classes: int) -> dict:
    return {
        "num_classes": classes,
        "class_groups": SEGMENTATION_GROUPS[name],
        "ignore_index": IGNORE_INDEX,
        "boundary_widths": BOUNDARY_WIDTHS,
    }


def _stratified_subset(labels: np.ndarray, train: np.ndarray, count: int) -> np.ndarray:
    if count > len(train):
        raise ValueError(f"Cannot sample {count} examples from {len(train)} training rows")
    if count == len(train):
        return train.copy()
    _, positions = stratified(labels[train], count)
    return train[positions]


def _eurosat_subsets(splits: dict[str, np.ndarray], labels: np.ndarray) -> None:
    train = splits["train"]
    splits["train_2000"] = _stratified_subset(labels, train, 2000)
    splits["train_500"] = _stratified_subset(labels, splits["train_2000"], 500)
    splits["train_full"] = train


def _band_stats(x: np.ndarray, train: np.ndarray) -> dict:
    sums = np.zeros(x.shape[1], dtype=np.float64)
    squares = np.zeros_like(sums)
    for start in range(0, len(train), 64):
        batch = x[train[start : start + 64]].astype(np.float64)
        sums += batch.sum(axis=(0, 2, 3))
        squares += np.square(batch).sum(axis=(0, 2, 3))
    n = len(train) * x.shape[-2] * x.shape[-1]
    mean = sums / n
    std = np.sqrt(np.maximum(squares / n - np.square(mean), 0))
    if not np.all(np.isfinite(std) & (std > 0)):
        raise ValueError("Training bands must have finite, nonzero standard deviations")
    return {"mean": mean.tolist(), "std": std.tolist()}


def _geo_url(filename: str) -> str:
    return (
        f"https://huggingface.co/datasets/{GEO_REPO}/resolve/{GEO_REVISION}/"
        f"{filename}?download=true"
    )


def _geo_samples(
    archive: Path,
) -> Iterator[tuple[str, np.ndarray, list[str], int | list[int]]]:
    with tarfile.open(archive, "r|") as stream:
        while (member := stream.next()) is not None:
            if not member.isfile() or not member.name.endswith(".bands.npz"):
                raise ValueError(f"{archive}: expected a sample bands payload, got {member.name}")
            sample = member.name.removesuffix(".bands.npz")
            with np.load(io.BytesIO(stream.extractfile(member).read())) as bands:
                meta_member = stream.next()
                if meta_member is None or meta_member.name != sample + ".meta.json":
                    raise ValueError(f"{archive}: missing metadata for {sample}")
                with stream.extractfile(meta_member) as payload:
                    meta = json.load(payload)
                order = meta["bands_order"]
                if list(bands.files) != order:
                    raise ValueError(f"{archive}: mismatched bands for {sample}")
                yield sample, np.stack([bands[b] for b in order]), order, meta["label"]


def _geo_band_order(name: str, order: list[str]) -> tuple[str, ...]:
    expected = BAND_ORDERS[name]
    stored = tuple("B" + band.split()[0].replace("08A", "8A") for band in order)
    # GEO-Bench v1's EuroSAT metadata places B8A ninth, but its pixels place it last.
    metadata_order = BAND_ORDERS["m_bigearthnet"][:10] + ("B10", "B11", "B12")
    if name == "m_eurosat" and stored == metadata_order:
        return expected
    if stored != expected:
        raise ValueError(f"{name}: unexpected source band order {stored}")
    return stored


def _build_geobench(root: Path, path: Path, name: str) -> dict:
    source_name = name.replace("_", "-")
    raw = root / "downloads" / "v3" / "geobench"
    counts = GEO_SPLITS[name]
    total = sum(counts)
    order = BAND_ORDERS[name]
    big = name == "m_bigearthnet"
    num_classes = 43 if big else 10
    manifest = raw / "SHA256SUMS"
    files = [_download(_geo_url("SHA256SUMS"), manifest)]
    relative = f"{source_name}/default_partition.json"
    partition = raw / relative
    files.append(_download(_geo_url(relative), partition))
    parts = _json(partition)
    ids = [
        sample
        for part, count in zip(("train", "valid", "test"), counts)
        for sample in _check_partition(parts, part, count)
    ]
    index = {sample: i for i, sample in enumerate(ids)}
    if len(index) != total:
        raise ValueError(f"{name}: duplicate sample IDs across partitions")
    checksums = {
        key: digest for digest, key in (line.split() for line in manifest.read_text().splitlines())
    }
    x = _allocate(path / "x.npy", (total, len(order), 64, 64), np.float32 if big else np.int16)
    y = _allocate(
        path / "y.npy", (total, num_classes) if big else (total,), np.float32 if big else np.int64
    )
    shards = sorted(k for k in checksums if k.startswith(f"{source_name}/shard_"))
    if not shards:
        raise ValueError(f"No archive shards listed for {source_name}")
    with tqdm(total=total, desc=name, unit="sample", mininterval=2) as progress:
        for relative in shards:
            archive = raw / relative
            files.append(
                _download(_geo_url(relative), archive, checksum=("sha256", checksums[relative]))
            )
            for sample, bands, stored_order, label in _geo_samples(archive):
                row = index.pop(sample)
                _geo_band_order(name, stored_order)
                if big:
                    target = np.asarray(label, dtype=np.float32)
                    if target.shape != (num_classes,) or not np.isin(target, (0, 1)).all():
                        raise ValueError(f"{sample}: invalid BigEarthNet multi-hot target")
                    if bands.shape != (len(order), 120, 120) or not np.isfinite(bands).all():
                        raise ValueError(f"{sample}: invalid BigEarthNet bands")
                    x[row] = _resize_bands(bands)
                    y[row] = target
                else:
                    if bands.shape != (len(order), 64, 64) or bands.dtype != np.int16:
                        raise ValueError(f"{sample}: unexpected EuroSAT array {bands.shape}")
                    if not isinstance(label, int) or not 0 <= label < num_classes:
                        raise ValueError(f"{sample}: invalid EuroSAT class ID")
                    x[row], y[row] = bands, label
                progress.update()
    if index:
        raise ValueError(f"{name}: {len(index)} partition samples missing from shards")
    return _finish_geo(
        path,
        name,
        x,
        y,
        counts,
        {
            "repo": GEO_REPO,
            "revision": GEO_REVISION,
            "files": files,
        },
    )


def _check_partition(parts: dict, part: str, count: int) -> list[str]:
    if len(parts[part]) != count:
        raise ValueError(f"Expected {count} GEO-Bench samples in {part}, found {len(parts[part])}")
    return parts[part]


def _resize_bands(bands: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            np.asarray(
                Image.fromarray(band.astype(np.float32, copy=False)).resize(
                    (64, 64), Image.Resampling.BILINEAR
                )
            )
            for band in bands
        ]
    )


def _finish_geo(
    path: Path, name: str, x: np.memmap, y: np.memmap, counts: tuple[int, ...], source: dict
) -> dict:
    x.flush()
    y.flush()
    splits = _contiguous_splits(counts)
    if name == "m_eurosat":
        _eurosat_subsets(splits, y)
    _save_indices(path, splits)
    metadata = {
        "source": source,
        "band_order": BAND_ORDERS[name],
        "band_groups": band_groups(name),
        "band_stats": _band_stats(x, splits["train"]),
        "num_classes": 10 if name == "m_eurosat" else y.shape[1],
    }
    if name == "m_eurosat":
        metadata["band_stats_by_subset"] = {
            size: metadata["band_stats"]
            if len(splits[f"train_{size}"]) == len(splits["train"])
            else _band_stats(x, splits[f"train_{size}"])
            for size in ("500", "2000")
        }
    return metadata


def _build_eurosat_tiff(root: Path, path: Path) -> dict:
    import tifffile

    archive = root / "eurosat" / "EuroSATallBands.zip"
    if not archive.is_file():
        archive = _archive_path(root, archive.name)
    source = _download(
        EUROSAT_URL,
        archive,
        size=2_067_725_275,
        checksum=("sha256", "751f070f9bffa2eed48b24ca2dd0b02959280c08837e8c9a5532a67ba611df59"),
    )
    split_hashes = (
        "1c1d2e855f95deee605a3d992f914d113fddbecf422ec61648057d029a37d695",
        "b385741f31daa9f1250cf1e1fe03adfab394e1172e0693df40141af004f60330",
        "cf37948894c12bd953930ff54ee9b7abf0b31478abb8d25fd2c6c721db74c592",
    )
    splits = []
    for part, digest in zip(("train", "val", "test"), split_hashes):
        file = f"eurosat-{part}.txt"
        split = archive.parent / file
        url = EUROSAT_URL.replace("EuroSATallBands.zip", file)
        _download(url, split, checksum=("sha256", digest))
        splits.append(
            [Path(row).with_suffix(".tif").name for row in split.read_text().splitlines()]
        )
    with zipfile.ZipFile(archive) as z:
        entries = {Path(n).name: n for n in z.namelist() if n.endswith(".tif")}
        ids = [n for part in splits for n in part]
        if len(ids) != 27_000 or len(set(ids)) != 27_000 or set(ids) != entries.keys():
            raise ValueError("TorchGeo EuroSAT partitions do not match the 27,000 TIFFs")
        classes = sorted({Path(n).parent.name for n in entries.values()})
        x = _allocate(path / "x.npy", (len(ids), 13, 64, 64), np.uint16)
        y = _allocate(path / "y.npy", (len(ids),), np.int64)
        for i, sample in enumerate(tqdm(ids, desc="EuroSAT MS fallback", mininterval=2)):
            entry = entries[sample]
            bands = tifffile.imread(io.BytesIO(z.read(entry)))
            if bands.shape == (64, 64, 13):
                bands = np.moveaxis(bands, -1, 0)
            if bands.shape != (13, 64, 64) or bands.dtype != np.uint16:
                raise ValueError(f"{sample}: unexpected EuroSAT TIFF layout")
            x[i], y[i] = bands, classes.index(Path(entry).parent.name)
    return _finish_geo(
        path,
        "m_eurosat",
        x,
        y,
        tuple(map(len, splits)),
        {
            "repo": "torchgeo/eurosat",
            "archive": source,
            "classes": classes,
        },
    )


def _build_eurosat(root: Path, path: Path) -> dict:
    try:
        return _build_geobench(root, path, "m_eurosat")
    except urllib.error.URLError as exc:
        tqdm.write(f"GEO-Bench EuroSAT unavailable ({exc}); using the TorchGeo EuroSAT MS split")
    return _build_eurosat_tiff(root, path)


def _build_bigearthnet(root: Path, path: Path) -> dict:
    return _build_geobench(root, path, "m_bigearthnet")


def _build_cifar100c(root: Path, path: Path) -> dict:
    names = {f"{name}.npy" for name in (*CIFAR100C, "labels")}
    legacy = root / "CIFAR-100-C"
    if all((legacy / n).is_file() for n in names):
        source = {"reused": str(legacy)}
        for name in names:
            shutil.copyfile(legacy / name, path / name)
    else:
        archive = _archive_path(root, "CIFAR-100-C.tar")
        source = _download(
            CIFAR100C_URL,
            archive,
            size=2_918_473_216,
            checksum=("md5", "11f0ed0f1191edbf9fa23466ae6021d3"),
        )
        with tarfile.open(archive, "r|") as z:
            for member in z:
                name = Path(member.name).name
                if member.isfile() and name in names:
                    with z.extractfile(member) as inp, (path / name).open("wb") as out:
                        shutil.copyfileobj(inp, out, length=1 << 20)
                    names.remove(name)
        if names:
            raise ValueError(f"CIFAR-100-C archive is missing {sorted(names)}")
    labels = np.load(path / "labels.npy", mmap_mode="r")
    if labels.shape != (50_000,) or np.any((labels < 0) | (labels >= 100)):
        raise ValueError("Invalid CIFAR-100-C label array")
    if not np.all(labels.reshape(5, 10_000) == labels[:10_000]):
        raise ValueError("CIFAR-100-C severity blocks have differing label order")
    for name in CIFAR100C:
        images = np.load(path / f"{name}.npy", mmap_mode="r")
        if images.shape != (50_000, 32, 32, 3) or images.dtype != np.uint8:
            raise ValueError(f"Invalid CIFAR-100-C image array for {name}")
    return {
        "source": source,
        "num_classes": 100,
        "severity_levels": CIFAR100C_SEVERITIES,
        "corruption_families": CIFAR100C_FAMILIES,
        "splits": {"test": 10_000},
    }


def _build_tiny_imagenet(root: Path, path: Path) -> dict:
    base = root / "tiny-imagenet-200"
    with ExitStack() as stack:
        if all((base / part).is_dir() for part in ("train", "val", "test")):
            source = {"local": str(base)}
            files = [p.relative_to(base).as_posix() for p in base.rglob("*.JPEG")]

            def read(name):
                return (base / name).read_bytes()
        else:
            archive = _archive_path(root, "tiny-imagenet-200.zip")
            source = _download(TINY_URL, archive, size=248_100_043, checksum=("md5", TINY_MD5))
            z = stack.enter_context(zipfile.ZipFile(archive))
            prefix = "tiny-imagenet-200/"
            files = [n.removeprefix(prefix) for n in z.namelist() if n.startswith(prefix)]

            def read(name):
                return z.read(prefix + name)

        classes = sorted(read("wnids.txt").decode().split())
        ids = {name: i for i, name in enumerate(classes)}
        train = sorted(n for n in files if n.startswith("train/") and n.endswith(".JPEG"))
        val_annotation = dict(
            line.split()[:2] for line in read("val/val_annotations.txt").decode().splitlines()
        )
        val = sorted(f"val/images/{n}" for n in val_annotation)
        test = sorted(n for n in files if n.startswith("test/") and n.endswith(".JPEG"))
        counts = (len(train), len(val), len(test))
        if counts != (100_000, 10_000, 10_000) or len(ids) != 200:
            raise ValueError(f"Unexpected Tiny ImageNet partition sizes {counts}")
        x = _allocate(path / "x.npy", (sum(counts), 3, 64, 64), np.uint8)
        targets = [ids[n.split("/")[1]] for n in train]
        targets += [ids[val_annotation[Path(n).name]] for n in val]
        y = np.asarray(targets + [-1] * counts[2], dtype=np.int64)
        splits = _contiguous_splits(counts)
        legacy_split = root / "splits" / "tiny_imagenet.json"
        legacy_x = root / "cache" / "tiny_imagenet_x.npy"
        legacy_y = root / "cache" / "tiny_imagenet_y.npy"
        images = train + val + test
        if legacy_split.is_file():
            old = _json(legacy_split)
            if old["files"] != train + val:
                raise ValueError("Existing Tiny ImageNet file order differs from the v2 layout")
            splits.update({f"labeled_{k}": np.asarray(old[k]) for k in ("train", "val", "test")})
            if legacy_x.is_file() and legacy_y.is_file():
                old_x = np.load(legacy_x, mmap_mode="r")
                old_y = np.load(legacy_y, mmap_mode="r")
                end = len(train) + len(val)
                if (
                    old_x.shape != x[:end].shape
                    or old_x.dtype != x.dtype
                    or not np.array_equal(old_y, y[:end])
                ):
                    raise ValueError("Invalid existing Tiny ImageNet cache")
                x[:end] = old_x
                images = test
                source["reused"] = str(legacy_x)
        else:
            keep, validation = stratified(y[: len(train)], 10_000)
            splits.update(labeled_train=keep, labeled_val=validation, labeled_test=splits["val"])
        start = len(x) - len(images)
        for i, name in enumerate(tqdm(images, desc="tiny_imagenet", mininterval=2), start):
            with Image.open(io.BytesIO(read(name))) as image:
                x[i] = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
    x.flush()
    np.save(path / "y.npy", y)
    _save_indices(path, splits)
    return {"source": source, "num_classes": 200, "classes": classes, "official_test_label": -1}


def _cityscapes_available(root: Path) -> bool:
    base = root / "cityscapes"
    return all(
        (base / folder).is_dir() or (base / f"{folder}_trainvaltest.zip").is_file()
        for folder in ("leftImg8bit", "gtFine")
    )


def _cityscapes_samples(base: Path, counts: tuple[int, int]) -> Iterator[tuple[bytes, bytes]]:
    with ExitStack() as stack:

        def source(folder):
            if (base / folder).is_dir():
                entries = [p.relative_to(base).as_posix() for p in (base / folder).rglob("*.png")]
                return entries, lambda name: (base / name).read_bytes()
            archive = stack.enter_context(zipfile.ZipFile(base / f"{folder}_trainvaltest.zip"))
            return archive.namelist(), archive.read

        image_names, read_image = source("leftImg8bit")
        _, read_mask = source("gtFine")
        for part, count in zip(("train", "val"), counts):
            images = sorted(
                n
                for n in image_names
                if n.startswith(f"leftImg8bit/{part}/") and n.endswith("_leftImg8bit.png")
            )
            if len(images) != count:
                raise ValueError(f"Cityscapes {part}: expected {count} images, found {len(images)}")
            for rgb in images:
                mask = rgb.replace("leftImg8bit/", "gtFine/", 1)
                mask = mask.removesuffix("_leftImg8bit.png") + "_gtFine_labelIds.png"
                yield read_image(rgb), read_mask(mask)


def _build_cityscapes(root: Path, path: Path) -> dict:
    from torchvision.datasets import Cityscapes

    label_map = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    for category in Cityscapes.classes:
        if category.id >= 0 and 0 <= category.train_id < 19:
            label_map[category.id] = category.train_id
    counts = (2975, 500)
    base = root / "cityscapes"
    _write_segmentation(path, "cityscapes", _cityscapes_samples(base, counts), counts, label_map)
    return {"source": {"local": str(base)}, **_segmentation_metadata("cityscapes", 19)}


_BUILDERS: dict[str, Callable[[Path, Path], dict]] = {
    "cifar100": _build_cifar100,
    "cifar100c": _build_cifar100c,
    "tiny_imagenet": _build_tiny_imagenet,
    "ade20k": _build_ade20k,
    "cityscapes": _build_cityscapes,
    "m_eurosat": _build_eurosat,
    "m_bigearthnet": _build_bigearthnet,
}


def _cache_location(name: str, root: Path) -> Path:
    if name not in _BUILDERS:
        raise ValueError(f"Unknown v3 dataset {name!r}; choose from {DATASETS}")
    base = root / "cache" / "v3"
    if name == "cityscapes" and not (base / name).is_dir() and not _cityscapes_available(root):
        return base / "ade20k"
    return base / name


def _validate_partition(splits: dict[str, np.ndarray], part_names: tuple[str, ...], n: int) -> None:
    rows = np.concatenate([splits[k] for k in part_names])
    if not np.array_equal(np.sort(rows), np.arange(n)):
        raise ValueError(f"Partitions {part_names} do not cover exactly {n} distinct samples")


def _array_info(path: Path) -> dict:
    array = np.load(path, mmap_mode="r")
    size = path.stat().st_size
    if size != array.offset + array.nbytes:
        raise ValueError(f"Unexpected size for {path}: {size} bytes")
    return {"shape": list(array.shape), "dtype": str(array.dtype), "bytes": size}


def _cache_details(path: Path, name: str) -> dict:
    if name == "cifar100c":
        arrays = (*CIFAR100C, "labels")
        return {"arrays": {k: _array_info(path / f"{k}.npy") for k in arrays}}
    arrays = {k: _array_info(path / f"{k}.npy") for k in ("x", "y")}
    n = arrays["x"]["shape"][0]
    if arrays["y"]["shape"][0] != n:
        raise ValueError("Cache image/target row counts differ")
    with np.load(path / "splits.npz") as file:
        splits = dict(file)
    _validate_partition(
        splits, ("train", "val") if name in SEGMENTATION_GROUPS else ("train", "val", "test"), n
    )
    if name == "tiny_imagenet":
        _validate_partition(splits, ("labeled_train", "labeled_val", "labeled_test"), 110_000)
    if name == "m_eurosat":
        for child, parent in (("train_500", "train_2000"), ("train_2000", "train_full")):
            size = int(child.split("_")[1])
            if (
                len(np.unique(splits[child])) != size
                or not np.isin(splits[child], splits[parent]).all()
            ):
                raise ValueError(f"Invalid nested EuroSAT partition {child}")
        if not np.array_equal(splits["train_full"], splits["train"]):
            raise ValueError("EuroSAT full subset differs from train")
    return {"arrays": arrays, "splits": {k: len(v) for k, v in splits.items()}}


def build_cache(name: str, root: Path | None = None) -> dict:
    """Download, validate, and publish a dataset once. Return its manifest."""
    root = data_root() if root is None else Path(root)
    output = _cache_location(name, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            manifest = _json(output / "manifest.json")
            details = _cache_details(output, output.name)
            if (
                manifest["version"] != CACHE_VERSION
                or manifest["dataset"] != output.name
                or any(manifest[k] != value for k, value in details.items())
            ):
                raise ValueError(f"Cache does not match its manifest: {output}")
            return manifest
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temp:
            stage = Path(temp) / output.name
            stage.mkdir()
            manifest = _BUILDERS[output.name](root, stage)
            manifest.update(
                _cache_details(stage, output.name), version=CACHE_VERSION, dataset=output.name
            )
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            stage.rename(output)
    return _json(output / "manifest.json")


def dataset_metadata(name: str, root: Path | None = None) -> dict:
    """Read cache provenance, split sizes, and segmentation/spectral metadata."""
    return _json(
        _cache_location(name, data_root() if root is None else Path(root)) / "manifest.json"
    )


def band_stats(
    name: str,
    root: Path | None = None,
    *,
    subset: str | int = "full",
) -> tuple[list[float], list[float]]:
    """Return per-band population mean and std from the requested training partition."""
    metadata = dataset_metadata(name, root)
    subset = str(subset)
    if subset == "full":
        stats = metadata["band_stats"]
    elif name == "m_eurosat" and subset in ("500", "2000"):
        stats = metadata["band_stats_by_subset"][subset]
    else:
        raise ValueError("Only m_eurosat train supports subsets 500 and 2000")
    return stats["mean"], stats["std"]


@dataclass(frozen=True)
class MappedSplit:
    """Lazy split over memory-mapped arrays. Index rows to load only those samples."""

    _images: np.ndarray
    _targets: np.ndarray
    _rows: slice | np.ndarray

    def __len__(self) -> int:
        if isinstance(self._rows, slice):
            return len(range(*self._rows.indices(len(self._images))))
        return len(self._rows)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the split's images without materializing noncontiguous rows."""
        return (len(self), *self._images.shape[1:])

    def __getitem__(self, index):
        if isinstance(self._rows, slice):
            return self._images[self._rows][index], self._targets[self._rows][index]
        rows = self._rows[index]
        return self._images[rows], self._targets[rows]

    @property
    def x(self) -> np.ndarray:
        """Images in split order. Noncontiguous splits materialize on access."""
        return self._images[self._rows]

    @property
    def y(self) -> np.ndarray:
        """Targets in split order. Noncontiguous splits materialize on access."""
        return self._targets[self._rows]


def load_memmap(
    name: str,
    part: str,
    *,
    subset: str | int = "full",
    protocol: str = "official",
    final: bool = False,
    record=None,
    root: Path | None = None,
) -> MappedSplit:
    """Open a cached split offline.

    For Tiny ImageNet, official test labels are unavailable and encoded as -1.
    Use `protocol="labeled"` for the fixed v2 supervised 90k/10k/10k partition.
    EuroSAT accepts training subsets 500, 2000 and full.
    """
    if part == "test":
        TestGuard.check(final, record)
    if part not in ("train", "val", "test"):
        raise ValueError(f"Unknown split {part!r}")
    if name == "cifar100c":
        raise ValueError("Use load_cifar100c_memmap to select a corruption and severity")
    if protocol not in ("official", "labeled") or (
        protocol == "labeled" and name != "tiny_imagenet"
    ):
        raise ValueError(f"Unsupported {name} protocol {protocol!r}")
    key = f"labeled_{part}" if protocol == "labeled" else part
    subset = str(subset)
    if subset != "full":
        if name != "m_eurosat" or part != "train" or subset not in ("500", "2000"):
            raise ValueError("Only m_eurosat train supports subsets 500 and 2000")
        key = f"train_{subset}"
    path = _cache_location(name, data_root() if root is None else Path(root))
    with np.load(path / "splits.npz") as splits:
        if key not in splits:
            raise ValueError(f"{path.name} has no {part} split")
        indices = splits[key]
    if len(indices) and np.all(np.diff(indices) == 1):
        indices = slice(int(indices[0]), int(indices[-1]) + 1)
    return MappedSplit(
        np.load(path / "x.npy", mmap_mode="r"),
        np.load(path / "y.npy", mmap_mode="r"),
        indices,
    )


def _to_device(data: MappedSplit, device: torch.device | str) -> Split:
    x, y = data[:]
    if x.dtype in (np.int16, np.uint16):
        x = x.astype(np.float32)
    # A read-only memmap cannot be passed to PyTorch as writable tensor storage.
    x = np.array(x, copy=True, order="C") if not x.flags.writeable else np.ascontiguousarray(x)
    y_dtype = np.float32 if y.dtype.kind == "f" else np.int64
    y = y.astype(y_dtype, copy=not y.flags.writeable)
    return Split(torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))


def load(
    name: str,
    part: str,
    device: torch.device | str = "cpu",
    *,
    subset: str | int = "full",
    protocol: str = "official",
    final: bool = False,
    record=None,
    root: Path | None = None,
) -> Split:
    """Materialize a split on a torch device, with integer reflectance promoted to float32."""
    return _to_device(
        load_memmap(
            name,
            part,
            subset=subset,
            protocol=protocol,
            final=final,
            record=record,
            root=root,
        ),
        device,
    )


def load_cifar100c_memmap(
    corruption: str,
    *,
    severity: int = 3,
    final: bool = False,
    record=None,
    root: Path | None = None,
) -> MappedSplit:
    """Open one of the 75 guarded CIFAR-100-C test conditions as a memmap."""
    TestGuard.check(final, record)
    if corruption not in CIFAR100C_FAMILY or severity not in CIFAR100C_SEVERITIES:
        raise ValueError(f"Invalid CIFAR-100-C condition: {corruption!r}, severity {severity}")
    path = _cache_location("cifar100c", data_root() if root is None else Path(root))
    x = np.load(path / f"{corruption}.npy", mmap_mode="r").transpose(0, 3, 1, 2)
    y = np.load(path / "labels.npy", mmap_mode="r")
    return MappedSplit(x, y, slice((severity - 1) * 10_000, severity * 10_000))


def load_cifar100c(
    corruption: str,
    device: torch.device | str = "cpu",
    *,
    severity: int = 3,
    final: bool = False,
    record=None,
    root: Path | None = None,
) -> Split:
    return _to_device(
        load_cifar100c_memmap(
            corruption,
            severity=severity,
            final=final,
            record=record,
            root=root,
        ),
        device,
    )
