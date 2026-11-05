"""Download every dataset under one root and write the fixed splits.

Usage: python scripts/download_data.py --root $FLYPRIOR_DATA

Safe to re-run: finished downloads are skipped, split files are only checked, never redrawn,
and decoded array caches are only built once.
Archive checksums (sha256) go to <root>/manifest.json for provenance.
"""

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger
from torchvision.datasets import CIFAR100, OxfordIIITPet
from torchvision.datasets.utils import download_and_extract_archive

from flyprior.data.datasets import POOLS, build_cache
from flyprior.data.splits import stratified, write_split

CIFAR100C_URL = "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1"
CIFAR100C_MD5 = "11f0ed0f1191edbf9fa23466ae6021d3"  # from the Zenodo record API
TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
# TorchGeo's pinned mirror; the original madm.dfki.de host did not respond on 4 Nov 2026.
EUROSAT_URL = (
    "https://hf.co/datasets/torchgeo/eurosat/resolve/"
    "1ce6f1bfb56db63fd91b6ecc466ea67f2509774c/EuroSATallBands.zip"
)
EUROSAT_TIF_DIR = Path("ds/images/remote_sensing/otherDatasets/sentinel_2/tif")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, filename: str, manifest: dict, md5: str | None = None) -> None:
    done = dest / f".{filename}.done"
    if done.exists():
        logger.info(f"{filename}: already extracted")
        return
    download_and_extract_archive(url, str(dest), filename=filename, md5=md5)
    archive = dest / filename
    manifest[filename] = {
        "url": url,
        "bytes": archive.stat().st_size,
        "sha256": sha256(archive),
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    done.touch()


def cifar100(root: Path) -> None:
    train = CIFAR100(str(root / "cifar100"), train=True, download=True)
    CIFAR100(str(root / "cifar100"), train=False, download=True)
    # Indices point into the pool: the 50,000 official train images, then the 10,000 test.
    keep, val = stratified(train.targets, 5000)
    write_split("cifar100", {"train": keep, "val": val, "test": list(range(50_000, 60_000))}, root)


def tiny_imagenet(root: Path, manifest: dict) -> None:
    fetch(TINY_URL, root, "tiny-imagenet-200.zip", manifest)
    base = root / "tiny-imagenet-200"
    wnids = sorted((base / "wnids.txt").read_text().split())
    label = {w: i for i, w in enumerate(wnids)}
    train_files = sorted(str(p.relative_to(base)) for p in base.glob("train/*/images/*.JPEG"))
    train_labels = [label[f.split("/")[1]] for f in train_files]
    assert len(train_files) == 100_000, len(train_files)
    # The official val set is our test set; its labels are in val_annotations.txt.
    val_ann = (base / "val" / "val_annotations.txt").read_text().splitlines()
    test_files = sorted(f"val/images/{line.split()[0]}" for line in val_ann)
    assert len(test_files) == 10_000, len(test_files)
    keep, val = stratified(train_labels, 10_000)
    n = len(train_files)
    write_split(
        "tiny_imagenet",
        {
            "files": train_files + test_files,
            "train": keep,
            "val": val,
            "test": list(range(n, n + len(test_files))),
        },
        root,
    )


def oxford_pet(root: Path) -> None:
    for split in ("trainval", "test"):
        OxfordIIITPet(
            str(root / "oxford_pet"), split=split, target_types="segmentation", download=True
        )
    # Indices point into the pool: trainval.txt then test.txt, in file line order.
    ann = root / "oxford_pet" / "oxford-iiit-pet" / "annotations"
    trainval = [line.split() for line in (ann / "trainval.txt").read_text().splitlines()]
    test = [line.split() for line in (ann / "test.txt").read_text().splitlines()]
    keep, val = stratified([int(row[1]) for row in trainval], 0.1)
    n = len(trainval)
    write_split(
        "oxford_pet",
        {
            "files": [row[0] for row in trainval + test],
            "train": keep,
            "val": val,
            "test": list(range(n, n + len(test))),
        },
        root,
    )


def eurosat(root: Path, manifest: dict) -> None:
    dest = root / "eurosat"
    fetch(EUROSAT_URL, dest, "EuroSATallBands.zip", manifest)
    files = sorted(str(p.relative_to(dest)) for p in (dest / EUROSAT_TIF_DIR).glob("*/*.tif"))
    classes = sorted({Path(f).parent.name for f in files})
    assert len(files) == 27_000 and len(classes) == 10, (len(files), classes)
    labels = [classes.index(Path(f).parent.name) for f in files]
    # 80/10/10: draw the test tenth first, then a val tenth of the whole from the rest.
    rest, test = stratified(labels, 2700)
    keep_pos, val_pos = stratified([labels[i] for i in rest], 2700)
    write_split(
        "eurosat",
        {
            "files": files,
            "classes": classes,
            "train": [rest[i] for i in keep_pos],
            "val": [rest[i] for i in val_pos],
            "test": test,
        },
        root,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("FLYPRIOR_DATA"))
    args = ap.parse_args()
    if not args.root:
        ap.error("pass --root or set FLYPRIOR_DATA")
    root = Path(args.root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    try:
        logger.info("CIFAR-100")
        cifar100(root)
        logger.info("CIFAR-100-C")
        fetch(CIFAR100C_URL, root, "CIFAR-100-C.tar", manifest, md5=CIFAR100C_MD5)
        logger.info("Tiny-ImageNet")
        tiny_imagenet(root, manifest)
        logger.info("Oxford-IIIT Pet")
        oxford_pet(root)
        logger.info("EuroSAT MS")
        eurosat(root, manifest)
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    for name in POOLS:
        logger.info(f"decoding {name} into {root / 'cache'}")
        build_cache(name, root)
    logger.info(f"done; splits in {root / 'splits'}, arrays in {root / 'cache'}")


if __name__ == "__main__":
    main()
