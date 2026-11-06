"""Map EuroSAT's 13 bands to five physical groups and pick C-fly's two channel-pure groups.

Usage: python scripts/group_eurosat_bands.py   (reads $FLYPRIOR_DATA)

Sources disagree on where B8A sits in the GeoTIFF band order: SPEC section 5.1 puts it after
B08, TorchGeo puts it last. The script settles it from the data. B01, B09 and B10 are 60 m
bands resampled to the 10 m grid, so they are the three smoothest bands; their positions
differ between the two orders. If neither order fits, the script stops.

Writes, on the train split only:
  $FLYPRIOR_DATA/eurosat/groups.json      band order, group indices, out-of-group correlation,
                                          pure groups, and the order check
  $FLYPRIOR_DATA/eurosat/band_stats.json  per-band mean and std for normalization
  configs/eurosat_groups.yaml             group indices and pure pair for the C arms
"""

import json

import numpy as np
import tifffile
import yaml
from loguru import logger
from tqdm import tqdm

from flyprior.data.splits import data_root, load_split
from flyprior.util.config import CONFIG_DIR

ORDERS = {
    "spec": "B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B10 B11 B12".split(),
    "torchgeo": "B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B8A".split(),
}
GROUPS = {
    "visible": ["B02", "B03", "B04"],
    "red_edge": ["B05", "B06", "B07"],
    "nir": ["B08", "B8A"],
    "swir": ["B11", "B12"],
    "coastal_atmos": ["B01", "B09", "B10"],
}
LOW_RES = {"B01", "B09", "B10"}
N_SMOOTH_SAMPLE = 2000


def read(path) -> tuple[np.ndarray, tuple[int, int]]:
    x = tifffile.imread(path)
    if x.shape[-1] == 13:
        x = np.moveaxis(x, -1, 0)
    assert x.shape[0] == 13, x.shape
    return x.reshape(13, -1).astype(np.float64), x.shape[1:]


def main() -> None:
    root = data_root() / "eurosat"
    split = load_split("eurosat")
    files = [root / split["files"][i] for i in split["train"]]

    n = 0
    s = np.zeros(13)
    sxx = np.zeros((13, 13))
    ratios = []
    # Every k-th image: the train list is in class order, so its head is a single class.
    stride = max(1, len(files) // N_SMOOTH_SAMPLE)
    for k, f in enumerate(tqdm(files, desc="train images")):
        x, hw = read(f)
        n += x.shape[1]
        s += x.sum(axis=1)
        sxx += x @ x.T
        if k % stride == 0:
            img = x.reshape(13, *hw)
            dx = np.abs(np.diff(img, axis=2)).mean(axis=(1, 2))
            ratios.append(dx / (img.std(axis=(1, 2)) + 1e-6))

    mean = s / n
    cov = sxx / n - np.outer(mean, mean)
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)

    # Median over images, so a few near-constant images cannot dominate.
    roughness = np.median(ratios, axis=0)
    smoothest = sorted(np.argsort(roughness)[:3].tolist())
    matches = [
        name
        for name, order in ORDERS.items()
        if smoothest == sorted(i for i, b in enumerate(order) if b in LOW_RES)
    ]
    if len(matches) != 1:
        raise SystemExit(
            f"band order unresolved: smoothest bands {smoothest}, "
            f"roughness {np.round(roughness, 4).tolist()}"
        )
    order = ORDERS[matches[0]]
    logger.info(f"band order matches '{matches[0]}' (smoothest indices {smoothest})")

    groups, out_corr = {}, {}
    for g, bands in GROUPS.items():
        inside = [order.index(b) for b in bands]
        outside = [i for i in range(13) if i not in inside]
        groups[g] = {"bands": bands, "indices": inside}
        out_corr[g] = float(np.abs(corr[np.ix_(inside, outside)]).mean())
    pure = sorted(out_corr, key=out_corr.get)[:2]
    logger.info(f"out-of-group |r|: {out_corr}; pure groups: {pure}")

    (root / "groups.json").write_text(
        json.dumps(
            {
                "band_order": order,
                "order_check": {
                    "matched": matches[0],
                    "smoothest_indices": smoothest,
                    "roughness_median": roughness.tolist(),
                    "corr_b08_b8a": float(corr[order.index("B08"), order.index("B8A")]),
                },
                "groups": groups,
                "out_of_group_abs_corr": out_corr,
                "pure_groups": pure,
                "n_train_images": len(files),
            },
            indent=2,
        )
        + "\n"
    )
    (root / "band_stats.json").write_text(
        json.dumps(
            {
                "band_order": order,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "split": "train",
            },
            indent=2,
        )
        + "\n"
    )
    # The architecture reads its band groups and pure pair from config, frozen with the design.
    cfg_path = CONFIG_DIR / "eurosat_groups.yaml"
    eurosat = {
        "provisional": False,
        "band_order": order,
        "groups": {g: v["indices"] for g, v in groups.items()},
        "pure": pure,
    }
    cfg_path.write_text(
        "# @package _global_\n# Written by scripts/group_eurosat_bands.py from "
        "the train split. Do not edit by hand.\n"
        + yaml.safe_dump({"eurosat": eurosat}, sort_keys=False)
    )
    logger.info(f"wrote {root / 'groups.json'}, {root / 'band_stats.json'} and {cfg_path}")


if __name__ == "__main__":
    main()
