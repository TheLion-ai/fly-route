"""Copy the three example inputs of Figure 1 from the local dataset cache into this folder.

    python paper_figures/data/fig1_approaches/fetch_examples.py

The dataset cache is $FLYPRIOR_DATA/cache/v3 (default ~/.cache/flyprior-data). Run it only to change an
example; the figure script reads the small files written here. All three examples come from training
splits, so no test image is shown in the paper.

- `a_frames.npy` (4, 48, 48, 3) uint8: one Tiny-ImageNet training image as a dynamic-clutter
  sequence, made by the function the experiments use (`make_dynamic_clutter_sequence`).
- `b_scene.npy` (128, 256, 3) uint8: one ADE20K training scene at the size the models see.
- `c_patch.npy` (13, 64, 64) int16 and `c_stats.json`: one Sentinel-2 EuroSAT training patch
  (GEO-Bench m-eurosat band order) with the per-band training mean and standard deviation.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # paper_figures, for paths.py
from paths import REPO  # noqa: E402

sys.path.insert(0, str(REPO))
from flyprior.data.v3_transforms import make_dynamic_clutter_sequence  # noqa: E402

CACHE = Path(os.environ.get("FLYPRIOR_DATA", Path.home() / ".cache/flyprior-data")) / "cache/v3"
A_INDEX, A_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 22016, int(sys.argv[4]) if len(sys.argv) > 4 else 1
B_INDEX = int(sys.argv[2]) if len(sys.argv) > 2 else 17948
C_INDEX = int(sys.argv[3]) if len(sys.argv) > 3 else 1425


def mapped(name, array):
    return np.load(CACHE / name / f"{array}.npy", mmap_mode="r")


def in_split(name, split, index):
    with np.load(CACHE / name / "splits.npz") as splits:
        return index in splits[split]


assert in_split("tiny_imagenet", "labeled_train", A_INDEX)
assert in_split("ade20k", "train", B_INDEX)
assert in_split("m_eurosat", "train", C_INDEX)

image = torch.from_numpy(np.array(mapped("tiny_imagenet", "x")[A_INDEX]))
frames = make_dynamic_clutter_sequence(image, T=4, out_size=48, gen=torch.Generator().manual_seed(A_SEED))
np.save(HERE / "a_frames.npy", frames.permute(0, 2, 3, 1).numpy())

np.save(HERE / "b_scene.npy", np.transpose(np.array(mapped("ade20k", "x")[B_INDEX]), (1, 2, 0)))

np.save(HERE / "c_patch.npy", np.array(mapped("m_eurosat", "x")[C_INDEX]))
manifest = json.loads((CACHE / "m_eurosat/manifest.json").read_text())
stats = {
    "band_order": manifest["band_order"],
    "band_groups": manifest["band_groups"],
    "mean": manifest["band_stats"]["mean"],
    "std": manifest["band_stats"]["std"],
    "label": int(mapped("m_eurosat", "y")[C_INDEX]),
}
(HERE / "c_stats.json").write_text(json.dumps(stats, indent=1))
print("frames", frames.shape, "label A", int(mapped("tiny_imagenet", "y")[A_INDEX]), "label C", stats["label"])
