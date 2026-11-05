"""Fixed splits, drawn once with split seed 0 and saved under $FLYPRIOR_DATA/splits/.

A split file holds integer indices for train, val and test. For datasets read from a folder
of files, it also holds the sorted relative file list that the indices point into.
"""

import json
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

SPLIT_SEED = 0


def data_root() -> Path:
    root = os.environ.get("FLYPRIOR_DATA")
    if not root:
        raise RuntimeError("set FLYPRIOR_DATA to the dataset root")
    return Path(root)


def stratified(labels, n_val: int | float, seed: int = SPLIT_SEED) -> tuple[list, list]:
    """Split positions 0..len(labels)-1 into (keep, val), stratified by label."""
    idx = np.arange(len(labels))
    keep, val = train_test_split(idx, test_size=n_val, stratify=labels, random_state=seed)
    return sorted(keep.tolist()), sorted(val.tolist())


def split_path(name: str, root: Path | None = None) -> Path:
    return (root or data_root()) / "splits" / f"{name}.json"


def write_split(name: str, split: dict, root: Path | None = None) -> Path:
    """Write a split file once. Rewriting with different content raises."""
    path = split_path(name, root)
    if path.exists():
        if json.loads(path.read_text()) != split:
            raise RuntimeError(f"{path} exists with different content; splits are fixed")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split))
    return path


def load_split(name: str, root: Path | None = None) -> dict:
    return json.loads(split_path(name, root).read_text())
