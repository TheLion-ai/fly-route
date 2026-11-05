"""Checkpoints: `last.pt` every `checkpoint_every` epochs (overwritten), `final.pt` at the
end. Every entrypoint resumes from `last.pt` if it exists."""

import os
from pathlib import Path

import torch


def save(path: Path, **state) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load(path: Path, device) -> dict | None:
    return torch.load(path, map_location=device, weights_only=False) if path.exists() else None
