"""One epoch of every arm on the real data (SPEC section 18). Needs a GPU and the caches."""

import pytest
import torch

from flyprior.data.datasets import cache_path
from flyprior.data.splits import data_root
from flyprior.train import loop
from flyprior.util.config import ARMS, RunPaths, compose, to_run_cfg

ALL_ARMS = [a for arms in ARMS.values() for a in arms]
DS = {"A": "cifar100", "B": "tiny_imagenet", "C": "eurosat"}


def _have_data(ds: str) -> bool:
    try:
        return cache_path(ds, "y", data_root()).exists()
    except RuntimeError:
        return False


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("arm", ALL_ARMS)
def test_one_epoch(arm, tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    ds = DS[arm[0]]
    if not _have_data(ds):
        pytest.skip(f"no {ds} cache under $FLYPRIOR_DATA")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    cfg = to_run_cfg(compose(arm, 0, ["job=smoke", f"train.epochs.{ds}=1", f"++train.lr.{ds}=0.1"]))
    p = RunPaths(f"{arm}-smoke", "smoke", tmp_path / f"{arm}.json", tmp_path / arm)
    rec = loop.train(cfg, p, ["job=smoke"], device="cuda")
    assert rec["train"]["nan_events"] == 0 and len(rec["train"]["val_top1"]) == 1
