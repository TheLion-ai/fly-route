"""End to end on synthetic data, on CPU: train, resume, fine-tune, evaluate once."""

import pytest
import torch

from flyprior.eval.final import evaluate
from flyprior.train import loop
from flyprior.train.seg_finetune import finetune
from flyprior.util.config import RunPaths, compose, to_run_cfg
from flyprior.util.record import RunRecord

DS = {"A": "cifar100", "B": "tiny_imagenet", "C": "eurosat"}


def short(arm: str, epochs: int = 2) -> list[str]:
    ds = DS[arm[0]]
    return [
        f"train.epochs.{ds}={epochs}",
        "train.batch_size=32",
        "train.warmup_epochs=1",
        f"++train.lr.{ds}=0.05",
        "train.checkpoint_every=1",
        "seg.epochs=1",
        "wandb.mode=disabled",
    ]


def paths(tmp, run_id, kind="runs"):
    return RunPaths(run_id, kind, tmp / kind / f"{run_id}.json", tmp / "ckpt" / run_id)


@pytest.mark.parametrize("arm", ["A-fly", "B-shuffle", "C-null"])
def test_train_then_evaluate_once(fake_data, tmp_path, arm):
    ov = short(arm)
    cfg = to_run_cfg(compose(arm, 1, ov))
    p = paths(tmp_path, f"{arm}-s1")
    rec = loop.train(cfg, p, [f"arm={arm}", "seed=1", *ov], device="cpu")
    assert len(rec["train"]["val_top1"]) == 2 and rec["train"]["nan_events"] == 0
    assert rec["realization"] == RunRecord.load(p.record)["realization"]
    if arm[0] == "B":
        finetune(cfg, rec, p.checkpoints, device="cpu")
        assert len(rec["segmentation"]["val_miou"]) == 1
    out = evaluate(rec, p.checkpoints, device="cpu")
    assert 0 <= out["top1"] <= 100
    key = {"A": "cifar100c_sev3", "B": "downsample_2x_top1", "C": "band_dropout"}[arm[0]]
    assert key in out
    with pytest.raises(PermissionError, match="already written"):
        evaluate(RunRecord.load(p.record), p.checkpoints, device="cpu")


@pytest.mark.parametrize("every", [1, 3])  # 3: the crash comes before the first checkpoint
def test_resume_reproduces_an_uninterrupted_run(fake_data, tmp_path, monkeypatch, every):
    ov = [*short("A-fly", epochs=3), "model.base_width=16", f"train.checkpoint_every={every}"]
    cfg = to_run_cfg(compose("A-fly", 2, ov))
    full = loop.train(cfg, paths(tmp_path, "full", "dev"), ov, device="cpu")

    calls = {"n": 0}
    real_top1 = loop.top1

    def crash_on_second_epoch(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real_top1(*a, **k)

    p = paths(tmp_path, "resumed", "dev")
    monkeypatch.setattr(loop, "top1", crash_on_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        loop.train(cfg, p, ov, device="cpu")
    monkeypatch.setattr(loop, "top1", real_top1)
    resumed = loop.train(cfg, p, ov, device="cpu")
    assert resumed["train"]["val_top1"] == pytest.approx(full["train"]["val_top1"])
    a = torch.load(tmp_path / "ckpt" / "full" / "final.pt")["model"]
    b = torch.load(p.checkpoints / "final.pt")["model"]
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-6) for k in a)


def test_dev_runs_never_touch_the_test_set(fake_data, tmp_path):
    ov = [*short("C-fly", epochs=1), "model.base_width=8"]
    cfg = to_run_cfg(compose("C-fly", 0, ov))
    p = paths(tmp_path, "dev-run", "dev")
    rec = loop.train(cfg, p, ov, device="cpu")
    with pytest.raises(PermissionError, match="only clean runs"):
        evaluate(rec, p.checkpoints, device="cpu")
