"""Smoke tests for v3 plotting (PNG/SVG) and v3 pre-registration dry-run."""

from __future__ import annotations

import torch

from flyprior.data.datasets import Split
from flyprior.figures.v3_plots import plot_pilot_curves_and_bars, plot_xai_summary
from flyprior.train.tracker import find_runs
from flyprior.train.v3_trainer import V3TrainConfig, train_v3_run


def test_v3_plots_from_synthetic_run(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKIO_MODE", "disabled")
    x_tr = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
    y_tr = torch.randint(0, 100, (8,), dtype=torch.long)
    x_va = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    y_va = torch.randint(0, 100, (4,), dtype=torch.long)

    cfg = V3TrainConfig(
        grid="fig_unit",
        arm="A-fly",
        seed=100,
        principle="A",
        regime="A1",
        dataset="cifar100",
        epochs=2,
        batch_size=4,
        eval_batch_size=4,
        warmup_epochs=1,
        eval_ood_every=1,
        probe_samples=4,
        base_dir=tmp_path,
        trackio_enabled=False,
    )
    train_v3_run(cfg, device="cpu", train_split=Split(x_tr, y_tr), val_split=Split(x_va, y_va))

    fig = plot_pilot_curves_and_bars(
        "fig_unit",
        metric_bars=[("val/top1", "Clean"), ("val/occluded", "Occluded")],
        base_dir=tmp_path,
    )
    out_svg = tmp_path / "summary.svg"
    out_png = tmp_path / "summary.png"
    fig.savefig(out_svg)
    fig.savefig(out_png)
    assert out_svg.stat().st_size > 1000 and out_png.stat().st_size > 1000

    runs = find_runs("fig_unit", base_dir=tmp_path)
    xfig = plot_xai_summary(runs[0])
    out_xai = tmp_path / "xai.png"
    xfig.savefig(out_xai)
    assert out_xai.stat().st_size > 1000
