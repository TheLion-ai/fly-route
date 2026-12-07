"""End-to-end fast unit tests for FlyPrior v3 trainer, metrics, tracker, and probes."""

from __future__ import annotations

import json

import torch

from flyprior.data.datasets import Split
from flyprior.train.tracker import (
    load_history,
    load_manifest,
    load_predictions,
    load_units,
    load_xai_probes,
)
from flyprior.train.v3_trainer import V3TrainConfig, train_v3_run


def test_v3_trainer_a1_and_a2_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKIO_MODE", "disabled")
    n_tr, n_va = 16, 8
    x_tr = torch.randint(0, 256, (n_tr, 3, 32, 32), dtype=torch.uint8)
    y_tr = torch.randint(0, 100, (n_tr,), dtype=torch.long)
    x_va = torch.randint(0, 256, (n_va, 3, 32, 32), dtype=torch.uint8)
    y_va = torch.randint(0, 100, (n_va,), dtype=torch.long)

    # A1 static anytime
    cfg_a1 = V3TrainConfig(
        grid="unit_a1",
        arm="A-fly",
        seed=100,
        principle="A",
        regime="A1",
        dataset="cifar100",
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        warmup_epochs=1,
        eval_ood_every=1,
        mech_every=1,
        probe_samples=4,
        base_dir=tmp_path,
        trackio_enabled=False,
    )
    out = train_v3_run(
        cfg_a1, device="cpu", train_split=Split(x_tr, y_tr), val_split=Split(x_va, y_va)
    )
    run_dir = tmp_path / "unit_a1" / "A-fly" / "seed_100"
    assert out["summary"]["nan_events"] == 0
    m = load_manifest(run_dir)
    assert m["phase"] == "pilot" and m["regime"] == "A1"
    h = load_history(run_dir)
    assert len(h) == 2 and "val/acc_t4" in h.columns and "val/occluded" in h.columns
    assert "mech/r_ent_L" in h.columns
    assert len(load_units(run_dir)) > 0
    assert "erf_inh_ablated" in load_xai_probes(run_dir)
    assert "val" in load_predictions(run_dir)

    # A2 sequential saccade
    cfg_a2 = V3TrainConfig(
        grid="unit_a2",
        arm="A-stateless-mod",
        seed=101,
        principle="A",
        regime="A2",
        dataset="cifar100",
        epochs=2,
        batch_size=8,
        eval_batch_size=8,
        warmup_epochs=1,
        seq_steps=4,
        seq_mode="saccade",
        probe_samples=4,
        base_dir=tmp_path,
        trackio_enabled=False,
    )
    out_a2 = train_v3_run(
        cfg_a2, device="cpu", train_split=Split(x_tr, y_tr), val_split=Split(x_va, y_va)
    )
    assert "val/delta_t" in out_a2["summary"]


def test_v3_trainer_b2_segmentation_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKIO_MODE", "disabled")
    # Provide a fake data_dir with no cityscapes so meta resolves ade20k cleanly, or use ade20k
    x_tr = torch.randint(0, 256, (4, 3, 128, 256), dtype=torch.uint8)
    y_tr = torch.randint(0, 150, (4, 128, 256), dtype=torch.uint8)
    x_va = torch.randint(0, 256, (2, 3, 128, 256), dtype=torch.uint8)
    y_va = torch.randint(0, 150, (2, 128, 256), dtype=torch.uint8)
    y_va[0, :10, :10] = 255  # ignore index test

    cfg = V3TrainConfig(
        grid="unit_b2",
        arm="B-fly",
        seed=100,
        principle="B",
        regime="B2",
        dataset="ade20k",
        epochs=2,
        batch_size=2,
        eval_batch_size=2,
        warmup_epochs=1,
        probe_samples=2,
        base_dir=tmp_path,
        trackio_enabled=False,
    )
    out = train_v3_run(
        cfg, device="cpu", train_split=Split(x_tr, y_tr), val_split=Split(x_va, y_va)
    )
    s = out["summary"]
    assert "val/miou" in s and "val/boundary_iou" in s
    assert "val/miou_thin" in s and "val/miou_large" in s
    xai = load_xai_probes(tmp_path / "unit_b2" / "B-fly" / "seed_100")
    assert "size_tuning_groups" in xai


def test_v3_trainer_c1_and_c2_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKIO_MODE", "disabled")
    # Build minimal fake cached band_stats for m_eurosat and m_bigearthnet
    for name, ch in (("m_eurosat", 13), ("m_bigearthnet", 12)):
        cdir = tmp_path / "data" / "cache" / "v3" / name
        cdir.mkdir(parents=True)
        (cdir / "manifest.json").write_text(
            json.dumps({"band_stats": {"mean": [100.0] * ch, "std": [50.0] * ch}})
        )

    # C1 single-label 13-band
    x_tr = torch.randint(0, 2000, (12, 13, 64, 64), dtype=torch.int16)
    y_tr = torch.randint(0, 10, (12,), dtype=torch.long)
    x_va = torch.randint(0, 2000, (6, 13, 64, 64), dtype=torch.int16)
    y_va = torch.randint(0, 10, (6,), dtype=torch.long)

    cfg_c1 = V3TrainConfig(
        grid="unit_c1",
        arm="C-fly",
        seed=100,
        principle="C",
        regime="C1",
        dataset="m_eurosat",
        epochs=2,
        batch_size=6,
        eval_batch_size=6,
        warmup_epochs=1,
        band_drop_p=0.2,
        eval_ood_every=1,
        probe_samples=4,
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        trackio_enabled=False,
    )
    out_c1 = train_v3_run(
        cfg_c1, device="cpu", train_split=Split(x_tr, y_tr), val_split=Split(x_va, y_va)
    )
    assert "val/clean" in out_c1["summary"]
    assert "val/photo_shift" in out_c1["summary"]
    assert "val/band_drop" in out_c1["summary"]
    xai_c1 = load_xai_probes(tmp_path / "unit_c1" / "C-fly" / "seed_100")
    assert xai_c1["synergy_5x5"].shape == (5, 5)
    assert float(xai_c1["max_flow"][0]) > 0.0

    # C2 multi-label 12-band
    x_tr2 = torch.randn(10, 12, 64, 64, dtype=torch.float32) * 50.0 + 100.0
    y_tr2 = (torch.rand(10, 43) > 0.8).float()
    y_tr2[:, 0] = 1.0  # ensure at least one positive class
    x_va2 = torch.randn(6, 12, 64, 64, dtype=torch.float32) * 50.0 + 100.0
    y_va2 = (torch.rand(6, 43) > 0.8).float()
    y_va2[:, 0] = 1.0

    cfg_c2 = V3TrainConfig(
        grid="unit_c2",
        arm="C-dense-early",
        seed=101,
        principle="C",
        regime="C2",
        dataset="m_bigearthnet",
        epochs=2,
        batch_size=5,
        eval_batch_size=6,
        warmup_epochs=1,
        optimizer="adamw",
        lr=1e-3,
        eval_ood_every=1,
        probe_samples=4,
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        trackio_enabled=False,
    )
    out_c2 = train_v3_run(
        cfg_c2, device="cpu", train_split=Split(x_tr2, y_tr2), val_split=Split(x_va2, y_va2)
    )
    assert "val/map_macro" in out_c2["summary"] and "val/map_micro" in out_c2["summary"]


def test_vectorized_boundary_band_equivalence():
    import torch.nn.functional as F

    from flyprior.eval.v3_metrics import _boundary_band

    def _ref_boundary_band(mask: torch.Tensor, width: int = 2, ignore_index: int = 255):
        valid = mask != ignore_index
        k = 2 * width + 1
        out = torch.zeros_like(valid)
        for c in torch.unique(mask[valid]).tolist():
            fg = (mask == c).float().unsqueeze(1)
            eroded = 1.0 - F.max_pool2d(1.0 - fg, kernel_size=k, stride=1, padding=width)
            out |= (fg - eroded).squeeze(1) > 0.5
        return out & valid

    gen = torch.Generator().manual_seed(0)
    masks = [
        torch.randint(0, 150, (4, 64, 64), generator=gen),
        torch.full((2, 32, 32), 255, dtype=torch.int64),
        torch.full((2, 32, 32), 7, dtype=torch.int64),
    ]
    masks[0][:, :8, :8] = 255
    for m in masks:
        got = _boundary_band(m, width=2, ignore_index=255)
        ref = _ref_boundary_band(m, 2, 255)
        assert torch.equal(got, ref)

