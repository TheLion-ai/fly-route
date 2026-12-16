"""Tests for RunPod Stage 1/2 runners, resume skipping, guarded test eval, and stats CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from flyprior.data.datasets import CIFAR100C, Split
from flyprior.data.heldout import TestGuard
from flyprior.eval.v3_confirm_eval import evaluate_confirm_run
from flyprior.train.tracker import _write_json, load_manifest, load_predictions
from flyprior.train.v3_trainer import V3TrainConfig, is_run_complete, train_v3_run


def _make_fake_cifar100(root: Path) -> None:
    cdir = root / "cache" / "v3" / "cifar100"
    cdir.mkdir(parents=True)
    x = np.random.randint(0, 255, (18, 3, 32, 32), dtype=np.uint8)
    y = np.arange(18, dtype=np.int64) % 100
    np.save(cdir / "x.npy", x)
    np.save(cdir / "y.npy", y)
    np.savez(
        cdir / "splits.npz",
        train=np.arange(0, 8, dtype=np.int64),
        val=np.arange(8, 12, dtype=np.int64),
        test=np.arange(12, 18, dtype=np.int64),
    )


def test_skip_completed_preserves_existing_run(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKIO_MODE", "disabled")
    x_tr = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
    y_tr = torch.randint(0, 100, (8,), dtype=torch.long)
    x_va = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    y_va = torch.randint(0, 100, (4,), dtype=torch.long)

    cfg = V3TrainConfig(
        grid="skip_test",
        arm="A-ff-params",
        seed=100,
        principle="A",
        regime="A1",
        dataset="cifar100",
        epochs=1,
        batch_size=4,
        eval_batch_size=4,
        warmup_epochs=1,
        probe_samples=2,
        base_dir=tmp_path,
        trackio_enabled=False,
    )
    rdir = tmp_path / "skip_test" / "A-ff-params" / "seed_100"
    assert not is_run_complete(rdir)
    train_v3_run(cfg, device="cpu", train_split=Split(x_tr, y_tr), val_split=Split(x_va, y_va))
    assert is_run_complete(rdir)
    started_first = load_manifest(rdir)["timestamps"]["started"]

    out2 = train_v3_run(
        cfg,
        device="cpu",
        train_split=Split(x_tr, y_tr),
        val_split=Split(x_va, y_va),
        skip_completed=True,
    )
    assert out2.get("skipped") is True
    assert load_manifest(rdir)["timestamps"]["started"] == started_first


def test_confirm_eval_guards_and_write_once(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKIO_MODE", "disabled")
    data_dir = tmp_path / "data"
    _make_fake_cifar100(data_dir)

    cfg_pilot = V3TrainConfig(
        grid="g_pilot",
        arm="A-fly",
        seed=100,
        principle="A",
        regime="A1",
        dataset="cifar100",
        phase="pilot",
        epochs=1,
        batch_size=4,
        eval_batch_size=4,
        warmup_epochs=1,
        probe_samples=2,
        base_dir=tmp_path / "runs",
        data_dir=data_dir,
        trackio_enabled=False,
    )
    train_v3_run(cfg_pilot, device="cpu")

    cfg_conf = V3TrainConfig(
        grid="g_conf",
        arm="A-fly",
        seed=0,
        principle="A",
        regime="A1",
        dataset="cifar100",
        phase="confirm",
        epochs=1,
        batch_size=4,
        eval_batch_size=4,
        warmup_epochs=1,
        probe_samples=2,
        base_dir=tmp_path / "runs",
        data_dir=data_dir,
        trackio_enabled=False,
    )
    out = train_v3_run(cfg_conf, device="cpu")
    rdir = Path(out["run_dir"])
    pdir = tmp_path / "runs" / "g_pilot" / "A-fly" / "seed_100"

    lock = tmp_path / "hypotheses_v3.lock"
    with pytest.raises(PermissionError, match="Pre-registration lock"):
        evaluate_confirm_run(
            rdir, device="cpu", data_dir=data_dir, lock_path=lock, eval_cifar100c=False
        )

    lock.write_text("deadbeef  hypotheses_v3.yaml\n")
    with pytest.raises(PermissionError, match="only confirm runs"):
        evaluate_confirm_run(
            pdir, device="cpu", data_dir=data_dir, lock_path=lock, eval_cifar100c=False
        )

    class _FakeCMap:
        def __init__(self):
            self.x = np.random.randint(0, 255, (4, 3, 32, 32), dtype=np.uint8)
            self.y = np.arange(4, dtype=np.int64)

        def __getitem__(self, idx):
            return self.x[idx], self.y[idx]

    def _fake_c100c(corr, *, severity=3, final=False, record=None, root=None):
        TestGuard.check(final, record)
        assert corr in CIFAR100C
        assert severity in (1, 2, 3, 4, 5)
        return _FakeCMap()

    monkeypatch.setattr("flyprior.eval.v3_confirm_eval.load_cifar100c_memmap", _fake_c100c)

    res = evaluate_confirm_run(
        rdir, device="cpu", data_dir=data_dir, lock_path=lock, eval_cifar100c=True
    )
    assert "test/top1" in res and "test/cifar100c_abs_mca" in res and "test/occluded" in res
    m = load_manifest(rdir)
    assert "test/cifar100c_sev3" in m["summary"]
    preds = load_predictions(rdir)
    assert "test" in preds and "test_occluded" in preds

    with pytest.raises(PermissionError, match="already written"):
        evaluate_confirm_run(
            rdir, device="cpu", data_dir=data_dir, lock_path=lock, eval_cifar100c=True
        )


def test_stage1_gate_report_and_confirm_stats_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKIO_MODE", "disabled")
    base = tmp_path / "v3"
    x_tr = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
    y_tr = torch.randint(0, 100, (8,), dtype=torch.long)
    x_va = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    y_va = torch.randint(0, 100, (4,), dtype=torch.long)

    for arm in ("A-fly", "A-stateless-mod"):
        train_v3_run(
            V3TrainConfig(
                grid="pilot_a1_gate",
                arm=arm,
                seed=100,
                phase="pilot",
                principle="A",
                regime="A1",
                dataset="cifar100",
                epochs=2,
                batch_size=4,
                eval_batch_size=4,
                warmup_epochs=1,
                mech_every=1,
                probe_samples=2,
                base_dir=base,
                trackio_enabled=False,
            ),
            device="cpu",
            train_split=Split(x_tr, y_tr),
            val_split=Split(x_va, y_va),
        )
    _write_json(base / "stage1_best_lrs.json", {"A1": {"A-fly": {"best_lr": 0.1}}})

    repo_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "runpod" / "stage1_gate_report.py"),
            "--base-dir",
            str(base),
            "--seeds",
            "100",
        ],
        check=True,
    )
    assert (base / "stage1_gate_report.md").is_file()
    report_json = json.loads((base / "stage1_gate_report.json").read_text())
    assert report_json["stage2_projected_hours"] > 0

    for arm, val in (
        ("C-fly", 88.0),
        ("C-dense-late", 82.0),
        ("C-dense-early", 80.0),
        ("C-null", 79.0),
    ):
        for s in (0, 1, 2, 3):
            rdir = base / "confirm_c1_2k" / arm / f"seed_{s}"
            rdir.mkdir(parents=True)
            _write_json(
                rdir / "manifest.json",
                {
                    "name": f"confirm_c1_2k_{arm}_s{s}",
                    "phase": "confirm",
                    "seed": s,
                    "summary": {
                        "best_val_primary": val + s * 0.1,
                        "test/clean": val + s * 0.1,
                        "test/photo_shift": val - 5.0 + s * 0.2,
                        "test/band_drop": val - 4.0 + s * 0.2,
                    },
                },
            )

    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_v3_stats.py"),
            "--base-dir",
            str(base),
            "--seeds",
            "0,1,2,3",
            "--families",
            "C",
        ],
        check=True,
    )
    stats_out = json.loads((base / "confirm_stats.json").read_text())
    assert len(stats_out["C"]) == 5
    assert "H-C1_c2_bd_null" in stats_out["missing"]["C"]
    assert len(stats_out["C"]) + len(stats_out["missing"]["C"]) == 12
    assert all(r["alternative"] == "two-sided" for r in stats_out["C"])
    # Holm counts the seven missing contrasts: 0.125 * 12 is capped at 1
    assert min(r["p_holm"] for r in stats_out["C"]) == 1.0
    assert "INCOMPLETE" in (base / "confirm_stats.md").read_text()


def test_registered_family_c_contrasts_are_all_tested():
    import yaml

    from scripts.run_v3_stats import FAMILY_CONTRASTS

    root = Path(__file__).resolve().parents[1]
    (h,) = yaml.safe_load((root / "hypotheses_v3_C_rev.yaml").read_text())["hypotheses"]
    tested = {(c["grid"], c["arm_b"], c["metric"]) for c in FAMILY_CONTRASTS["C"]}
    for grid in ("confirm_c2", "confirm_c1_2k"):
        for arm in h["against_early_null"]["arms"]:
            for metric in h["against_early_null"]["metrics"]:
                assert (grid, arm, f"test/{metric}") in tested
    assert ("confirm_c2", "C-dense-late", "test/map_macro") in tested
    assert ("confirm_c1_2k", "C-dense-late", "test/clean") in tested


def test_stage2_confirm_cli_guards(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script = str(repo_root / "scripts" / "runpod" / "stage2_confirm.py")
    missing_lock = tmp_path / "missing.lock"
    res1 = subprocess.run(
        [sys.executable, script, "--lock-path", str(missing_lock), "--base-dir", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert res1.returncode != 0
    assert "freeze_v3.py" in res1.stderr or "not found" in res1.stderr

    lock = tmp_path / "hypotheses_v3.lock"
    lock.write_text("deadbeef  hypotheses_v3.yaml\n")
    res2 = subprocess.run(
        [
            sys.executable,
            script,
            "--lock-path",
            str(lock),
            "--base-dir",
            str(tmp_path),
            "--seeds",
            "100",
        ],
        capture_output=True,
        text=True,
    )
    assert res2.returncode != 0
    assert "pilot seeds" in res2.stderr


def test_per_family_freeze_and_lock_resolution(tmp_path):
    from flyprior.train.tracker import prereg_lock_path

    repo_root = Path(__file__).resolve().parents[1]
    freeze_script = str(repo_root / "scripts" / "freeze_v3.py")
    subprocess.run(
        [sys.executable, freeze_script, "--family", "C", "--root", str(tmp_path)],
        check=True,
    )
    lock_c = tmp_path / "hypotheses_v3_C.lock"
    yaml_c = tmp_path / "hypotheses_v3_C.yaml"
    assert lock_c.is_file() and yaml_c.is_file()
    assert "H-C1" in yaml_c.read_text() and "H-A1a" not in yaml_c.read_text()
    assert prereg_lock_path("C", root=tmp_path) == lock_c
    assert prereg_lock_path("A", root=tmp_path) == tmp_path / "hypotheses_v3.lock"

    # Re-freezing the same family fails (write-once)
    res_dup = subprocess.run(
        [sys.executable, freeze_script, "--family", "C", "--root", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert res_dup.returncode != 0
    assert "already exists" in res_dup.stderr
