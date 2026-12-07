"""v3 tracker: trackio telemetry and the run-directory files round-trip."""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from flyprior.train import tracker as tr
from flyprior.train.tracker import V3RunTracker

TAGS = {"phase": "pilot", "principle": "A", "regime": "A1"}


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKIO_MODE", "disabled")

    def build(arm="A-fly", seed=100, **kw):
        kw = {**TAGS, "config": {"lr": 0.1}, **kw}
        return V3RunTracker("g1", arm, seed, base_dir=tmp_path, trackio_dir=tmp_path / "tk", **kw)

    return build


def unit_rows(n=3):
    rows = []
    for i in range(n):
        row = {c: float(i) for c in tr.UNIT_COLUMNS}
        row.update(stage=f"L{i}", group="E", role="inh", sign=-1, flow_layer=1.5)
        rows.append(row)
    return rows


def test_disabled_tracker_writes_files_only(make, tmp_path):
    t = make().start()
    t.log_epoch(0, {"train/loss": 2.0, "val/primary": 10.0})
    t.finish({"val/primary": 10.0}, params=1000, flops=2000, peak_vram_mb=12.5)
    assert t._run is None and not (tmp_path / "tk").exists()
    m = tr.load_manifest(t.dir)
    assert t.dir == tmp_path / "g1" / "A-fly" / "seed_100"
    assert m["name"] == "g1_A-fly_s100"
    assert (m["phase"], m["principle"], m["regime"], m["arm"], m["seed"]) == (
        "pilot", "A", "A1", "A-fly", 100
    )  # fmt: skip
    assert m["config"] == {"lr": 0.1}
    assert (m["params"], m["flops"], m["peak_vram_mb"]) == (1000, 2000, 12.5)
    assert m["summary"] == {"val/primary": 10.0}
    assert {"started", "finished"} <= set(m["timestamps"])
    assert "git_sha" in m and "prereg_hash" in m


def test_bad_tags_and_metric_names_raise(make):
    with pytest.raises(ValueError):
        make(phase="final")
    with pytest.raises(ValueError):
        make(regime="B1")
    with pytest.raises(KeyError):
        make().log_epoch(0, {"loss": 1.0})


def test_history_round_trip_and_resume(make):
    t = make().start()
    for e in range(6):
        metrics = {"train/loss": 1.0 / (e + 1), "val/acc_t4": torch.tensor(float(e))}
        if e % 5 == 0:
            metrics |= {"mech/lat_gain": 0.5, "grad/L": 0.1}
        t.log_epoch(e, metrics)
    h = tr.load_history(t.dir)
    assert list(h["epoch"]) == list(range(6))
    assert h["mech/lat_gain"].notna().tolist() == [True, False, False, False, False, True]
    assert h["val/acc_t4"].iloc[3] == 3.0

    # A restart re-logs epoch 4: the row is replaced, not duplicated, and the manifest kept.
    t2 = make().start()
    t2.log_epoch(4, {"train/loss": 9.0})
    h = tr.load_history(t2.dir)
    assert list(h["epoch"]) == list(range(6))
    assert h.loc[h.epoch == 4, "train/loss"].item() == 9.0
    assert t2.manifest["timestamps"] == t.manifest["timestamps"]


def test_predictions_round_trip(make):
    t = make()
    rng = np.random.default_rng(0)
    logits = rng.normal(size=50)
    t.save_predictions(np.arange(50), np.arange(50)[::-1], logits, np.abs(logits))
    t.save_predictions(
        torch.zeros(20, dtype=torch.long), torch.ones(20), torch.randn(20), torch.rand(20),
        split_name="cifar100c/blur/5",
    )  # fmt: skip
    p = tr.load_predictions(t.dir)
    assert set(p) == {"test", "cifar100c/blur/5"}
    assert set(p["test"]) == set(tr.PREDICTION_FIELDS)
    assert p["test"]["top1_logit"].dtype == np.float16
    assert p["test"]["margin"].dtype == np.float16
    np.testing.assert_array_equal(p["test"]["y_pred"], np.arange(50)[::-1])
    np.testing.assert_allclose(p["test"]["top1_logit"], logits, atol=1e-2)
    assert p["cifar100c/blur/5"]["y_true"].shape == (20,)
    with pytest.raises(ValueError):
        t.save_predictions(np.arange(3), np.arange(4), np.zeros(3), np.zeros(3))


def test_units_round_trip(make):
    t = make()
    rows = unit_rows()
    rows[0]["extra"] = 1.0
    t.save_units(rows)
    u = tr.load_units(t.dir)
    assert list(u.columns[: len(tr.UNIT_COLUMNS)]) == list(tr.UNIT_COLUMNS)
    assert len(u) == 3 and "extra" in u.columns
    assert u["stage"].tolist() == ["L0", "L1", "L2"]
    t.save_units(pd.DataFrame(unit_rows(2)))
    assert len(tr.load_units(t.dir)) == 2
    with pytest.raises(KeyError):
        t.save_units(pd.DataFrame(unit_rows()).drop(columns="DSI"))


def test_xai_probes_round_trip(make):
    t = make()
    t.save_xai_probes(
        W_signed=np.random.randn(8, 8),
        rose=np.random.rand(16, 24, 2, 2),
        erf_trained=np.random.randn(4, 33, 33),
        R_traces=np.random.rand(64, 4, 3, 4),
    )
    t.save_xai_probes(synergy_5x5=torch.randn(5, 5), max_flow=np.array(3.5))
    x = tr.load_xai_probes(t.dir)
    assert set(x) == {"W_signed", "rose", "erf_trained", "R_traces", "synergy_5x5", "max_flow"}
    assert x["W_signed"].dtype == np.float32
    assert x["rose"].shape == (16, 24, 2, 2)
    with pytest.raises(ValueError):
        t.save_xai_probes(rose=np.zeros((16, 12, 2, 2)))
    with pytest.raises(ValueError):
        t.save_xai_probes(erf_init=np.zeros((32, 32)))


def test_checkpoint_round_trip(make):
    t = make()
    assert t.load_checkpoint() is None
    model = torch.nn.Linear(3, 2)
    t.save_best_checkpoint(model.state_dict(), epoch=7, val_primary=55.0)
    t.save_last_checkpoint(model.state_dict(), epoch=9)
    best = tr.load_checkpoint(t.dir, "best")
    assert best["epoch"] == 7 and best["val_primary"] == 55.0
    torch.testing.assert_close(best["model"]["weight"], model.weight.detach())
    assert t.load_checkpoint("last")["epoch"] == 9
    assert not list(t.dir.glob("*.tmp"))


def test_find_runs_and_collect(make, tmp_path):
    for arm, seed in [("A-fly", 101), ("A-fly", 100), ("A-null", 100)]:
        t = make(arm=arm, seed=seed).start()
        t.log_epoch(0, {"train/loss": float(seed)})
        t.save_units(unit_rows(2))
    runs = tr.find_runs(base_dir=tmp_path)
    assert [(r.parent.name, r.name) for r in runs] == [
        ("A-fly", "seed_100"), ("A-fly", "seed_101"), ("A-null", "seed_100")
    ]  # fmt: skip
    assert len(tr.find_runs(arm="A-null", base_dir=tmp_path)) == 1
    h = tr.collect("history", grid="g1", base_dir=tmp_path)
    assert list(h.columns[:3]) == ["grid", "arm", "seed"]
    assert h["seed"].tolist() == [100, 101, 100]
    assert len(tr.collect("units", base_dir=tmp_path)) == 6


TRACKIO_SCRIPT = """
import json, sys
from pathlib import Path
from flyprior.train.tracker import V3RunTracker
base = Path(sys.argv[1])
t = V3RunTracker("g1", "A-fly", 0, phase="confirm", principle="A", regime="A2",
                 config={"lr": 0.1}, base_dir=base, trackio_dir=base / "trackio").start()
for e in range(3):
    t.log_epoch(e, {"train/loss": 1.0 / (e + 1), "val/primary": float(e)})
t.finish({"val/primary": 2.0})
from trackio.sqlite_storage import SQLiteStorage
print(json.dumps({
    "runs": SQLiteStorage.get_runs("flyprior-v3"),
    "logs": SQLiteStorage.get_logs("flyprior-v3", "g1_A-fly_s0"),
    "config": SQLiteStorage.get_run_config("flyprior-v3", "g1_A-fly_s0"),
}))
"""


def test_real_trackio_local_sqlite(tmp_path):
    # A subprocess, because trackio fixes its directory at import time.
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRACKIO_")}
    out = subprocess.run(
        [sys.executable, "-c", TRACKIO_SCRIPT, str(tmp_path)],
        env=env, capture_output=True, text=True, timeout=120, check=True,
    )  # fmt: skip
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert (tmp_path / "trackio" / "flyprior-v3.db").exists()
    assert got["runs"] == ["g1_A-fly_s0"]
    assert [r["step"] for r in got["logs"]] == [0, 1, 2]
    assert [r["train/loss"] for r in got["logs"]] == pytest.approx([1.0, 0.5, 1 / 3])
    cfg = got["config"]
    assert (cfg["phase"], cfg["principle"], cfg["regime"], cfg["arm"], cfg["seed"]) == (
        "confirm", "A", "A2", "A-fly", 0
    )  # fmt: skip
    assert cfg["lr"] == 0.1 and cfg["grid"] == "g1"
    assert tr.load_history(tmp_path / "g1" / "A-fly" / "seed_0")["epoch"].tolist() == [0, 1, 2]
