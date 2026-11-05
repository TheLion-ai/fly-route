"""The energy protocol on CPU with NVML and nvidia-smi mocked; durations shrunk."""

import json
import subprocess
import sys
import types

import pytest
import torch
from torch import nn

from flyprior.energy import nvml, protocol
from flyprior.energy.protocol import Protocol, Subject
from flyprior.train import checkpoint
from flyprior.util.config import compose, config_hash, to_run_cfg

FAST = Protocol(batch_sizes=(4, 1), idle_s=0.005, warmup_s=0.005, timed_s=0.02, repeats=3, hz=500)


def subject(arm: str) -> Subject:
    return Subject(arm, f"{arm}-s3", 3, nn.Conv2d(3, 4, 3).eval(), torch.randn(16, 3, 8, 8), False)


def test_energy_integrates_samples_with_interpolated_ends():
    s = nvml.PowerSampler(lambda: 0.0)
    s.t, s.p = [0.0, 1.0, 2.0], [0.0, 10.0, 10.0]
    assert s.joules(0.5, 2.0) == pytest.approx((5 + 10) / 2 * 0.5 + 10.0)
    assert s.joules(1.2, 1.7) == pytest.approx(10 * 0.5)  # shorter than one sample period


def test_nvml_reader_with_mocked_pynvml(monkeypatch):
    class NVMLError(Exception):
        pass

    def no_default_clock(handle, kind):
        raise NVMLError("not supported")

    fake = types.SimpleNamespace(
        NVMLError=NVMLError,
        NVML_CLOCK_GRAPHICS=0,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda i: f"gpu{i}",
        nvmlDeviceGetPowerUsage=lambda h: 123_456,  # milliwatts
        nvmlDeviceGetName=lambda h: b"Fake GPU",
        nvmlSystemGetDriverVersion=lambda: "999.1",
        nvmlDeviceGetDefaultApplicationsClock=no_default_clock,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    reader = nvml.NvmlReader(1)
    assert reader() == pytest.approx(123.456)
    assert reader.info() == {"gpu": "Fake GPU", "gpu_index": 1, "driver": "999.1"}
    assert reader.default_graphics_clock() is None
    with nvml.PowerSampler(reader, hz=1000) as s:
        pass
    assert len(s.p) >= 2 and s.mean_watts() == pytest.approx(123.456)


def test_clock_locking_records_whether_it_worked(monkeypatch):
    def fake_run(code, out="", err=""):
        return lambda cmd, **kw: subprocess.CompletedProcess(cmd, code, out, err)

    monkeypatch.setattr(nvml.subprocess, "run", fake_run(4, err="Insufficient Permissions"))
    r = nvml.lock_clocks(0, 1500)
    assert r == {"requested_mhz": 1500, "locked": False, "message": "Insufficient Permissions"}
    monkeypatch.setattr(nvml.subprocess, "run", fake_run(0, out="All done."))
    assert nvml.lock_clocks(0, 1500)["locked"]

    def missing(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(nvml.subprocess, "run", missing)
    assert not nvml.lock_clocks(0, 1500)["locked"]
    assert not nvml.lock_clocks(0, None)["locked"]


def test_idle_power_is_subtracted():
    m = protocol.measure(subject("A-fly"), 4, lambda: 100.0, idle_w=40.0, p=FAST)
    assert m["images"] > 0 and m["images"] % 4 == 0
    assert m["mean_w"] == pytest.approx(100.0)
    assert m["joules_per_image"] == pytest.approx(60.0 * m["seconds"] / m["images"])
    assert m["latency_ms"]["p50"] <= m["latency_ms"]["p90"] <= m["latency_ms"]["p99"]
    assert protocol.idle_watts(lambda: 40.0, 0.005, 500) == pytest.approx(40.0)


def test_repeats_randomize_the_arm_order(tmp_path):
    subjects = [subject(a) for a in ("A-fly", "A-null", "A-ff")]
    out = protocol.run(subjects, lambda: 50.0, FAST)
    orders = out["arm_order"]
    assert len(orders) == 3 and all(sorted(o) == ["A-ff", "A-fly", "A-null"] for o in orders)
    assert len(set(map(tuple, orders))) > 1
    for arm in ("A-fly", "A-null", "A-ff"):
        for b in ("4", "1"):
            reps = out["arms"][arm]["batches"][b]["repeats"]
            assert [r["repeat"] for r in reps] == [0, 1, 2]
    path = tmp_path / "energy.json"
    protocol.merge_into(path, out, {"gpu": "Fake GPU"})
    again = protocol.run(subjects[:1], lambda: 50.0, FAST)
    merged = protocol.merge_into(path, again, {"gpu": "Other GPU"})
    assert set(merged["arms"]) == {"A-fly", "A-null", "A-ff"}
    assert json.loads(path.read_text())["arms"]["A-fly"]["session"]["gpu"] == "Other GPU"
    assert merged["arms"]["A-ff"]["session"]["gpu"] == "Fake GPU"


def _record(arm, seed, top1, cfg, overrides):
    return {
        "run_id": f"{arm}-s{seed}",
        "arm": arm,
        "seed": seed,
        "overrides": [f"arm={arm}", f"seed={seed}", *overrides],
        "config_hash": config_hash(cfg),
        "test": {"top1": top1},
    }


def test_median_seed_and_the_validation_inputs(fake_data, tmp_path, monkeypatch):
    overrides = ["model.base_width=16"]
    cfg = to_run_cfg(compose("A-fly", 0, overrides))
    top1 = [61.0, 60.2, 60.9, 60.5, 60.4, 60.8, 60.1, 60.6]  # lower median 60.5 -> seed 3
    runs = {"A-fly": {s: _record("A-fly", s, v, cfg, overrides) for s, v in enumerate(top1)}}
    assert protocol.median_seed(runs, "A-fly") == 3
    del runs["A-fly"][5]["test"]
    with pytest.raises(RuntimeError, match="energy runs last"):
        protocol.median_seed(runs, "A-fly")
    runs["A-fly"][5]["test"] = {"top1": top1[5]}

    from flyprior.models.registry import build_model

    checkpoint.save(tmp_path / "A-fly-s3" / "final.pt", model=build_model(cfg, 3).state_dict())
    calls = []
    real_load = protocol.load

    def spy(name, part, device, **kw):
        calls.append((name, part, kw.get("final", False)))
        return real_load(name, part, device, **kw)

    monkeypatch.setattr(protocol, "load", spy)
    s = protocol.load_subject(runs, "A-fly", "cpu", checkpoints=tmp_path)
    assert calls == [("cifar100", "val", False)]
    assert (s.run_id, s.seed, s.bf16) == ("A-fly-s3", 3, False)
    assert s.inputs.dtype == torch.float32 and s.inputs.shape[1:] == (3, 32, 32)
