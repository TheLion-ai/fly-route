"""scripts/dev_signs.py on a tiny A-fly and fake images (CPU)."""

import importlib.util
from pathlib import Path

import torch

from flyprior.data.transforms import Pipeline
from flyprior.models.registry import build_model
from flyprior.util.config import compose, to_run_cfg

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dev_signs", ROOT / "scripts" / "dev_signs.py")
dev_signs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev_signs)


def tiny():
    cfg = to_run_cfg(compose("A-fly", 0, ["model.base_width=8", "train.timesteps=2"]))
    torch.manual_seed(0)
    return cfg, build_model(cfg)


def images(n=16):
    g = torch.Generator().manual_seed(0)
    raw = torch.randint(0, 256, (n, 3, 32, 32), generator=g, dtype=torch.uint8)
    return Pipeline("cifar100", torch.device("cpu")).normalize(raw)


def test_structural_fraction_is_the_built_in_share():
    _, model = tiny()
    assert abs(dev_signs.structural(model) - 0.69) < 0.03  # 31/69 additive/inhibitory by design


def test_drive_effect_covers_each_feedback_gate_and_removes_its_hooks():
    _, model = tiny()
    res = dev_signs.drive_effect(model, images(), 8)
    assert set(res) == {"stage1_step2", "stage2_step2"}
    assert all(0.0 <= v["drive_lowered"] <= 1.0 for v in res.values())
    assert not any(g._forward_hooks for g in model.fb_gate)


def test_a_purely_subtractive_gate_always_lowers_the_drive():
    _, model = tiny()
    for g in model.fb_gate:
        g.sign.fill_(-1.0)
        g.is_div.fill_(False)
    res = dev_signs.drive_effect(model, images(), 8)
    assert all(v["drive_lowered"] == 1.0 for v in res.values())
    assert all(v["lowered_by_kind"] == {"add": 1.0, "sub": 1.0, "div": 1.0} for v in res.values())


def test_weight_graph_fraction_is_a_share():
    cfg, model = tiny()
    f = dev_signs.weight_graph(model, cfg)
    assert f is None or 0.0 <= f <= 1.0
