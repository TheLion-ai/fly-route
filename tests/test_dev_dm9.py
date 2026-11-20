"""scripts/dev_dm9.py on a tiny C-fly and fake images (CPU)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

from flyprior.models.registry import build_model
from flyprior.util.config import compose, to_run_cfg

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dev_dm9", ROOT / "scripts" / "dev_dm9.py")
dev_dm9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev_dm9)


def pipe():
    mean = torch.linspace(100.0, 400.0, 13).view(1, -1, 1, 1)
    std = torch.linspace(10.0, 60.0, 13).view(1, -1, 1, 1)
    return SimpleNamespace(
        mean=mean, std=std, normalize=lambda x: (x.float() - mean) / std, dataset="eurosat"
    )


def tiny(*extra):
    cfg = to_run_cfg(compose("C-fly", 0, ["model.base_width=8", *extra]))
    torch.manual_seed(0)
    return cfg, build_model(cfg)


def test_the_fills_set_exactly_the_dropped_channels():
    p = pipe()
    x = torch.randn(6, 13, 16, 16)
    idx = [2, 5, 6]
    others = [i for i in range(13) if i not in idx]
    raw = dev_dm9.drop_fill(idx, "raw_zero", p)(x)
    assert torch.allclose(raw[:, idx], (-p.mean / p.std)[:, idx].expand(6, 3, 16, 16))
    assert torch.equal(raw[:, others], x[:, others])
    noise = dev_dm9.drop_fill(idx, "noise", p)
    a, b = noise(x), dev_dm9.drop_fill(idx, "noise", p)(x)
    assert torch.equal(a, b) and torch.equal(
        a[:, others], x[:, others]
    )  # same noise for each model
    assert abs(a[:, idx].std().item() - 1) < 0.1 and abs(a[:, idx].mean().item()) < 0.1


def test_the_shifts_are_applied_to_every_band():
    p = pipe()
    x = torch.randn(2, 13, 4, 4)
    raw = x * p.std + p.mean
    assert torch.allclose(dev_dm9.gain(1.3, p)(x) * p.std + p.mean, raw * 1.3, atol=1e-3)
    assert torch.allclose(dev_dm9.haze(0.5)(x), x + 0.5)


def test_evaluate_and_coefficients_on_a_model_with_the_pool():
    cfg, model = tiny("++model.dm9=shared")
    model.eval()
    for a in model.dm9.coef:
        a.data.normal_(0.0, 0.1)
    g = torch.Generator().manual_seed(0)
    val = SimpleNamespace(
        x=torch.rand(24, 13, 32, 32, generator=g) * 300,
        y=torch.randint(0, 10, (24,), generator=g),
    )
    res = dev_dm9.evaluate(model, val, pipe(), dict(cfg.eurosat["groups"]), 16, False)
    assert set(res) >= {
        "clean",
        "one_group_mean_fill",
        "two_groups_mean_fill",
        "one_group_raw_zero",
    }
    assert set(res["one_group_noise"]["per_group"]) == set(cfg.eurosat["groups"])
    assert set(res["shifts"]) == {"gain_0.7", "gain_1.3", "haze_0.5"}
    coef = dev_dm9.coefficients(model)
    assert [c["tower"] for c in coef] == list(dev_dm9.GROUP_NAMES) and coef[0]["max_abs"] > 0
    assert dev_dm9.coefficients(tiny()[1]) is None
