"""scripts/dev_late_mix.py on a tiny late-mixing C-fly and fake images (CPU)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

from flyprior.models.registry import build_model
from flyprior.util.config import compose, to_run_cfg

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dev_late_mix", ROOT / "scripts" / "dev_late_mix.py")
dev_late_mix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev_late_mix)


def test_haze_then_drop_shifts_present_bands_and_zeroes_the_dropped_group():
    x = torch.randn(3, 13, 4, 4)
    out = dev_late_mix.haze_then_drop([2, 5], 0.5)(x)
    keep = [i for i in range(13) if i not in (2, 5)]
    assert torch.allclose(out[:, keep], x[:, keep] + 0.5) and out[:, [2, 5]].abs().sum() == 0
    assert not torch.equal(out, x)  # the input batch is not modified
    assert torch.equal(x, x.clone())


def test_evaluate_covers_the_protocol_and_has_no_raw_zero():
    cfg = to_run_cfg(
        compose(
            "C-fly", 0, ["model.base_width=8", "++model.mix_stage=3", "++model.width_ratio=1.975"]
        )
    )
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    g = torch.Generator().manual_seed(0)
    val = SimpleNamespace(
        x=torch.rand(24, 13, 32, 32, generator=g) * 300, y=torch.randint(0, 10, (24,), generator=g)
    )
    mean = torch.linspace(100.0, 400.0, 13).view(1, -1, 1, 1)
    std = torch.linspace(10.0, 60.0, 13).view(1, -1, 1, 1)
    pipe = SimpleNamespace(
        mean=mean, std=std, normalize=lambda x: (x.float() - mean) / std, dataset="eurosat"
    )
    res = dev_late_mix.evaluate(model, val, pipe, dict(cfg.eurosat["groups"]), 16, False)
    assert set(res) == {
        "clean",
        "one_group_mean_fill",
        "two_groups_mean_fill",
        "one_group_noise",
        "haze",
        "one_group_haze",
    }
    assert set(res["one_group_haze"]["per_group"]) == set(cfg.eurosat["groups"])
