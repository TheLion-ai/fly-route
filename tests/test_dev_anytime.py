"""scripts/dev_anytime.py: per-step accuracy and feedback gain on tiny models, fake data (CPU)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

from flyprior.data.transforms import Pipeline
from flyprior.eval.classify import top1
from flyprior.models.registry import build_model
from flyprior.util.config import compose, to_run_cfg

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dev_anytime", ROOT / "scripts" / "dev_anytime.py")
dev_anytime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev_anytime)

BASE = ["++model.cache_ff1=true", "++model.lateral_now=true", "++model.rho=0", "train.timesteps=2"]


def tiny(*extra, seed=0):
    cfg = to_run_cfg(compose("A-fly", seed, [*BASE, "model.base_width=8", *extra]))
    torch.manual_seed(seed)
    model = build_model(cfg)
    # BatchNorm gammas start at one, so give the feedback path some weight to measure
    for p in model.fb.parameters():
        torch.nn.init.normal_(p, std=0.2) if p.dim() > 1 else None
    return cfg, model


def split(n=64):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (n, 3, 32, 32), generator=g, dtype=torch.uint8)
    return SimpleNamespace(x=x, y=torch.randint(0, 100, (n,), generator=g))


def test_last_step_is_the_normal_forward_and_timesteps_is_restored():
    cfg, model = tiny()
    val, pipe = split(), Pipeline("cifar100", torch.device("cpu"))
    steps = dev_anytime.per_step_top1(model, val, pipe, 32, False)
    assert len(steps) == 2 and model.timesteps == 2
    assert steps[-1] == top1(model, val.x, val.y, pipe, 32, False)


def test_first_step_ignores_feedback():
    _, model = tiny()
    model.eval()
    x = Pipeline("cifar100", torch.device("cpu")).normalize(split().x[:8])
    model.timesteps = 1
    a = model(x)
    model.fb_off = True
    assert torch.equal(a, model(x))  # no feedback exists at step 1, so the switch changes nothing


def test_feedback_gain_is_positive_and_leaves_the_model_unchanged():
    _, model = tiny()
    val, pipe = split(), Pipeline("cifar100", torch.device("cpu"))
    model.eval()
    x = pipe.normalize(val.x[:8])
    before = model(x)
    gain = dev_anytime.feedback_gain(model, val, pipe, 32)
    assert gain > 0
    assert torch.equal(before, model(x))
    assert not any(blk._forward_hooks for blk in model.fb)


def test_gain_is_zero_without_feedback_blocks():
    _, model = tiny("++model.feedback=false")
    assert (
        dev_anytime.feedback_gain(model, split(), Pipeline("cifar100", torch.device("cpu")), 32)
        == 0.0
    )
