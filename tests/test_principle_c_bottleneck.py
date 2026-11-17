"""Option `bottleneck` of BandTowers (docs/decisions.md, 17 Nov, workstation screens)."""

import pytest
import torch

from flyprior.budget.count import measure
from flyprior.models.principle_c import BOTTLENECK
from flyprior.models.registry import build_model, input_shape
from flyprior.util.config import compose, config_hash, to_run_cfg


def cfg(*extra, seed=0):
    return to_run_cfg(compose("C-fly", seed, list(extra)))


def test_default_is_the_constant_and_the_explicit_default_is_the_same_model():
    torch.manual_seed(0)
    a = build_model(cfg())
    torch.manual_seed(0)
    b = build_model(cfg(f"++model.bottleneck={BOTTLENECK}"))
    assert a.bottleneck == BOTTLENECK
    assert list(a.state_dict()) == list(b.state_dict())
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    x = torch.randn(2, 13, 64, 64)
    a.eval(), b.eval()
    assert torch.equal(a(x), b(x))


def test_config_hash_of_the_default_run_does_not_see_the_option():
    assert config_hash(cfg()) == config_hash(cfg())
    assert config_hash(cfg("++model.bottleneck=6")) != config_hash(cfg())


@pytest.mark.parametrize("width", [2, 6, 8])
def test_width_changes_the_message_and_every_parameter_trains(width):
    model = build_model(cfg(f"++model.bottleneck={width}"))
    mixed = [p for p in model.proj[0] if not isinstance(p, torch.nn.Identity)]
    assert len(mixed) == 3 and all(p.out_channels == width for p in mixed)
    w3 = mixed[0].in_channels
    blocks = [b for b, m in zip(model.stage3[0], model.mixed) if m]
    assert all(b.body[0][0].in_channels == w3 + width for b in blocks)
    model.train()
    x = torch.randn(4, 13, 64, 64)
    model(x).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("width", [2, 4, 6, 8])
def test_budget_stays_within_three_percent_of_c_fly(width):
    ref = measure(lambda: build_model(cfg()), input_shape(cfg()))
    m = measure(lambda: build_model(cfg(f"++model.bottleneck={width}")), input_shape(cfg()))
    assert abs(m["params"] / ref["params"] - 1) < 0.03
    assert abs(m["flops"] / ref["flops"] - 1) < 0.03
