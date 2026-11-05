import pytest
import torch

from flyprior.models.registry import build_model, input_shape
from flyprior.util.config import ARMS, compose, to_run_cfg

ALL_ARMS = [a for arms in ARMS.values() for a in arms]


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_every_arm_runs_forward_and_backward(arm):
    cfg = to_run_cfg(compose(arm, 0))
    model = build_model(cfg)
    x = torch.randn(2, *input_shape(cfg)[1:])
    y = model(x)
    assert y.shape == (2, {"A": 100, "B": 200, "C": 10}[cfg.principle])
    y.sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_structure_rng_is_separate_from_weight_init():
    cfg = to_run_cfg(compose("A-null", 3))
    torch.manual_seed(0)
    a = build_model(cfg)
    torch.manual_seed(1)
    b = build_model(cfg)
    assert a.realization == b.realization  # structure depends on the run seed only
    assert not torch.equal(a.stem[0].weight, b.stem[0].weight)
