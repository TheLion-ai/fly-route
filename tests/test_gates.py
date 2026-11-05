import torch
import torch.nn.functional as F

from flyprior.models.gates import BETA_INIT, SignGate, fixed_kinds
from flyprior.models.registry import build_model
from flyprior.util.config import compose, to_run_cfg


def test_fly_gate_fractions_within_one_channel():
    model = build_model(to_run_cfg(compose("A-fly", 0)))
    for g in model.fb_gate:
        c = g.counts()
        n = sum(c.values())
        assert abs(c["add"] - 0.31 * n) <= 1
        assert abs(c["sub"] + c["div"] - 0.69 * n) <= 1
        assert abs(c["sub"] - c["div"]) <= 1
    for g in model.lat_gate:
        c = g.counts()
        assert c["div"] == 0 and abs(c["add"] - c["sub"]) <= 1


def test_divisive_floor_and_signs():
    gen = torch.Generator().manual_seed(0)
    gate = SignGate(fixed_kinds(12, 0.69, True, gen))
    beta = F.softplus(gate.b)
    assert torch.allclose(beta, torch.full_like(beta, BETA_INIT))
    u = torch.ones(1, 12, 2, 2)
    f = torch.full((1, 12, 2, 2), -3.0)  # softplus keeps the magnitude positive
    out = gate(u, f)
    mag = F.softplus(torch.tensor(-3.0))
    k = gate.kinds
    assert torch.allclose(out[0, k == 0], 1 + mag)
    assert torch.allclose(out[0, k == 1], 1 - mag)
    assert (out[0, k == 2] < 1).all() and (out[0, k == 2] > 0).all()
