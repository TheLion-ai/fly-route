import pytest
from torch import nn

from flyprior.budget import match as M
from flyprior.budget.count import measure


class Toy(nn.Module):
    def __init__(self, base_width):
        super().__init__()
        self.conv = nn.Conv2d(3, base_width, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


class ToyCfg:
    class match:
        dims = ["params", "flops"]
        tol = 0.03
        knobs = {"base_width": {"min": 1, "max": 64, "step": 1}}


def test_matcher_finds_known_solution(monkeypatch):
    target = measure(lambda: Toy(24), (1, 3, 8, 8))
    monkeypatch.setattr(M, "build_model", lambda cfg, seed, knobs: Toy(knobs["base_width"]))
    monkeypatch.setattr(M, "input_shape", lambda cfg: (1, 3, 8, 8))
    err, knobs, _ = M.search(ToyCfg, 0, target)[0]
    assert err == 0 and knobs == {"base_width": 24}


def test_matcher_raises_when_impossible(monkeypatch):
    monkeypatch.setattr(M, "build_model", lambda cfg, seed, knobs: Toy(knobs["base_width"]))
    monkeypatch.setattr(M, "input_shape", lambda cfg: (1, 3, 8, 8))
    target = {"params": 10**9, "flops": 10**9}
    assert M.search(ToyCfg, 0, target)[0][0] > ToyCfg.match.tol
    monkeypatch.setattr(M, "search", lambda cfg, seed, target, extra=None: [(0.5, {}, {})])
    with pytest.raises(M.MatchError, match="no candidate within"):
        M._best_for("A-free", 0, target)


def test_committed_matches_are_within_tolerance():
    from flyprior.models.registry import build_model, input_shape
    from flyprior.util.config import ARMS, compose, to_run_cfg

    for p, arms in ARMS.items():
        target = M.target_budget(p)
        for arm in arms[1:]:
            cfg = to_run_cfg(compose(arm, 0))
            m = measure(lambda cfg=cfg: build_model(cfg), input_shape(cfg))
            d = M.rel_delta(m, target)
            assert all(abs(d[x]) <= cfg.match.tol for x in cfg.match.dims), (arm, d)


def test_knob_axes():
    axes = M.knob_axes({"a": {"min": 1.0, "max": 1.2, "step": 0.1}, "b": {"choices": [1, 3]}})
    assert axes == {"a": [1.0, 1.1, 1.2], "b": [1, 3]}
    with pytest.raises(KeyError):
        M.knob_axes({"a": {"min": 1}})
