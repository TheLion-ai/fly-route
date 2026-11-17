"""Follow-up options of Principle A (docs/decisions.md, 16 Nov): learned gate strength, state
carry, no-feedback control. All are off in the SPEC arms."""

import pytest
import torch
import torch.nn.functional as F

from flyprior.budget.count import measure
from flyprior.models.gates import ADD, DIV, SUB, SignGate, fixed_kinds
from flyprior.models.registry import build_model, input_shape
from flyprior.train import loop
from flyprior.util.config import RunPaths, compose, to_run_cfg

BASE = [
    "++model.cache_ff1=true",
    "++model.lateral_now=true",
    "++train.timesteps=2",
    "++model.rho=0",
]
SMALL = [*BASE, "++model.base_width=16"]
ALPHA = ["++model.fb_alpha=0.1", "++model.lat_alpha=0.1"]
# Every configuration that is trained, at its FLOPs-matched base width.
MATCHED = {
    "base": [*BASE, "++model.base_width=56"],
    "fb_alpha": [*BASE, "++model.base_width=56", "++model.fb_alpha=0.1"],
    "fb_lat_alpha": [*BASE, "++model.base_width=56", *ALPHA],
    "carry": [*BASE, "++model.base_width=56", "++model.carry=true"],
    "cache_lat1": [*BASE, "++model.base_width=59", "++model.cache_lat1=true"],
    "carry_nofb": [*BASE, "++model.base_width=58", "++model.carry=true", "++model.feedback=false"],
    "nofb_one_step": [
        "++model.cache_ff1=true",
        "++model.lateral_now=true",
        "++train.timesteps=1",
        "++model.rho=0",
        "++model.base_width=77",
        "++model.feedback=false",
    ],
}


def build(overrides=(), seed=0):
    torch.manual_seed(seed)
    return build_model(to_run_cfg(compose("A-fly", seed, list(overrides))))


def images(n=8):
    return torch.randn(n, 3, 32, 32, generator=torch.Generator().manual_seed(0))


def test_spec_arm_is_unchanged_by_default():
    cfg = to_run_cfg(compose("A-fly", 0))
    model = build_model(cfg)
    assert model.gate_strengths() == {}
    assert not any(k.endswith(".a") for k in model.state_dict())
    assert all((bn.weight == 1).all() for bns in model.bn for bn in bns)
    budget = measure(lambda: build_model(cfg), input_shape(cfg))
    assert budget == cfg_target()


def cfg_target():
    return dict(to_run_cfg(compose("A-ff", 0)).matched["target_budget"])


def test_gate_with_strength_one_is_the_old_gate():
    kinds = fixed_kinds(12, 0.69, True, torch.Generator().manual_seed(0))
    u, f = torch.randn(2, 12, 4, 4), torch.randn(2, 12, 4, 4)
    assert torch.allclose(SignGate(kinds, 1.0)(u, f), SignGate(kinds)(u, f), atol=1e-6)


def test_gate_strength_formulas_signs_and_nonnegativity():
    kinds = fixed_kinds(12, 0.69, True, torch.Generator().manual_seed(0))
    gate = SignGate(kinds, 0.1)
    assert gate.a.shape == (1,)  # one scalar per gate, 1-d so the optimizer does not decay it
    assert torch.allclose(F.softplus(gate.a), torch.tensor(0.1))
    u, f = torch.randn(2, 12, 4, 4), torch.randn(2, 12, 4, 4)
    out, mag, k = gate(u, f), F.softplus(f), torch.tensor(kinds)
    beta = F.softplus(gate.b)[0]
    assert torch.allclose(out[:, k == ADD], (u + 0.1 * mag)[:, k == ADD])
    assert torch.allclose(out[:, k == SUB], (u - 0.1 * mag)[:, k == SUB])
    assert torch.allclose(out[:, k == DIV], (u / (1 + 0.1 * (mag + beta)))[:, k == DIV])
    # The sign of each channel's action is fixed whatever the block output and the raw parameter.
    for raw in (-30.0, -1.0, 5.0):
        gate.a.data.fill_(raw)
        assert F.softplus(gate.a) >= 0
        d = gate(torch.ones_like(u), f) - 1
        assert (d[:, k == ADD] >= 0).all() and (d[:, k != ADD] <= 0).all()
    gate.a.data.fill_(-100.0)  # strength 0: the gate passes u through
    assert torch.allclose(gate(u, f), u)


def test_model_with_strength_one_matches_the_base():
    base, one = build(SMALL), build([*SMALL, "++model.fb_alpha=1.0", "++model.lat_alpha=1.0"])
    assert one.load_state_dict(base.state_dict(), strict=False).unexpected_keys == []
    x = images()
    with torch.no_grad():
        for mode in (True, False):
            assert torch.allclose(base.train(mode)(x), one.train(mode)(x), atol=1e-5)


def test_strengths_are_scoped_and_start_small():
    fb_only = build([*SMALL, "++model.fb_alpha=0.1"])
    assert list(fb_only.gate_strengths()) == ["fb"]
    assert fb_only.gate_strengths()["fb"] == pytest.approx([0.1, 0.1])
    assert all(g.a is None for g in fb_only.lat_gate)
    both = build([*SMALL, *ALPHA])
    got = both.gate_strengths()
    assert got["lat"] == pytest.approx([0.1] * 3) and got["fb"] == pytest.approx([0.1] * 2)
    # Masks and inhibitory shares are those of the base.
    base = build(SMALL)
    assert both.realization["fb_mask_counts"] == base.realization["fb_mask_counts"]
    assert all(torch.equal(a.kinds, b.kinds) for a, b in zip(both.fb_gate, base.fb_gate))


def test_feedback_strength_zero_equals_feedback_off():
    model = build([*SMALL, "++model.fb_alpha=0.1"]).eval()
    x = images()
    with torch.no_grad():
        on = model(x)
        model.fb_off = True
        off = model(x)
        model.fb_off = False
        for g in model.fb_gate:
            g.a.fill_(-100.0)
        zero = model(x)
    assert not torch.allclose(on, off) and torch.allclose(zero, off, atol=1e-5)


def step_one_readout(model, x):
    """Classifier head on h_3(1), read from the first step's stage-3 BatchNorm."""
    seen = []
    hook = model.bn[2][0].register_forward_hook(lambda m, i, o: seen.append(o))
    out = model(x)
    hook.remove()
    return out, model.head(F.relu(seen[0]))


def test_carry_keeps_the_state_when_the_correction_is_zero():
    model = build([*SMALL, "++model.carry=true"])
    x = images()
    for mode in (True, False):
        with torch.no_grad():
            out, first = step_one_readout(model.train(mode), x)
        assert torch.equal(out, first)  # corrections start at zero: step 2 returns h(1)
    for bns in model.bn:  # a non-zero correction changes the state
        torch.nn.init.ones_(bns[1].weight)
    with torch.no_grad():
        out, first = step_one_readout(model, x)
    assert not torch.allclose(out, first)


def test_carry_needs_lateral_now():
    with pytest.raises(AssertionError):
        build(["++model.carry=true", "++model.rho=0"])


@pytest.mark.parametrize("name", ["fb_alpha", "fb_lat_alpha", "carry", "carry_nofb"])
def test_gradients_shapes_and_eval_mode(name):
    over = [o for o in MATCHED[name] if "base_width" not in o] + ["++model.base_width=16"]
    model = build(over)
    x = images(32)
    if model.carry:
        # With every correction at zero only stage 3's BatchNorm weight has a gradient (the
        # lower stages act through it); the corrections open from the top down.
        model(x).logsumexp(1).sum().backward()
        assert model.bn[2][1].weight.grad.abs().sum() > 0
        model.zero_grad()
        for bns in model.bn:
            torch.nn.init.ones_(bns[1].weight)
    out = model(x)
    assert out.shape == (32, 100)
    out.logsumexp(1).sum().backward()
    blocks = [model.ff, model.lat] + ([model.fb] if model.feedback else [])
    for group in blocks:  # weights shared across steps all receive gradient
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in group.parameters())
    for gates in (model.lat_gate, model.fb_gate or []):
        assert all(g.a.grad.abs().sum() > 0 for g in gates if g.a is not None)
    if model.carry:
        assert all(bns[1].weight.grad.abs().sum() > 0 for bns in model.bn)
    # Per-step statistics: eval mode reproduces training mode on the same batch.
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = 1.0
    with torch.no_grad():
        train_out, eval_out = model.train()(x), model.eval()(x)
    assert torch.allclose(train_out, eval_out, atol=2e-2), (train_out - eval_out).abs().max()


def test_cached_stage_one_lateral_gives_identical_outputs():
    base, cached = build(SMALL), build([*SMALL, "++model.cache_lat1=true"])
    cached.load_state_dict(base.state_dict())
    x = images()
    with torch.no_grad():
        assert torch.equal(base.train()(x), cached.train()(x))  # also updates the statistics
        assert torch.equal(base.eval()(x), cached.eval()(x))
    with pytest.raises(AssertionError):
        build(["++model.cache_lat1=true"])


def test_no_feedback_control_has_no_feedback_parts():
    model = build(MATCHED["carry_nofb"])
    assert len(model.fb) == 0 and model.fb_gate is None
    split = model.kind_split()
    assert split[2] == 0 and abs(split[0] - 0.45 / 0.88) <= 0.01
    lat = build(MATCHED["carry"]).realization["lat_mask_counts"]
    assert [sum(c.values()) for c in lat] == [56, 112, 224]


def test_every_trained_variant_is_within_two_percent_of_a_ff_flops():
    ff_cfg = to_run_cfg(compose("A-ff", 0))
    ff = measure(lambda: build_model(ff_cfg), input_shape(ff_cfg))["flops"]
    for name, over in MATCHED.items():
        cfg = to_run_cfg(compose("A-fly", 0, over))
        got = measure(lambda cfg=cfg: build_model(cfg), input_shape(cfg))["flops"]
        assert abs(got / ff - 1) <= 0.02, (name, got / ff - 1)


def test_loop_records_gate_strengths(fake_data, tmp_path):
    ov = [
        *SMALL,
        *ALPHA,
        "train.epochs.cifar100=2",
        "train.batch_size=32",
        "train.warmup_epochs=1",
        "++train.lr.cifar100=0.05",
        "wandb.mode=disabled",
    ]
    cfg = to_run_cfg(compose("A-fly", 0, ov))
    p = RunPaths("x", "dev", tmp_path / "dev" / "x.json", tmp_path / "ckpt" / "x")
    rec = loop.train(cfg, p, ["arm=A-fly", "seed=0", *ov], device="cpu")
    alphas = rec["train"]["gate_alpha"]
    assert len(alphas) == 3  # initialization, then one entry per epoch
    assert alphas[0]["lat"] == pytest.approx([0.1] * 3)
    assert alphas[0]["fb"] == pytest.approx([0.1] * 2)
    assert alphas[-1] != alphas[0] and all(v >= 0 for k in alphas[-1] for v in alphas[-1][k])
