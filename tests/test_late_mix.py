"""Option `mix_stage` of BandTowers (docs/decisions.md, 20 Nov, late mixing)."""

import pytest
import torch

from flyprior.budget.count import measure
from flyprior.models.backbone import stage_widths
from flyprior.models.principle_c import GROUP_NAMES
from flyprior.models.registry import build_model, input_shape
from flyprior.util.config import compose, config_hash, to_run_cfg

L1 = ["++model.mix_stage=3", "++model.width_ratio=1.975"]


def cfg(*extra, arm="C-fly", seed=0):
    return to_run_cfg(compose(arm, seed, list(extra)))


def build(*extra, arm="C-fly", seed=0):
    torch.manual_seed(0)
    return build_model(cfg(*extra, arm=arm, seed=seed))


def first_conv(module):
    return next(m for m in module.modules() if isinstance(m, torch.nn.Conv2d))


def images(n=4, side=32):
    return torch.randn(n, 13, side, side, generator=torch.Generator().manual_seed(1))


def same_state(a, b):
    return list(a.state_dict()) == list(b.state_dict()) and all(
        torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items()
    )


# (i) off is the unchanged model (the comparison with the previous commit is in the decision log)


@pytest.mark.parametrize("arm", ["C-fly", "C-null"])
@pytest.mark.parametrize("seed", [0, 3])
def test_explicit_default_is_the_baseline_and_the_option_changes_the_hash(arm, seed):
    a, b = build(arm=arm, seed=seed), build("++model.mix_stage=2", arm=arm, seed=seed)
    assert same_state(a, b)
    a.eval(), b.eval()
    assert torch.equal(a(images()), b(images()))
    assert config_hash(cfg(*L1, arm=arm)) != config_hash(cfg(arm=arm))


def test_a_bad_stage_is_refused():
    with pytest.raises(AssertionError):
        build("++model.mix_stage=4")


# (ii) no leakage before the routing: perturbing group k changes only tower k


@pytest.mark.parametrize("extra", [[], L1])
@pytest.mark.parametrize("arm", ["C-fly", "C-null"])
def test_before_the_routing_only_the_own_tower_sees_a_group(extra, arm):
    model = build(*extra, arm=arm).eval()
    x = images()
    with torch.no_grad():
        ref = model.pre_mix(x)
        for k, idx in enumerate(model.band_idx):
            xp = x.clone()
            xp[:, idx] += 1.0
            out = model.pre_mix(xp)
            assert len(out) == 5
            for j in range(5):
                assert torch.equal(out[j], ref[j]) == (j != k), (arm, extra, k, j)


# (iii) shapes and routing at stage 3


@pytest.mark.parametrize("arm", ["C-fly", "C-null"])
def test_same_routing_matrix_and_the_pairs_enter_the_transition(arm):
    base, late = build(arm=arm), build(*L1, arm=arm)
    assert late.realization == base.realization and late.rows == base.rows
    w1, w2, w3 = stage_widths(20, 1.975)
    assert len(late.stage2) == 5 and len(late.transition) == 5
    for blk in late.stage2:  # every stage-2 block reads one tower only
        assert first_conv(blk).in_channels == w1
    for r, t in zip(late.rows, late.transition):  # the pairs are concatenated on entering stage 3
        assert first_conv(t).in_channels == len(r) * w2 and first_conv(t).out_channels == w3
    feats = late.eval().features(images())
    assert len(feats) == 5 and all(f.shape == (4, w3) for f in feats)
    assert late(images()).shape == (4, 10)


def test_pure_rows_pass_through_and_the_mixed_rows_are_pairs():
    model = build(*L1).eval()
    assert model.rows[:2] == [[GROUP_NAMES.index("visible")], [GROUP_NAMES.index("coastal_atmos")]]
    assert all(len(r) == 2 for r in model.rows[2:])
    x = images()
    with torch.no_grad():
        ref = model.features(x)
        xp = x.clone()
        xp[:, model.band_idx[GROUP_NAMES.index("nir")]] += 1.0  # a mixed group
        out = model.features(xp)
    assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])  # pure rows unchanged
    assert not torch.equal(out[2], ref[2]) or not torch.equal(out[3], ref[3])


def test_late_mix_trains():
    model = build(*L1).train()
    model(images()).logsumexp(1).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


# (iv) budget


@pytest.mark.parametrize("arm", ["C-fly", "C-null"])
def test_budget_within_three_percent_of_c_fly(arm):
    ref = measure(lambda: build_model(cfg()), input_shape(cfg()))
    m = measure(lambda: build_model(cfg(*L1, arm=arm)), input_shape(cfg()))
    assert abs(m["params"] / ref["params"] - 1) < 0.03
    assert abs(m["flops"] / ref["flops"] - 1) < 0.03
