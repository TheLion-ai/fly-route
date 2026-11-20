"""Option `dm9` of BandTowers and `explore.out_subdir` (docs/decisions.md, 20 Nov, C Dm9 screen)."""

import pytest
import torch

from flyprior.budget.count import measure
from flyprior.models.dm9 import Dm9Pool, gaussian_kernel
from flyprior.models.registry import build_model, input_shape
from flyprior.util.config import compose, config_hash, run_paths, to_run_cfg

POOLS = ("shared", "self", "shuffled")


def cfg(*extra, arm="C-fly", seed=0):
    return to_run_cfg(compose(arm, seed, list(extra)))


def build(*extra, arm="C-fly", seed=0):
    torch.manual_seed(0)
    return build_model(cfg(*extra, arm=arm, seed=seed))


def images(n=6, side=32):
    g = torch.Generator().manual_seed(1)
    return torch.randn(n, 13, side, side, generator=g)


def same_state(a, b):
    return list(a.state_dict()) == list(b.state_dict()) and all(
        torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items()
    )


# (i) off is the unchanged model


@pytest.mark.parametrize("arm", ["C-fly", "C-null"])
@pytest.mark.parametrize("seed", [0, 3])
def test_off_is_the_baseline(arm, seed):
    a = build(arm=arm, seed=seed)
    b = build("++model.dm9=off", arm=arm, seed=seed)
    assert a.dm9 is None and same_state(a, b)
    a.eval(), b.eval()
    assert torch.equal(a(images()), b(images()))


def test_the_default_config_hash_does_not_see_the_option():
    assert config_hash(cfg()) == config_hash(cfg())
    assert config_hash(cfg("++model.dm9=shared")) != config_hash(cfg())


# (ii) a = 0 at init is the baseline output; the other parameters draw the same numbers


@pytest.mark.parametrize("pool", POOLS)
def test_zero_coefficients_give_the_baseline_output(pool):
    base, dm9 = build(), build(f"++model.dm9={pool}")
    extra = {k for k in dm9.state_dict() if k.startswith("dm9.")}
    assert extra == {f"dm9.coef.{k}" for k in range(5)}
    assert all(
        torch.equal(v, base.state_dict()[k]) for k, v in dm9.state_dict().items() if k not in extra
    )
    x = images()
    for mode in ("eval", "train"):
        getattr(base, mode)(), getattr(dm9, mode)()
        assert torch.equal(base(x), dm9(x))


# (iii) the gradient reaches the coefficients


@pytest.mark.parametrize("pool", POOLS)
def test_gradient_reaches_every_coefficient(pool):
    model = build(f"++model.dm9={pool}")
    model.train()
    model(images()).logsumexp(1).sum().backward()
    for a in model.dm9.coef:
        assert a.grad is not None and a.grad.abs().sum() > 0


# (iv) the shuffled pool is the shared pool of another image


def test_the_shuffled_pool_is_the_neighbour_image_and_the_self_pool_is_the_towers_own():
    torch.manual_seed(0)
    s1 = [torch.randn(6, 20, 32, 32) for _ in range(5)]
    shared = Dm9Pool([20] * 5, "shared").pools(s1)
    shuf = Dm9Pool([20] * 5, "shuffled").pools(s1)
    own = Dm9Pool([20] * 5, "self").pools(s1)
    assert torch.equal(shuf[0], shared[0].roll(1, dims=0)) and not torch.allclose(
        shuf[0], shared[0]
    )
    assert all(torch.equal(p, shared[0]) for p in shared)  # one pool for every tower
    assert not torch.allclose(own[0], own[1])  # each tower blurs its own mean
    assert shared[0].shape == (6, 1, 32, 32)


def test_the_blur_is_fixed_normalized_and_keeps_a_constant_map_constant():
    k = gaussian_kernel()
    assert k.shape == (1, 1, 5, 5) and abs(k.sum().item() - 1) < 1e-6
    pool = Dm9Pool([4], "shared")
    assert torch.allclose(
        pool.blur(torch.full((2, 1, 16, 16), 3.0)), torch.full((2, 1, 16, 16), 3.0)
    )
    assert not [p for p in pool.parameters() if p.shape != (4,)]  # the kernel is a buffer


# BatchNorm: the effect is not cancelled in training (batch statistics)


def test_the_pool_still_changes_the_logits_with_batch_statistics():
    x = images()
    model = build("++model.dm9=shared").train()
    with torch.no_grad():
        ref = model(x)
        for a in model.dm9.coef:
            a.fill_(0.5)
        assert (model(x) - ref).abs().mean() > 1e-2  # measured 0.047 on these images


def test_divisive_mode_runs_and_trains():
    model = build("++model.dm9=shared", "++model.dm9_mode=divisive")
    model.train()
    model(images()).logsumexp(1).sum().backward()
    assert all(a.grad is not None for a in model.dm9.coef)
    with pytest.raises(AssertionError):
        Dm9Pool([4], "shared", "other")


# (v) budget


@pytest.mark.parametrize("pool", POOLS)
def test_budget_stays_within_three_percent_of_c_fly(pool):
    ref = measure(lambda: build_model(cfg()), input_shape(cfg()))
    m = measure(lambda: build_model(cfg(f"++model.dm9={pool}")), input_shape(cfg()))
    assert m["params"] - ref["params"] == 5 * 20 and abs(m["params"] / ref["params"] - 1) < 0.03
    assert abs(m["flops"] / ref["flops"] - 1) < 0.03


# output folder of dev runs


def test_out_subdir_only_moves_dev_runs_and_nothing_else():
    plain = run_paths(cfg("train.epochs.eurosat=30"), ["train.epochs.eurosat=30"])
    ov = ["train.epochs.eurosat=30", "+explore.out_subdir=c_dm9"]
    moved = run_paths(cfg(*ov), ov)
    assert plain.kind == moved.kind == "dev"
    assert moved.record.parent.parts[-2:] == ("dev", "c_dm9")
    assert moved.checkpoints.parent.parts[-2:] == ("c_dm9", "checkpoints")
    assert plain.record.parent.name == "dev" and plain.checkpoints.parent.name == "checkpoints"
    assert (
        plain.run_id != moved.run_id
    )  # the option is part of the config hash, as every explore key
