"""Options of the third round of Principle C (docs/decisions.md, 17 Nov); all off by default."""

import json

import pytest
import torch

from flyprior.models.principle_c import GROUP_NAMES
from flyprior.models.principle_c2 import contrast, lowpass
from flyprior.models.registry import build_model
from flyprior.train.loop import drop_one_group
from flyprior.util.config import CONFIG_DIR, compose, config_hash, to_run_cfg

C2 = ["++model.type=branch_towers", "++model.branch=visible", "++model.width_ratio=1.9"]


def build(*extra, arm="C-fly"):
    return build_model(to_run_cfg(compose(arm, 0, [*(C2 if arm == "C-fly" else []), *extra])))


def reads(model, k):
    x = torch.randn(2, 13, 16, 16, requires_grad=True)
    model.features(x)[k].sum().backward()
    g = x.grad.abs().sum(dim=(0, 2, 3))
    return {GROUP_NAMES[i] for i, idx in enumerate(model.band_idx) if (g[idx] > 0).any()}


@pytest.mark.parametrize("mix_into", [[0], [1], [2], [0, 2], []])
def test_shared_branch_reaches_only_the_allowed_towers(mix_into):
    model = build(f"++model.mix_into={mix_into}".replace(" ", ""))
    model.eval()
    model.cut = {"bottleneck"}  # otherwise every mixed tower reads the others through it
    towers = model.realization["towers"]
    assert towers[:3] == [["coastal_atmos"], ["visible"], ["visible"]]
    for k in range(3):
        assert ("visible" in towers[3 + k]) == (k in mix_into)
        assert reads(model, 3 + k) == set(towers[3 + k])
    assert reads(model, 1) == reads(model, 2) == {"visible"}


def test_cut_mix_removes_visible_from_the_mixed_towers():
    model = build()
    model.eval()
    model.cut = {"mix"}
    assert all("visible" not in reads(model, k) for k in (3, 4, 5))


@pytest.mark.parametrize(
    "extra",
    [
        ["++model.mix_gain=true"],
        ["++model.mix_into=[1]", "++model.mix_gain=true"],
        ["++model.branch_ops=[lowpass,contrast,identity]"],
        ["++model.recv_gate=true"],
        ["++model.msg_norm=true"],
        ["++model.stage3_blocks=2", "++model.msg_decay=0.5"],
        ["++model.stage3_blocks=2", "++model.msg_decay=learned"],
    ],
)
def test_options_train_and_every_parameter_gets_a_gradient(extra):
    model = build(*extra)
    model.train()
    out = model(torch.randn(4, 13, 16, 16))
    assert out.shape == (4, 10)
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_learned_strengths_start_at_the_base_model():
    torch.manual_seed(0)
    base = build()
    torch.manual_seed(0)
    gain = build("++model.mix_gain=true")
    x = torch.randn(2, 13, 16, 16)
    base.eval(), gain.eval()
    assert torch.allclose(base(x), gain(x), atol=1e-5)
    assert gain.gate_values()["mix_gain"] == pytest.approx([1.0] * 3, abs=1e-3)


def test_reception_gates_start_open_and_can_be_forced_open():
    model = build("++model.recv_gate=true")
    model.eval()
    model.trace = {}
    x = torch.randn(2, 13, 16, 16)
    gated = model(x)
    assert torch.tensor(model.trace["recv_gate"]).flatten().tolist() == pytest.approx(
        [torch.sigmoid(torch.tensor(2.0)).item()] * 12
    )
    model.cut = {"recv"}
    assert not torch.equal(gated, model(x))


def test_branch_operators():
    x = torch.rand(2, 3, 16, 16) + 0.5
    assert torch.allclose(lowpass(torch.full_like(x, 2.0)), torch.full_like(x, 2.0))
    # Local contrast ignores an added level and, for signals well above its floor, a gain.
    assert torch.allclose(contrast(x + 3.0), contrast(x), atol=1e-4)
    assert torch.allclose(contrast(1e3 * x), contrast(1e4 * x), atol=1e-2)


@pytest.mark.parametrize("arm", ["C-fly", "C-dense-late", "C-null"])
def test_tower_classifiers_exist_only_in_training(arm):
    extra = ["++model.aux_weight=0.3"]
    model = build(*extra, arm=arm) if arm != "C-fly" else build(*extra)
    plain = build(arm=arm) if arm != "C-fly" else build()
    x = torch.randn(2, 13, 16, 16)
    model.train()
    out, aux = model(x)
    assert out.shape == (2, 10) and aux.shape == (len(model.aux), 2, 10)
    model.eval()
    assert model(x).shape == (2, 10)
    n = sum(p.numel() for p in model.aux.parameters())
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert count(model) - n == count(plain)


def test_group_dropout_zeroes_one_whole_group_of_some_images():
    groups = [[1, 2, 3], [4, 5, 6], [7, 12], [10, 11], [0, 8, 9]]
    x = torch.rand(400, 13, 4, 4) + 1.0
    out = drop_one_group(x, 0.5, groups, torch.Generator().manual_seed(0))
    zero = (out == 0).all(dim=(2, 3))  # (images, bands)
    per_image = [{tuple(g) for g in groups if zero[i, g].all()} for i in range(400)]
    assert all(
        len(s) <= 1 and zero[i].sum() == sum(len(g) for g in s) for i, s in enumerate(per_image)
    )
    assert 150 < sum(len(s) for s in per_image) < 250
    assert torch.equal(out[~zero.any(1)], x[~zero.any(1)])
    assert torch.equal(drop_one_group(x, 0.0, groups, torch.Generator().manual_seed(0)), x)


def test_frozen_hashes_do_not_see_the_explore_key():
    lock = json.loads((CONFIG_DIR / "frozen.lock").read_text())["arms"]
    for arm in ("C-fly", "C-dense-late", "A-fly"):
        assert config_hash(to_run_cfg(compose(arm, 0))) == lock[arm]
    a = config_hash(to_run_cfg(compose("C-fly", 0, ["+explore.group_drop=0.25"])))
    assert a != lock["C-fly"]
