"""Unit tests for FlyPrior v3 architectures, budget parity, and XAI neurophysiology probes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flyprior.models.v3.principle_a import FlyLatticeA
from flyprior.models.v3.registry import (
    BIGEARTHNET_BANDS,
    EUROSAT_BANDS,
    V3_ARMS,
    build_v3_model,
)
from flyprior.probes.neurophys import (
    band_group_synergy,
    effective_rank,
    erf_radius,
    run_all_probes,
)
from flyprior.probes.stimuli import mazurek_indices


def test_fly_lattice_a_zero_init_and_t1_ff_equivalence():
    m_fly = build_v3_model("A-fly", in_ch=3, num_classes=10, seed=0)
    m_ff = build_v3_model(
        "A-ff-params", in_ch=3, num_classes=10, seed=0, base_width=m_fly.widths[0]
    )
    assert isinstance(m_fly, FlyLatticeA)
    assert isinstance(m_ff, FlyLatticeA)
    assert m_fly.widths == [48, 96, 192, 192]

    # Copy shared FF backbone weights
    m_ff.E.load_state_dict(m_fly.E.state_dict())
    m_ff.L_ff.load_state_dict(m_fly.L_ff.state_dict(), strict=False)
    m_ff.D.load_state_dict(m_fly.D.state_dict())
    m_ff.head.load_state_dict(m_fly.head.state_dict())

    m_fly.eval()
    m_ff.eval()
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        out_t1 = m_fly.forward_all_steps(x, steps=1)[0]
        out_ff = m_ff(x)
        out_eval = m_fly(x)
        out_all_last = m_fly.forward_all_steps(x)[-1]
    assert torch.allclose(out_t1, out_ff, atol=1e-5)
    assert torch.allclose(out_eval, out_all_last, atol=1e-5)


def test_fly_lattice_a_sequential_and_anytime():
    m = build_v3_model("A-fly", in_ch=3, num_classes=10, seed=1)
    m.train()
    x_static = torch.randn(3, 3, 32, 32)
    out_any = m(x_static)
    assert out_any.dim() == 3 and 1 <= out_any.shape[0] <= 4 and out_any.shape[1:] == (3, 10)

    x_seq = torch.randn(2, 6, 3, 32, 32)  # generalization to T=6
    m.eval()
    out_seq = m.forward_all_steps(x_seq)
    assert out_seq.shape == (6, 2, 10)

    m_a2_ff = build_v3_model("A-ff-flops", in_ch=3, num_classes=10, seed=0, regime="A2")
    assert isinstance(m_a2_ff, FlyLatticeA)
    assert m_a2_ff.widths[0] == 48


def test_all_v3_arms_forward():
    x_a = torch.randn(2, 3, 32, 32)
    for arm in V3_ARMS["A"]:
        m = build_v3_model(arm, in_ch=3, num_classes=10, seed=0)
        m.eval()
        assert m(x_a).shape == (2, 10)

    x_b = torch.randn(2, 3, 64, 64)
    for arm in V3_ARMS["B"]:
        cls_m = build_v3_model(arm, in_ch=3, num_classes=20, seed=0, segmentation=False)
        seg_m = build_v3_model(arm, in_ch=3, num_classes=19, seed=0, segmentation=True)
        cls_m.eval()
        seg_m.eval()
        assert cls_m(x_b).shape == (2, 20)
        assert seg_m(x_b).shape == (2, 19, 64, 64)

    x_c13 = torch.randn(2, 13, 64, 64)
    x_c12 = torch.randn(2, 12, 64, 64)
    for arm in V3_ARMS["C"]:
        m13 = build_v3_model(arm, in_ch=13, num_classes=10, seed=0, bands=EUROSAT_BANDS)
        m12 = build_v3_model(arm, in_ch=12, num_classes=19, seed=0, bands=BIGEARTHNET_BANDS)
        m13.eval()
        m12.eval()
        assert m13(x_c13).shape == (2, 10)
        assert m12(x_c12).shape == (2, 19)


def test_b_flex_gate_controls_share_initial_network_and_can_learn():
    arms = ("B-fly", "B-flex-global", "B-flex-spatial")
    models = []
    with torch.random.fork_rng(devices=[]):
        for arm in arms:
            torch.manual_seed(3)
            models.append(build_v3_model(arm, in_ch=3, num_classes=5, segmentation=True).eval())
    x = torch.randn(2, 3, 16, 24)
    with torch.no_grad():
        expected = models[0](x)
        for model in models[1:]:
            torch.testing.assert_close(model(x), expected, atol=0, rtol=0)

    for model in models[1:]:
        model(x).square().mean().backward()
        gates = [p for name, p in model.named_parameters() if name.endswith(".gate.weight")]
        assert len(gates) == 4
        assert all(gate.grad is not None and gate.grad.abs().sum() > 0 for gate in gates)

    with torch.no_grad():
        spatial, global_ = models[2], models[1]
        for name, parameter in global_.named_parameters():
            if name.endswith(".gate.weight"):
                parameter.fill_(1)
        spatial.load_state_dict(global_.state_dict())
        assert not torch.allclose(spatial(x), global_(x))


def test_xai_probes_suite_a_b_c():
    # Mazurek index sanity
    r_dir = torch.zeros(24)
    r_dir[0] = 10.0
    dsi, osi, pref = mazurek_indices(r_dir.numpy())
    assert dsi > 0.99 and osi > 0.99 and abs(pref) < 1e-3

    # Effective rank (centered I_8 has rank 7)
    eye = torch.eye(8)
    re, rs = effective_rank(eye)
    assert abs(re - 7.0) < 1e-3 and abs(rs - 7.0) < 1e-3

    # Run full probes on A-fly, B-fly, C-fly
    m_a = build_v3_model("A-fly", in_ch=3, num_classes=10, seed=0, base_width=16)
    init_a = build_v3_model("A-fly", in_ch=3, num_classes=10, seed=0, base_width=16)
    df_a, xai_a = run_all_probes(m_a, init_a, torch.randn(4, 3, 32, 32), principle="A")
    assert "DSI" in df_a.columns and "erf_t4" in df_a.columns
    assert "erf_inh_ablated" in xai_a and xai_a["erf_trained"].shape == (4, 33, 33)
    assert erf_radius(xai_a["erf_trained"][0]) > 0.0

    m_b = build_v3_model("B-fly", in_ch=3, num_classes=10, seed=0, base_width=8)
    init_b = build_v3_model("B-fly", in_ch=3, num_classes=10, seed=0, base_width=8)
    df_b, xai_b = run_all_probes(m_b, init_b, torch.randn(4, 3, 64, 64), principle="B")
    assert "size_tuning_groups" in xai_b and (df_b["size_pref"] > 0).all()

    m_c = build_v3_model("C-fly", in_ch=13, num_classes=10, seed=0, base_width=8)
    init_c = build_v3_model("C-fly", in_ch=13, num_classes=10, seed=0, base_width=8)
    df_c, xai_c = run_all_probes(
        m_c, init_c, torch.randn(4, 13, 64, 64), principle="C", bands=EUROSAT_BANDS
    )
    assert xai_c["synergy_5x5"].shape == (5, 5)
    assert float(xai_c["max_flow"][0]) > 0.0
    assert (df_c["eff_ch_ig"] >= 1.0).all()


def test_band_group_synergy_is_zero_without_interaction():
    class Additive(torch.nn.Module):
        def __init__(self, product=0.0):
            super().__init__()
            self.product = product

        def forward(self, x):
            g = torch.stack([x[:, b].pow(2).mean(dim=(1, 2, 3)) for b in EUROSAT_BANDS.values()])
            return (1.3 + g.sum(dim=0) + self.product * g[0] * g[1])[:, None]

    x = torch.randn(4, 13, 8, 8)
    s, zero = band_group_synergy(Additive(), x, EUROSAT_BANDS)
    assert zero == pytest.approx(1.3)
    assert np.allclose(s, 0.0, atol=1e-5)

    s, _ = band_group_synergy(Additive(product=2.0), x, EUROSAT_BANDS)
    assert s[0, 1] == s[1, 0] > 0.5
    s[0, 1] = s[1, 0] = 0.0
    assert np.allclose(s, 0.0, atol=1e-5)


def test_v3_modulator_wd_and_a2_ff_frame_avg():
    from flyprior.eval.v3_metrics import eval_classification_v3
    from flyprior.train.v3_trainer import V3TrainConfig, _make_optimizer

    m_a = build_v3_model("A-fly", in_ch=3, num_classes=10, seed=0, base_width=16)
    cfg = V3TrainConfig(
        grid="t", arm="A-fly", seed=100, principle="A", regime="A1", dataset="cifar100"
    )
    opt = _make_optimizer(m_a, cfg)
    no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
    assert id(m_a.lat_mods[0].proj.weight) in no_decay_ids
    assert id(m_a.fb_mods[0].proj.weight) in no_decay_ids
    assert id(m_a.lat_cells[0].dw.weight) in no_decay_ids
    assert id(m_a.lat_cells[0].pw.weight) in no_decay_ids
    assert id(m_a.lat_cells[0].gate.weight) in no_decay_ids
    assert id(m_a.fb_cells[0].proj.weight) in no_decay_ids

    m_c = build_v3_model("C-fly", in_ch=13, num_classes=10, seed=0, base_width=12)
    opt_c = _make_optimizer(m_c, cfg)
    no_decay_c = {id(p) for p in opt_c.param_groups[1]["params"]}
    assert id(m_c.opponency[0].gamma) in no_decay_c
    assert id(m_c.alpha_msg[0]) in no_decay_c

    m_free = build_v3_model("A-free", in_ch=3, num_classes=10, seed=0, base_width=16)
    with torch.no_grad():
        m_free.fb_mods[0].proj.weight[:4].fill_(-0.2)
        m_free.fb_mods[0].proj.weight[4:].fill_(0.2)
    tel = m_free.mech_telemetry()
    assert 0.0 < tel["mech/free_fb_inh_frac"] < 1.0

    m_ff = build_v3_model("A-ff-flops", in_ch=3, num_classes=10, seed=0, base_width=16)
    x_seq = torch.randn(4, 4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))
    mean = torch.zeros(1, 3, 1, 1)
    std = torch.ones(1, 3, 1, 1)
    metrics, _ = eval_classification_v3(
        m_ff, x_seq, y, mean=mean, std=std, batch_size=2, steps=4, sequential=True
    )
    assert "acc_t4" in metrics and "delta_t" in metrics


def test_switchboard_c_pure_route_isolation_and_no_visible_leak():
    from flyprior.models.v3.principle_c import SwitchboardC

    m_fly = build_v3_model("C-fly", in_ch=13, num_classes=10, seed=0, bands=EUROSAT_BANDS)
    assert isinstance(m_fly, SwitchboardC)
    assert m_fly.realization["branch_group"] == "visible"
    assert m_fly.realization["pure_sensor"] == "coastal_atmos"
    assert m_fly.realization["share_branch"] is False
    assert set(map(tuple, m_fly.realization["mixed_pairs"])) == {
        ("red_edge", "nir"),
        ("red_edge", "swir"),
        ("nir", "swir"),
    }

    # Perturbing visible or coastal_atmos must NOT change any of the 3 mixed tower features
    m_fly.eval()
    x0 = torch.randn(2, 13, 64, 64)
    x_vis = x0.clone()
    x_vis[:, EUROSAT_BANDS["visible"]] += 5.0
    x_coast = x0.clone()
    x_coast[:, EUROSAT_BANDS["coastal_atmos"]] -= 4.0
    with torch.no_grad():
        f0 = m_fly.features(x0)
        f_vis = m_fly.features(x_vis)
        f_coast = m_fly.features(x_coast)

    # Routes: [0: coastal_atmos, 1: vis_lowpass, 2: vis_contrast, 3..5: mixed land pairs]
    assert torch.equal(f0[0], f_vis[0])
    for idx in (3, 4, 5):
        assert torch.equal(f0[idx], f_vis[idx])
        assert torch.equal(f0[idx], f_coast[idx])
    assert torch.equal(f0[1], f_coast[1]) and torch.equal(f0[2], f_coast[2])

    # C-null must reject both orderings of {"visible", "coastal_atmos"} across seeds
    for s in range(25):
        m_null = build_v3_model("C-null", in_ch=13, num_classes=10, seed=s, bands=EUROSAT_BANDS)
        pair = {m_null.realization["branch_group"], m_null.realization["pure_sensor"]}
        assert pair != {"visible", "coastal_atmos"}
