"""Fast CPU tests for FlexRecurrentA (Principle A v4) and its registry, trainer and probe hooks."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flyprior.budget.count import measure
from flyprior.data.datasets import Split
from flyprior.eval.v3_metrics import eval_classification_v3
from flyprior.models.v3 import FlexRecurrentA
from flyprior.models.v3.principle_a_flex import LearnableEIModulator
from flyprior.models.v3.registry import A_FLEX_ARMS, V3_ARMS, build_v3_model
from flyprior.probes.neurophys import run_all_probes, signed_erf_2d
from flyprior.train.tracker import load_history, load_xai_probes
from flyprior.train.v3_trainer import (
    V3TrainConfig,
    _compute_loss,
    _make_optimizer,
    train_v3_run,
)

RECURRENT_ARMS = [a for a in A_FLEX_ARMS if "-ff-" not in a]
FF_ARMS = [a for a in A_FLEX_ARMS if "-ff-" in a]


def _randomize(model: torch.nn.Module, seed: int = 0, scale: float = 0.3) -> None:
    """Give the zero-initialized Lat/FB/modulator weights non-trivial values."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("modulators", "lat_cells", "fb_cells", "carries")):
                p.copy_(scale * torch.randn(p.shape, generator=g))


def _small(arm: str = "A-flex-T2", **kw) -> FlexRecurrentA:
    m = build_v3_model(arm, in_ch=3, num_classes=10, seed=0, base_width=8, **kw)
    assert isinstance(m, FlexRecurrentA)
    return m


# Registry, shapes and budgets


def test_v3_arms_untouched_and_flex_arms_separate():
    assert V3_ARMS["A"] == [
        "A-fly",
        "A-ff-flops",
        "A-ff-params",
        "A-stateless-mod",
        "A-null-sign",
        "A-free",
    ]
    assert set(V3_ARMS) == {"A", "B", "C"}
    assert len(A_FLEX_ARMS) == 10 and not set(A_FLEX_ARMS) & set(V3_ARMS["A"])


@pytest.mark.parametrize("regime", ["A1", "A2"])
def test_flex_arms_build_and_output_shapes(regime):
    x = torch.randn(2, 3, 32, 32)
    x_seq = torch.randn(2, 4, 3, 32, 32)
    for arm in A_FLEX_ARMS:
        m = build_v3_model(arm, in_ch=3, num_classes=100, seed=0, regime=regime)
        assert isinstance(m, FlexRecurrentA), arm
        m.eval()
        with torch.no_grad():
            assert m(x).shape == (2, 100), arm
            assert m.forward_all_steps(x).shape == (m.timesteps, 2, 100), arm
            if m.recurrent:
                assert m.forward_all_steps(x_seq).shape == (4, 2, 100), arm
        m.train()
        assert m(x).shape == (m.timesteps, 2, 100), arm


def test_flex_arm_settings_and_overrides():
    t2 = build_v3_model("A-flex-T2", seed=0)
    assert (t2.timesteps, t2.wiring, t2.ei_mode) == (2, "mid", "shunting_film")
    assert (t2.rec_drop_p, t2.zoneout_p) == (0.10, 0.05)
    assert build_v3_model("A-flex-T4", seed=0).timesteps == 4
    assert build_v3_model("A-flex-T4-gcarry", seed=0).readout_carry is not None
    assert build_v3_model("A-flex-T4", seed=0).readout_carry is None
    noreg = build_v3_model("A-flex-noreg", seed=0)
    assert (noreg.rec_drop_p, noreg.zoneout_p) == (0.0, 0.0)
    assert build_v3_model("A-flex-stateless", seed=0).stateless
    assert build_v3_model("A-flex-additive", seed=0).ei_mode == "additive"
    assert build_v3_model("A-flex-fly-fixed", seed=0).ei_mode == "fly_fixed"
    assert build_v3_model("A-flex-ff-wide", seed=0, regime="A1").widths[0] == 30
    assert build_v3_model("A-flex-ff-wide", seed=0, regime="A2").widths[0] == 24
    deep = build_v3_model("A-flex-ff-deep", seed=0)
    assert deep.L_extra is not None and not deep.recurrent
    # overrides and num_classes / in_ch pass through
    m = build_v3_model("A-flex-T2", in_ch=13, num_classes=7, seed=0, base_width=8, timesteps=3)
    assert m.widths[0] == 8 and m.timesteps == 3
    assert m.eval()(torch.randn(1, 13, 32, 32)).shape == (1, 7)


def test_flex_fly_fixed_structure_follows_seed():
    a = build_v3_model("A-flex-fly-fixed", seed=0, base_width=8)
    b = build_v3_model("A-flex-fly-fixed", seed=0, base_width=8)
    c = build_v3_model("A-flex-fly-fixed", seed=3, base_width=8)
    ka = a.modulators[0].fb_is_add
    assert torch.equal(ka, b.modulators[0].fb_is_add)
    assert not torch.equal(ka, c.modulators[0].fb_is_add)


def test_flex_budgets():
    shape = (1, 3, 32, 32)
    b = {a: measure(lambda a=a: build_v3_model(a, regime="A1"), shape) for a in A_FLEX_ARMS}
    t2 = b["A-flex-T2"]
    assert abs(t2["params"] - 417_000) / 417_000 < 0.01
    # Variants of the recurrent arm share its weights; noreg and T4 are the same network
    assert b["A-flex-T4"]["params"] == t2["params"] == b["A-flex-noreg"]["params"]
    assert b["A-flex-noreg"]["flops"] == t2["flops"]
    # Parameter-matched FF control
    assert abs(b["A-flex-ff-params"]["params"] / t2["params"] - 1) <= 0.03
    # FLOP-matched FF controls: deep is within 3%; wide (w=30, as in the pilots) is 9.5% below
    assert abs(b["A-flex-ff-deep"]["flops"] / t2["flops"] - 1) <= 0.03
    assert abs(b["A-flex-ff-wide"]["flops"] / t2["flops"] - 1) <= 0.10
    assert b["A-flex-ff-wide"]["flops"] < t2["flops"]


# Regularizers and readout carry


def test_rec_dropout_and_zoneout_only_in_training():
    m = _small()
    _randomize(m)
    x = torch.randn(4, 3, 32, 32)
    m.train()
    lat, fb = m._sample_rec_masks(4, x.device, x.dtype)
    assert lat[0].shape == (4, m.d_lat[0], 1, 1) and fb[1].shape == (4, m.d_fb[1], 1, 1)
    vals = torch.unique(lat[0])
    assert torch.allclose(vals[vals > 0], torch.tensor(1.0 / 0.9))
    torch.manual_seed(0)
    y1 = m(x)
    torch.manual_seed(1)
    y2 = m(x)
    assert not torch.allclose(y1, y2)
    m.eval()
    assert m._sample_rec_masks(4, x.device, x.dtype) == ([None, None], [None, None])
    with torch.no_grad():
        assert torch.equal(m(x), m(x))


def test_zoneout_one_freezes_state_and_tar_loss():
    m = _small(zoneout_p=1.0, rec_drop_p=0.0)
    _randomize(m)
    m.train()
    out = m(torch.randn(2, 3, 32, 32))
    # Zoneout with p=1 keeps h_{t-1}, so both steps give the same logits and TAR is zero
    assert torch.allclose(out[0], out[1])
    assert float(m.last_tar_loss.detach()) == 0.0


def test_last_tar_loss():
    m = _small()
    _randomize(m)
    m.train()
    m(torch.randn(2, 3, 32, 32))
    tar = m.last_tar_loss
    assert tar is not None and tar.dim() == 0 and tar.requires_grad and float(tar.detach()) > 0
    ff = _small("A-flex-ff-params")
    ff.train()
    ff(torch.randn(2, 3, 32, 32))
    assert ff.last_tar_loss is None


def test_global_readout_carry():
    m = _small("A-flex-T4-gcarry")
    assert m.readout_carry is not None
    assert _small("A-flex-T4-gcarry", stateless=True).readout_carry is None
    _randomize(m)
    with torch.no_grad():
        m.readout_carry.gate.weight.normal_(0, 0.3)
        out = m.eval().forward_all_steps(torch.randn(2, 3, 32, 32))
    assert out.shape == (4, 2, 10) and torch.isfinite(out).all()


# Telemetry, trace and causal ablation


def test_ei_and_mech_telemetry():
    m = _small()
    _randomize(m)
    m.eval()
    with torch.no_grad():
        m(torch.randn(2, 3, 32, 32))
    assert m.ei_telemetry() == {}
    m.record_ei_stats = True
    with torch.no_grad():
        m(torch.randn(2, 3, 32, 32))
    ei = m.ei_telemetry()
    mech = m.mech_telemetry()
    assert "L1/lat_inh_delta_frac" in ei and "L2/fb_mul_rms" in ei
    assert mech == {f"mech/ei/{k}": v for k, v in ei.items()}
    assert _small("A-flex-ff-params").mech_telemetry() == {}


def test_trace_recurrent_and_ff():
    m = _small()
    _randomize(m)
    m.eval()
    m.trace = {}
    with torch.no_grad():
        m(torch.randn(3, 3, 32, 32))
    tr = m.trace
    assert set(tr["h_states"]) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert tr["h_states"][(1, 0)].device.type == "cpu"
    assert not tr["h_states"][(1, 0)].requires_grad
    for key in ("ff_norm", "lat_delta", "fb_delta"):
        assert len(tr[key]) == 4
        assert all(v.shape == (3,) for _, _, v in tr[key])
    lat = {(t, li): v for t, li, v in tr["lat_delta"]}
    fb = {(t, li): v for t, li, v in tr["fb_delta"]}
    assert (lat[(0, 0)] == 0).all() and (lat[(1, 0)] > 0).all() and (fb[(1, 0)] > 0).all()
    m.trace = None

    ff = _small("A-flex-ff-deep").eval()
    ff.trace = {}
    with torch.no_grad():
        ff(torch.randn(2, 3, 32, 32))
    assert set(ff.trace["h_states"]) == {(0, 0), (0, 1)}


@pytest.mark.parametrize("ei_mode", ["shunting_film", "additive", "fly_fixed", "softmax_mix"])
def test_ablate_fb_changes_output(ei_mode):
    m = _small(ei_mode=ei_mode)
    _randomize(m, seed=1)
    m.eval()
    x = torch.randn(2, 3, 32, 32)
    outs = {}
    with torch.no_grad():
        for mode in (None, "inh", "exc", "all"):
            m.ablate_fb = mode
            outs[mode] = m(x)
    m.ablate_fb = None
    for mode in ("inh", "exc", "all"):
        assert not torch.allclose(outs[mode], outs[None]), (ei_mode, mode)
    assert not torch.allclose(outs["inh"], outs["exc"])


@pytest.mark.parametrize("mode", ["shunting_film", "additive"])
def test_ablate_fb_sign_semantics_film(mode):
    mod = LearnableEIModulator(6, 4, 4, mode=mode)
    with torch.no_grad():
        for p in mod.parameters():
            p.uniform_(0.1, 0.5)
    h = torch.randn(2, 6, 5, 5)
    lat = torch.randn(2, 4, 5, 5)
    fb = torch.rand(2, 4, 5, 5) + 0.1  # positive feedback drive -> purely excitatory FB terms
    y = mod(h, lat, fb)
    assert torch.allclose(mod(h, lat, fb, ablate_fb="inh"), y)
    y_no_fb = mod(h, lat, None)
    assert torch.allclose(mod(h, lat, fb, ablate_fb="exc"), y_no_fb)
    assert torch.allclose(mod(h, lat, fb, ablate_fb="all"), y_no_fb)
    # Negative feedback drive -> purely inhibitory FB terms
    assert torch.allclose(mod(h, lat, -fb, ablate_fb="exc"), mod(h, lat, -fb))
    assert torch.allclose(mod(h, lat, -fb, ablate_fb="inh"), y_no_fb)


def test_ablate_fb_sign_semantics_fly_fixed():
    gen = torch.Generator().manual_seed(7)
    mod = LearnableEIModulator(16, 4, 4, mode="fly_fixed", gen=gen)
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(0, 0.5)
    h, lat, fb = torch.randn(2, 16, 5, 5), torch.randn(2, 4, 5, 5), torch.randn(2, 4, 5, 5)
    y = mod(h, lat, fb)
    y_inh = mod(h, lat, fb, ablate_fb="inh")
    y_exc = mod(h, lat, fb, ablate_fb="exc")
    is_add = mod.fb_is_add.expand_as(y)
    is_inh = (mod.fb_is_sub | mod.fb_is_div).expand_as(y)
    assert is_add.any() and is_inh.any()
    # Removing inhibition leaves excitatory channels alone, and vice versa
    assert torch.allclose(y_inh[is_add], y[is_add])
    assert torch.allclose(y_exc[is_inh], y[is_inh])
    assert not torch.allclose(y_inh[is_inh], y[is_inh])
    assert not torch.allclose(y_exc[is_add], y[is_add])


def test_record_deltas_decomposition():
    mod = LearnableEIModulator(6, 4, 4, mode="shunting_film")
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(0, 0.5)
    h, lat, fb = torch.randn(2, 6, 5, 5), torch.randn(2, 4, 5, 5), torch.randn(2, 4, 5, 5)
    y = mod(h, lat, fb, record_deltas=True)
    d_lat, d_fb = mod.last_deltas
    assert torch.allclose(h + d_lat + d_fb, y, atol=1e-6)
    assert torch.allclose(h + d_lat, mod(h, lat, None), atol=1e-6)


# Metrics, probes and trainer


def test_eval_classification_flex_a1_a2():
    mean = torch.zeros(1, 3, 1, 1)
    std = torch.ones(1, 3, 1, 1)
    y = torch.randint(0, 10, (6,))
    m = _small()
    _randomize(m)
    metrics, preds = eval_classification_v3(m, torch.randn(6, 3, 32, 32), y, mean=mean, std=std)
    assert {"acc_t1", "acc_t2", "top1", "delta_t"} <= set(metrics)
    assert preds["y_pred"].shape == (6,)

    x_seq = torch.randn(6, 4, 3, 32, 32)
    metrics, _ = eval_classification_v3(
        m, x_seq, y, mean=mean, std=std, batch_size=4, steps=4, sequential=True
    )
    assert {"acc_t4", "delta_t"} <= set(metrics) and "acc_t5" not in metrics
    ff = _small("A-flex-ff-params")
    metrics, _ = eval_classification_v3(
        ff, x_seq, y, mean=mean, std=std, batch_size=4, steps=4, sequential=True
    )
    assert {"acc_t4", "delta_t"} <= set(metrics)


def test_signed_erf_flex_gradients_and_ablation():
    m = _small()
    _randomize(m, seed=2)
    x = torch.randn(4, 3, 32, 32)
    erf = signed_erf_2d(m, x, steps=2)
    assert erf.shape == (2, 33, 33) and abs(erf).sum() > 0
    erf_inh = signed_erf_2d(m, x, steps=2, ablate_fb="inh")
    # Feedback acts at t=2 only, so ablation leaves t=1 unchanged and changes t=2
    assert abs(erf_inh[0] - erf[0]).max() < 1e-6
    assert abs(erf_inh[1] - erf[1]).max() > 1e-8
    assert m.ablate_fb is None and m.trace is None


def test_run_all_probes_flex():
    m = _small()
    _randomize(m)
    init = _small()
    df, xai = run_all_probes(m, init, torch.randn(4, 3, 32, 32), principle="A")
    assert "DSI" in df.columns and "erf_t4" in df.columns and len(df) == sum(m.widths[1:3])
    assert xai["erf_trained"].shape == (2, 33, 33)
    assert xai["erf_inh_ablated"].shape == xai["erf_exc_ablated"].shape == (2, 33, 33)
    assert xai["R_traces"].shape == (64, 2, 2, 3)
    assert (xai["R_traces"][:, 1, :, 1] > 0).all()  # lateral delta at t=2
    assert len(xai["r_ent"]) == 2

    ff = _small("A-flex-ff-deep")
    init_ff = _small("A-flex-ff-deep")
    df_ff, xai_ff = run_all_probes(ff, init_ff, torch.randn(4, 3, 32, 32), principle="A")
    assert xai_ff["erf_trained"].shape == (1, 33, 33)
    assert "erf_inh_ablated" in xai_ff and len(df_ff) > 0


def test_optimizer_rec_weight_decay_groups():
    m = build_v3_model("A-flex-T4-gcarry", seed=0, base_width=8)
    base = V3TrainConfig(
        grid="t", arm="A-flex-T2", seed=100, principle="A", regime="A1", dataset="cifar100"
    )
    opt = _make_optimizer(m, base)
    assert len(opt.param_groups) == 2

    cfg = V3TrainConfig(**{**base.__dict__, "rec_weight_decay": 5e-4})
    opt = _make_optimizer(m, cfg)
    assert len(opt.param_groups) == 3
    rec = opt.param_groups[2]
    assert rec["weight_decay"] == 5e-4
    names = {id(p): n for n, p in m.named_parameters()}
    rec_names = [names[id(p)] for p in rec["params"]]
    assert all(
        n.split(".")[0] in ("lat_cells", "fb_cells", "modulators", "carries", "readout_carry")
        for n in rec_names
    )
    assert any(n.startswith("readout_carry") for n in rec_names)
    assert all(p.ndim > 1 for p in rec["params"])
    n_total = sum(len(g["params"]) for g in opt.param_groups)
    assert n_total == len(list(m.parameters()))

    mix = FlexRecurrentA(base_width=8, num_classes=10, timesteps=2, ei_mode="softmax_mix")
    opt = _make_optimizer(mix, cfg)
    mix_names = {id(p): n for n, p in mix.named_parameters()}
    assert not any("gate_logits" in mix_names[id(p)] for p in opt.param_groups[2]["params"])


def test_compute_loss_step_modes_and_tar():
    torch.manual_seed(0)
    y = torch.randint(0, 5, (3,))
    cfg = V3TrainConfig(
        grid="t", arm="A-flex-T2", seed=100, principle="A", regime="A1", dataset="cifar100"
    )

    def ce(lg):
        return F.cross_entropy(lg, y, label_smoothing=cfg.label_smoothing)

    model = torch.nn.Linear(1, 1)
    for t_len, w in ((4, [0.15, 0.20, 0.25, 0.40]), (2, [0.30, 0.70]), (3, [1 / 6, 2 / 6, 3 / 6])):
        logits = torch.randn(t_len, 3, 5)
        legacy = _compute_loss(model, logits, y, cfg)
        aux = sum(ce(logits[k]) for k in range(t_len - 1)) / (t_len - 1)
        assert torch.allclose(legacy, 0.7 * ce(logits[-1]) + 0.3 * aux)
        ramped_cfg = V3TrainConfig(**{**cfg.__dict__, "step_loss_mode": "ramped"})
        ramped = _compute_loss(model, logits, y, ramped_cfg)
        assert torch.allclose(ramped, sum(w[k] * ce(logits[k]) for k in range(t_len)))

    logits = torch.randn(2, 3, 5)
    model.last_tar_loss = torch.tensor(2.0)
    assert torch.allclose(
        _compute_loss(model, logits, y, cfg), _compute_loss(model, logits, y, cfg)
    )
    tar_cfg = V3TrainConfig(**{**cfg.__dict__, "tar_weight": 0.02})
    base = _compute_loss(torch.nn.Linear(1, 1), logits, y, cfg)
    assert torch.allclose(_compute_loss(model, logits, y, tar_cfg), base + 0.04)
    model.last_tar_loss = None
    assert torch.allclose(_compute_loss(model, logits, y, tar_cfg), base)


def test_train_v3_run_flex_synthetic(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACKIO_MODE", "disabled")
    torch.manual_seed(0)
    x_tr = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
    y_tr = torch.randint(0, 100, (16,), dtype=torch.long)
    x_va = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
    y_va = torch.randint(0, 100, (8,), dtype=torch.long)
    common = dict(
        seed=100,
        principle="A",
        dataset="cifar100",
        epochs=1,
        batch_size=8,
        eval_batch_size=8,
        warmup_epochs=1,
        eval_ood_every=1,
        mech_every=1,
        probe_samples=4,
        base_dir=tmp_path,
        trackio_enabled=False,
        rec_weight_decay=5e-4,
        tar_weight=0.02,
        step_loss_mode="ramped",
    )
    cfg = V3TrainConfig(grid="flex_a1", arm="A-flex-T2", regime="A1", **common)
    out = train_v3_run(
        cfg, device="cpu", train_split=Split(x_tr, y_tr), val_split=Split(x_va, y_va)
    )
    run_dir = tmp_path / "flex_a1" / "A-flex-T2" / "seed_100"
    assert out["summary"]["nan_events"] == 0
    assert abs(out["budget"]["params"] - 417_000) / 417_000 < 0.01
    h = load_history(run_dir)
    assert {"val/acc_t1", "val/acc_t2", "val/occluded", "mech/r_ent_L", "grad/L"} <= set(h.columns)
    assert "mech/ei/L1/lat_inh_delta_frac" in h.columns
    xai = load_xai_probes(run_dir)
    assert "erf_inh_ablated" in xai and "erf_exc_ablated" in xai

    cfg_a2 = V3TrainConfig(
        grid="flex_a2", arm="A-flex-T4-gcarry", regime="A2", seq_steps=4, **common
    )
    out_a2 = train_v3_run(
        cfg_a2, device="cpu", train_split=Split(x_tr, y_tr), val_split=Split(x_va, y_va)
    )
    assert out_a2["summary"]["nan_events"] == 0 and "val/delta_t" in out_a2["summary"]
