import numpy as np
import pytest
import scipy.sparse as sp
import torch
from torch import nn

from flyprior.connectome.analysis import input_groups
from flyprior.connectome.flow import (
    FB,
    FF,
    LAT,
    calibrate_theta,
    class_shares,
    edge_classes,
    flow_layers,
    inprop,
)
from flyprior.connectome.graph import _Builder, block_level, build_weight_graph, input_labels
from flyprior.models.backbone import PlainNet
from flyprior.models.gates import ADD
from flyprior.models.principle_a import PrincipleA
from flyprior.models.principle_b import MultiRes
from flyprior.models.registry import build_model
from flyprior.util.config import compose, to_run_cfg
from flyprior.util.seed import structure_rng

RGB = {"rgb": [0, 1, 2]}
EPS = 1e-5


def plain(width: int = 4) -> PlainNet:
    torch.manual_seed(0)
    m = PlainNet(in_ch=3, num_classes=5, gen=structure_rng(0), base_width=width, blocks_per_stage=1)
    return m.eval()


def principle_a(timesteps: int = 3, gates: str = "fly") -> PrincipleA:
    torch.manual_seed(0)
    kw = (
        {"split": [0.45, 0.43, 0.12], "rho": 0.25}
        if gates == "fly"
        else {"split": [1 / 3, 1 / 3, 1 / 3], "rho": 0.0}
    )
    m = PrincipleA(
        in_ch=3, num_classes=5, gen=structure_rng(0), base_width=8, gates=gates,
        timesteps=timesteps, **kw,
    )  # fmt: skip
    return m.eval()


def ids(G, module: str) -> np.ndarray:
    out = np.flatnonzero(G.module == module)
    assert out.size, module
    return out


def kernel_sums(conv: nn.Module) -> tuple[np.ndarray, np.ndarray]:
    """(sum |k|, sum k) over the kernel, shape (out, in)."""
    k = conv.weight.detach().double()
    if k.ndim == 4:
        return k.abs().sum((2, 3)).numpy(), k.sum((2, 3)).numpy()
    return k.abs().numpy(), k.numpy()


def test_conv_edges_with_batchnorm_folded():
    m = plain()
    bn = m.body.stem[1]
    gamma, var = torch.tensor([2.0, -1.0, 0.5, 1.0]), torch.tensor([3.0, 1.0, 0.25, 4.0])
    with torch.no_grad():
        bn.weight.copy_(gamma)
        bn.running_var.copy_(var)
    mag, tot = kernel_sums(m.body.stem[0])
    factor = (gamma.abs() / torch.sqrt(var + EPS)).double().numpy()

    G = build_weight_graph(m, RGB)
    x, stem = G.input_nodes, ids(G, "body.stem")
    assert x.tolist() == [0, 1, 2] and set(G.group[x]) == {"rgb"}
    W = G.W.toarray()
    np.testing.assert_allclose(W[np.ix_(x, stem)], (mag * factor[:, None]).T)

    Ws = build_weight_graph(m, RGB, signed=True).W.toarray()
    sign = np.sign(tot) * np.sign(gamma.numpy())[:, None]
    np.testing.assert_allclose(Ws[np.ix_(x, stem)], (sign * mag * factor[:, None]).T)

    W0 = build_weight_graph(m, RGB, fold_bn=False).W.toarray()
    np.testing.assert_allclose(W0[np.ix_(x, stem)], mag.T)


def test_residual_identity_projection_and_head_edges():
    m = plain()
    G = build_weight_graph(m, RGB, identity_weight=0.5)
    W = G.W.toarray()
    stem, hidden, out = (
        ids(G, "body.stem"),
        ids(G, "body.stages.0.0.body.0"),
        ids(G, "body.stages.0.0"),
    )
    # Identity shortcut: stem channel c -> block output channel c only, weight 0.5.
    np.testing.assert_allclose(W[np.ix_(stem, out)], 0.5 * np.eye(4))
    # Last conv of the body goes straight into the block output (BatchNorm at init: 1/sqrt(1+eps)).
    mag, _ = kernel_sums(m.body.stages[0][0].body[1][0])
    np.testing.assert_allclose(W[np.ix_(hidden, out)], mag.T / np.sqrt(1 + EPS))
    # Stride-2 block: 1x1 projection shortcut, no BatchNorm.
    src, out2 = ids(G, "body.stages.0.0"), ids(G, "body.stages.1.0")
    np.testing.assert_allclose(W[np.ix_(src, out2)], kernel_sums(m.body.stages[1][0].shortcut)[0].T)
    np.testing.assert_allclose(
        W[np.ix_(ids(G, "body.stages.2.0"), ids(G, "head.fc"))], kernel_sums(m.head.fc)[0].T
    )
    # 3 inputs, stem 4, then (hidden + output) per block, 5 classes.
    assert G.n_nodes == 3 + 4 + 8 + 16 + 32 + 5
    assert set(np.flatnonzero(G.seeds)) == set(G.input_nodes) | set(stem)
    assert set(np.flatnonzero(G.calibration)) == set(hidden) | set(out)
    assert G.depth[stem].max() == 1 and G.depth[hidden].max() == 2 and G.depth[out].max() == 3


def test_grouped_convolution_edges_stay_within_groups():
    b = _Builder(1.0, True)
    x = b.alloc(4, module="x", depth=0)
    conv = nn.Conv2d(4, 6, 3, groups=2, bias=False)
    y = b.emit(b.conv(x, conv), module="y")
    W = b.graph(False, [x], y).W.toarray()
    mag, _ = kernel_sums(conv)  # (6, 2)
    np.testing.assert_allclose(W[np.ix_(x[:2], y[:3])], mag[:3].T)
    np.testing.assert_allclose(W[np.ix_(x[2:], y[3:])], mag[3:].T)
    assert W[np.ix_(x[:2], y[3:])].sum() == 0 and W[np.ix_(x[2:], y[:3])].sum() == 0


def test_builder_must_use_every_weighted_module_once():
    m = plain()
    m.extra = nn.Conv2d(3, 3, 1)
    with pytest.raises(RuntimeError, match="out of step"):
        build_weight_graph(m, RGB)
    with pytest.raises(TypeError, match="no weight-graph builder"):
        build_weight_graph(nn.Sequential(nn.Conv2d(3, 3, 1)), RGB)
    with pytest.raises(ValueError, match="once each"):
        input_labels({"a": [0, 1], "b": [1, 3]})


def test_recurrent_graph_is_static_and_its_back_edges_are_feedback():
    m = principle_a()
    G = build_weight_graph(m, RGB)
    # Each module once: the graph does not depend on the number of timesteps.
    W2 = build_weight_graph(principle_a(timesteps=2), RGB).W
    assert (W2.astype(bool) != G.W.astype(bool)).nnz == 0
    assert (G.kind == "state").sum() == sum(m.widths)

    layers = flow_layers(inprop(G.W), G.seeds, theta=0.1, n_steps=64)
    rows, cols, _, cls = edge_classes(G.W, layers)
    for s in (0, 1):
        fb, state = ids(G, f"fb.{s}"), ids(G, f"state.{s}")
        back = np.isin(rows, fb) & np.isin(cols, state)
        assert back.sum() == state.size  # one pass-through per channel
        assert (cls[back] == FB).all()
    # The cycle state -> lateral block -> state exists.
    lat, state0 = ids(G, "lat.0"), ids(G, "state.0")
    assert G.W[lat][:, state0].nnz == state0.size and G.W[state0][:, ids(G, "lat.0.body.0")].nnz

    # Gate pass-throughs carry the gate's sign: + additive, - subtractive and divisive.
    Ws = build_weight_graph(m, RGB, signed=True).W
    for s in (0, 1):
        sign = np.sign(Ws[ids(G, f"fb.{s}")][:, ids(G, f"state.{s}")].diagonal())
        kinds = m.fb_gate[s].kinds.numpy()
        assert ((sign > 0) == (kinds == ADD)).all()
        assert (sign < 0).mean() == pytest.approx(0.69, abs=0.07)


def test_feedforward_and_feedback_slices_are_disjoint():
    m = principle_a()
    G = build_weight_graph(m, RGB)
    state1 = ids(G, "state.1")
    n_ff = state1.size - m.fb_ch[1]
    read_by_ff2 = np.flatnonzero(G.W[state1][:, ids(G, "ff.2.body.0")].getnnz(axis=1))
    read_by_fb0 = np.flatnonzero(G.W[state1][:, ids(G, "fb.0.body.0")].getnnz(axis=1))
    assert read_by_ff2.tolist() == list(range(n_ff))
    assert read_by_fb0.tolist() == list(range(n_ff, state1.size))
    # A-free (no gates, no slices) has the same topology kinds, with + pass-throughs.
    free = principle_a(gates="none")
    Gf = build_weight_graph(free, RGB, signed=True)
    assert (Gf.W[ids(Gf, "lat.0")][:, ids(Gf, "state.0")].diagonal() > 0).all()


def test_exchange_edges():
    torch.manual_seed(0)
    m = MultiRes(in_ch=3, num_classes=5, gen=structure_rng(0), base_width=2, blocks_per_stage=1)
    G = build_weight_graph(m.eval(), RGB)
    W = G.W.toarray()
    blocks = [ids(G, f"stages.0.0.0.{g}") for g in range(4)]
    out0, out3 = ids(G, "stages.0.0.1.out.0"), ids(G, "stages.0.0.1.out.3")
    np.testing.assert_allclose(W[np.ix_(blocks[0], out0)], np.eye(2))  # own group: identity
    path = m.stages[0][0][1].paths[0][2]  # group 2 -> group 0: 1x1 conv + BatchNorm
    np.testing.assert_allclose(
        W[np.ix_(blocks[2], out0)], kernel_sums(path[0])[0].T / np.sqrt(1 + EPS)
    )
    # Group 0 -> group 3 runs through two intermediate stride-2 node sets.
    chain = [ids(G, f"stages.0.0.1.paths.3.0.{k}") for k in (0, 1)]
    assert W[np.ix_(blocks[0], chain[0])].all() and W[np.ix_(chain[1], out3)].all()
    assert W[np.ix_(blocks[0], out3)].sum() == 0
    # Seeds: inputs, stem and the three stride-2 openers of the lower groups.
    assert set(G.module[G.seeds]) == {"input", "stem", "down.0", "down.1", "down.2"}
    assert set(G.group[G.calibration]) == {"0", "1", "2", "3"}


def reachable(W: sp.csr_matrix, start: np.ndarray) -> np.ndarray:
    seen = np.zeros(W.shape[0], dtype=bool)
    seen[start] = True
    frontier = seen.copy()
    while frontier.any():
        nxt = (W.T @ frontier.astype(float)) > 0
        frontier = nxt & ~seen
        seen |= nxt
    return seen


def test_pure_towers_unreachable_from_the_bottleneck():
    cfg = to_run_cfg(compose("C-fly", 0, ["model.base_width=4"]))
    m = build_model(cfg).eval()
    G = build_weight_graph(m, dict(cfg.eurosat["groups"]))
    reach = reachable(G.W, np.flatnonzero(G.kind == "bottleneck"))
    pure = m.realization["pure_groups"]
    pure_nodes = np.isin(G.group, pure)  # pure towers, their stage-2 rows, transitions, stage 3
    assert pure_nodes.sum() > 0 and not reach[pure_nodes].any()
    mixed = np.array(["+" in g for g in G.group])  # stage-2/3 rows reading two towers
    assert reach[mixed & (G.stage == 3) & (G.kind != "bottleneck")].any()
    assert reach[G.kind == "head"].all()
    # Stage-1 towers read only their own bands.
    for g, idx in enumerate(m.band_idx):
        stem = ids(G, f"stage1.{g}.0")
        readers = np.flatnonzero(G.W[:, stem].getnnz(axis=1))
        assert readers.tolist() == sorted(idx)


def test_block_level_sums_path_products():
    m = plain()
    G = build_weight_graph(m, RGB, identity_weight=0.5)
    W = G.W.toarray()
    B = block_level(G)
    keep = np.flatnonzero(G.between)
    assert set(G.module[~G.between]) == {f"body.stages.{i}.0.body.0" for i in range(3)}
    Wb = B.W.toarray()
    stem, out = ids(G, "body.stem"), ids(G, "body.stages.0.0")
    hidden = ids(G, "body.stages.0.0.body.0")
    k_stem, k_out = (np.searchsorted(keep, x) for x in (stem, out))
    # One internal layer: identity plus stem -> hidden -> output path products.
    expected = W[np.ix_(stem, out)] + W[np.ix_(stem, hidden)] @ W[np.ix_(hidden, out)]
    np.testing.assert_allclose(Wb[np.ix_(k_stem, k_out)], expected)
    assert (B.kind == "head").sum() == 5 and B.calibration.sum() == out.size
    # Signed: unsigned magnitudes, sign of the summed signed paths.
    Gs = build_weight_graph(m, RGB, signed=True, identity_weight=0.5)
    np.testing.assert_allclose(abs(block_level(G, signs_from=Gs).W).toarray(), Wb)
    with pytest.raises(ValueError, match="unsigned"):
        block_level(Gs)


def block_flow(arm: str, seed: int = 0):
    """Block graph, calibrated layers and network shares of an untrained arm."""
    cfg = to_run_cfg(compose(arm, seed))
    m = build_model(cfg).eval()
    B = block_level(build_weight_graph(m, input_groups(cfg)))
    P = inprop(B.W)
    theta = calibrate_theta(
        P, B.seeds, lambda L: L[B.calibration].mean(), 1.0, lo=1e-4, n_steps=64, ftol=1e-6
    )
    layers = flow_layers(P, B.seeds, theta, n_steps=64)
    return m, B, layers, class_shares(P, layers, source_mask=B.kind != "input")


def test_block_graph_labels_principle_a_blocks_by_kind():
    _, B, layers, share = block_flow("A-fly")
    for s in range(3):
        assert layers[ids(B, f"state.{s}")] == pytest.approx(s + 1, abs=0.25)
    rows, cols, _, cls = edge_classes(B.W, layers)
    src, dst = B.module[rows], B.module[cols]
    expect = {("stem", "state.0"): FF}
    for s in range(3):
        expect[(f"state.{s}", f"state.{s}")] = LAT
        if s < 2:
            expect[(f"state.{s}", f"state.{s + 1}")] = FF
            expect[(f"state.{s + 1}", f"state.{s}")] = FB
    for (a, b), c in expect.items():
        sel = (src == a) & (dst == b)
        assert sel.any() and (cls[sel] == c).all(), (a, b)
    assert all(v > 0.05 for v in share.values())
    _, _, _, share_ff = block_flow("A-ff")
    assert share_ff["fb"] == 0 and share_ff["lat"] == 0


@pytest.mark.parametrize("seed", [0, 2])
def test_a_null_shares_follow_its_permuted_allocation(seed):
    fly, _, _, fly_share = block_flow("A-fly")
    null, _, _, null_share = block_flow("A-null", seed)
    for k, a, b in zip(("ff", "lat", "fb"), fly.kind_split(), null.kind_split(), strict=True):
        if abs(b - a) > 0.1:  # allocation moved by more than ten points
            assert np.sign(null_share[k] - fly_share[k]) == np.sign(b - a), k


@pytest.mark.parametrize("arm", ["A-free", "B-fly", "B-shuffle", "B-null", "C-fly", "C-dense-late"])
def test_block_graph_builds_and_calibrates(arm):
    _, B, layers, share = block_flow(arm)
    assert B.between.all() and B.calibration.any()
    assert layers[B.calibration].mean() == pytest.approx(1.0, abs=1e-5)
    assert (layers < 64).all() and sum(share.values()) == pytest.approx(1.0)
