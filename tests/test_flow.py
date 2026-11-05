import numpy as np
import pytest
import scipy.sparse as sp

from flyprior.connectome.flow import (
    FB,
    FF,
    LAT,
    N_STEPS,
    activation_cmf,
    calibrate_theta,
    class_shares,
    edge_classes,
    flow_layers,
    group_median,
    inhibitory_fractions,
    inprop,
)


def graph(n: int, edges: list[tuple[int, int, float]]) -> sp.csr_matrix:
    """W[source, target] from (source, target, weight) triples."""
    src, tgt, w = zip(*edges, strict=True)
    return sp.csr_matrix((w, (src, tgt)), shape=(n, n))


def test_inprop_columns_sum_to_one():
    W = graph(3, [(0, 1, 2.0), (2, 1, 6.0), (1, 2, 3.0)])
    P = inprop(W)
    np.testing.assert_allclose(np.asarray(P.sum(axis=0)).ravel(), [0.0, 1.0, 1.0])
    assert P[0, 1] == pytest.approx(0.25)
    assert P[2, 1] == pytest.approx(0.75)


def test_three_node_chain_layers():
    P = inprop(graph(3, [(0, 1, 1.0), (1, 2, 1.0)]))
    np.testing.assert_allclose(flow_layers(P, [0], theta=0.1), [0.0, 1.0, 2.0])


def test_back_edge_is_feedback():
    W = graph(3, [(0, 1, 1.0), (1, 2, 1.0), (2, 1, 0.2)])
    layers = flow_layers(inprop(W), [0], theta=0.1)
    np.testing.assert_allclose(layers, [0.0, 1.0, 2.0])
    rows, cols, _, cls = edge_classes(W, layers)
    label = {(int(u), int(v)): int(c) for u, v, c in zip(rows, cols, cls, strict=True)}
    assert label == {(0, 1): FF, (1, 2): FF, (2, 1): FB}


def test_repeated_trials_closed_form():
    # Node 1 takes half its input from the seed: with theta = 1 it fires with p = 1/2 at
    # every step, so c(t) = 1 - 2^-t and the hitting time is sum_t t 2^-t over 20 steps.
    P = inprop(graph(3, [(0, 1, 1.0), (2, 1, 1.0)]))
    cmf = activation_cmf(P, [0], theta=1.0)
    t = np.arange(N_STEPS + 1)
    np.testing.assert_allclose(cmf[1], 1 - 0.5**t)
    layers = flow_layers(P, [0], theta=1.0)
    assert layers[1] == pytest.approx(2 - (N_STEPS + 2) / 2**N_STEPS)
    assert layers[2] == N_STEPS  # never reached


def test_calibration_puts_first_block_at_layer_one():
    # Seed 0 feeds the first block (nodes 1, 2) with half of their input; node 3 is a
    # silent second input. Mean layer 1 holds up to theta = 0.5 and rises beyond it.
    W = graph(5, [(0, 1, 1.0), (3, 1, 1.0), (0, 2, 1.0), (3, 2, 1.0), (1, 4, 1.0), (2, 4, 1.0)])
    P = inprop(W)
    block = np.array([1, 2])

    def mean_layer(layers):
        return layers[block].mean()

    theta = calibrate_theta(P, [0], mean_layer, target=1.0, lo=1e-3, hi=4.0)
    assert theta == pytest.approx(0.5, rel=1e-3)
    assert mean_layer(flow_layers(P, [0], theta)) == pytest.approx(1.0)
    # A target inside the smooth part is hit to within the bisection tolerance.
    theta = calibrate_theta(P, [0], mean_layer, target=1.5, lo=1e-3, hi=4.0)
    assert mean_layer(flow_layers(P, [0], theta)) == pytest.approx(1.5, abs=1e-3)


def test_calibration_rejects_unbracketed_target():
    P = inprop(graph(2, [(0, 1, 1.0)]))
    with pytest.raises(ValueError, match="not bracketed"):
        calibrate_theta(P, [0], lambda layers: layers[1], target=1.0, lo=2.0, hi=4.0)


def test_negative_graph_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        flow_layers(inprop(graph(2, [(0, 1, -1.0)])), [0], theta=0.1)


def test_group_median_broadcast():
    med = group_median(np.array([0.0, 1.0, 3.0, 2.0]), np.array(["a", "b", "b", "c"]))
    assert med.to_dict() == {"a": 0.0, "b": 2.0, "c": 2.0}
    np.testing.assert_allclose(med.reindex(["b", "a"]).to_numpy(), [2.0, 0.0])


def test_class_shares_and_inhibitory_fractions():
    layers = np.array([0.0, 1.0, 1.2, 2.0])
    W = graph(4, [(0, 1, 2.0), (1, 2, 1.0), (2, 1, -1.0), (3, 1, -3.0), (1, 3, 3.0)])
    shares = class_shares(W, layers)
    assert shares == pytest.approx({"ff": 5 / 10, "lat": 2 / 10, "fb": 3 / 10})
    assert sum(shares.values()) == pytest.approx(1.0)
    inh = inhibitory_fractions(W, layers)
    assert inh == pytest.approx({"ff": 0.0, "lat": 0.5, "fb": 1.0})
    # Restricting to edges whose source is node 1.
    assert class_shares(W, layers, source_mask=[1]) == pytest.approx(
        {"ff": 3 / 4, "lat": 1 / 4, "fb": 0.0}
    )
    _, _, _, cls = edge_classes(W, layers)
    assert set(cls.tolist()) == {FF, LAT, FB}
