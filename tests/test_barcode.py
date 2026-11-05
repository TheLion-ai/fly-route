import numpy as np
import pytest
import scipy.sparse as sp

from flyprior.connectome.barcode import (
    barcodes,
    effective_channels,
    effective_weight,
    pathway_classes,
    trim_feedforward,
)
from flyprior.connectome.flow import flow_layers, inprop


def two_group_graph() -> sp.csr_matrix:
    """Inputs a=0 (group g1) and b=1 (g2); hidden h=2 gets 3a + 1b; output o=3 gets h + 0.05a.

    o -> h is a backward edge that trimming must drop. With theta = 0.1, h is at layer 1
    and o at about 1.52 (the weak direct input from a fires with p = 0.48 at step 1).
    """
    edges = [(0, 2, 3.0), (1, 2, 1.0), (2, 3, 1.0), (0, 3, 0.05), (3, 2, 0.01)]
    src, tgt, w = zip(*edges, strict=True)
    return sp.csr_matrix((w, (src, tgt)), shape=(4, 4))


def test_barcodes_match_hand_calculation():
    P = inprop(two_group_graph())
    layers = flow_layers(P, [0, 1], theta=0.1)
    T = trim_feedforward(P, layers)
    assert T[3, 2] == 0 and T.nnz == 4
    labels, E = effective_weight(T, np.array([0, 1]), np.array(["g1", "g2"]), n_steps=2)
    assert labels.tolist() == ["g1", "g2"]
    np.testing.assert_allclose(layers[2:], [1.0, 1.0 + 1 - 0.05 / 1.05 / 0.1])
    # inprop: h takes 3/4.01 from a and 1/4.01 from b (o -> h still counts); o takes
    # 1/1.05 from h and 0.05/1.05 from a. E sums the one- and two-step paths.
    ah, bh, ho, ao = 3 / 4.01, 1 / 4.01, 1 / 1.05, 0.05 / 1.05
    np.testing.assert_allclose(E[:, 2], [ah, bh])
    np.testing.assert_allclose(E[:, 3], [ao + ah * ho, bh * ho])
    B = barcodes(E)
    np.testing.assert_allclose(B[2], [0.75, 0.25])
    np.testing.assert_allclose(B[3], E[:, 3] / E[:, 3].sum())
    assert np.isnan(B[0]).all() and np.isnan(B[1]).all()  # inputs receive nothing


def test_trim_keeps_strictly_forward_edges():
    W = sp.csr_matrix(np.array([[0, 1.0, 1.0], [0, 0, 1.0], [1.0, 0, 0]]))
    layers = np.array([0.0, 0.0, 1.0])
    T = trim_feedforward(W, layers)
    assert sorted(zip(*T.nonzero(), strict=True)) == [(0, 2), (1, 2)]
    assert trim_feedforward(W, layers, min_diff=1.0).nnz == 0


def test_effective_channels():
    assert effective_channels(np.full((1, 5), 0.2))[0] == pytest.approx(5.0)
    assert effective_channels(np.eye(3))[1] == pytest.approx(1.0)
    assert effective_channels(np.array([[0.5, 0.5, 0.0]]))[0] == pytest.approx(2.0)
    assert np.isnan(effective_channels(np.array([[np.nan, np.nan]])))[0]


def test_pathway_classes_separate_clear_groups():
    rng = np.random.default_rng(0)
    centers = np.eye(3)
    B = np.repeat(centers, 10, axis=0) + rng.normal(0, 0.01, (30, 3))
    labels = pathway_classes(B, k=3)
    assert len(set(labels.tolist())) == 3
    for i in range(3):
        assert len(set(labels[10 * i : 10 * (i + 1)].tolist())) == 1
    with pytest.raises(ValueError, match="NaN"):
        pathway_classes(np.array([[np.nan, 1.0], [0.0, 1.0]]))
