import numpy as np
import pytest
import scipy.sparse as sp

from flyprior.connectome.liketolike import edge_similarity, like_to_like


def random_graph(n: int, n_edges: int, rng: np.random.Generator) -> tuple:
    u = rng.integers(0, n, n_edges)
    v = rng.integers(0, n, n_edges)
    B = rng.dirichlet(np.ones(5), size=n)
    return u, v, B


def test_shuffled_control_is_near_zero_on_random_graph():
    rng = np.random.default_rng(1)
    n = 400
    u, v, B = random_graph(n, 6000, rng)
    sim = np.einsum("ij,ij->i", B[u], B[v]) / (
        np.linalg.norm(B[u], axis=1) * np.linalg.norm(B[v], axis=1)
    )
    w = sim + rng.normal(0, 0.05, sim.size)  # weight follows similarity
    W = sp.csr_matrix((w, (u, v)), shape=(n, n))
    res = like_to_like(W, B, blocks=np.zeros(n), n_boot=200, n_shuffle=200, seed=0)
    assert res.r > 0.5
    assert res.r_ci[0] > 0
    assert abs(res.control_r.mean()) < 0.02
    assert res.control_q975 < 0.1 < res.r_ci[0]


def test_block_shuffle_keeps_block_structure():
    # Weight depends only on the block pair, and similarity tracks blocks too: shuffling
    # within (source block, target block) leaves r unchanged.
    rng = np.random.default_rng(2)
    n = 200
    blocks = np.repeat([0, 1], n // 2)
    B = np.where(blocks[:, None] == 0, [1.0, 0.1], [0.1, 1.0]) + rng.normal(0, 1e-3, (n, 2))
    pairs = np.unique(rng.integers(0, n * n, 3000))  # distinct edges, so no summed weights
    u, v = pairs // n, pairs % n
    w = np.where(blocks[u] == blocks[v], 1.0, 0.2)
    W = sp.csr_matrix((w, (u, v)), shape=(n, n))
    res = like_to_like(W, np.abs(B), blocks, n_boot=50, n_shuffle=20, seed=0)
    np.testing.assert_allclose(res.control_r, res.r, atol=1e-9)


def test_exact_linear_relation():
    B = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.2]])
    u, v = np.array([0, 0, 1, 3]), np.array([1, 2, 2, 0])
    W0 = sp.csr_matrix((np.ones(4), (u, v)), shape=(4, 4))
    _, _, _, sim = edge_similarity(W0, B)
    W = sp.csr_matrix((2 * sim + 1, (u, v)), shape=(4, 4))
    res = like_to_like(W, B, blocks=np.zeros(4), n_boot=20, n_shuffle=5)
    assert res.slope == pytest.approx(2.0)
    assert res.intercept == pytest.approx(1.0)
    assert res.r == pytest.approx(1.0)
    assert res.n_edges == 4


def test_edges_without_barcode_are_dropped():
    B = np.array([[1.0, 0.0], [np.nan, np.nan], [0.0, 1.0]])
    W = sp.csr_matrix((np.ones(3), ([0, 0, 1], [1, 2, 2])), shape=(3, 3))
    u, v, _, sim = edge_similarity(W, B)
    assert list(zip(u, v, strict=True)) == [(0, 2)]
    assert sim[0] == pytest.approx(0.0)
