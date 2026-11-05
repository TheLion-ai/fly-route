import torch

from flyprior.models.registry import build_model
from flyprior.util.config import compose, to_run_cfg


def test_gate_matrix_rows_and_null_differs():
    fly = build_model(to_run_cfg(compose("C-fly", 0)))
    G = fly.realization["gate_matrix"]
    assert all(sum(r) <= 2 for r in G)
    assert sorted(sum(r) for r in G) == [1, 1, 2, 2, 2]
    for seed in range(8):
        null = build_model(to_run_cfg(compose("C-null", seed)))
        assert null.realization["gate_matrix"] != G
        assert sorted(sum(r) for r in null.realization["gate_matrix"]) == [1, 1, 2, 2, 2]


def test_stage1_towers_read_only_their_bands():
    model = build_model(to_run_cfg(compose("C-fly", 0)))
    model.eval()
    for tower, idx in zip(model.stage1, model.band_idx):
        x = torch.randn(1, 13, 16, 16, requires_grad=True)
        tower(x[:, idx]).sum().backward()
        g = x.grad.abs().sum(dim=(0, 2, 3))
        outside = [i for i in range(13) if i not in idx]
        assert (g[outside] == 0).all() and (g[idx] > 0).all()
