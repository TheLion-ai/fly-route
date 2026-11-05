import numpy as np
import pytest
import torch

from flyprior.connectome.erf import area, erf, gradient_maps
from flyprior.models.principle_b import MultiRes
from flyprior.util.seed import structure_rng


def tiny_multires() -> MultiRes:
    torch.manual_seed(0)
    m = MultiRes(in_ch=3, num_classes=5, gen=structure_rng(0), base_width=2, blocks_per_stage=1)
    return m.eval()


def stage_output(m: MultiRes, x: torch.Tensor, stage: int) -> list[torch.Tensor]:
    """Group outputs after the last exchange of `stage` (1-based), recomputed by hand."""
    xs = [m.stem(x)]
    for d in m.down:
        xs.append(d(xs[-1]))
    for reps in m.stages[:stage]:
        for blocks, exchange in reps:
            xs = exchange([b(t) for b, t in zip(blocks, xs, strict=True)])
    return xs


def test_area_is_the_smallest_set_holding_the_mass():
    m = np.array([[0.1, 0.5], [0.3, 0.1]])
    assert area(m, 0.8) == 2
    assert area(m, 0.95) == 4
    assert area(m, 0.5) == 1
    with pytest.raises(ValueError, match="zero"):
        area(np.zeros(4), 0.95)


def test_gradient_maps_match_a_hand_computed_centre_unit():
    m = tiny_multires()
    x = torch.randn(3, 3, 32, 32)
    maps = gradient_maps(m, x, batch_size=2)
    assert sorted(maps) == [(s, g) for s in (1, 2, 3) for g in range(4)]
    for s, g in [(1, 0), (2, 3), (3, 1)]:
        xr = x.clone().requires_grad_(True)
        y = stage_output(m, xr, s)[g]
        y[:, :, y.shape[2] // 2, y.shape[3] // 2].mean(dim=1).sum().backward()
        np.testing.assert_allclose(maps[(s, g)], xr.grad.sum(0).abs().numpy(), atol=1e-6)
    # Batching does not change the sum over images.
    one = gradient_maps(m, x, batch_size=1)
    np.testing.assert_allclose(one[(3, 2)], maps[(3, 2)], atol=1e-6)


def test_erf_cells_and_correlations():
    m = tiny_multires()
    out = erf(m, torch.randn(4, 3, 32, 32), mass=0.95)
    cells = out["cells"]
    assert len(cells) == 12
    units = m.unit_counts(input_hw=32)
    for c in cells:
        assert c["units"] == units[(c["stage"], c["group"])]
        assert 1 <= c["area"] <= 32 * 32
    assert -1 <= out["r_unit_count"] <= 1 and -1 <= out["r_stage"] <= 1
    assert out["n_images"] == 4
