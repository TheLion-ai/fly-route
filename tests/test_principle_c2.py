import torch

from flyprior.models.principle_c import GROUP_NAMES
from flyprior.models.registry import build_model
from flyprior.util.config import compose, to_run_cfg

OVERRIDES = ["++model.type=branch_towers", "++model.branch=visible"]


def test_unmixed_towers_read_only_their_group():
    model = build_model(to_run_cfg(compose("C-fly", 0, OVERRIDES)))
    model.eval()
    towers = model.realization["towers"]
    assert towers[:3] == [["coastal_atmos"], ["visible"], ["visible"]]
    assert all(len(t) == 3 and t[-1] == "visible" for t in towers[3:]) and len(towers) == 6
    for k, groups in enumerate(towers):
        x = torch.randn(2, 13, 16, 16, requires_grad=True)
        model.features(x)[k].sum().backward()
        g = x.grad.abs().sum(dim=(0, 2, 3))
        reads = {GROUP_NAMES[i] for i, idx in enumerate(model.band_idx) if (g[idx] > 0).any()}
        # The mixed towers share the bottleneck, so each of them reads all four mixing groups.
        assert reads == (set(groups) if len(groups) == 1 else set(GROUP_NAMES) - {"coastal_atmos"})


def test_branches_partition_the_stage1_channels():
    model = build_model(to_run_cfg(compose("C-fly", 0, OVERRIDES)))
    w1 = model.stage1[0][0][0].out_channels
    assert [s.start for s in model.slices] + [model.slices[-1].stop] == sorted(
        {0, w1, *(s.start for s in model.slices)}
    )
    assert model(torch.randn(2, 13, 16, 16)).shape == (2, 10)
