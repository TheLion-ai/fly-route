import torch

from flyprior.models.principle_b import SegModel
from flyprior.models.registry import build_model
from flyprior.util.config import compose, to_run_cfg


def test_fly_unit_counts_follow_abundance_rule():
    model = build_model(to_run_cfg(compose("B-fly", 0)))
    units = model.unit_counts()
    for s in (1, 2, 3):
        row = [units[(s, g)] for g in range(4)]
        assert row == sorted(row, reverse=True) and len(set(row)) == 4


def test_shuffle_is_a_non_identity_permutation_of_unit_counts():
    fly = build_model(to_run_cfg(compose("B-fly", 0)))
    for seed in range(8):
        cfg = to_run_cfg(compose("B-shuffle", seed))
        m = build_model(cfg)
        perm = m.realization["group_permutation"]
        assert sorted(perm) == [0, 1, 2, 3] and perm != [0, 1, 2, 3]
        ratio = [m.widths[g] / m.widths[0] for g in range(4)]
        assert sorted(ratio) == sorted(2**p / 2 ** perm[0] for p in range(4))
    assert fly.realization["group_permutation"] is None


def test_segmentation_head_outputs_input_resolution():
    for arm in ("B-fly", "B-null", "B-shuffle"):
        seg = SegModel(build_model(to_run_cfg(compose(arm, 0))))
        assert seg(torch.randn(2, 3, 64, 64)).shape == (2, 3, 64, 64)
