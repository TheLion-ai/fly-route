import numpy as np
import pytest

from flyprior.stats import verdict as V
from flyprior.stats.bootstrap import diff
from flyprior.stats.power import mdd

BOOT = {"n": 4000, "sd_assumed": 0.4}


def test_bootstrap_covers_a_known_difference():
    rng = np.random.default_rng(1)
    base = rng.normal(70, 0.4, 8)
    mean, (lo, hi) = diff(base + 1.0 + rng.normal(0, 0.1, 8), base)
    assert lo < 1.0 < hi and lo > 0
    _, (lo0, hi0) = diff(base + rng.normal(0, 0.3, 8), base)
    assert lo0 < 0 < hi0


def test_mdd_matches_the_proposal():
    assert mdd(0.4, 8) == pytest.approx(0.56, abs=0.005)
    assert mdd(0.4, 5) == pytest.approx(0.71, abs=0.01)


def test_decide_rules():
    assert V.decide(0.8, (0.3, 1.2), 0.5, 0.3, 0.56) == "support"
    assert V.decide(0.52, (0.1, 0.9), 0.5, 0.3, 0.56) == "inconclusive"  # below MDD
    assert V.decide(0.6, (-0.1, 1.3), 0.5, 0.3, 0.56) == "inconclusive"  # CI includes 0
    assert V.decide(0.1, (-0.3, 0.5), 0.5, 0.3, 0.56) == "null"


def _row(**kw):
    return {
        "id": "X1",
        "arm": "F",
        "against": ["N1", "N2"],
        "metric": "m",
        "threshold": 0.5,
        "inconclusive_floor": 0.3,
        **kw,
    }


def test_row_needs_every_control_and_any_metric():
    rng = np.random.default_rng(0)
    fly = list(70 + rng.normal(0, 0.2, 8))
    beat = [f - 1.0 + rng.normal(0, 0.05) for f in fly]
    tie = [f + rng.normal(0, 0.05) for f in fly]
    vals = {"m": {"F": fly, "N1": beat, "N2": beat}}
    assert V.comparison(_row(), vals, BOOT)["verdict"] == "support"
    vals = {"m": {"F": fly, "N1": beat, "N2": tie}}
    out = V.comparison(_row(), vals, BOOT)
    assert out["verdict"] == "null" and out["controls"]["N1"]["verdict"] == "support"
    row = _row(
        metric=["m", "k"], threshold={"m": 0.5, "k": 2.0}, inconclusive_floor={"m": 0.3, "k": 1.0}
    )
    vals = {
        "m": {"F": fly, "N1": tie, "N2": tie},
        "k": {"F": [f + 3 for f in fly], "N1": fly, "N2": fly},
    }
    assert V.comparison(row, vals, BOOT)["verdict"] == "support"


def test_smaller_is_better_metric_is_flipped():
    fly = [5.0, 5.1, 4.9, 5.0, 5.2, 4.8, 5.0, 5.1]
    worse = [x + 2.0 for x in fly]
    row = _row(metric="cifar100c_sev3_drop", against=["N1"], threshold=1.0, inconclusive_floor=0.5)
    vals = {"cifar100c_sev3_drop": {"F": fly, "N1": worse}}
    assert V.comparison(row, vals, BOOT)["verdict"] == "support"


def test_measurement_rules():
    a3 = {
        "share": [{"ff": 0.47, "lat": 0.40, "fb": 0.13}] * 8,
        "inhibitory_fraction": [{"lat": 0.4, "fb": 0.6 + 0.01 * i} for i in range(8)],
    }
    assert (
        V.RULES["within_10_points_of_fly_share_and_fb_more_inhibitory_than_lateral"](a3)[0]
        == "support"
    )
    falling = [[5.0, 4.6, 4.2, 3.9]] * 8
    assert (
        V.RULES["monotone_decrease_after_stem_across_seeds"]({"eff_channels_by_block": falling})[0]
        == "support"
    )
    flat = [[5.0, 4.0, 4.0, 4.0]] * 8
    assert (
        V.RULES["monotone_decrease_after_stem_across_seeds"]({"eff_channels_by_block": flat})[0]
        == "null"
    )
    b2 = {"r_unit_count": [-0.5] * 8, "r_stage": [0.1 + 0.01 * i for i in range(8)]}
    assert V.RULES["abs_r_unit_count_exceeds_abs_r_stage"](b2)[0] == "support"
    c3 = {"like_to_like": [{"r": 0.3, "ci": [0.2, 0.4], "control_p975": 0.05}] * 8}
    assert V.RULES["positive_r_ci_excludes_zero_and_control"](c3)[0] == "support"
