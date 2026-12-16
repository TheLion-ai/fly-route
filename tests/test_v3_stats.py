"""Unit tests for v3 Holm-Bonferroni and paired bootstrap tests."""

from __future__ import annotations

import pytest

from flyprior.stats.v3_stats import holm_bonferroni, paired_bootstrap_test


def test_holm_bonferroni_monotonic():
    res = holm_bonferroni([0.005, 0.04, 0.02])
    assert res[0]["p_holm"] == 0.015 and res[0]["reject"]
    assert res[2]["p_holm"] == 0.04 and res[2]["reject"]
    assert res[1]["p_holm"] == 0.04 and res[1]["reject"]

    res2 = holm_bonferroni([0.005, 0.03, 0.06])
    assert res2[0]["reject"] and not res2[1]["reject"] and not res2[2]["reject"]


def test_paired_bootstrap_test():
    a = [80.0, 81.0, 82.0, 80.5, 81.5, 82.5, 81.2, 81.8]
    b = [77.0, 78.2, 78.9, 77.4, 78.6, 79.1, 78.0, 78.7]
    out = paired_bootstrap_test(a, b)
    assert out["mean_diff"] > 2.5
    assert out["ci95"][0] > 0.0
    assert abs(out["p_raw"] - 2 / 256) < 1e-9

    out_dir = paired_bootstrap_test(a, b, alternative="greater")
    assert abs(out_dir["p_raw"] - 1 / 256) < 1e-9
    # At n=8 with m=10 directional contrasts, 8/8 win rejects Holm-Bonferroni (0.0391 <= 0.05)
    holm10 = holm_bonferroni([out_dir["p_raw"]] + [0.5] * 9)
    assert holm10[0]["reject"] is True


def test_holm_counts_contrasts_without_a_p_value():
    assert holm_bonferroni([0.01, 0.02], family_size=5)[0]["p_holm"] == 0.05
    assert holm_bonferroni([0.01, 0.02], family_size=5)[1]["p_holm"] == 0.08
    with pytest.raises(ValueError):
        holm_bonferroni([0.01, 0.02], family_size=1)
