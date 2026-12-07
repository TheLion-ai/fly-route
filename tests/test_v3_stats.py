"""Unit tests for v3 Holm-Bonferroni and paired bootstrap tests."""

from __future__ import annotations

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
    assert out["p_raw"] < 0.01
