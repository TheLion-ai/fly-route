"""One verdict per hypothesis row: support, inconclusive or null (SPEC section 13).

Comparison rows (A1, A2, B1, C1). For each metric and each control, the paired bootstrap
difference fly - control over seeds (control - fly for smaller-is-better metrics):
  support       CI excludes zero, mean >= threshold, and mean >= MDD
  inconclusive  not support, and mean >= the row's inconclusive floor
  null          otherwise
A row with several metrics ("... or ...") takes the best verdict over its metrics, per
control. A row with several controls takes the weakest verdict over its controls, so it
counts as support only if the fly arm beats every control it was registered against
(decided 4 Nov, docs/decisions.md). Per-control verdicts are always reported too.

Measurement rows (A3, B2, C2, C3) use the named rule in their `rule:` field; each rule is
a function below taking the per-seed measurements.
"""

import numpy as np

from flyprior.connectome.fly_reference import FLY
from flyprior.stats.bootstrap import diff, mean_ci
from flyprior.stats.power import mdd, pooled_sd

ORDER = {"null": 0, "inconclusive": 1, "support": 2}
LOWER_IS_BETTER = {"cifar100c_sev3_drop"}


def decide(
    mean_diff: float, ci: tuple[float, float], threshold: float, floor: float, min_detectable: float
) -> str:
    if ci[0] > 0 and mean_diff >= threshold and mean_diff >= min_detectable:
        return "support"
    if mean_diff >= floor:
        return "inconclusive"
    return "null"


def _per_metric(v, name):
    return v[name] if isinstance(v, dict) else v


def comparison(row: dict, values: dict[str, dict[str, list[float]]], boot: dict) -> dict:
    """`values[metric][arm]` is the per-seed list, seeds aligned across arms."""
    metrics = row["metric"] if isinstance(row["metric"], list) else [row["metric"]]
    per_control = {}
    for control in row["against"]:
        per_metric = {}
        for m in metrics:
            fly, ctl = values[m][row["arm"]], values[m][control]
            a, b = (ctl, fly) if m in LOWER_IS_BETTER else (fly, ctl)
            mean, ci = diff(a, b, paired=True, n=boot["n"], seed=0)
            sd = pooled_sd(fly, ctl)
            md = mdd(sd, n=len(fly))
            v = decide(
                mean,
                ci,
                _per_metric(row["threshold"], m),
                _per_metric(row["inconclusive_floor"], m),
                md,
            )
            per_metric[m] = {
                "mean_diff": mean,
                "ci": list(ci),
                "observed_sd": sd,
                "mdd": md,
                "mdd_assumed_sd": mdd(boot["sd_assumed"], n=len(fly)),
                "n_seeds": len(fly),
                "verdict": v,
            }
        best = max((r["verdict"] for r in per_metric.values()), key=ORDER.get)
        per_control[control] = {"verdict": best, "metrics": per_metric}
    verdict = min((r["verdict"] for r in per_control.values()), key=ORDER.get)
    return {"id": row["id"], "kind": "comparison", "verdict": verdict, "controls": per_control}


# Measurement rules. Each returns (verdict, details).


def within_10_points_of_fly_share_and_fb_more_inhibitory_than_lateral(m: dict) -> tuple:
    """A3 on A-free. `m`: share {ff, lat, fb} and inhibitory_fraction {lat, fb}, per seed.
    Support if the seed-mean share is within 10 points of 45/43/12 on every component and
    the feedback-minus-lateral inhibitory fraction has a CI above zero; inconclusive if one
    of the two holds; null if neither."""
    fly = dict(zip(("ff", "lat", "fb"), FLY["ff_lat_fb_share"]))
    share = {k: float(np.mean([s[k] for s in m["share"]])) for k in fly}
    near = all(abs(share[k] - fly[k]) <= 0.10 for k in fly)
    gap = [x["fb"] - x["lat"] for x in m["inhibitory_fraction"]]
    mean, ci = mean_ci(gap)
    sign = ci[0] > 0
    v = "support" if near and sign else "inconclusive" if near or sign else "null"
    return v, {
        "mean_share": share,
        "share_within_10_points": near,
        "fb_minus_lat_inhibitory": {"mean": mean, "ci": list(ci)},
    }


def abs_r_unit_count_exceeds_abs_r_stage(m: dict) -> tuple:
    """B2 on B-fly and B-shuffle seeds pooled. `m`: r_unit_count and r_stage per seed.
    Support if mean(|r_unit| - |r_stage|) has a CI above zero; null if the mean is not
    positive; inconclusive otherwise."""
    gap = [abs(u) - abs(s) for u, s in zip(m["r_unit_count"], m["r_stage"])]
    mean, ci = mean_ci(gap)
    v = "support" if ci[0] > 0 else "null" if mean <= 0 else "inconclusive"
    return v, {"abs_r_unit_minus_abs_r_stage": {"mean": mean, "ci": list(ci)}}


def monotone_decrease_after_stem_across_seeds(m: dict) -> tuple:
    """C2 on C-dense-early. `m`: eff_channels_by_block per seed (index 0 is the stem).
    Support if every seed's curve never rises after the stem and ends lower than it starts;
    inconclusive if only the seed-mean curve does; null otherwise (flat or increasing)."""

    def falls(curve):
        c = np.asarray(curve[1:], float)
        return bool(np.all(np.diff(c) <= 0) and c[-1] < c[0])

    curves = m["eff_channels_by_block"]
    each = [falls(c) for c in curves]
    mean_curve = np.mean(np.asarray(curves, float), axis=0)
    v = "support" if all(each) else "inconclusive" if falls(mean_curve) else "null"
    return v, {"seeds_monotone": sum(each), "n_seeds": len(each), "mean_curve": mean_curve.tolist()}


def positive_r_ci_excludes_zero_and_control(m: dict) -> tuple:
    """C3 on C-dense-early. `m`: like_to_like {r, ci, control_p975} per seed. A seed passes
    when r > 0 and its CI lies above both zero and the shuffled control's 97.5th percentile
    (SPEC section 11.4). Support if every seed passes; inconclusive if at least half do."""
    passes = [x["r"] > 0 and x["ci"][0] > max(0.0, x["control_p975"]) for x in m["like_to_like"]]
    v = "support" if all(passes) else "inconclusive" if sum(passes) >= len(passes) / 2 else "null"
    return v, {
        "seeds_passing": sum(passes),
        "n_seeds": len(passes),
        "mean_r": float(np.mean([x["r"] for x in m["like_to_like"]])),
    }


RULES = {
    f.__name__: f
    for f in (
        within_10_points_of_fly_share_and_fb_more_inhibitory_than_lateral,
        abs_r_unit_count_exceeds_abs_r_stage,
        monotone_decrease_after_stem_across_seeds,
        positive_r_ci_excludes_zero_and_control,
    )
}


def measurement(row: dict, measurements: dict) -> dict:
    v, details = RULES[row["rule"]](measurements)
    return {"id": row["id"], "kind": "measurement", "verdict": v, "details": details}
