"""The recovery table (figure 5 data): which of the fly's statistics each trained arm shows.

Rows are the five fly statistics, columns every arm, cells the seed-mean measurement and
whether it is within the tolerance in hypotheses.yaml `recovery:`. "n/a" where the metric
does not apply to the arm (barcodes need several input groups; ERF is measured on B-fly and
B-shuffle).
"""

import numpy as np

from flyprior.connectome.fly_reference import FLY
from flyprior.util.config import ARMS


def _seed_values(runs, arm, fn):
    vals = [fn(r["connectome"]) for r in runs[arm].values() if r.get("connectome")]
    return [v for v in vals if v is not None]


def _falls(curve) -> bool:
    c = np.asarray(curve[1:], float)
    return bool(c.size > 1 and np.all(np.diff(c) <= 0) and c[-1] < c[0])


def recovery_table(runs: dict, tolerances: dict) -> list[dict]:
    fly_share = dict(zip(("ff", "lat", "fb"), FLY["ff_lat_fb_share"]))
    rows = []
    for arm in [a for arms in ARMS.values() for a in arms]:
        cell = {"arm": arm}
        shares = _seed_values(runs, arm, lambda c: c.get("share"))
        if shares:
            mean = {k: float(np.mean([s[k] for s in shares])) for k in fly_share}
            tol = tolerances["ff_lat_fb_share"]["tolerance_points"] / 100
            cell["ff_lat_fb_share"] = {
                "value": mean,
                "within": all(abs(mean[k] - fly_share[k]) <= tol for k in fly_share),
            }
        fb = _seed_values(runs, arm, lambda c: (c.get("inhibitory_fraction") or {}).get("fb"))
        if fb:
            v = float(np.mean(fb))
            cell["fb_inhibitory_fraction"] = {
                "value": v,
                "within": abs(v - FLY["fb_inhibitory"])
                <= tolerances["fb_inhibitory_fraction"]["tolerance"],
            }
        erf = _seed_values(runs, arm, lambda c: c.get("erf"))
        if erf:
            ru = float(np.mean([e["r_unit_count"] for e in erf]))
            rs = float(np.mean([e["r_stage"] for e in erf]))
            cell["rf_corr_sign_pattern"] = {
                "value": {"r_unit_count": ru, "r_stage": rs},
                "within": abs(ru) > abs(rs),
            }
        curves = _seed_values(runs, arm, lambda c: c.get("eff_channels_by_block"))
        if curves:
            mean_curve = np.mean(np.asarray(curves, float), axis=0).tolist()
            cell["eff_channels_narrowing"] = {"value": mean_curve, "within": _falls(mean_curve)}
        ltl = _seed_values(runs, arm, lambda c: c.get("like_to_like"))
        if ltl:
            r = float(np.mean([x["r"] for x in ltl]))
            cell["like_to_like"] = {
                "value": r,
                "within": all(x["r"] > 0 and x["ci"][0] > 0 for x in ltl),
            }
        rows.append(cell)
    return rows
