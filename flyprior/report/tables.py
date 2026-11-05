"""Verdicts, per-principle tables, and the long-or-short gate (SPEC sections 13, 15.3, 17).

Everything is computed from run records (flyprior.report.records). A hypothesis row whose
data is not complete for all eight seeds gets the status `missing` instead of a verdict;
scripts/make_tables.py fails on any `missing` row unless it is only reporting the gate.
"""

import numpy as np

from flyprior.connectome.fly_reference import FLY
from flyprior.report.records import complete, per_seed
from flyprior.stats.bootstrap import mean_ci
from flyprior.stats.verdict import comparison, measurement
from flyprior.util.config import ARMS
from flyprior.util.seed import SEEDS

PRIMARY = {"A": "cifar100_top1", "B": "tinyimagenet_top1", "C": "eurosat_top1"}
ROBUST = {
    "A": "cifar100c_sev3_drop",
    "B": "tinyimagenet_downsample_2x_top1",
    "C": "eurosat_top1_one_group_dropped",
}
EXTRA = {"B": ["pet_miou"], "C": ["eurosat_top1_two_groups_dropped"]}


def _connectome(runs: dict, arm: str, key: str) -> list | None:
    """Per-seed values of a connectome field, in seed order, or None if any seed lacks it."""
    vals = [(runs[arm].get(s) or {}).get("connectome") or {} for s in SEEDS]
    out = [v.get(key) for v in vals]
    return None if any(x is None for x in out) else out


def measurements_for(row: dict, runs: dict) -> dict | None:
    arms = row["arm"] if isinstance(row["arm"], list) else [row["arm"]]
    rule = row["rule"]
    if rule.startswith("within_10_points"):
        share = _connectome(runs, arms[0], "share")
        inh = _connectome(runs, arms[0], "inhibitory_fraction")
        return (
            None if share is None or inh is None else {"share": share, "inhibitory_fraction": inh}
        )
    if rule == "abs_r_unit_count_exceeds_abs_r_stage":
        erf = [_connectome(runs, a, "erf") for a in arms]
        if any(e is None for e in erf):
            return None
        cells = [x for e in erf for x in e]
        return {
            "r_unit_count": [c["r_unit_count"] for c in cells],
            "r_stage": [c["r_stage"] for c in cells],
        }
    if rule == "monotone_decrease_after_stem_across_seeds":
        curves = _connectome(runs, arms[0], "eff_channels_by_block")
        return None if curves is None else {"eff_channels_by_block": curves}
    if rule == "positive_r_ci_excludes_zero_and_control":
        ltl = _connectome(runs, arms[0], "like_to_like")
        return None if ltl is None else {"like_to_like": ltl}
    raise KeyError(rule)


def verdicts(hyp: dict, runs: dict) -> list[dict]:
    boot = {"n": hyp["ci"]["n"], "sd_assumed": hyp["mdd"]["sd_assumed"]}
    out = []
    for row in hyp["hypotheses"]:
        if row["kind"] == "comparison":
            metrics = row["metric"] if isinstance(row["metric"], list) else [row["metric"]]
            values = {
                m: {a: complete(runs, a, m) for a in [row["arm"], *row["against"]]} for m in metrics
            }
            if any(v is None for per in values.values() for v in per.values()):
                out.append({"id": row["id"], "kind": "comparison", "verdict": "missing"})
            else:
                out.append(comparison(row, values, boot))
        else:
            m = measurements_for(row, runs)
            out.append(
                {"id": row["id"], "kind": "measurement", "verdict": "missing"}
                if m is None
                else measurement(row, m)
            )
    return out


def _fmt(values: list[float]) -> str:
    if not values:
        return "n/a"
    mean, (lo, hi) = mean_ci(values)
    return f"{mean:.2f} [{lo:.2f}, {hi:.2f}] (n={len(values)})"


def _mean_conn(runs: dict, arm: str, fn) -> float | None:
    vals = [fn(r["connectome"]) for r in runs[arm].values() if r.get("connectome")]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def principle_table(p: str, runs: dict, fly_comparison: bool = True) -> list[dict]:
    rows = []
    for arm in ARMS[p]:
        recs = list(runs[arm].values())
        b = recs[0]["budget"] if recs else {}
        row = {
            "arm": arm,
            "seeds": len(recs),
            "params": b.get("params"),
            "flops": b.get("flops"),
            "d_params": (b.get("match") or {}).get("delta_params"),
            "d_flops": (b.get("match") or {}).get("delta_flops"),
            "matched_on": "+".join((b.get("match") or {}).get("dims") or []) or "target",
        }
        for name in [PRIMARY[p], ROBUST[p], *EXTRA.get(p, [])]:
            row[name] = _fmt(list(per_seed(runs, arm, name).values()))
        if p == "A":
            for i, k in enumerate(("ff", "lat", "fb")):
                v = _mean_conn(runs, arm, lambda c, k=k: (c.get("share") or {}).get(k))
                row[f"share_{k}"] = None if v is None else round(100 * v, 1)
                if fly_comparison:
                    row[f"fly_share_{k}"] = 100 * FLY["ff_lat_fb_share"][i]
            v = _mean_conn(runs, arm, lambda c: (c.get("inhibitory_fraction") or {}).get("fb"))
            row["fb_inhibitory"] = v
            if fly_comparison:
                row["fly_fb_inhibitory"] = FLY["fb_inhibitory"]
        if p == "B":
            for k, fk in (("r_unit_count", "rf_corr_unit_count"), ("r_stage", "rf_corr_layer")):
                row[f"erf_{k}"] = _mean_conn(runs, arm, lambda c, k=k: (c.get("erf") or {}).get(k))
                if fly_comparison:
                    row[f"fly_{fk}"] = FLY[fk]
        if p == "C":
            row["eff_channels_last_block"] = _mean_conn(
                runs, arm, lambda c: (c.get("eff_channels_by_block") or [None])[-1]
            )
            row["like_to_like_r"] = _mean_conn(
                runs, arm, lambda c: (c.get("like_to_like") or {}).get("r")
            )
            if fly_comparison:
                row["fly_eff_channels"] = (
                    f"{FLY['eff_channels_optic_lobe']} -> {FLY['eff_channels_central_brain']}"
                )
        rows.append(row)
    return rows


def gate(verdict_rows: list[dict], runs: dict, matches_ok: dict[str, bool]) -> dict:
    """SPEC 15.3. The decision is human; this only reports the criteria."""
    complete_p = {
        p: all(
            set(runs[a]) == set(SEEDS) and all(r.get("test") for r in runs[a].values())
            for a in ARMS[p]
        )
        for p in ARMS
    }
    by_id = {v["id"]: v for v in verdict_rows}

    def excludes_zero(v):
        if v.get("kind") == "comparison" and "controls" in v:
            return any(
                m["ci"][0] > 0 for c in v["controls"].values() for m in c["metrics"].values()
            )
        return v.get("verdict") == "support"

    pairs = {"A": ("A1", "A2"), "B": ("B1", "B2"), "C": ("C1", "C2")}
    signal = {
        p: any(excludes_zero(by_id[i]) for i in ids if i in by_id) for p, ids in pairs.items()
    }
    recovery_done = all(
        by_id[i]["verdict"] != "missing" for i in ("A3", "B2", "C2", "C3") if i in by_id
    )
    go_long = (all(complete_p.values()) and any(signal.values())) or recovery_done
    go_short = not all(complete_p.values()) or not all(matches_ok.values())
    return {
        "complete_8_seeds": complete_p,
        "ci_excludes_zero_in_pair": signal,
        "recovery_table_complete": recovery_done,
        "matchers_ok": matches_ok,
        "criteria_for_long": go_long,
        "criteria_for_short": go_short,
    }
