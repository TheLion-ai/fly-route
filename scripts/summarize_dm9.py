"""Summary of the Dm9 screen (hypotheses_ext.yaml, docs/decisions.md 20 Nov). Validation split only.

Usage: python scripts/summarize_dm9.py --epochs 30|100 [--out results/dev/c_dm9/summary.md]

Reads results/dev/c_dm9/eval/*.json (written by scripts/dev_dm9.py) of the regime-B runs at the
given epoch count. --epochs 30 is stage 1: the table plus the gate, no verdict. --epochs 100 is
stage 2: the same plus X1 and X2, tested only when R0 to R3 have all of seeds 0 to 7.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from flyprior.stats.bootstrap import diff, mean_ci
from flyprior.util.config import RESULTS

EVAL = RESULTS / "dev" / "c_dm9" / "eval"
POOL = {"shared": "R1", "self": "R2", "shuffled": "R3"}
ARMS = ["R0", "R1", "R2", "R3"]
SEEDS = tuple(range(8))
N_BOOT = 10_000
CLEAN_FLOOR = -0.2
GATE_POINTS = 2.0
UNTRAINED = ("raw_zero", "noise", "haze")
METRICS = [
    "clean",
    "one_group_mean",
    "one_group_worst",
    "two_groups_mean",
    "raw_zero",
    "noise",
    "haze",
    "untrained_mean",
    "gain_0.7",
    "gain_1.3",
]
LABEL = {
    "one_group_mean": "one-group mean (descriptive)",
    "one_group_worst": "one-group worst (descriptive)",
    "two_groups_mean": "two-group mean (X1)",
    "raw_zero": "raw-zero fill (X2)",
    "noise": "noise fill (X2)",
    "haze": "haze +0.5 (X2)",
    "untrained_mean": "untrained mean (gate)",
}


def arm_of(overrides: list[str]) -> str:
    for o in overrides:
        if o.startswith("++model.dm9="):
            return POOL[o.split("=", 1)[1]]
    return "R0"


def metrics(r: dict) -> dict[str, float]:
    m = {
        "clean": r["clean"],
        "one_group_mean": r["one_group_mean_fill"]["mean"],
        "one_group_worst": r["one_group_mean_fill"]["worst"],
        "two_groups_mean": r["two_groups_mean_fill"],
        "raw_zero": r["one_group_raw_zero"]["mean"],
        "noise": r["one_group_noise"]["mean"],
        "haze": r["shifts"]["haze_0.5"],
        "gain_0.7": r["shifts"]["gain_0.7"],
        "gain_1.3": r["shifts"]["gain_1.3"],
    }
    m["untrained_mean"] = float(np.mean([m[k] for k in UNTRAINED]))
    for k in UNTRAINED:
        m[f"loss_{k}"] = m["clean"] - m[k]
    return m


def load(epochs: int, eval_dir: Path = EVAL) -> dict[str, dict[int, dict]]:
    """arm -> seed -> eval record, regime B (group_drop 0.25) at `epochs`."""
    out: dict[str, dict[int, dict]] = {a: {} for a in ARMS}
    for p in sorted(eval_dir.glob("*.json")):
        r = json.loads(p.read_text())
        ov = r["overrides"]
        if r["epochs"] != epochs or "+explore.group_drop=0.25" not in ov:
            continue
        out[arm_of(ov)][r["seed"]] = r
    return out


def values(runs, seeds) -> dict[str, dict[str, list[float]]]:
    """metric -> arm -> per-seed list, seeds aligned across arms."""
    per = {a: [metrics(runs[a][s]) for s in seeds] for a in ARMS}
    return {k: {a: [m[k] for m in per[a]] for a in ARMS} for k in per["R0"][0]}


def gate(v, seeds) -> dict:
    """Stage-1 gate: R1 above R2 and R3 by >= 2.0 on average and on each seed, on either metric."""
    res = {}
    for metric in ("two_groups_mean", "untrained_mean"):
        rows = {}
        for ctl in ("R2", "R3"):
            d = np.array(v[metric]["R1"]) - np.array(v[metric][ctl])
            rows[ctl] = {
                "per_seed": d.tolist(),
                "mean": float(d.mean()),
                "ok": bool(d.mean() >= GATE_POINTS and (d > 0).all()),
            }
        res[metric] = {**rows, "pass": all(r["ok"] for r in rows.values())}
    res["pass"] = any(res[m]["pass"] for m in ("two_groups_mean", "untrained_mean"))
    return res


def verdict(mean: float, ci: tuple[float, float]) -> str:
    return "support" if mean > 0 and ci[0] > 0 else "inconclusive" if mean > 0 else "null"


def x1(v) -> dict:
    comps = {
        c: diff(v["two_groups_mean"]["R1"], v["two_groups_mean"][c], n=N_BOOT) for c in ("R2", "R3")
    }
    clean = float(np.mean(np.array(v["clean"]["R1"]) - np.array(v["clean"]["R0"])))
    both = all(m > 0 and ci[0] > 0 for m, ci in comps.values())
    pos = all(m > 0 for m, _ in comps.values())
    ok = clean >= CLEAN_FLOOR
    return {
        "comparisons": comps,
        "clean_diff": clean,
        "clean_ok": ok,
        "verdict": "support" if both and ok else "inconclusive" if pos else "null",
    }


def x2(v) -> dict:
    out = {}
    for k in UNTRAINED:
        mean, ci = diff(v[f"loss_{k}"]["R2"], v[f"loss_{k}"]["R1"], n=N_BOOT)
        out[k] = {"mean": mean, "ci": ci, "verdict": verdict(mean, ci)}
    return out


def fmt(mean: float, ci: tuple[float, float]) -> str:
    return f"{mean:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def tables(runs, seeds, v) -> list[str]:
    out = ["## Arm by condition: mean over seeds [95% bootstrap interval, unit = seed]", ""]
    out += ["| condition | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for k in METRICS:
        name = LABEL.get(k, k)
        out.append(
            f"| {name} | " + " | ".join(fmt(*mean_ci(v[k][a], n=N_BOOT)) for a in ARMS) + " |"
        )
    for ref in ("R0", "R2"):
        out += ["", f"## Paired difference against {ref} (arm minus {ref}, points)", ""]
        arms = [a for a in ARMS if a != ref]
        out += ["| condition | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        for k in METRICS:
            cells = [fmt(*diff(v[k][a], v[k][ref], n=N_BOOT)) for a in arms]
            out.append(f"| {LABEL.get(k, k)} | " + " | ".join(cells) + " |")
    out += [
        "",
        "## Per seed",
        "",
        "| condition | arm | " + " | ".join(f"s{s}" for s in seeds) + " |",
    ]
    out.append("|---|---|" + "---|" * len(seeds))
    for k in METRICS:
        for a in ARMS:
            out.append(
                f"| {LABEL.get(k, k)} | {a} | " + " | ".join(f"{x:.2f}" for x in v[k][a]) + " |"
            )
    return out


def budget_table(runs, seeds) -> list[str]:
    b = {a: runs[a][seeds[0]]["budget"] for a in ARMS}
    out = ["", "## Parameters and FLOPs (FLOPs as reported by torch.utils.flop_counter)", ""]
    out += ["| arm | params | vs R0 | FLOPs (G) | vs R0 |", "|---|---|---|---|---|"]
    for a in ARMS:
        dp = 100 * (b[a]["params"] / b["R0"]["params"] - 1)
        df = 100 * (b[a]["flops"] / b["R0"]["flops"] - 1)
        out.append(
            f"| {a} | {b[a]['params']:,} | {dp:+.3f}% | {b[a]['flops'] / 1e9:.4f} | {df:+.3f}% |"
        )
    return out


def coefficient_tables(runs, seeds) -> list[str]:
    out = [
        "",
        "## Learned a_k (mean over the 20 channels of each tower; per seed, then averaged)",
        "",
    ]
    out += ["| arm | tower | mean a_k | mean abs | max abs | fraction positive | sign by seed |"]
    out += ["|---|---|---|---|---|---|---|"]
    for a in ARMS[1:]:
        towers = [c["tower"] for c in runs[a][seeds[0]]["coefficients"]]
        for t, name in enumerate(towers):
            cs = [runs[a][s]["coefficients"][t] for s in seeds]
            signs = "".join("+" if c["mean"] > 0 else "-" for c in cs)
            out.append(
                f"| {a} | {name} | {np.mean([c['mean'] for c in cs]):+.4f} "
                f"| {np.mean([c['mean_abs'] for c in cs]):.4f} "
                f"| {np.mean([c['max_abs'] for c in cs]):.4f} "
                f"| {np.mean([c['frac_positive'] for c in cs]):.2f} | {signs} |"
            )
    out += [
        "",
        "## Effective input band groups per tower (exp of the entropy of the input-gradient ",
    ]
    out[-1] += "share, mean over seeds; 1 = one group, 5 = all five)"
    out += ["", "| arm | " + " | ".join(t["tower"] for t in _towers(runs, seeds)) + " |"]
    out.append("|---|" + "---|" * 5)
    for a in ARMS:
        eff = np.mean([[t["effective"] for t in runs[a][s]["attribution"]] for s in seeds], axis=0)
        out.append(f"| {a} | " + " | ".join(f"{e:.2f}" for e in eff) + " |")
    return out


def _towers(runs, seeds):
    return [{"tower": n} for n in runs["R1"][seeds[0]]["attribution"][0]["share"]]


def stage1_text(g) -> list[str]:
    out = ["", "## Stage-1 gate (a spending decision, not a claim)", ""]
    out += [
        f"Pass if R1 exceeds both R2 and R3 by at least {GATE_POINTS} points on average over the "
        "two seeds, with R1 above each on both seeds, on the two-group mean or the untrained mean.",
        "",
        "| metric | R1 - R2 mean (per seed) | R1 - R3 mean (per seed) | pass |",
        "|---|---|---|---|",
    ]
    for m in ("two_groups_mean", "untrained_mean"):
        cells = [
            f"{g[m][c]['mean']:+.2f} ({', '.join(f'{x:+.2f}' for x in g[m][c]['per_seed'])})"
            for c in ("R2", "R3")
        ]
        out.append(f"| {LABEL[m]} | {cells[0]} | {cells[1]} | {'yes' if g[m]['pass'] else 'no'} |")
    out += ["", f"**Gate: {'PASS' if g['pass'] else 'FAIL, stop and report'}.**"]
    return out


def stage2_text(v) -> list[str]:
    r1 = x1(v)
    out = ["", "## X1 (primary): R1 beats R2 and R3 on the two-group mean, regime B", ""]
    for c, (m, ci) in r1["comparisons"].items():
        out.append(f"- R1 - {c}: {fmt(m, ci)} points")
    out += [
        f"- clean accuracy R1 - R0: {r1['clean_diff']:+.2f} points "
        f"({'holds' if r1['clean_ok'] else 'fails'}, floor {CLEAN_FLOOR})",
        f"- **Verdict X1: {r1['verdict']}**",
        "",
        "## X2 (secondary): R1 loses less than R2 on the untrained conditions, each separately",
        "",
        "| condition | R2 - R1 on the loss (clean minus condition) | verdict |",
        "|---|---|---|",
    ]
    for k, r in x2(v).items():
        out.append(f"| {k} | {fmt(r['mean'], r['ci'])} | {r['verdict']} |")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    stage = 1 if args.epochs == 30 else 2
    out_path = args.out or EVAL.parent / ("summary_stage1.md" if stage == 1 else "summary.md")
    runs = load(args.epochs)
    want = (0, 1) if stage == 1 else SEEDS
    complete = all(s in runs[a] for a in ARMS for s in want)
    seeds = want if complete else sorted(set.intersection(*(set(runs[a]) for a in ARMS)))
    if not seeds:
        raise SystemExit("no seed has all four arms evaluated")
    v = values(runs, seeds)
    head = [
        f"# Dm9 shared feedback in the C towers: stage {stage} ({args.epochs} epochs, regime B)",
        "",
        "Exploratory, validation split only (EuroSAT, 2,700 images), dev runs, one machine. The "
        "registered C verdicts of hypotheses.yaml are unchanged. Hypotheses X1 and X2 are in "
        "hypotheses_ext.yaml, locked before any run. Accuracies in percentage points; "
        f"seeds {', '.join(map(str, seeds))}"
        + ("" if complete else f" (INCOMPLETE: wanted {', '.join(map(str, want))})")
        + ". Everything not labelled X1, X2 or gate is descriptive.",
        "",
    ]
    body = tables(runs, seeds, v) + budget_table(runs, seeds) + coefficient_tables(runs, seeds)
    if stage == 1:
        body += stage1_text(gate(v, seeds))
    elif complete:
        body += stage2_text(v)
    else:
        body += [
            "",
            "## X1 and X2",
            "",
            "Not tested: the 32 runs R0 to R3 x seeds 0 to 7 are not all there.",
        ]
    out_path.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
