"""Summary of the late-mixing screen (hypotheses_ext2.yaml, docs/decisions.md 20 Nov).

Validation split only. Usage: python scripts/summarize_late_mix.py --epochs 30|100 [--out PATH]

Reads results/dev/c_late_mix/eval/*.json (written by scripts/dev_late_mix.py). --epochs 30 is
stage 1: the tables plus the gate, no verdict. --epochs 100 is stage 2: the same plus Y1, Y2 and
the descriptive gap Y3, tested only when R0, L1, L2 and R4 all have seeds 0 to 7.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from flyprior.stats.bootstrap import diff, mean_ci
from flyprior.util.config import RESULTS

EVAL = RESULTS / "dev" / "c_late_mix" / "eval"
ARMS = ["R0", "L1", "L2", "R4"]
SEEDS = tuple(range(8))
N_BOOT = 10_000
CLEAN_FLOOR = -0.2
GATE_POINTS = 2.0
METRICS = [
    "clean",
    "one_group_mean",
    "one_group_worst",
    "two_groups_mean",
    "one_group_noise",
    "haze",
    "one_group_haze",
]
LABEL = {
    "one_group_mean": "one-group mean (descriptive)",
    "one_group_worst": "one-group worst (descriptive)",
    "two_groups_mean": "two-group mean (gate, Y1-Y3)",
    "one_group_noise": "one group, noise fill (descriptive)",
    "haze": "haze +0.5 (descriptive)",
    "one_group_haze": "one group dropped under haze (descriptive)",
}


def arm_of(arm: str, overrides: list[str]) -> str:
    late = "++model.mix_stage=3" in overrides
    if arm == "C-dense-late":
        return "R4"
    return {"C-null": "L2", "C-fly": "L1"}[arm] if late else "R0"


def metrics(r: dict) -> dict[str, float]:
    return {
        "clean": r["clean"],
        "one_group_mean": r["one_group_mean_fill"]["mean"],
        "one_group_worst": r["one_group_mean_fill"]["worst"],
        "two_groups_mean": r["two_groups_mean_fill"],
        "one_group_noise": r["one_group_noise"]["mean"],
        "haze": r["haze"],
        "one_group_haze": r["one_group_haze"]["mean"],
    }


def load(epochs: int, eval_dir: Path = EVAL) -> dict[str, dict[int, dict]]:
    """arm -> seed -> eval record, with group dropout (group_drop 0.25) at `epochs`."""
    out: dict[str, dict[int, dict]] = {a: {} for a in ARMS}
    for p in sorted(eval_dir.glob("*.json")):
        r = json.loads(p.read_text())
        ov = r["overrides"]
        if r["epochs"] != epochs or "+explore.group_drop=0.25" not in ov:
            continue
        out[arm_of(r["arm"], ov)][r["seed"]] = r
    return out


def values(runs, seeds) -> dict[str, dict[str, list[float]]]:
    """metric -> arm -> per-seed list, seeds aligned across arms."""
    per = {a: [metrics(runs[a][s]) for s in seeds] for a in ARMS}
    return {k: {a: [m[k] for m in per[a]] for a in ARMS} for k in METRICS}


def gate(v) -> dict:
    """Stage-1 gate: the two-group mean of L1 exceeds that of R0 by >= 2.0 on every seed."""
    d = np.array(v["two_groups_mean"]["L1"]) - np.array(v["two_groups_mean"]["R0"])
    return {"per_seed": d.tolist(), "mean": float(d.mean()), "pass": bool((d >= GATE_POINTS).all())}


def verdict(mean: float, ci: tuple[float, float], extra: bool = True) -> str:
    if mean > 0 and ci[0] > 0 and extra:
        return "support"
    return "inconclusive" if mean > 0 else "null"


def y1(v) -> dict:
    mean, ci = diff(v["two_groups_mean"]["L1"], v["two_groups_mean"]["R0"], n=N_BOOT)
    clean = float(np.mean(np.array(v["clean"]["L1"]) - np.array(v["clean"]["R0"])))
    ok = clean >= CLEAN_FLOOR
    return {
        "mean": mean,
        "ci": ci,
        "clean_diff": clean,
        "clean_ok": ok,
        "verdict": verdict(mean, ci, ok),
    }


def y2(v) -> dict:
    mean, ci = diff(v["two_groups_mean"]["L1"], v["two_groups_mean"]["L2"], n=N_BOOT)
    return {"mean": mean, "ci": ci, "verdict": verdict(mean, ci)}


def fmt(mean: float, ci: tuple[float, float]) -> str:
    return f"{mean:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def diff_table(v, pairs: list[tuple[str, str]], title: str) -> list[str]:
    cols = [f"{a} - {b}" for a, b in pairs]
    out = ["", f"## {title}", "", "| condition | " + " | ".join(cols) + " |"]
    out.append("|---|" + "---|" * len(cols))
    for k in METRICS:
        cells = [fmt(*diff(v[k][a], v[k][b], n=N_BOOT)) for a, b in pairs]
        out.append(f"| {LABEL.get(k, k)} | " + " | ".join(cells) + " |")
    return out


def tables(runs, seeds, v) -> list[str]:
    out = ["## Arm by condition: mean over seeds [95% bootstrap interval, unit = seed]", ""]
    out += ["| condition | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for k in METRICS:
        row = " | ".join(fmt(*mean_ci(v[k][a], n=N_BOOT)) for a in ARMS)
        out.append(f"| {LABEL.get(k, k)} | {row} |")
    out += diff_table(v, [("L1", "R0"), ("L2", "R0"), ("R4", "R0")], "Paired difference against R0")
    out += diff_table(v, [("L1", "L2"), ("L1", "R4")], "Paired difference of L1 against L2 and R4")
    out += [
        "",
        "## Per seed",
        "",
        "| condition | arm | " + " | ".join(f"s{s}" for s in seeds) + " |",
    ]
    out.append("|---|---|" + "---|" * len(seeds))
    for k in METRICS:
        for a in ARMS:
            cells = " | ".join(f"{x:.2f}" for x in v[k][a])
            out.append(f"| {LABEL.get(k, k)} | {a} | {cells} |")
    return out


def budget_table(runs, seeds) -> list[str]:
    b = {a: runs[a][seeds[0]]["budget"] for a in ARMS}
    out = ["", "## Parameters and FLOPs (FLOPs as reported by torch.utils.flop_counter)", ""]
    out += ["| arm | params | vs R0 | FLOPs (G) | vs R0 |", "|---|---|---|---|---|"]
    for a in ARMS:
        dp = 100 * (b[a]["params"] / b["R0"]["params"] - 1)
        df = 100 * (b[a]["flops"] / b["R0"]["flops"] - 1)
        out.append(
            f"| {a} | {b[a]['params']:,} | {dp:+.2f}% | {b[a]['flops'] / 1e9:.4f} | {df:+.2f}% |"
        )
    pure = "; ".join(
        f"s{s}: {' + '.join(sorted(runs['L2'][s]['pure_groups'] or []))}" for s in seeds
    )
    return [*out, "", f"Pure groups drawn for L2 (R0 and L1 use coastal_atmos + visible): {pure}"]


def gate_text(g) -> list[str]:
    per = ", ".join(f"{x:+.2f}" for x in g["per_seed"])
    return [
        "",
        "## Stage-1 gate (a spending decision, not a claim)",
        "",
        f"Pass only if L1 exceeds R0 by at least {GATE_POINTS} points on the two-group mean on "
        f"each seed separately. L1 - R0 per seed: {per} (mean {g['mean']:+.2f}).",
        "",
        f"**Gate: {'PASS' if g['pass'] else 'FAIL, stop and report'}.**",
    ]


def stage2_text(v) -> list[str]:
    a, b = y1(v), y2(v)
    gap = diff(v["two_groups_mean"]["L1"], v["two_groups_mean"]["R4"], n=N_BOOT)
    holds = "holds" if a["clean_ok"] else "fails"
    return [
        "",
        "## Y1 (primary): L1 beats R0 on the two-group mean",
        "",
        f"- L1 - R0: {fmt(a['mean'], a['ci'])} points",
        f"- clean accuracy L1 - R0: {a['clean_diff']:+.2f} points ({holds}, floor {CLEAN_FLOOR})",
        f"- **Verdict Y1: {a['verdict']}**",
        "",
        "## Y2 (secondary): L1 beats L2 on the two-group mean",
        "",
        f"- L1 - L2: {fmt(b['mean'], b['ci'])} points",
        f"- **Verdict Y2: {b['verdict']}**",
        "",
        "## Y3 (descriptive): gap between L1 and R4 on the two-group mean",
        "",
        f"- L1 - R4: {fmt(*gap)} points. No verdict.",
    ]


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
    note = "" if complete else f" (INCOMPLETE: wanted {', '.join(map(str, want))})"
    head = [
        f"# Late mixing of the colour pairs in C-fly: stage {stage} ({args.epochs} epochs, "
        "group dropout in training)",
        "",
        "Exploratory, validation split only (EuroSAT, 2,700 images), dev runs, one machine. The "
        "registered C verdicts of hypotheses.yaml are unchanged. Hypotheses Y1 to Y3 are in "
        "hypotheses_ext2.yaml, locked before any run. Accuracies in percentage points; "
        f"seeds {', '.join(map(str, seeds))}{note}. Everything not labelled gate, Y1 or Y2 is "
        "descriptive.",
        "",
    ]
    body = tables(runs, seeds, v) + budget_table(runs, seeds)
    if stage == 1:
        body += gate_text(gate(v))
    elif complete:
        body += stage2_text(v)
    else:
        body += [
            "",
            "## Y1 and Y2",
            "",
            "Not tested: not all 32 runs (4 arms x seeds 0 to 7) are there.",
        ]
    out_path.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
