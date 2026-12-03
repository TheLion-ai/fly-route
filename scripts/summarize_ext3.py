"""Summary tables of the group-dropout study (hypotheses_ext3.yaml, docs/decisions.md).

Usage: python scripts/summarize_ext3.py --split val|test [--out PATH]

--split val reads results/ext3/val/*.json (scripts/ext3_val.py) and writes
results/ext3/summary_val.md. --split test reads results/ext3/test/*.json (scripts/ext3_test.py)
and writes results/ext3/summary_test.md. Tables: arm by condition (mean over seeds, 95% bootstrap
interval over seeds), paired differences against C-fly, per-seed values, parameters and FLOPs.
The Z1 verdict and the Z2 differences follow hypotheses_ext3.yaml on whichever split is read;
the verdict of record is the test one.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from flyprior.stats.bootstrap import diff, mean_ci
from flyprior.util.config import RESULTS

EXT3 = RESULTS / "ext3"
ARMS = ["C-fly", "C-null", "C-dense-early", "C-dense-late"]
SEEDS = tuple(range(8))
N_BOOT = 10_000
BAND = 1.0
LABEL = {
    "clean": "clean top-1 (Z3)",
    "one_group_mean": "one group missing, mean (Z1)",
    "two_groups_mean": "two groups missing, mean (Z2)",
    "one_group_worst": "one group missing, worst group (Z3)",
    "noise": "one group replaced by noise (Z3, validation only)",
    "haze_drop": "haze with one group missing (Z3, validation only)",
}
HEADER_TEST = [
    "Pre-specified extension, test set used once. Registered C verdicts unchanged.",
    "A missing group is filled with its training mean, and group-dropout training uses the same "
    "fill. Noise and haze are conditions the models did not train on.",
]


def metrics(split: str, r: dict) -> dict[str, float]:
    if split == "val":
        return {
            "clean": r["clean"],
            "one_group_mean": r["one_group_mean_fill"]["mean"],
            "two_groups_mean": r["two_groups_mean_fill"],
            "one_group_worst": r["one_group_mean_fill"]["worst"],
            "noise": r["one_group_noise"]["mean"],
            "haze_drop": r["one_group_haze"]["mean"],
        }
    bd = r["test"]["band_dropout"]
    return {
        "clean": r["test"]["top1"],
        "one_group_mean": bd["one_group"]["mean"],
        "two_groups_mean": bd["two_groups"]["mean"],
        "one_group_worst": min(bd["one_group"]["per_group"].values()),
    }


def load(split: str, folder: Path | None = None) -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {a: {} for a in ARMS}
    for p in sorted((folder or EXT3 / split).glob("*.json")):
        r = json.loads(p.read_text())
        arm = r["arm"].removesuffix("-gd")
        if arm in out and r["arm"].endswith("-gd"):
            out[arm][r["seed"]] = r
    return out


def z1(v) -> dict:
    """Z1: every design's paired difference against C-fly has its 95% interval inside +-1.0."""
    comps = {}
    for a in ARMS[1:]:
        mean, ci = diff(v["one_group_mean"][a], v["one_group_mean"]["C-fly"], n=N_BOOT)
        comps[a] = {
            "mean": mean,
            "ci": ci,
            "inside": ci[0] >= -BAND and ci[1] <= BAND,
            "outside": ci[0] > BAND or ci[1] < -BAND,
        }
    if all(c["inside"] for c in comps.values()):
        verdict = "support"
    elif any(c["outside"] for c in comps.values()):
        verdict = "null"
    else:
        verdict = "inconclusive"
    return {"comparisons": comps, "verdict": verdict}


def fmt(mean: float, ci: tuple[float, float]) -> str:
    return f"{mean:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def build(split: str, runs, seeds) -> list[str]:
    first = metrics(split, runs["C-fly"][seeds[0]])
    keys = list(first)
    v = {k: {a: [metrics(split, runs[a][s])[k] for s in seeds] for a in ARMS} for k in keys}
    out = ["## Arm by condition: mean over seeds [95% bootstrap interval, unit = seed]", ""]
    out += ["| condition | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for k in keys:
        cells = " | ".join(fmt(*mean_ci(v[k][a], n=N_BOOT)) for a in ARMS)
        out.append(f"| {LABEL[k]} | {cells} |")
    out += ["", "## Paired difference against C-fly (arm minus C-fly, points)", ""]
    others = ARMS[1:]
    out += ["| condition | " + " | ".join(others) + " |", "|---|" + "---|" * len(others)]
    for k in keys:
        cells = " | ".join(fmt(*diff(v[k][a], v[k]["C-fly"], n=N_BOOT)) for a in others)
        out.append(f"| {LABEL[k]} | {cells} |")
    r = z1({"one_group_mean": v["one_group_mean"]})
    out += [
        "",
        f"## Z1 (primary) on the {split} split: one-group mean, equivalence band +-{BAND}",
        "",
    ]
    for a, c in r["comparisons"].items():
        where = "inside" if c["inside"] else "outside" if c["outside"] else "crosses"
        out.append(f"- {a} - C-fly: {fmt(c['mean'], c['ci'])}; the interval {where} +-{BAND}")
    out += ["", f"**Verdict Z1 ({split} split): {r['verdict']}**"]
    out += [
        "",
        "## Z2: two-group mean, paired differences against C-fly (no threshold, no verdict)",
        "",
    ]
    for a in others:
        out.append(
            f"- {a} - C-fly: "
            + fmt(*diff(v["two_groups_mean"][a], v["two_groups_mean"]["C-fly"], n=N_BOOT))
        )
    out += [
        "",
        "## Per seed",
        "",
        "| condition | arm | " + " | ".join(f"s{s}" for s in seeds) + " |",
    ]
    out.append("|---|---|" + "---|" * len(seeds))
    for k in keys:
        for a in ARMS:
            out.append(f"| {LABEL[k]} | {a} | " + " | ".join(f"{x:.2f}" for x in v[k][a]) + " |")
    return out


def budget_table(runs, seeds) -> list[str]:
    b = {a: runs[a][seeds[0]]["budget"] for a in ARMS}
    out = ["", "## Parameters and FLOPs (FLOPs as reported by torch.utils.flop_counter)", ""]
    out += ["| arm | params | vs C-fly | FLOPs (G) | vs C-fly |", "|---|---|---|---|---|"]
    for a in ARMS:
        dp = 100 * (b[a]["params"] / b["C-fly"]["params"] - 1)
        df = 100 * (b[a]["flops"] / b["C-fly"]["flops"] - 1)
        out.append(
            f"| {a} | {b[a]['params']:,} | {dp:+.2f}% | {b[a]['flops'] / 1e9:.4f} | {df:+.2f}% |"
        )
    return out


def effective_table(runs, seeds) -> list[str]:
    out = [
        "",
        "## Effective input band groups per tower (validation, first 256 images; descriptive)",
        "",
    ]
    out += ["| arm | mean over towers and seeds | per tower (mean over seeds) |", "|---|---|---|"]
    for a in ARMS:
        att = [runs[a][s].get("attribution") for s in seeds]
        if any(x is None for x in att):
            out.append(f"| {a} | not defined for this design | |")
            continue
        per = np.mean([[t["effective"] for t in x] for x in att], axis=0)
        out.append(f"| {a} | {per.mean():.2f} | {', '.join(f'{e:.2f}' for e in per)} |")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    runs = load(args.split)
    complete = all(s in runs[a] for a in ARMS for s in SEEDS)
    seeds = SEEDS if complete else sorted(set.intersection(*(set(runs[a]) for a in ARMS)))
    if not seeds:
        raise SystemExit("no seed has all four arms")
    name = "validation" if args.split == "val" else "test"
    head = [
        f"# Group-dropout study: all four designs trained with group dropout ({name} split)",
        "",
    ]
    if args.split == "test":
        head += [f"**{line}**" if i == 0 else line for i, line in enumerate(HEADER_TEST)] + [
            "The noise and haze conditions and the effective channels are in summary_val.md only: "
            "the registered test path (scripts/evaluate_final.py) does not compute them and was "
            "not modified.",
            "",
        ]
    note = "" if complete else f" INCOMPLETE: seeds {seeds} of {list(SEEDS)}."
    head += [
        f"Seeds {seeds[0]} to {seeds[-1]}, 100 epochs, final-epoch checkpoint, group dropout 0.25 "
        "for every arm, one workstation (plan: hypotheses_ext3.yaml, locked before "
        f"training).{note}",
        "",
    ]
    body = build(args.split, runs, seeds) + budget_table(runs, seeds)
    if args.split == "val":
        body += effective_table(runs, seeds)
    out = args.out or EXT3 / f"summary_{args.split}.md"
    out.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
