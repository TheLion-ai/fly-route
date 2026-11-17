"""Tables of the validation-split C evaluations in results/dev_c/ (written by scripts/dev_c.py).

Usage: python scripts/dev_c_table.py [--epochs 30] [--base "<config label>"] [--seeds 0,1]

One row per configuration (arm plus its overrides, seed aside): the mean and the sample sd over
seeds of clean top-1, each single-group dropout, their mean and worst case, the pair mean and
worst, and the brightness and contrast mean and worst. With `--base`, the paired difference to
that configuration over the seeds they share, with a bootstrap 95% interval when there are at
least three (`flyprior.stats.bootstrap`). Everything is on the validation images.
"""

import argparse
import json
from collections import defaultdict

import numpy as np

from flyprior.stats.bootstrap import diff
from flyprior.util.config import RESULTS

DROP_KEYS = ("epochs", "post_freeze", "seed", "arm")
SHORT = {
    "++model.type=branch_towers": "C2",
    "++model.branch=visible": "",
    "++model.branch=coastal_atmos": "swap",
    "++model.width_ratio=1.9": "",
}
GROUPS = ("visible", "red_edge", "nir", "swir", "coastal_atmos")


def label(r: dict) -> str:
    parts = [
        SHORT.get(o, o.replace("++model.", "").replace("+explore.", "")) for o in r["overrides"]
    ]
    parts = [p for p in parts if p and not any(k in p for k in DROP_KEYS)]
    if parts[:1] == ["C2"]:
        return " ".join(parts)
    return " ".join([r["arm"], *parts])


def metrics(r: dict) -> dict:
    per = r["band_dropout"]["one_group"]["per_group"]
    return {
        "clean": r["clean"],
        **{f"-{g[:4]}": per[g] for g in GROUPS},
        "one": r["one_group"],
        "worst1": r["one_group_worst"],
        "two": r["two_groups"],
        "worst2": r["two_groups_worst"],
        "bc": r["brightness_contrast"]["mean"],
        "bc_worst": r["brightness_contrast"]["worst"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--base")
    ap.add_argument("--seeds", help="comma-separated; default every seed present")
    args = ap.parse_args()
    seeds = {int(s) for s in args.seeds.split(",")} if args.seeds else None

    rows = defaultdict(dict)  # label -> seed -> metrics
    for path in sorted((RESULTS / "dev_c").glob("*.json")):
        r = json.loads(path.read_text())
        if r["epochs"] == args.epochs and (seeds is None or r["seed"] in seeds):
            rows[label(r)][r["seed"]] = metrics(r)
    if not rows:
        raise SystemExit("no records")
    cols = list(next(iter(next(iter(rows.values())).values())))
    print("| Configuration | n | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for name, by_seed in rows.items():
        v = np.array([[m[c] for c in cols] for m in by_seed.values()])
        sd = v.std(axis=0, ddof=1) if len(v) > 1 else np.zeros(len(cols))
        cells = [f"{a:.2f} ± {s:.2f}" if len(v) > 1 else f"{a:.2f}" for a, s in zip(v.mean(0), sd)]
        print(f"| {name} | {len(v)} | " + " | ".join(cells) + " |")

    if args.base:
        base = rows[args.base]
        print(f"\nPaired difference to `{args.base}` (points; 95% bootstrap interval over seeds)\n")
        show = ("clean", "-visi", "one", "worst1", "two", "bc")
        print("| Configuration | seeds | " + " | ".join(show) + " |")
        print("|---|---|" + "---|" * len(show))
        for name, by_seed in rows.items():
            shared = sorted(set(by_seed) & set(base))
            if name == args.base or not shared:
                continue
            cells = []
            for c in show:
                a, b = [by_seed[s][c] for s in shared], [base[s][c] for s in shared]
                mean, (lo, hi) = diff(a, b)
                cells.append(
                    f"{mean:+.2f} [{lo:+.2f}, {hi:+.2f}]" if len(shared) > 2 else f"{mean:+.2f}"
                )
            print(f"| {name} | {len(shared)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
