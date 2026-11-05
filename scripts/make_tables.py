"""Verdicts, per-principle tables, the recovery table, and the long-or-short gate.

Usage:
  python scripts/make_tables.py                     all tables; fails on any row without data
  python scripts/make_tables.py --gate              report the 14 Nov gate criteria only
  python scripts/make_tables.py --no-fly-comparison drop the fly-value columns (fallback)

Reads only results/runs/*.json (post-freeze runs excluded). Writes results/tables/ and
results/summary/verdicts.json. Every number in a table is a mean with its 95% bootstrap CI.
"""

import argparse
import csv
import json
import subprocess
import sys

import yaml
from loguru import logger

from flyprior.report.records import load_runs
from flyprior.report.recovery import recovery_table
from flyprior.report.tables import gate, principle_table, verdicts
from flyprior.util.config import ARMS, RESULTS, ROOT


def write_table(rows: list[dict], stem: str) -> None:
    out = RESULTS / "tables"
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += [
        "| " + " | ".join("" if r.get(k) is None else str(r[k]) for k in keys) + " |" for r in rows
    ]
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--no-fly-comparison", action="store_true")
    args = ap.parse_args()
    hyp = yaml.safe_load((ROOT / "hypotheses.yaml").read_text())
    runs = load_runs()
    rows = verdicts(hyp, runs)

    if args.gate:
        matches = {
            p: subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "check_match.py"), "--principle", p],
                cwd=ROOT,
                capture_output=True,
            ).returncode
            == 0
            for p in ARMS
        }
        print(json.dumps(gate(rows, runs, matches), indent=1))
        print("The decision is human; record it in docs/decisions.md.")
        return

    for p in ARMS:
        write_table(principle_table(p, runs, not args.no_fly_comparison), f"table_{p}")
    rec = recovery_table(runs, hyp["recovery"])
    write_table(
        [
            {
                "arm": r["arm"],
                **{
                    k: f"{v['value']} ({'within' if v['within'] else 'outside'})"
                    for k, v in r.items()
                    if k != "arm"
                },
            }
            for r in rec
        ],
        "recovery",
    )
    (RESULTS / "summary").mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary" / "verdicts.json").write_text(
        json.dumps(
            {"verdicts": rows, "recovery": rec, "fly_comparison": not args.no_fly_comparison},
            indent=1,
        )
        + "\n"
    )
    for v in rows:
        logger.info(f"{v['id']}: {v['verdict']}")
    missing = [v["id"] for v in rows if v["verdict"] == "missing"]
    if missing:
        sys.exit(f"no verdict for {missing}: their data is not complete for all eight seeds")


if __name__ == "__main__":
    main()
