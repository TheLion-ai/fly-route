"""Stage 3 of the group-dropout study (hypotheses_ext3.yaml): the test set, once per run.

Usage: python scripts/ext3_test.py

Refuses to start unless results/ext3/summary_val.md is committed and unchanged, all 32 runs
(four arms, seeds 0 to 7) are finished clean runs, and none has a `test` result yet. It then calls
the registered entrypoint, scripts/evaluate_final.py, once for each run, on the final-epoch
checkpoint; that entrypoint and the repo's test guard do the evaluation and write the record's
write-once `test` field. This script touches no test data itself and does not change the guard. A
run whose evaluation fails is written to results/ext3/test/FAILED.txt and is not retried. For each
run that succeeded it saves the record's `test` field to results/ext3/test/<run_id>.json.
"""

import json
import subprocess
import sys
from pathlib import Path

from flyprior.util.config import RESULTS

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["C-fly-gd", "C-null-gd", "C-dense-early-gd", "C-dense-late-gd"]
SEEDS = range(8)
OUT = RESULTS / "ext3" / "test"
SUMMARY = RESULTS / "ext3" / "summary_val.md"


def git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def preconditions() -> list[Path]:
    rel = SUMMARY.relative_to(ROOT).as_posix()
    if not SUMMARY.exists() or not git("ls-files", "--", rel):
        sys.exit(f"{rel} is not committed: stage 3 starts only after the validation summary is")
    if git("status", "--porcelain", "--", rel):
        sys.exit(f"{rel} has uncommitted changes")
    paths = []
    for arm in ARMS:
        for seed in SEEDS:
            p = RESULTS / "runs" / f"{arm}-s{seed}.json"
            if not p.exists():
                sys.exit(f"missing run record {p.name}")
            rec = json.loads(p.read_text())
            if rec.get("kind") != "runs" or not rec.get("timestamps", {}).get("finished"):
                sys.exit(f"{p.name} is not a finished clean run")
            if rec.get("test") is not None:
                sys.exit(f"{p.name} already has a test result; test sets are touched once")
            paths.append(p)
    return paths


def main() -> None:
    paths = preconditions()
    OUT.mkdir(parents=True, exist_ok=True)
    failed = []
    for p in paths:
        run_id = p.stem
        proc = subprocess.run(
            [sys.executable, "scripts/evaluate_final.py", "--run", str(p)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            failed.append(f"{run_id}: exit {proc.returncode}\n{proc.stderr[-1500:]}")
            print("FAILED", run_id)
            continue
        rec = json.loads(p.read_text())
        val = RESULTS / "ext3" / "val" / f"{run_id}.json"
        budget = json.loads(val.read_text())["budget"] if val.exists() else None
        out = {
            "run_id": run_id,
            "arm": rec["arm"],
            "seed": rec["seed"],
            "checkpoint": "final.pt (final epoch)",
            "test": rec["test"],
            "budget": budget,
        }
        (OUT / f"{run_id}.json").write_text(json.dumps(out, indent=1) + "\n")
        print("tested", run_id, round(rec["test"]["top1"], 2))
    if failed:
        (OUT / "FAILED.txt").write_text("\n\n".join(failed) + "\n", encoding="utf-8")
        print(f"{len(failed)} run(s) failed; reported in {OUT / 'FAILED.txt'}, not retried")


if __name__ == "__main__":
    main()
