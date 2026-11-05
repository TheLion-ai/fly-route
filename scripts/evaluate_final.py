"""Evaluate one trained model on its test set, once (CLAUDE.md rule 4, SPEC section 12).

Usage: python scripts/evaluate_final.py --run results/runs/A-fly-s0.json

The only entrypoint that passes final=True. Writes the record's write-once `test` field (and
for Principle B `segmentation.pet_miou`). Only clean runs (results/runs/) are evaluated.
"""

import argparse
from pathlib import Path

from flyprior.eval.final import evaluate
from flyprior.util.config import RESULTS
from flyprior.util.record import RunRecord


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    args = ap.parse_args()
    record = RunRecord.load(args.run)
    evaluate(record, RESULTS / "checkpoints" / record["run_id"])


if __name__ == "__main__":
    main()
