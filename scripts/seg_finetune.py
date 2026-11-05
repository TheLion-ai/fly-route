"""Fine-tune a trained Principle B run on Oxford-IIIT Pet segmentation.

Usage: python scripts/seg_finetune.py --run results/runs/B-fly-s0.json
"""

import argparse
from pathlib import Path

from flyprior.train.seg_finetune import finetune
from flyprior.util.config import RESULTS, cfg_from_record
from flyprior.util.record import RunRecord


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    args = ap.parse_args()
    record = RunRecord.load(args.run)
    if record["principle"] != "B":
        raise SystemExit("the segmentation fine-tune is for Principle B runs")
    finetune(cfg_from_record(record), record, RESULTS / "checkpoints" / record["run_id"])


if __name__ == "__main__":
    main()
