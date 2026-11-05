"""The shared learning-rate sweep for one dataset (SPEC section 6.3).

Usage: python scripts/sweep_lr.py --dataset cifar100 --gpus 0,1

Trains the fly arm at seed 0 for the full epoch count at each LR in train.lr_grid, scores
each by final-epoch validation top-1, and writes the best into configs/harness.lr.yaml.
Every other arm of the principle inherits it. Records go to results/sweeps/.
"""

import argparse
import json

import yaml
from loguru import logger

from flyprior.train.queue import Job, python, run
from flyprior.util.config import CONFIG_DIR, FLY_ARM, RESULTS, compose, run_paths, to_run_cfg
from flyprior.util.record import RunRecord

FLY_FOR = {"cifar100": FLY_ARM["A"], "tiny_imagenet": FLY_ARM["B"], "eurosat": FLY_ARM["C"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(FLY_FOR))
    ap.add_argument("--gpus", default="0")
    args = ap.parse_args()
    ds, arm = args.dataset, FLY_FOR[args.dataset]
    grid = to_run_cfg(compose(arm, 0)).train.lr_grid
    runs = []
    for lr in grid:
        overrides = ["job=sweep", f"++train.lr.{ds}={lr}"]
        paths = run_paths(to_run_cfg(compose(arm, 0, overrides)), overrides)
        runs.append((lr, paths))
    jobs = [
        Job(
            p.run_id,
            [python("train.py", f"arm={arm}", "seed=0", "job=sweep", f"++train.lr.{ds}={lr}")],
        )
        for lr, p in runs
    ]
    run(jobs, args.gpus.split(","), RESULTS / "logs")
    scores = {}
    for lr, p in runs:
        rec = RunRecord.load(p.record)
        if not rec.get("timestamps", {}).get("finished"):
            raise SystemExit(f"{p.run_id} did not finish; re-run to resume it")
        scores[lr] = {
            "final_val_top1": rec["train"]["val_top1"][-1],
            "nan_events": rec["train"]["nan_events"],
            "record": str(p.record),
        }
    best = max(scores, key=lambda lr: scores[lr]["final_val_top1"])
    path = CONFIG_DIR / "harness.lr.yaml"
    content = yaml.safe_load(path.read_text())
    content["train"]["lr"][ds] = best
    path.write_text(
        "# One learning rate per dataset, written by scripts/sweep_lr.py from the "
        "validation sweep.\n" + yaml.safe_dump(content, sort_keys=True)
    )
    out = RESULTS / "summary" / f"lr_sweep_{ds}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"dataset": ds, "arm": arm, "best": best, "scores": scores}, indent=1) + "\n"
    )
    logger.info(f"{ds}: best lr {best} -> {path}; scores {scores}")


if __name__ == "__main__":
    main()
