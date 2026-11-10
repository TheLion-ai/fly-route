"""The shared learning-rate sweep for one dataset (SPEC section 6.3).

Usage: python scripts/sweep_lr.py --dataset cifar100 --gpus 0,1
       python scripts/sweep_lr.py --dataset cifar100 --lr_index 0   one grid LR (one SLURM job)

Trains the fly arm at seed 0 for the full epoch count at each LR in train.lr_grid, scores
each by final-epoch validation top-1, and writes the best into configs/harness.lr.yaml.
Every other arm of the principle inherits it. Records go to results/sweeps/. With
--lr_index only that LR trains; the scoring runs once every LR of the grid has finished, so
the last of the per-LR jobs to finish writes the result.
"""

import argparse
import json

import yaml
from loguru import logger

from flyprior.train.queue import Job, python, run
from flyprior.util.config import CONFIG_DIR, FLY_ARM, RESULTS, compose, run_paths, to_run_cfg
from flyprior.util.record import RunRecord

FLY_FOR = {"cifar100": FLY_ARM["A"], "tiny_imagenet": FLY_ARM["B"], "eurosat": FLY_ARM["C"]}


def finished(record) -> bool:
    return record.exists() and bool(RunRecord.load(record).get("timestamps", {}).get("finished"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(FLY_FOR))
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--lr_index", type=int, default=None, help="train only train.lr_grid[i]")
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
    if args.lr_index is not None:
        jobs = [jobs[args.lr_index]]
    run(jobs, args.gpus.split(","), RESULTS / "logs")
    if failed := [j.name for j in jobs if j.status == "failed"]:
        raise SystemExit(f"{failed} failed; see results/logs/; re-run to resume")
    unfinished = [p.run_id for _, p in runs if not finished(p.record)]
    if unfinished and args.lr_index is not None:
        logger.info(f"{ds}: waiting for {unfinished}; the last LR to finish scores the sweep")
        return
    if unfinished:
        raise SystemExit(f"{unfinished} did not finish; re-run to resume")
    scores = {}
    for lr, p in runs:
        rec = RunRecord.load(p.record)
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
