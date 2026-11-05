"""Run a principle's grid: every arm x seeds 0-7, one run per GPU, resumable.

Usage: python scripts/run_grid.py --principle A --gpus 0,1

Finished runs are skipped; interrupted ones resume from their checkpoint. For Principle B each
job also runs the Pet segmentation fine-tune after training. Status goes to
results/summary/grid_<principle>.json, logs to results/logs/.
"""

import argparse
import sys

from loguru import logger

from flyprior.train.queue import Job, python, run
from flyprior.util.config import ARMS, RESULTS
from flyprior.util.record import RunRecord
from flyprior.util.seed import SEEDS


def done(run_id: str, principle: str) -> bool:
    path = RESULTS / "runs" / f"{run_id}.json"
    if not path.exists():
        return False
    rec = RunRecord.load(path)
    if not rec.get("timestamps", {}).get("finished"):
        return False
    return principle != "B" or bool((rec.get("segmentation") or {}).get("finished"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--principle", required=True, choices=sorted(ARMS))
    ap.add_argument("--gpus", default="0")
    args = ap.parse_args()
    jobs = []
    for seed in SEEDS:  # seed-major, so a partial grid has every arm at the early seeds
        for arm in ARMS[args.principle]:
            run_id = f"{arm}-s{seed}"
            cmds = [python("train.py", f"arm={arm}", f"seed={seed}")]
            if args.principle == "B":
                cmds.append(
                    python("seg_finetune.py", "--run", str(RESULTS / "runs" / f"{run_id}.json"))
                )
            job = Job(run_id, cmds)
            if done(run_id, args.principle):
                job.status = "done"
            jobs.append(job)
    logger.info(f"{sum(j.status == 'pending' for j in jobs)} of {len(jobs)} jobs to run")
    jobs = run(
        jobs,
        args.gpus.split(","),
        RESULTS / "logs",
        RESULTS / "summary" / f"grid_{args.principle}.json",
    )
    failed = [j.name for j in jobs if j.status == "failed"]
    if failed:
        logger.error(f"failed: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
