"""Smoke runs on validation (SPEC sections 8.7 and 19).

Usage:
  python scripts/smoke.py --principle A --epochs 1          every arm of A, seed 0
  python scripts/smoke.py --principle A --gate_share 0.50,0.69,0.85   A-fly, 20 epochs each

Before the sweep has run, the dataset's LR falls back to 0.1 (the middle of the grid).
Results go to results/summary/smoke.json; records to results/smoke/.
"""

import argparse
import json

from loguru import logger

from flyprior.train.queue import Job, python, run
from flyprior.util.config import ARMS, RESULTS, compose, run_paths, to_run_cfg
from flyprior.util.record import RunRecord

FALLBACK_LR = 0.1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--principle", required=True, choices=sorted(ARMS))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--gate_share", default=None, help="A only: feedback inhibitory shares")
    ap.add_argument("--gpus", default="0")
    args = ap.parse_args()
    if args.gate_share and args.principle != "A":
        ap.error("--gate_share applies to Principle A only")
    epochs = args.epochs or (20 if args.gate_share else 1)
    variants = (
        [("A-fly", [f"++model.fb_inhibitory={s}"]) for s in args.gate_share.split(",")]
        if args.gate_share
        else [(arm, []) for arm in ARMS[args.principle]]
    )
    specs = []
    for arm, extra in variants:
        cfg = to_run_cfg(compose(arm, 0))
        ds = cfg.dataset
        overrides = ["job=smoke", f"train.epochs.{ds}={epochs}", *extra]
        if ds not in cfg.train.lr:
            overrides.append(f"++train.lr.{ds}={FALLBACK_LR}")
        paths = run_paths(to_run_cfg(compose(arm, 0, overrides)), overrides)
        specs.append((arm, overrides, paths))
    jobs = [
        Job(p.run_id, [python("train.py", f"arm={arm}", "seed=0", *ov)]) for arm, ov, p in specs
    ]
    run(jobs, args.gpus.split(","), RESULTS / "logs")

    out = RESULTS / "summary" / "smoke.json"
    summary = json.loads(out.read_text()) if out.exists() else {}
    for (arm, ov, p), job in zip(specs, jobs):
        entry = {"arm": arm, "overrides": ov, "status": job.status}
        if p.record.exists():
            tr = RunRecord.load(p.record)["train"]
            entry |= {
                "val_top1": tr["val_top1"],
                "nan_events": tr["nan_events"],
                "wall_s": tr["wall_s"],
            }
        summary[p.run_id] = entry
        logger.info(
            f"{p.run_id}: {entry.get('val_top1', [None])[-1:]} nan "
            f"{entry.get('nan_events')} ({job.status})"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
