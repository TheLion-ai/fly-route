"""Fine-tune a trained Principle B run on Oxford-IIIT Pet segmentation.

Usage: python scripts/seg_finetune.py --run results/runs/B-fly-s0.json [override ...]

With overrides (e.g. `++model.seg_all=true`) it is a dev fine-tune after the freeze
(docs/decisions.md, 16 Nov): the run's trained classifier is read, nothing of the run is written,
and the result goes to a new record results/dev/<arm>-s<seed>-seg-<hash>.json with its own
checkpoint directory. Overrides must leave the classifier's weights loadable.
"""

import argparse
from pathlib import Path

from flyprior.train.seg_finetune import finetune
from flyprior.util.config import (
    RESULTS,
    cfg_from_record,
    compose,
    config_hash,
    override_key,
    to_run_cfg,
)
from flyprior.util.record import RunRecord


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    record = RunRecord.load(args.run)
    if record["principle"] != "B":
        raise SystemExit("the segmentation fine-tune is for Principle B runs")
    ckpt = RESULTS / "checkpoints" / record["run_id"]
    if not args.overrides:
        finetune(cfg_from_record(record), record, ckpt)
        return
    cfg_from_record(record)  # the run's own config must still compose to its hash
    kept = [o for o in record["overrides"] if override_key(o) not in ("arm", "seed", "post_freeze")]
    overrides = [*kept, *args.overrides, "post_freeze=true"]
    cfg = to_run_cfg(compose(record["arm"], record["seed"], overrides))
    run_id = f"{cfg.arm}-s{cfg.seed}-seg-{config_hash(cfg)[:8]}"
    dev = RunRecord.load_or_new(
        RESULTS / "dev" / f"{run_id}.json",
        run_id=run_id,
        kind="dev",
        source=record["run_id"],
        arm=cfg.arm,
        principle=cfg.principle,
        dataset=cfg.dataset,
        seed=cfg.seed,
        job="seg",
        overrides=[f"arm={cfg.arm}", f"seed={cfg.seed}", *overrides],
        config_hash=config_hash(cfg),
        post_freeze=True,
    )
    dev["timestamps"].setdefault("finished", record["timestamps"]["finished"])
    finetune(cfg, dev, RESULTS / "checkpoints" / run_id, backbone=ckpt / "final.pt")


if __name__ == "__main__":
    main()
