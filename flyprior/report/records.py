"""Run records for tables and figures: the only source (CLAUDE.md conventions).

Reads results/runs/*.json, drops post-freeze runs, and groups by arm and seed. Metric names
are the ones hypotheses.yaml uses.
"""

import json
from pathlib import Path

from flyprior.util.config import ARMS, RESULTS
from flyprior.util.seed import SEEDS


def load_runs(runs_dir: Path | None = None) -> dict[str, dict[int, dict]]:
    """{arm: {seed: record}} for finished clean runs, post-freeze runs excluded."""
    out: dict[str, dict[int, dict]] = {a: {} for arms in ARMS.values() for a in arms}
    for path in sorted((runs_dir or RESULTS / "runs").glob("*.json")):
        rec = json.loads(path.read_text())
        if rec.get("post_freeze") or rec.get("kind") != "runs":
            continue
        if rec.get("timestamps", {}).get("finished"):
            out[rec["arm"]][rec["seed"]] = rec
    return out


def _get(rec: dict, *keys):
    for k in keys:
        if rec is None:
            return None
        rec = rec.get(k)
    return rec


METRICS = {  # metric name -> path into a run record
    "cifar100_top1": ("test", "top1"),
    "cifar100c_sev3_drop": ("test", "cifar100c_sev3", "mean_drop"),
    "tinyimagenet_top1": ("test", "top1"),
    "tinyimagenet_downsample_2x_top1": ("test", "downsample_2x_top1"),
    "pet_miou": ("segmentation", "pet_miou"),
    "eurosat_top1": ("test", "top1"),
    "eurosat_top1_one_group_dropped": ("test", "band_dropout", "one_group", "mean"),
    "eurosat_top1_two_groups_dropped": ("test", "band_dropout", "two_groups", "mean"),
}


def metric(rec: dict, name: str):
    return _get(rec, *METRICS[name])


def per_seed(runs: dict, arm: str, name: str) -> dict[int, float]:
    """Seed -> metric value, for seeds whose record has it."""
    return {s: v for s, r in runs[arm].items() if (v := metric(r, name)) is not None}


def complete(runs: dict, arm: str, name: str) -> list[float] | None:
    """The metric over all eight seeds in seed order, or None if any seed is missing."""
    vals = per_seed(runs, arm, name)
    return [vals[s] for s in SEEDS] if set(vals) == set(SEEDS) else None
