"""Connectome analysis of one trained run (SPEC.md section 11.7).

Usage: python scripts/analyze.py --run results/runs/A-fly-s0.json [--checkpoint PATH]

Refuses to run without a passing results/crosscheck/PASS (CLAUDE.md rule 7). Rebuilds the
model from the record's arm, seed and overrides, refuses if the composed config hash
differs from the record's, loads <runs>/../checkpoints/<run_id>/final.pt, and writes the
record's `connectome` field (flyprior.connectome.analysis). Each analysis appends to
`timestamps.analysis_history`. Uses the validation split only (ERF images).
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from loguru import logger

from flyprior.connectome.analysis import analyze
from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline
from flyprior.models.principle_b import MultiRes
from flyprior.models.registry import build_model
from flyprior.train import checkpoint
from flyprior.train.loop import git_state
from flyprior.util.config import RESULTS, cfg_from_record
from flyprior.util.record import RunRecord, now

PASS = RESULTS / "crosscheck" / "PASS"


def crosscheck_passed(path: Path) -> dict | None:
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    return record if record.get("passed") else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True, help="results/runs/<arm>-s<seed>.json")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--crosscheck", type=Path, default=PASS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    passed = crosscheck_passed(args.crosscheck)
    if passed is None:
        raise SystemExit(
            f"refusing to analyze: no passing cross-check at {args.crosscheck}; "
            "run scripts/crosscheck.py (CLAUDE.md rule 7)"
        )
    rec = RunRecord.load(args.run)
    cfg = cfg_from_record(rec)  # raises if the configs changed since training
    ckpt = args.checkpoint or args.run.parents[1] / "checkpoints" / rec["run_id"] / "final.pt"
    device = torch.device(args.device)
    state = checkpoint.load(ckpt, device)
    if state is None:
        raise SystemExit(f"no checkpoint at {ckpt}")
    model = build_model(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    images = None
    if isinstance(model, MultiRes):
        val = load(cfg.dataset, "val", device)
        images = Pipeline(cfg.dataset, device).normalize(val.x[: cfg.connectome.erf_images])

    rec["connectome"] = analyze(model, cfg, images)
    sha, dirty = git_state()
    stamp = now()
    ts = rec.setdefault("timestamps", {})
    ts["analyzed"] = stamp
    ts.setdefault("analysis_history", []).append(
        {
            "utc": stamp,
            "git_sha": sha,
            "git_dirty": dirty,
            "crosscheck_git_sha": passed.get("repo_git_sha"),
            "checkpoint": str(ckpt),
        }
    )
    rec.save()
    c = rec["connectome"]
    s = c["share"]
    logger.info(
        f"{rec['run_id']}: theta {c['theta']:.4f}, ff/lat/fb "
        f"{s['ff']:.3f}/{s['lat']:.3f}/{s['fb']:.3f} (normalized graph) -> {args.run}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
