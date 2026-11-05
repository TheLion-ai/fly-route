"""Joules per image and latency on one GPU (SPEC section 14). Secondary; supplement only.

Usage:
  python scripts/energy.py --arm A-fly [A-null ...]     these arms in one session
  python scripts/energy.py --principle A C               every arm of these principles
  options: --gpu 0  --clock-mhz MHZ  --out results/summary/energy.json

Runs flyprior.energy.protocol on the final model of each arm's median-accuracy seed, the
arms in a fresh random order per repeat, so give every arm to compare in one call. Needs a
CUDA GPU and every seed of each arm evaluated by scripts/evaluate_final.py (energy runs
last). Tries `nvidia-smi -lgc` at --clock-mhz (default: the GPU's default applications
clock), records whether it worked, and resets the clocks afterwards. Merges the results
by arm into results/summary/energy.json.
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from loguru import logger

from flyprior.energy.nvml import NvmlReader, lock_clocks, reset_clocks
from flyprior.energy.protocol import load_subject, merge_into, run
from flyprior.report.records import load_runs
from flyprior.util.config import ARMS, RESULTS
from flyprior.util.record import now


def main() -> None:
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # before CUDA starts: as NVML
    ap = argparse.ArgumentParser()
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--arm", nargs="+", choices=[a for arms in ARMS.values() for a in arms])
    which.add_argument("--principle", nargs="+", choices=sorted(ARMS))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--clock-mhz", type=int, default=None)
    ap.add_argument("--out", type=Path, default=RESULTS / "summary" / "energy.json")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("the energy protocol needs a CUDA GPU")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        sys.exit("unset CUDA_VISIBLE_DEVICES and pick the GPU with --gpu, so NVML reads it")
    arms = args.arm or [a for p in args.principle for a in ARMS[p]]
    device = torch.device(f"cuda:{args.gpu}")
    runs = load_runs()
    subjects = [load_subject(runs, arm, device) for arm in arms]

    reader = NvmlReader(args.gpu)
    session = {
        "measured_at": now(),
        **reader.info(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    if session["gpu"] != (name := torch.cuda.get_device_name(device)):
        logger.warning(f"NVML reads {session['gpu']} but torch runs on {name}")
    session["clocks"] = lock_clocks(args.gpu, args.clock_mhz or reader.default_graphics_clock())
    logger.info(f"clocks: {session['clocks']}")
    try:
        result = run(subjects, reader)
    finally:
        if session["clocks"]["locked"]:
            reset_clocks(args.gpu)
        reader.close()
    merge_into(args.out, result, session)
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()
