"""Re-measure every matched arm of a principle and print the budget table (SPEC section 7.2).

Usage: python scripts/check_match.py --principle A [--rematch] [--traces]

--rematch runs the matcher first and rewrites configs/matched/<arm>.yaml. --traces writes
each arm's per-module FLOP counts at seed 0 to results/summary/traces/<arm>.json, the check
that recurrent arms are counted unrolled. Exits non-zero if
any arm, at any seed, misses its fly arm by more than its tolerance on a matched dimension.
"""

import argparse
import json
import sys

import torch
from loguru import logger
from torch.utils.flop_counter import FlopCounterMode

from flyprior.budget.count import measure
from flyprior.budget.match import match_arm, rel_delta, target_budget, write_matched
from flyprior.models.registry import build_model, input_shape
from flyprior.util.config import ARMS, RESULTS, compose, to_run_cfg
from flyprior.util.seed import SEEDS


def check(principle: str) -> list[dict]:
    target = target_budget(principle)
    rows = []
    for arm in ARMS[principle]:
        for seed in SEEDS:
            cfg = to_run_cfg(compose(arm, seed))
            m = measure(lambda cfg=cfg, seed=seed: build_model(cfg, seed), input_shape(cfg))
            d = rel_delta(m, target)
            dims = cfg.match.dims
            ok = cfg.match.target is None or all(abs(d[x]) <= cfg.match.tol for x in dims)
            rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    **m,
                    "d_params": d["params"],
                    "d_flops": d["flops"],
                    "dims": "+".join(dims) or "target",
                    "ok": ok,
                }
            )
    return rows


def write_traces(principle: str) -> None:
    out = RESULTS / "summary" / "traces"
    out.mkdir(parents=True, exist_ok=True)
    for arm in ARMS[principle]:
        cfg = to_run_cfg(compose(arm, 0))
        with torch.device("meta"):
            model = build_model(cfg).eval()
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(torch.zeros(input_shape(cfg), device="meta"))
        per_module = {m: sum(ops.values()) for m, ops in counter.get_flop_counts().items()}
        (out / f"{arm}.json").write_text(json.dumps(per_module, indent=1) + "\n")
        logger.info(
            f"trace {arm}: {counter.get_total_flops()} FLOPs over {len(per_module)} modules"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--principle", required=True, choices=sorted(ARMS))
    ap.add_argument("--rematch", action="store_true")
    ap.add_argument("--traces", action="store_true")
    args = ap.parse_args()
    if args.rematch:
        for arm in ARMS[args.principle][1:]:
            logger.info(f"matching {arm}")
            logger.info(f"wrote {write_matched(arm, match_arm(arm))}")
    if args.traces:
        write_traces(args.principle)
    rows = check(args.principle)
    print(
        f"{'arm':14s} {'seed':>4s} {'params':>10s} {'flops':>14s} {'dP':>8s} {'dF':>8s}  matched on"
    )
    for r in rows:
        flag = "" if r["ok"] else "   OUT OF TOLERANCE"
        print(
            f"{r['arm']:14s} {r['seed']:4d} {r['params']:10d} {r['flops']:14d} "
            f"{r['d_params']:+8.2%} {r['d_flops']:+8.2%}  {r['dims']}{flag}"
        )
    if not all(r["ok"] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
