"""CLI entrypoint for guarded held-out test evaluation of finished v3 confirmation runs."""

from __future__ import annotations

import argparse

from flyprior.eval.v3_confirm_eval import evaluate_confirm_run
from flyprior.train.tracker import V3_ROOT, find_runs, load_manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid", required=True)
    p.add_argument("--arm", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--skip-evaluated", action="store_true", default=True)
    p.add_argument("--no-cifar100c", action="store_true")
    args = p.parse_args()

    runs = find_runs(grid=args.grid, arm=args.arm, base_dir=V3_ROOT)
    if not runs:
        raise SystemExit(f"No runs found under {V3_ROOT / args.grid}")

    for rdir in runs:
        m = load_manifest(rdir)
        if args.skip_evaluated and m.get("test") is not None:
            print(f"[SKIP] {rdir.relative_to(V3_ROOT)} already has guarded test metrics")
            continue
        out = evaluate_confirm_run(rdir, device=args.device, eval_cifar100c=not args.no_cifar100c)
        print(f"[TEST] {rdir.relative_to(V3_ROOT)} | test/primary={out['test/primary']:.2f}")


if __name__ == "__main__":
    main()
