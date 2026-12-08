"""Stage 2 Confirmation Grid runner (seeds 0..7) on a single 24 GB CUDA GPU.

Requires `hypotheses_v3.lock` (created by `scripts/freeze_v3.py`) and Stage 1
per-arm winning LRs (`results/v3/stage1_best_lrs.json`).
Executes in strict priority order: C1+C2 -> A1+A2 -> B1 -> B2.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from flyprior.eval.v3_confirm_eval import evaluate_confirm_run
from flyprior.models.v3.registry import V3_ARMS
from flyprior.train.tracker import V3_ROOT, load_manifest, prereg_lock_path, run_dir
from flyprior.train.v3_trainer import PILOT_SEEDS, V3TrainConfig, train_v3_run

DEFAULT_STEPS = ("C1", "C2", "A1", "A2", "B1", "B2")

DEFAULT_LRS: dict[str, dict[str, float]] = {
    "C1": {arm: 0.1 for arm in V3_ARMS["C"]},
    "C2": {arm: 1e-3 for arm in V3_ARMS["C"]},
    "A1": {arm: 0.1 for arm in V3_ARMS["A"]},
    "A2": {arm: 0.1 for arm in V3_ARMS["A"]},
    "B1": {arm: 0.1 for arm in V3_ARMS["B"]},
    "B2": {arm: 1e-3 for arm in V3_ARMS["B"]},
}


def _load_lr_table(path: Path, allow_default: bool) -> dict[str, dict[str, float]]:
    if not path.is_file():
        if not allow_default:
            raise FileNotFoundError(
                f"Missing {path}. Run Stage 1 first (or pass --allow-default-lrs)."
            )
        return {k: dict(v) for k, v in DEFAULT_LRS.items()}
    raw = json.loads(path.read_text())
    table: dict[str, dict[str, float]] = {k: dict(v) for k, v in DEFAULT_LRS.items()}
    for regime, arm_map in raw.items():
        if isinstance(arm_map, dict):
            for arm, info in arm_map.items():
                if isinstance(info, dict) and "best_lr" in info:
                    table.setdefault(regime, {})[arm] = float(info["best_lr"])
    return table


def _grid_specs(lr_table: dict[str, dict[str, float]], b2_batch_size: int) -> list[dict[str, Any]]:
    return [
        # --- C1 + C2 ---
        {
            "step": "C1",
            "grid": "confirm_c1_2k",
            "arms": V3_ARMS["C"],
            "lr_regime": "C1",
            "cfg": dict(
                principle="C",
                regime="C1",
                dataset="m_eurosat",
                subset="2000",
                epochs=60,
                batch_size=128,
                eval_batch_size=256,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=5,
                band_drop_p=0.0,
            ),
        },
        {
            "step": "C1",
            "grid": "confirm_c1_2k_bd",
            "arms": V3_ARMS["C"],
            "lr_regime": "C1",
            "cfg": dict(
                principle="C",
                regime="C1",
                dataset="m_eurosat",
                subset="2000",
                epochs=60,
                batch_size=128,
                eval_batch_size=256,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=5,
                band_drop_p=0.2,
            ),
        },
        {
            "step": "C1",
            "grid": "confirm_c1_500",
            "arms": V3_ARMS["C"],
            "lr_regime": "C1",
            "cfg": dict(
                principle="C",
                regime="C1",
                dataset="m_eurosat",
                subset="500",
                epochs=60,
                batch_size=128,
                eval_batch_size=256,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=5,
                band_drop_p=0.0,
            ),
        },
        {
            "step": "C2",
            "grid": "confirm_c2",
            "arms": V3_ARMS["C"],
            "lr_regime": "C2",
            "cfg": dict(
                principle="C",
                regime="C2",
                dataset="m_bigearthnet",
                epochs=25,
                batch_size=128,
                eval_batch_size=256,
                optimizer="adamw",
                weight_decay=1e-2,
                warmup_epochs=3,
            ),
        },
        # --- A1 + A2 ---
        {
            "step": "A1",
            "grid": "confirm_a1",
            "arms": V3_ARMS["A"],
            "lr_regime": "A1",
            "cfg": dict(
                principle="A",
                regime="A1",
                dataset="cifar100",
                epochs=100,
                batch_size=128,
                eval_batch_size=256,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=5,
                grad_clip=5.0,
            ),
        },
        {
            "step": "A2",
            "grid": "confirm_a2_saccade",
            "arms": ["A-fly", "A-ff-flops", "A-stateless-mod", "A-null-sign"],
            "lr_regime": "A2",
            "cfg": dict(
                principle="A",
                regime="A2",
                dataset="tiny_imagenet",
                protocol="labeled",
                epochs=25,
                batch_size=128,
                eval_batch_size=64,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=4,
                grad_clip=5.0,
                seq_mode="saccade",
                seq_steps=4,
            ),
        },
        {
            "step": "A2",
            "grid": "confirm_a2_clutter",
            "arms": ["A-fly", "A-ff-flops", "A-stateless-mod"],
            "lr_regime": "A2",
            "cfg": dict(
                principle="A",
                regime="A2",
                dataset="tiny_imagenet",
                protocol="labeled",
                epochs=25,
                batch_size=128,
                eval_batch_size=64,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=4,
                grad_clip=5.0,
                seq_mode="clutter",
                seq_steps=4,
            ),
        },
        # --- B1 ---
        {
            "step": "B1",
            "grid": "confirm_b1",
            "arms": V3_ARMS["B"],
            "lr_regime": "B1",
            "cfg": dict(
                principle="B",
                regime="B1",
                dataset="tiny_imagenet",
                protocol="labeled",
                epochs=45,
                batch_size=128,
                eval_batch_size=256,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=5,
            ),
        },
        # --- B2 ---
        {
            "step": "B2",
            "grid": "confirm_b2",
            "arms": V3_ARMS["B"],
            "lr_regime": "B2",
            "cfg": dict(
                principle="B",
                regime="B2",
                dataset="ade20k",
                epochs=30,
                batch_size=b2_batch_size,
                eval_batch_size=b2_batch_size,
                optimizer="adamw",
                weight_decay=1e-2,
                warmup_epochs=4,
                eval_ood_every=5,
                mech_every=5,
                probe_samples=8,
            ),
        },
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", default="C1,C2,A1,A2,B1,B2", help="Steps or grid names in order")
    p.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    p.add_argument("--device", default="cuda")
    p.add_argument("--base-dir", type=Path, default=V3_ROOT)
    p.add_argument("--lock-path", type=Path, default=None)
    p.add_argument("--lrs-file", type=Path, default=None)
    p.add_argument("--allow-default-lrs", action="store_true")
    p.add_argument("--b2-batch-size", type=int, default=32)
    p.add_argument("--usd-per-hour", type=float, default=0.30)
    p.add_argument("--max-usd", type=float, default=None, help="Optional soft USD stop cap")
    p.add_argument("--skip-completed", action="store_true", default=True)
    p.add_argument("--no-skip-completed", action="store_false", dest="skip_completed")
    p.add_argument("--no-trackio", action="store_true")
    p.add_argument("--no-cifar100c", action="store_true")
    p.add_argument("--skip-stats", action="store_true")
    p.add_argument(
        "--stats-alternative",
        choices=["two-sided", "greater"],
        default="two-sided",
        help="Alternative hypothesis passed to run_v3_stats.py",
    )
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument(
        "--fast-cudnn",
        action="store_true",
        help="Disable deterministic CUDA kernels and enable cuDNN benchmark for speed",
    )
    args = p.parse_args()

    selected = {x.strip() for x in args.steps.split(",") if x.strip()}
    # Validate requested steps before checking locks/LRs cleanly
    seeds = tuple(int(s.strip()) for s in args.seeds.split(","))

    if args.lock_path is not None and not args.lock_path.is_file():
        raise SystemExit(
            f"Pre-registration lock {args.lock_path} not found!\n"
            "Inspect Stage 1 results first, then run: uv run --frozen python scripts/freeze_v3.py"
        )

    if any(s in PILOT_SEEDS for s in seeds):
        raise SystemExit(f"Stage 2 cannot include pilot seeds {PILOT_SEEDS}: {seeds}")

    base_dir = Path(args.base_dir)
    lrs_path = args.lrs_file or (base_dir / "stage1_best_lrs.json")
    lr_table = _load_lr_table(lrs_path, allow_default=args.allow_default_lrs)

    specs = [
        sp
        for sp in _grid_specs(lr_table, args.b2_batch_size)
        if sp["step"] in selected or sp["grid"] in selected
    ]
    if not specs:
        raise SystemExit(f"No Stage 2 grids matched --steps={args.steps!r}")

    needed_principles = sorted({sp["cfg"]["principle"] for sp in specs})
    lock_by_principle = {
        fam: (args.lock_path if args.lock_path is not None else prereg_lock_path(fam))
        for fam in needed_principles
    }
    missing_locks = [(fam, lp) for fam, lp in lock_by_principle.items() if not lp.is_file()]
    if missing_locks:
        msg = ", ".join(f"{fam} ({lp})" for fam, lp in missing_locks)
        raise SystemExit(
            f"Pre-registration lock not found for {msg}!\n"
            "Inspect Stage 1 results first, then run: "
            "uv run --frozen python scripts/freeze_v3.py [--family C]"
        )

    t_start = time.time()
    completed_grids: list[tuple[str, str]] = []

    for sp in specs:
        grid = sp["grid"]
        regime = sp["cfg"]["regime"]
        run_lock = lock_by_principle[sp["cfg"]["principle"]]
        print(
            f"\n=== Stage 2 Block: {grid} ({len(sp['arms'])} arms x {len(seeds)} seeds) ===",
            flush=True,
        )
        for arm in sp["arms"]:
            lr = lr_table.get(sp["lr_regime"], {}).get(arm)
            if lr is None:
                raise SystemExit(f"No best_lr for {sp['lr_regime']}/{arm} in {lrs_path}")
            for s in seeds:
                if args.max_usd is not None:
                    spent = ((time.time() - t_start) / 3600.0) * args.usd_per_hour
                    if spent >= args.max_usd:
                        print(
                            f"[BUDGET STOP] Reached ${spent:.2f} >= --max-usd ${args.max_usd:.2f}. "
                            "Re-run Stage 2 with --skip-completed to resume.",
                            flush=True,
                        )
                        return
                cfg = V3TrainConfig(
                    grid=grid,
                    arm=arm,
                    seed=s,
                    phase="confirm",
                    lr=float(lr),
                    deterministic=not args.fast_cudnn,
                    base_dir=base_dir,
                    trackio_enabled=not args.no_trackio,
                    **sp["cfg"],
                )
                out = train_v3_run(cfg, device=args.device, skip_completed=args.skip_completed)
                rdir = run_dir(grid, arm, s, base_dir=base_dir)
                manifest = load_manifest(rdir)
                if manifest.get("test") is None:
                    test_out = evaluate_confirm_run(
                        rdir,
                        device=args.device,
                        lock_path=run_lock,
                        eval_cifar100c=not args.no_cifar100c,
                    )
                    t_prim = test_out["test/primary"]
                else:
                    t_prim = manifest["test"].get("test/primary", float("nan"))
                tag = "SKIP" if out.get("skipped") else "DONE"
                print(
                    f"[{tag}] {grid}/{arm}/seed_{s} lr={lr:g} | "
                    f"val={out['summary']['best_val_primary']:.2f} | test={t_prim:.2f}",
                    flush=True,
                )

        completed_grids.append((grid, regime))
        hrs = (time.time() - t_start) / 3600.0
        usd = hrs * args.usd_per_hour
        print(
            f"[STAGE2 BUDGET] Finished {grid}: {hrs:.2f} GPU-h "
            f"(~${usd:.2f} @ ${args.usd_per_hour:.2f}/h)",
            flush=True,
        )

    if not args.skip_stats:
        stats_script = Path(__file__).resolve().parents[1] / "run_v3_stats.py"
        subprocess.run(
            [
                sys.executable,
                str(stats_script),
                "--base-dir",
                str(base_dir),
                "--seeds",
                args.seeds,
                "--families",
                ",".join(needed_principles),
                "--alternative",
                args.stats_alternative,
            ],
            check=True,
        )

    if not args.skip_figures:
        fig_script = Path(__file__).resolve().parents[1] / "make_v3_figures.py"
        for grid, regime in completed_grids:
            subprocess.run(
                [
                    sys.executable,
                    str(fig_script),
                    "--grid",
                    grid,
                    "--regime",
                    regime,
                    "--base-dir",
                    str(base_dir),
                ],
                check=False,
            )


if __name__ == "__main__":
    main()
