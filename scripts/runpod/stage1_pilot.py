"""Stage 1 Pilot Gate & per-arm LR sweep on a single 24 GB CUDA GPU (seeds 100, 101 only).

Runs:
  1. C1_2k     : m_eurosat 2k (30 ep) 3-pt LR sweep -> best LR orthogonal band_drop_p=0.2
  2. C2        : m_bigearthnet (15 ep) 3-pt LR sweep
  3. A1        : cifar100 45k (30 ep) 3-pt LR sweep -> 60 ep gate check at best LR
  4. A2        : tiny_imagenet labeled (20 ep, 30k subset) saccade LR sweep -> clutter check
  5. B1        : tiny_imagenet labeled (20 ep, 30k subset) 3-pt LR sweep
  6. B2        : ade20k (bs=32, eval_bs=32, 4k subset, 10 ep) LR sweep & 24 GB VRAM sanity check

Outputs:
  - results/v3/stage1_best_lrs.json
  - results/v3/stage1_gate_report.md & .json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from flyprior.models.v3.registry import V3_ARMS
from flyprior.train.tracker import V3_ROOT, _write_json
from flyprior.train.v3_trainer import PILOT_SEEDS, V3TrainConfig, sweep_v3_lr, train_v3_run

ALL_BLOCKS = ("C1", "C2", "A1", "A2", "B1", "B2")


def _load_best_lrs(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text())
    return {}


def _save_best_lrs(path: Path, data: dict[str, Any]) -> None:
    _write_json(path, data)


def _sweep_block(
    *,
    regime: str,
    grid: str,
    arms: list[str],
    cfg_kwargs: dict[str, Any],
    lrs: list[float],
    seeds: tuple[int, ...],
    device: str | None,
    base_dir: Path,
    skip_completed: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in arms:
        cfg = V3TrainConfig(
            grid=grid,
            arm=arm,
            seed=seeds[0],
            phase="pilot",
            base_dir=base_dir,
            **cfg_kwargs,
        )
        res = sweep_v3_lr(
            cfg,
            lrs=lrs,
            seeds=seeds,
            device=device,
            skip_completed=skip_completed,
        )
        out[arm] = res
        print(
            f"[STAGE1 SWEEP] {regime} {arm:16s} | best_lr={res['best_lr']:g} | {res['candidates']}",
            flush=True,
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blocks", default="C1,C2,A1,A2,B1,B2", help="Comma-separated Stage 1 blocks")
    p.add_argument("--seeds", default="100,101", help="Pilot seeds (must be subset of 100,101)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--base-dir", type=Path, default=V3_ROOT)
    p.add_argument("--a2-max-train", type=int, default=30_000)
    p.add_argument("--b1-max-train", type=int, default=30_000)
    p.add_argument("--b2-batch-size", type=int, default=32)
    p.add_argument("--b2-max-train", type=int, default=4_000)
    p.add_argument("--b2-max-val", type=int, default=1_000)
    p.add_argument("--usd-per-hour", type=float, default=0.30)
    p.add_argument("--skip-completed", action="store_true", default=True)
    p.add_argument("--no-skip-completed", action="store_false", dest="skip_completed")
    p.add_argument("--no-trackio", action="store_true")
    p.add_argument("--skip-report", action="store_true")
    p.add_argument(
        "--fast-cudnn",
        action="store_true",
        help="Disable deterministic CUDA kernels and enable cuDNN benchmark for speed",
    )
    args = p.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(","))
    if any(s not in PILOT_SEEDS for s in seeds):
        raise SystemExit(f"Stage 1 only allows pilot seeds {PILOT_SEEDS}, got {seeds}")

    blocks = [b.strip().upper() for b in args.blocks.split(",") if b.strip()]
    for b in blocks:
        if b not in ALL_BLOCKS:
            raise SystemExit(f"Unknown block {b!r}; choose from {ALL_BLOCKS}")

    base_dir = Path(args.base_dir)
    lrs_path = base_dir / "stage1_best_lrs.json"
    best_lrs = _load_best_lrs(lrs_path)
    t_start = time.time()

    def _log_elapsed(tag: str) -> None:
        h = (time.time() - t_start) / 3600.0
        usd = h * args.usd_per_hour
        print(
            f"[STAGE1 BUDGET] After {tag}: {h:.2f} GPU-h "
            f"(~${usd:.2f} @ ${args.usd_per_hour:.2f}/h)",
            flush=True,
        )

    # 1. C1 (m_eurosat 2k, p=0.0 sweep + p=0.2 orthogonal check)
    if "C1" in blocks:
        c1_sweep = _sweep_block(
            regime="C1",
            grid="pilot_c1_2k",
            arms=V3_ARMS["C"],
            cfg_kwargs=dict(
                principle="C",
                regime="C1",
                dataset="m_eurosat",
                subset="2000",
                epochs=30,
                batch_size=128,
                eval_batch_size=256,
                lr=0.1,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=5,
                deterministic=not args.fast_cudnn,
                trackio_enabled=not args.no_trackio,
            ),
            lrs=[0.05, 0.1, 0.2],
            seeds=seeds,
            device=args.device,
            base_dir=base_dir,
            skip_completed=args.skip_completed,
        )
        best_lrs["C1"] = c1_sweep
        _save_best_lrs(lrs_path, best_lrs)

        for arm in V3_ARMS["C"]:
            lr = float(c1_sweep[arm]["best_lr"])
            for s in seeds:
                train_v3_run(
                    V3TrainConfig(
                        grid="pilot_c1_2k_bd",
                        arm=arm,
                        seed=s,
                        phase="pilot",
                        principle="C",
                        regime="C1",
                        dataset="m_eurosat",
                        subset="2000",
                        epochs=30,
                        batch_size=128,
                        eval_batch_size=256,
                        lr=lr,
                        optimizer="sgd",
                        weight_decay=5e-4,
                        warmup_epochs=5,
                        band_drop_p=0.2,
                        deterministic=not args.fast_cudnn,
                        base_dir=base_dir,
                        trackio_enabled=not args.no_trackio,
                    ),
                    device=args.device,
                    skip_completed=args.skip_completed,
                )
        _log_elapsed("C1")

    # 2. C2 (m_bigearthnet 20k)
    if "C2" in blocks:
        c2_sweep = _sweep_block(
            regime="C2",
            grid="pilot_c2",
            arms=V3_ARMS["C"],
            cfg_kwargs=dict(
                principle="C",
                regime="C2",
                dataset="m_bigearthnet",
                epochs=15,
                batch_size=128,
                eval_batch_size=256,
                lr=1e-3,
                optimizer="adamw",
                weight_decay=1e-2,
                warmup_epochs=3,
                deterministic=not args.fast_cudnn,
                trackio_enabled=not args.no_trackio,
            ),
            lrs=[5e-4, 1e-3, 2e-3],
            seeds=seeds,
            device=args.device,
            base_dir=base_dir,
            skip_completed=args.skip_completed,
        )
        best_lrs["C2"] = c2_sweep
        _save_best_lrs(lrs_path, best_lrs)
        _log_elapsed("C2")

    # 3. A1 (cifar100 45k LR sweep + 60-epoch deeper gate & ERF check)
    if "A1" in blocks:
        a1_sweep = _sweep_block(
            regime="A1",
            grid="pilot_a1",
            arms=V3_ARMS["A"],
            cfg_kwargs=dict(
                principle="A",
                regime="A1",
                dataset="cifar100",
                epochs=30,
                batch_size=128,
                eval_batch_size=256,
                lr=0.2,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=5,
                grad_clip=5.0,
                deterministic=not args.fast_cudnn,
                trackio_enabled=not args.no_trackio,
            ),
            lrs=[0.1, 0.2, 0.3],
            seeds=seeds,
            device=args.device,
            base_dir=base_dir,
            skip_completed=args.skip_completed,
        )
        best_lrs["A1"] = a1_sweep
        _save_best_lrs(lrs_path, best_lrs)

        gate_arms = [
            "A-fly",
            "A-ff-flops",
            "A-ff-params",
            "A-stateless-mod",
            "A-null-sign",
            "A-free",
        ]
        for arm in gate_arms:
            lr = float(a1_sweep[arm]["best_lr"])
            for s in seeds:
                train_v3_run(
                    V3TrainConfig(
                        grid="pilot_a1_gate",
                        arm=arm,
                        seed=s,
                        phase="pilot",
                        principle="A",
                        regime="A1",
                        dataset="cifar100",
                        epochs=60,
                        batch_size=128,
                        eval_batch_size=256,
                        lr=lr,
                        optimizer="sgd",
                        weight_decay=5e-4,
                        warmup_epochs=5,
                        grad_clip=5.0,
                        deterministic=not args.fast_cudnn,
                        base_dir=base_dir,
                        trackio_enabled=not args.no_trackio,
                    ),
                    device=args.device,
                    skip_completed=args.skip_completed,
                )
        _log_elapsed("A1")

    # 4. A2 (tiny_imagenet labeled: saccade sweep -> clutter check at best LR)
    if "A2" in blocks:
        a2_arms = ["A-fly", "A-ff-flops", "A-stateless-mod", "A-null-sign"]
        a2_max_tr = args.a2_max_train if args.a2_max_train > 0 else None
        a2_sweep = _sweep_block(
            regime="A2",
            grid="pilot_a2_saccade",
            arms=a2_arms,
            cfg_kwargs=dict(
                principle="A",
                regime="A2",
                dataset="tiny_imagenet",
                protocol="labeled",
                epochs=20,
                batch_size=128,
                eval_batch_size=64,
                lr=0.2,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=4,
                grad_clip=5.0,
                seq_mode="saccade",
                seq_steps=4,
                max_train_samples=a2_max_tr,
                deterministic=not args.fast_cudnn,
                trackio_enabled=not args.no_trackio,
            ),
            lrs=[0.1, 0.2, 0.3],
            seeds=seeds,
            device=args.device,
            base_dir=base_dir,
            skip_completed=args.skip_completed,
        )
        best_lrs["A2"] = a2_sweep
        _save_best_lrs(lrs_path, best_lrs)

        for arm in ("A-fly", "A-ff-flops", "A-stateless-mod"):
            lr = float(a2_sweep[arm]["best_lr"])
            for s in seeds:
                train_v3_run(
                    V3TrainConfig(
                        grid="pilot_a2_clutter",
                        arm=arm,
                        seed=s,
                        phase="pilot",
                        principle="A",
                        regime="A2",
                        dataset="tiny_imagenet",
                        protocol="labeled",
                        epochs=20,
                        batch_size=128,
                        eval_batch_size=64,
                        lr=lr,
                        optimizer="sgd",
                        weight_decay=5e-4,
                        warmup_epochs=4,
                        grad_clip=5.0,
                        seq_mode="clutter",
                        seq_steps=4,
                        max_train_samples=a2_max_tr,
                        deterministic=not args.fast_cudnn,
                        base_dir=base_dir,
                        trackio_enabled=not args.no_trackio,
                    ),
                    device=args.device,
                    skip_completed=args.skip_completed,
                )
        _log_elapsed("A2")

    # 5. B1 (tiny_imagenet labeled LR sweep)
    if "B1" in blocks:
        b1_max_tr = args.b1_max_train if args.b1_max_train > 0 else None
        b1_sweep = _sweep_block(
            regime="B1",
            grid="pilot_b1",
            arms=V3_ARMS["B"],
            cfg_kwargs=dict(
                principle="B",
                regime="B1",
                dataset="tiny_imagenet",
                protocol="labeled",
                epochs=20,
                batch_size=128,
                eval_batch_size=256,
                lr=0.1,
                optimizer="sgd",
                weight_decay=5e-4,
                warmup_epochs=4,
                max_train_samples=b1_max_tr,
                trackio_enabled=not args.no_trackio,
            ),
            lrs=[0.05, 0.1, 0.2],
            seeds=seeds,
            device=args.device,
            base_dir=base_dir,
            skip_completed=args.skip_completed,
        )
        best_lrs["B1"] = b1_sweep
        _save_best_lrs(lrs_path, best_lrs)
        _log_elapsed("B1")

    # 6. B2 (ade20k bs=32 sanity check + LR sweep)
    if "B2" in blocks:
        b2_max_tr = args.b2_max_train if args.b2_max_train > 0 else None
        b2_max_va = args.b2_max_val if args.b2_max_val > 0 else None
        b2_sweep = _sweep_block(
            regime="B2",
            grid="pilot_b2_sanity",
            arms=V3_ARMS["B"],
            cfg_kwargs=dict(
                principle="B",
                regime="B2",
                dataset="ade20k",
                epochs=15,
                batch_size=args.b2_batch_size,
                eval_batch_size=args.b2_batch_size,
                lr=2e-3,
                optimizer="adamw",
                weight_decay=1e-2,
                warmup_epochs=3,
                eval_ood_every=5,
                mech_every=5,
                probe_samples=8,
                max_train_samples=b2_max_tr,
                max_val_samples=b2_max_va,
                trackio_enabled=not args.no_trackio,
            ),
            lrs=[1e-3, 2e-3, 4e-3],
            seeds=seeds,
            device=args.device,
            base_dir=base_dir,
            skip_completed=args.skip_completed,
        )
        best_lrs["B2"] = b2_sweep
        _save_best_lrs(lrs_path, best_lrs)
        _log_elapsed("B2")

    print(f"\nSaved best LRs -> {lrs_path}", flush=True)
    if not args.skip_report:
        report_script = Path(__file__).with_name("stage1_gate_report.py")
        subprocess.run(
            [
                sys.executable,
                str(report_script),
                "--base-dir",
                str(base_dir),
                "--usd-per-hour",
                str(args.usd_per_hour),
                "--seeds",
                args.seeds,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
