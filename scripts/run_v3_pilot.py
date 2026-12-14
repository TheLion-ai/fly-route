"""Run FlyPrior v3 developer pilot experiments or per-arm LR sweeps (pilot seeds 100, 101 only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flyprior.models.v3.registry import A_FLEX_ARMS, V3_ARMS
from flyprior.train.tracker import V3_ROOT
from flyprior.train.v3_trainer import V3TrainConfig, sweep_v3_lr, train_v3_run

REGIME_DEFAULTS = {
    "A1": {
        "principle": "A",
        "dataset": "cifar100",
        "epochs": 25,
        "batch_size": 128,
        "lr": 0.1,
        "optimizer": "sgd",
        "weight_decay": 5e-4,
    },
    "A2": {
        "principle": "A",
        "dataset": "cifar100",
        "epochs": 25,
        "batch_size": 128,
        "lr": 0.1,
        "optimizer": "sgd",
        "weight_decay": 5e-4,
    },
    "B1": {
        "principle": "B",
        "dataset": "tiny_imagenet",
        "epochs": 25,
        "batch_size": 128,
        "lr": 0.1,
        "optimizer": "sgd",
        "weight_decay": 5e-4,
    },
    "B2": {
        "principle": "B",
        "dataset": "cityscapes",
        "epochs": 40,
        "batch_size": 16,
        "lr": 1e-3,
        "optimizer": "adamw",
        "weight_decay": 1e-2,
    },
    "C1": {
        "principle": "C",
        "dataset": "m_eurosat",
        "epochs": 40,
        "batch_size": 128,
        "lr": 0.1,
        "optimizer": "sgd",
        "weight_decay": 5e-4,
    },
    "C2": {
        "principle": "C",
        "dataset": "m_bigearthnet",
        "epochs": 30,
        "batch_size": 128,
        "lr": 1e-3,
        "optimizer": "adamw",
        "weight_decay": 1e-2,
    },
}


def main() -> None:
    p = argparse.ArgumentParser(description="FlyPrior v3 pilot runner (seeds 100, 101)")
    p.add_argument("--grid", required=True)
    p.add_argument("--regime", required=True, choices=sorted(REGIME_DEFAULTS))
    p.add_argument("--arms", default="all", help="Comma-separated arms, 'all', or 'flex'")
    p.add_argument("--seeds", default="100,101", help="Comma-separated pilot seeds (100,101)")
    p.add_argument("--dataset", default=None)
    p.add_argument("--subset", default="full")
    p.add_argument("--protocol", default="official")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--optimizer", choices=["sgd", "adamw"], default=None)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--rec-weight-decay", type=float, default=0.0)
    p.add_argument("--tar-weight", type=float, default=0.0)
    p.add_argument("--step-loss-mode", choices=["legacy", "ramped"], default="legacy")
    p.add_argument("--band-drop-p", type=float, default=0.0)
    p.add_argument("--seq-steps", type=int, default=4)
    p.add_argument("--seq-mode", choices=["saccade", "clutter"], default="saccade")
    p.add_argument("--sweep-lr", action="store_true")
    p.add_argument("--lrs", default=None, help="Comma-separated LRs for --sweep-lr")
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--fast", action="store_true", help="Disable deterministic ops for GPU speed")
    p.add_argument("--skip-completed", action="store_true")
    p.add_argument("--no-trackio", action="store_true")
    args = p.parse_args()

    d = REGIME_DEFAULTS[args.regime]
    principle = d["principle"]
    if args.arms == "all":
        arms = V3_ARMS[principle]
    elif args.arms == "flex":
        arms = list(A_FLEX_ARMS)
    else:
        arms = [a.strip() for a in args.arms.split(",")]
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    lrs = [float(x.strip()) for x in args.lrs.split(",")] if args.lrs else None
    eval_bs = (
        args.eval_batch_size
        if args.eval_batch_size is not None
        else (32 if args.regime == "B2" else (64 if args.regime == "A2" else 256))
    )

    results = []
    for arm in arms:
        cfg = V3TrainConfig(
            grid=args.grid,
            arm=arm,
            seed=seeds[0],
            principle=principle,
            regime=args.regime,
            dataset=args.dataset or d["dataset"],
            subset=args.subset,
            protocol=args.protocol,
            epochs=args.epochs or d["epochs"],
            batch_size=args.batch_size or d["batch_size"],
            eval_batch_size=eval_bs,
            lr=args.lr or d["lr"],
            optimizer=args.optimizer or d["optimizer"],
            weight_decay=d["weight_decay"],
            rec_weight_decay=args.rec_weight_decay,
            tar_weight=args.tar_weight,
            step_loss_mode=args.step_loss_mode,
            grad_clip=args.grad_clip,
            warmup_epochs=min(5, max(1, (args.epochs or d["epochs"]) // 5)),
            band_drop_p=args.band_drop_p,
            seq_steps=args.seq_steps,
            seq_mode=args.seq_mode,
            deterministic=not args.fast,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            trackio_enabled=not args.no_trackio,
        )
        if args.sweep_lr:
            out = sweep_v3_lr(
                cfg,
                lrs=lrs,
                seeds=tuple(seeds),
                device=args.device,
                skip_completed=args.skip_completed,
            )
            results.append(out)
            print(f"[SWEEP] {arm:16s} best_lr={out['best_lr']:g} candidates={out['candidates']}")
        else:
            for s in seeds:
                cfg_s = V3TrainConfig(**{**cfg.__dict__, "seed": s})
                out = train_v3_run(cfg_s, device=args.device, skip_completed=args.skip_completed)
                results.append({"arm": arm, "seed": s, **out})
                sm = out["summary"]
                print(
                    f"[PILOT] {arm:16s} seed={s} | val/primary={sm['val/primary']:.2f} "
                    f"| params={out['budget']['params']:,d} | flops={out['budget']['flops']:,d}"
                )

    out_path = Path(V3_ROOT) / args.grid / "pilot_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str) + "\n")
    print(f"Saved pilot summary -> {out_path}")


if __name__ == "__main__":
    main()
