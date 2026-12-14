"""Run the paired B Flex pilot or the held-out B1/B2 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from flyprior.data.datasets import Split
from flyprior.data.v3_datasets import load_memmap
from flyprior.eval.v3_confirm_eval import evaluate_confirm_run
from flyprior.models.v3.registry import build_v3_model
from flyprior.stats.v3_stats import holm_bonferroni, paired_bootstrap_test
from flyprior.train.tracker import load_manifest, prereg_hash, run_dir
from flyprior.train.v3_trainer import V3TrainConfig, _to_cpu_split, train_v3_run

PILOT_ARMS = ("B-pyramid", "B-fly", "B-flex-global", "B-flex-spatial")
FULL_ARMS = (*PILOT_ARMS, "B-uniform", "B-anti-fly")
B2_METRICS = ("boundary_iou", "miou_thin", "miou", "miou_large")
PRIMARY_PAIRS = (
    ("B-flex-spatial", "B-flex-global"),
    ("B-flex-global", "B-pyramid"),
    ("B-flex-spatial", "B-pyramid"),
)
LOCK = Path(__file__).resolve().parents[1] / "hypotheses_v3_B_flex.lock"


def segmentation_splits(data_dir: Path, pilot: bool) -> tuple[Split, Split]:
    # The official validation set serves as the held-out score for B2.
    official_train = load_memmap("ade20k", "train", root=data_dir)
    order = np.random.default_rng(42).permutation(len(official_train))
    fit = order[1000:]
    if pilot:
        fit = fit[:4096]
    splits = []
    for indices in (fit, order[:1000]):
        x, y = official_train[np.sort(indices)]
        splits.append(Split(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))))
    return splits[0], splits[1]


def config(regime: str, arm: str, seed: int, pilot: bool, args) -> V3TrainConfig:
    segmentation = regime == "B2"
    return V3TrainConfig(
        grid="pilot_b2" if pilot else f"confirm_{regime.lower()}",
        arm=arm,
        seed=seed,
        principle="B",
        regime=regime,
        phase="pilot" if pilot else "confirm",
        dataset="ade20k" if segmentation else "tiny_imagenet",
        protocol="official" if segmentation else "labeled",
        epochs=12 if pilot else (30 if segmentation else 45),
        batch_size=32 if segmentation else 128,
        eval_batch_size=32 if segmentation else 256,
        optimizer="adamw" if segmentation else "sgd",
        lr=0.004 if segmentation else 0.2,
        weight_decay=1e-2 if segmentation else 5e-4,
        warmup_epochs=2 if pilot else (4 if segmentation else 5),
        grad_clip=5.0,
        deterministic=False,
        eval_ood_every=5,
        mech_every=12 if pilot else 5,
        probe_samples=2 if pilot else 8,
        base_dir=args.out,
        data_dir=args.data_dir,
        trackio_enabled=False,
    )


@torch.inference_mode()
def measure_latency(device: str) -> dict[str, float]:
    """Median CUDA event latency for BF16 B2 inference, batch 1, milliseconds."""
    with torch.cuda.device(device):
        x = torch.zeros((1, 3, 128, 256), device=device)
        results = {}
        for arm in PILOT_ARMS:
            model = build_v3_model(arm, in_ch=3, num_classes=150, segmentation=True)
            model = model.to(device).eval()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            samples = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(20):
                    model(x)
                for _ in range(5):
                    start.record()
                    for _ in range(20):
                        model(x)
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) / 20)
            results[arm] = float(np.median(samples))
        return results


def contrasts(rows: list[dict], regime: str, pilot: bool) -> list[dict]:
    index = {(r["arm"], r["seed"]): r["metrics"] for r in rows if r["regime"] == regime}
    pairs = [
        ("B-fly", "B-pyramid"),
        ("B-flex-global", "B-fly"),
        ("B-flex-spatial", "B-flex-global"),
        ("B-flex-spatial", "B-fly"),
        ("B-flex-global", "B-pyramid"),
        ("B-flex-spatial", "B-pyramid"),
    ]
    if not pilot:
        pairs.extend([("B-fly", "B-uniform"), ("B-fly", "B-anti-fly")])
    metrics = B2_METRICS if regime == "B2" else ("scale_mean", "top1")
    prefix = "val" if pilot else "test"
    seeds = (100, 101) if pilot else range(8)
    results = []
    for arm, control in pairs:
        for metric in metrics:
            key = f"{prefix}/{metric}"
            a = [index[arm, s][key] for s in seeds]
            b = [index[control, s][key] for s in seeds]
            result = {
                "arm": arm,
                "control": control,
                "metric": metric,
                "delta_by_seed": [x - y for x, y in zip(a, b)],
            }
            if not pilot:
                result["primary"] = (arm, control) in PRIMARY_PAIRS and metric in (
                    "boundary_iou",
                    "miou_thin",
                    "scale_mean",
                )
                result.update(paired_bootstrap_test(a, b))
            results.append(result)
    if not pilot:
        primary = [r for r in results if r["primary"]]
        for result, correction in zip(primary, holm_bonferroni([r["p_raw"] for r in primary])):
            result.update(correction)
    return results


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "full"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--regimes", nargs="+", choices=("B2", "B1"))
    args = parser.parse_args()
    pilot = args.phase == "pilot"
    regimes = args.regimes or (["B2"] if pilot else ["B2", "B1"])
    if pilot and regimes != ["B2"]:
        parser.error("the gate selection pilot uses B2")
    if not pilot:
        protocol = LOCK.with_suffix(".yaml")
        if not (LOCK.is_file() and protocol.is_file()):
            parser.error(f"missing confirmatory protocol or lock in {LOCK.parent}")
        digest = hashlib.sha256(protocol.read_bytes()).hexdigest()
        if LOCK.read_text().split() != [digest, protocol.name]:
            parser.error(f"{protocol} does not match {LOCK}")
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = (100, 101) if pilot else range(8)
    arms = PILOT_ARMS if pilot else FULL_ARMS
    rows = []
    for regime in regimes:
        if regime == "B2":
            train, val = segmentation_splits(args.data_dir, pilot)
        else:
            train = _to_cpu_split(
                load_memmap("tiny_imagenet", "train", protocol="labeled", root=args.data_dir)
            )
            val = _to_cpu_split(
                load_memmap("tiny_imagenet", "val", protocol="labeled", root=args.data_dir)
            )
        for seed in seeds:
            for arm in arms:
                cfg = config(regime, arm, seed, pilot, args)
                print(f"{regime} {arm} seed={seed}", flush=True)
                path = run_dir(cfg.grid, arm, seed, base_dir=args.out)
                if not pilot and (path / "manifest.json").is_file():
                    if load_manifest(path)["prereg_hash"] != prereg_hash(LOCK):
                        raise RuntimeError(f"{path} belongs to another experimental protocol")
                output = train_v3_run(
                    cfg,
                    device=args.device,
                    train_split=train,
                    val_split=val,
                    skip_completed=True,
                    prereg_lock=None if pilot else LOCK,
                )
                if pilot:
                    metrics = output["summary"]
                else:
                    metrics = load_manifest(path).get("test")
                    if metrics is None:
                        metrics = evaluate_confirm_run(path, device=args.device, lock_path=LOCK)
                rows.append(
                    dict(
                        regime=regime, arm=arm, seed=seed, metrics=metrics, budget=output["budget"]
                    )
                )
                write_json(args.out / f"{args.phase}_progress.json", rows)
        del train, val
    summary = {"runs": rows, "contrasts": {r: contrasts(rows, r, pilot) for r in regimes}}
    if pilot:
        summary["b2_cuda_latency_ms_batch_1"] = measure_latency(args.device)
    write_json(args.out / f"{args.phase}_summary.json", summary)


if __name__ == "__main__":
    main()
