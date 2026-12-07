"""Guarded held-out test-set evaluation for FlyPrior v3 confirmation runs (seeds 0..7).

Only runs when:
1. `hypotheses_v3.lock` exists (created by `scripts/freeze_v3.py`),
2. `manifest["phase"] == "confirm"` and `seed not in PILOT_SEEDS`,
3. `TestGuard.check(final=True, record=manifest, field="test")` passes (write-once).
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch

from flyprior.data.datasets import CIFAR100C, Split
from flyprior.data.heldout import TestGuard
from flyprior.data.v3_datasets import (
    CIFAR100C_FAMILIES,
    CIFAR100C_SEVERITIES,
    data_root,
    load_cifar100c_memmap,
    load_memmap,
)
from flyprior.data.v3_transforms import (
    make_band_dropout,
    make_dynamic_clutter_sequence,
    make_occluded,
    make_photometric_shift,
    make_saccadic_sequence,
    make_scale_shift,
)
from flyprior.eval.v3_metrics import eval_classification_v3, eval_segmentation_v3
from flyprior.models.v3.registry import build_v3_model
from flyprior.train.tracker import (
    PREDICTION_FIELDS,
    _flat,
    _np,
    _write_json,
    _write_npz,
    load_checkpoint,
    load_manifest,
    load_predictions,
    prereg_lock_path,
)
from flyprior.train.v3_trainer import (
    PILOT_SEEDS,
    V3TrainConfig,
    _autocast_dtype,
    _dataset_meta,
    _pick_device,
    _to_cpu_split,
)
from flyprior.util.record import now


def _save_split_predictions(run_dir: Path, preds: dict[str, np.ndarray], split_name: str) -> None:
    if not preds:
        return
    arrays = {k: _np(preds[k]) for k in PREDICTION_FIELDS}
    arrays["top1_logit"] = arrays["top1_logit"].astype(np.float16)
    arrays["margin"] = arrays["margin"].astype(np.float16)
    path = run_dir / "predictions.npz"
    stored = _flat(load_predictions(run_dir)) if path.exists() else {}
    stored.update({f"{split_name}/{k}": a for k, a in arrays.items()})
    _write_npz(path, stored)


def _eval_photometric_and_dropout(
    model,
    x_cpu: torch.Tensor,
    y_cpu: torch.Tensor,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    eval_bs: int,
    adtype: torch.dtype | None,
    bands: dict[str, list[int]],
    multilabel: bool,
) -> dict[str, float]:
    out: dict[str, float] = {}
    x_photo_base = x_cpu.float()
    white_scalar = max(
        float(torch.quantile(x_photo_base[: min(256, len(x_photo_base))], 0.99).item()),
        1.0,
    )
    white_per_ch = (
        torch.quantile(
            x_photo_base[: min(256, len(x_photo_base))].permute(1, 0, 2, 3).flatten(1),
            0.99,
            dim=1,
        )
        .clamp_min(1.0)
        .view(1, -1, 1, 1)
    )
    photo_scores = []
    for mode in ("brightness", "contrast", "haze"):
        if mode == "haze" and x_photo_base.shape[1] > 3:
            xp = x_photo_base * 0.75 + white_per_ch * 0.25
        else:
            xp = make_photometric_shift(x_photo_base, mode=mode, white_level=white_scalar)
        mp, _ = eval_classification_v3(
            model,
            xp,
            y_cpu,
            mean=mean,
            std=std,
            batch_size=eval_bs,
            autocast_dtype=adtype,
            multilabel=multilabel,
        )
        out[f"test/photo_{mode}"] = mp["primary"]
        photo_scores.append(mp["primary"])
    out["test/photo_shift"] = float(np.mean(photo_scores))

    gen1 = torch.Generator(device="cpu").manual_seed(177)
    gen2 = torch.Generator(device="cpu").manual_seed(178)
    m1, _ = eval_classification_v3(
        model,
        x_cpu,
        y_cpu,
        mean=mean,
        std=std,
        batch_size=eval_bs,
        autocast_dtype=adtype,
        input_transform=lambda t: make_band_dropout(t, bands, drop_groups=1, gen=gen1),
        multilabel=multilabel,
    )
    m2, _ = eval_classification_v3(
        model,
        x_cpu,
        y_cpu,
        mean=mean,
        std=std,
        batch_size=eval_bs,
        autocast_dtype=adtype,
        input_transform=lambda t: make_band_dropout(t, bands, drop_groups=2, gen=gen2),
        multilabel=multilabel,
    )
    out["test/band_drop_1"] = m1["primary"]
    out["test/band_drop_2"] = m2["primary"]
    out["test/band_drop"] = 0.5 * (m1["primary"] + m2["primary"])
    return out


def evaluate_confirm_run(
    run_path: Path,
    *,
    device: str | torch.device | None = None,
    data_dir: Path | None = None,
    lock_path: Path | None = None,
    eval_cifar100c: bool = True,
) -> dict[str, Any]:
    """Evaluate a finished v3 confirmation run on its held-out test set once."""
    run_path = Path(run_path)
    manifest = load_manifest(run_path)
    resolved_lock = (
        Path(lock_path)
        if lock_path is not None
        else prereg_lock_path(manifest.get("principle"))
    )
    if not resolved_lock.is_file():
        raise PermissionError(
            f"Pre-registration lock {resolved_lock} does not exist. Run scripts/freeze_v3.py first."
        )

    if manifest.get("phase") != "confirm":
        raise PermissionError(
            f"{run_path}: phase={manifest.get('phase')!r}; only confirm runs touch test sets"
        )
    if manifest.get("seed") in PILOT_SEEDS:
        raise PermissionError(
            f"{run_path}: pilot seed {manifest.get('seed')} cannot touch test set"
        )
    if not manifest.get("timestamps", {}).get("finished"):
        raise RuntimeError(f"{run_path}: training has not finished")

    manifest.setdefault("run_id", manifest.get("name", run_path.name))
    TestGuard.check(final=True, record=manifest, field="test")

    raw_cfg = manifest["config"]
    cfg = V3TrainConfig(
        grid=raw_cfg["grid"],
        arm=raw_cfg["arm"],
        seed=int(raw_cfg["seed"]),
        principle=raw_cfg["principle"],
        regime=raw_cfg["regime"],
        dataset=raw_cfg["dataset"],
        phase=raw_cfg["phase"],
        subset=raw_cfg.get("subset", "full"),
        protocol=raw_cfg.get("protocol", "official"),
        epochs=int(raw_cfg.get("epochs", 50)),
        batch_size=int(raw_cfg.get("batch_size", 128)),
        eval_batch_size=int(raw_cfg.get("eval_batch_size", 256)),
        seq_steps=int(raw_cfg.get("seq_steps", 4)),
        seq_mode=raw_cfg.get("seq_mode", "saccade"),
        autocast=bool(raw_cfg.get("autocast", True)),
        data_dir=data_dir or (Path(raw_cfg["data_dir"]) if raw_cfg.get("data_dir") else None),
    )

    dev = _pick_device(device)
    adtype = _autocast_dtype(dev, cfg.autocast)
    root = Path(cfg.data_dir) if cfg.data_dir is not None else data_root()
    meta = _dataset_meta(cfg)

    model = build_v3_model(
        cfg.arm,
        in_ch=meta["in_ch"],
        num_classes=meta["num_classes"],
        seed=cfg.seed,
        bands=meta["bands"],
        segmentation=meta["segmentation"],
        regime=cfg.regime,
    ).to(dev)
    ckpt = load_checkpoint(run_path, "best", map_location=dev)
    if ckpt is None:
        raise FileNotFoundError(f"Missing best.pt in {run_path}")
    model.load_state_dict(ckpt["model"])
    model.eval()

    mean = torch.tensor(meta["mean"], device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    std = torch.tensor(meta["std"], device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    eval_bs = cfg.eval_batch_size

    test_metrics: dict[str, Any] = {}

    if cfg.regime == "B2":
        # ADE20K and Cityscapes caches only expose labeled train/val partitions.
        val_split = _to_cpu_split(load_memmap(cfg.dataset, "val", protocol=cfg.protocol, root=root))
        m_seg = eval_segmentation_v3(
            model,
            val_split.x,
            val_split.y,
            mean=mean,
            std=std,
            num_classes=meta["num_classes"],
            thin_classes=meta["thin_classes"],
            large_classes=meta["large_classes"],
            batch_size=eval_bs,
            autocast_dtype=adtype,
        )
        test_metrics["split_evaluated"] = "val_no_public_test"
        test_metrics["test/primary"] = m_seg["miou"]
        for k, v in m_seg.items():
            test_metrics[f"test/{k}"] = v
    else:
        test_split: Split = _to_cpu_split(
            load_memmap(
                cfg.dataset,
                "test",
                protocol=cfg.protocol,
                final=True,
                record=manifest,
                root=root,
            )
        )
        test_metrics["split_evaluated"] = "test"

        if cfg.regime == "A1":
            m_clean, preds = eval_classification_v3(
                model,
                test_split.x,
                test_split.y,
                mean=mean,
                std=std,
                batch_size=eval_bs,
                autocast_dtype=adtype,
            )
            test_metrics["test/primary"] = m_clean["primary"]
            for k, v in m_clean.items():
                if k != "primary":
                    test_metrics[f"test/{k}"] = v
            _save_split_predictions(run_path, preds, "test")

            gen_occ = torch.Generator(device="cpu").manual_seed(1123)
            x_occ = make_occluded(test_split.x, (0.2, 0.4), gen=gen_occ)
            m_occ, preds_occ = eval_classification_v3(
                model,
                x_occ,
                test_split.y,
                mean=mean,
                std=std,
                batch_size=eval_bs,
                autocast_dtype=adtype,
            )
            test_metrics["test/occluded"] = m_occ["top1"]
            _save_split_predictions(run_path, preds_occ, "test_occluded")

            if eval_cifar100c:
                sev3_by_corr: dict[str, float] = {}
                all_by_corr: dict[str, list[float]] = {c: [] for c in CIFAR100C}
                detail: dict[str, float] = {}
                for corr in CIFAR100C:
                    for sev in CIFAR100C_SEVERITIES:
                        mc_map = load_cifar100c_memmap(
                            corr, severity=sev, final=True, record=manifest, root=root
                        )
                        x_c, y_c = mc_map[:]
                        x_t = torch.from_numpy(np.array(x_c, copy=True, order="C"))
                        y_t = torch.from_numpy(np.array(y_c, dtype=np.int64, copy=True))
                        m_c, _ = eval_classification_v3(
                            model,
                            x_t,
                            y_t,
                            mean=mean,
                            std=std,
                            batch_size=eval_bs,
                            autocast_dtype=adtype,
                        )
                        acc = m_c["top1"]
                        all_by_corr[corr].append(acc)
                        detail[f"{corr}_s{sev}"] = acc
                        if sev == 3:
                            sev3_by_corr[corr] = acc
                test_metrics["test/cifar100c_abs_mca"] = float(
                    np.mean([v for vals in all_by_corr.values() for v in vals])
                )
                test_metrics["test/cifar100c_sev3"] = float(np.mean(list(sev3_by_corr.values())))
                for fam, corrs in CIFAR100C_FAMILIES.items():
                    key = fam.lower()
                    test_metrics[f"test/cifar100c_{key}"] = float(
                        np.mean([v for c in corrs for v in all_by_corr[c]])
                    )
                    test_metrics[f"test/cifar100c_sev3_{key}"] = float(
                        np.mean([sev3_by_corr[c] for c in corrs])
                    )
                test_metrics["cifar100c_detail"] = detail

        elif cfg.regime == "A2":
            seq_fn = (
                make_saccadic_sequence
                if cfg.seq_mode == "saccade"
                else make_dynamic_clutter_sequence
            )
            kw = {"crop_size": 32} if cfg.seq_mode == "saccade" else {"out_size": 48}
            gen4 = torch.Generator(device="cpu").manual_seed(1042)
            x_seq4 = seq_fn(test_split.x, T=cfg.seq_steps, gen=gen4, **kw)
            m4, preds4 = eval_classification_v3(
                model,
                x_seq4,
                test_split.y,
                mean=mean,
                std=std,
                batch_size=eval_bs,
                steps=cfg.seq_steps,
                sequential=True,
                autocast_dtype=adtype,
            )
            test_metrics["test/primary"] = m4["primary"]
            for k, v in m4.items():
                if k != "primary":
                    test_metrics[f"test/{k}"] = v
            _save_split_predictions(run_path, preds4, "test")

            gen6 = torch.Generator(device="cpu").manual_seed(1062)
            x_seq6 = seq_fn(test_split.x, T=6, gen=gen6, **kw)
            m6, _ = eval_classification_v3(
                model,
                x_seq6,
                test_split.y,
                mean=mean,
                std=std,
                batch_size=eval_bs,
                steps=6,
                sequential=True,
                autocast_dtype=adtype,
            )
            test_metrics["test/acc_t1_gen6"] = m6["acc_t1"]
            test_metrics["test/acc_t6_gen"] = m6["acc_t6"]
            test_metrics["test/delta_t6_gen"] = m6["acc_t6"] - m6["acc_t1"]

        elif cfg.regime == "B1":
            m_clean, preds = eval_classification_v3(
                model,
                test_split.x,
                test_split.y,
                mean=mean,
                std=std,
                batch_size=eval_bs,
                autocast_dtype=adtype,
            )
            test_metrics["test/primary"] = m_clean["primary"]
            test_metrics["test/top1"] = m_clean["top1"]
            _save_split_predictions(run_path, preds, "test")

            shifts = make_scale_shift(test_split.x, scales=(0.5, 0.75, 1.0, 1.25, 1.5))
            scale_accs = []
            for s, xs in shifts.items():
                ms, _ = eval_classification_v3(
                    model,
                    xs,
                    test_split.y,
                    mean=mean,
                    std=std,
                    batch_size=eval_bs,
                    autocast_dtype=adtype,
                )
                test_metrics[f"test/scale_{s}"] = ms["top1"]
                scale_accs.append(ms["top1"])
            test_metrics["test/scale_mean"] = float(np.mean(scale_accs))

        elif cfg.principle == "C":
            m_clean, preds = eval_classification_v3(
                model,
                test_split.x,
                test_split.y,
                mean=mean,
                std=std,
                batch_size=eval_bs,
                autocast_dtype=adtype,
                multilabel=meta["multilabel"],
            )
            test_metrics["test/primary"] = m_clean["primary"]
            for k, v in m_clean.items():
                if k != "primary":
                    test_metrics[f"test/{k}"] = v
            test_metrics["test/clean"] = m_clean["primary"]
            _save_split_predictions(run_path, preds, "test")

            test_metrics.update(
                _eval_photometric_and_dropout(
                    model,
                    test_split.x,
                    test_split.y,
                    mean=mean,
                    std=std,
                    eval_bs=eval_bs,
                    adtype=adtype,
                    bands=meta["bands"],
                    multilabel=meta["multilabel"],
                )
            )

    test_metrics["evaluated_at"] = now()
    manifest["test"] = test_metrics
    scalar_summary = {
        k: v
        for k, v in test_metrics.items()
        if k.startswith("test/") and isinstance(v, (int, float))
    }
    manifest.setdefault("summary", {}).update(scalar_summary)
    _write_json(run_path / "manifest.json", manifest)

    del model, ckpt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return test_metrics
