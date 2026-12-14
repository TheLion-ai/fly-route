"""Unified training, validation, LR sweep, and XAI probing loop for FlyPrior v3."""

from __future__ import annotations

import copy
import gc
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from flyprior.budget.count import measure
from flyprior.data.datasets import Split
from flyprior.data.v3_datasets import SEGMENTATION_GROUPS, band_stats, data_root, load_memmap
from flyprior.data.v3_transforms import (
    make_band_dropout,
    make_dynamic_clutter_sequence,
    make_occluded,
    make_photometric_shift,
    make_saccadic_sequence,
    make_scale_shift,
)
from flyprior.eval.v3_metrics import eval_classification_v3, eval_segmentation_v3
from flyprior.models.v3.principle_a import FlyLatticeA
from flyprior.models.v3.principle_a_flex import FlexRecurrentA
from flyprior.models.v3.principle_c import SwitchboardC
from flyprior.models.v3.registry import BIGEARTHNET_BANDS, EUROSAT_BANDS, build_v3_model
from flyprior.probes.neurophys import effective_rank, run_all_probes
from flyprior.train.tracker import V3_ROOT, V3RunTracker, load_manifest
from flyprior.train.tracker import run_dir as v3_run_dir
from flyprior.util.seed import epoch_rng, seed_everything

PILOT_SEEDS = (100, 101)
RGB_STATS = {
    "cifar100": (
        [0.5071 * 255, 0.4865 * 255, 0.4409 * 255],
        [0.2673 * 255, 0.2564 * 255, 0.2762 * 255],
    ),
    "tiny_imagenet": (
        [0.4802 * 255, 0.4481 * 255, 0.3975 * 255],
        [0.2770 * 255, 0.2691 * 255, 0.2821 * 255],
    ),
    "ade20k": ([0.485 * 255, 0.456 * 255, 0.406 * 255], [0.229 * 255, 0.224 * 255, 0.225 * 255]),
    "cityscapes": (
        [0.485 * 255, 0.456 * 255, 0.406 * 255],
        [0.229 * 255, 0.224 * 255, 0.225 * 255],
    ),
}


@dataclass
class V3TrainConfig:
    grid: str
    arm: str
    seed: int
    principle: str
    regime: str
    dataset: str
    phase: str = "pilot"
    subset: str = "full"
    protocol: str = "official"
    epochs: int = 50
    batch_size: int = 128
    eval_batch_size: int = 256
    lr: float = 0.1
    optimizer: str = "sgd"  # "sgd" | "adamw"
    weight_decay: float = 5e-4
    momentum: float = 0.9
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    band_drop_p: float = 0.0
    seq_steps: int = 4
    seq_mode: str = "saccade"  # "saccade" | "clutter"
    autocast: bool = True
    deterministic: bool = True
    eval_ood_every: int = 5
    mech_every: int = 5
    probe_samples: int = 16
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    base_dir: Path | None = None
    data_dir: Path | None = None
    trackio_enabled: bool = True
    rec_weight_decay: float = 0.0  # >0: own decay group for recurrent/modulator weights
    tar_weight: float = 0.0  # weight of model.last_tar_loss (temporal activation reg.)
    step_loss_mode: str = "legacy"  # "legacy" | "ramped" step weights for (T, B, C) logits


def _pick_device(device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _autocast_dtype(device: torch.device, enabled: bool) -> torch.dtype | None:
    if not enabled:
        return None
    if device.type == "cuda":
        return torch.bfloat16
    if device.type == "mps":
        return torch.float16
    return None


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e6
    if device.type == "mps" and hasattr(torch.mps, "driver_allocated_memory"):
        return torch.mps.driver_allocated_memory() / 1e6
    return 0.0


def _dataset_meta(cfg: V3TrainConfig) -> dict[str, Any]:
    ds = cfg.dataset
    root = Path(cfg.data_dir) if cfg.data_dir is not None else data_root()
    if ds == "cifar100":
        mean, std = RGB_STATS["cifar100"]
        return {
            "in_ch": 3,
            "num_classes": 100,
            "segmentation": False,
            "multilabel": False,
            "mean": mean,
            "std": std,
            "bands": None,
            "input_shape": (1, 3, 32, 32)
            if cfg.regime == "A1"
            else (
                1,
                3,
                48 if cfg.seq_mode == "clutter" else 32,
                48 if cfg.seq_mode == "clutter" else 32,
            ),
        }
    if ds == "tiny_imagenet":
        mean, std = RGB_STATS["tiny_imagenet"]
        shape = (
            (1, 3, 64, 64)
            if cfg.regime == "B1"
            else (
                1,
                3,
                48 if cfg.seq_mode == "clutter" else 32,
                48 if cfg.seq_mode == "clutter" else 32,
            )
        )
        return {
            "in_ch": 3,
            "num_classes": 200,
            "segmentation": False,
            "multilabel": False,
            "mean": mean,
            "std": std,
            "bands": None,
            "input_shape": shape,
        }
    if ds in ("cityscapes", "ade20k"):
        mean, std = RGB_STATS[ds]
        # Note: if cityscapes falls back to ade20k in cache, resolve actual cached dataset
        actual = ds
        if ds == "cityscapes" and not (root / "cache" / "v3" / "cityscapes").is_dir():
            if (root / "cache" / "v3" / "ade20k").is_dir():
                actual = "ade20k"
        n_cls = 19 if actual == "cityscapes" else 150
        groups = SEGMENTATION_GROUPS[actual]
        return {
            "in_ch": 3,
            "num_classes": n_cls,
            "segmentation": True,
            "multilabel": False,
            "mean": mean,
            "std": std,
            "bands": None,
            "input_shape": (1, 3, 128, 256),
            "thin_classes": groups["thin"],
            "large_classes": groups["large"],
        }
    if ds == "m_eurosat":
        try:
            mean, std = band_stats("m_eurosat", root=root, subset=cfg.subset)
        except KeyError:
            mean, std = band_stats("m_eurosat", root=root, subset="full")
        return {
            "in_ch": 13,
            "num_classes": 10,
            "segmentation": False,
            "multilabel": False,
            "mean": mean,
            "std": std,
            "bands": EUROSAT_BANDS,
            "input_shape": (1, 13, 64, 64),
        }
    if ds == "m_bigearthnet":
        mean, std = band_stats("m_bigearthnet", root=root)
        return {
            "in_ch": 12,
            "num_classes": 43,
            "segmentation": False,
            "multilabel": True,
            "mean": mean,
            "std": std,
            "bands": BIGEARTHNET_BANDS,
            "input_shape": (1, 12, 64, 64),
        }
    raise ValueError(f"Unsupported v3 dataset: {ds!r}")


def _to_cpu_split(mapped, max_samples: int | None = None) -> Split:
    if max_samples is not None and len(mapped) > max_samples:
        x_np, y_np = mapped[:max_samples]
    else:
        x_np, y_np = mapped[:]
    x_np = np.array(x_np, copy=True, order="C")
    y_dtype = np.float32 if y_np.dtype.kind == "f" else np.int64
    y_np = np.array(y_np, dtype=y_dtype, copy=True)
    return Split(torch.from_numpy(x_np), torch.from_numpy(y_np))


def _make_optimizer(model: nn.Module, cfg: V3TrainConfig) -> torch.optim.Optimizer:
    decay_params: list[torch.Tensor] = []
    no_decay_params: list[torch.Tensor] = []
    rec_params: list[torch.Tensor] = []
    rec_markers = (
        "lat_cells",
        "fb_cells",
        "modulators",
        "carries",
        "readout_carry",
        "lat_mods",
        "fb_mods",
    )
    gate_markers = (
        "lat_mods",
        "fb_mods",
        "lat_cells",
        "fb_cells",
        ".gamma",
        ".alpha_msg",
        "alpha_msg.",
    )
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            cfg.rec_weight_decay > 0.0
            and p.ndim > 1
            and "gate_logits" not in name
            and any(tok in name for tok in rec_markers)
        ):
            rec_params.append(p)
        elif p.ndim <= 1 or any(tok in name for tok in gate_markers):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if rec_params:
        groups.append({"params": rec_params, "weight_decay": cfg.rec_weight_decay})
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr)
    return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=True)


def _make_scheduler(opt: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def _random_crop(x: torch.Tensor, pad: int, cpu_gen: torch.Generator) -> torch.Tensor:
    b, _, h, w = x.shape
    xp = F.pad(x.float(), (pad, pad, pad, pad))
    dy = torch.randint(0, 2 * pad + 1, (b,), generator=cpu_gen, device="cpu").to(x.device)
    dx = torch.randint(0, 2 * pad + 1, (b,), generator=cpu_gen, device="cpu").to(x.device)
    rows = (dy[:, None] + torch.arange(h, device=x.device))[:, :, None]
    cols = (dx[:, None] + torch.arange(w, device=x.device))[:, None, :]
    bi = torch.arange(b, device=x.device)[:, None, None]
    return xp.permute(0, 2, 3, 1)[bi, rows, cols].permute(0, 3, 1, 2).to(x.dtype)


def _augment_batch(
    x: torch.Tensor,
    y: torch.Tensor | None,
    cfg: V3TrainConfig,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n, dev = x.shape[0], x.device
    if cfg.dataset in ("cifar100", "tiny_imagenet") and cfg.regime in ("A1", "B1"):
        pad = 4 if cfg.dataset == "cifar100" else 8
        x = _random_crop(x, pad, gen)
        flip = (torch.rand(n, generator=gen) < 0.5).to(dev)
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        return x, y
    if cfg.dataset in ("cityscapes", "ade20k"):
        flip = (torch.rand(n, generator=gen) < 0.5).to(dev)
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        if y is not None:
            y = torch.where(flip.view(-1, 1, 1), y.flip(-1), y)
        return x, y
    if cfg.dataset in ("m_eurosat", "m_bigearthnet"):
        hf = (torch.rand(n, generator=gen) < 0.5).to(dev)
        vf = (torch.rand(n, generator=gen) < 0.5).to(dev)
        x = torch.where(hf.view(-1, 1, 1, 1), x.flip(-1), x)
        x = torch.where(vf.view(-1, 1, 1, 1), x.flip(-2), x)
        k = torch.randint(0, 4, (n,), generator=gen)
        if (k > 0).any():
            out = x.clone()
            for r in (1, 2, 3):
                sel = (k == r).to(dev)
                if sel.any():
                    out[sel] = torch.rot90(x[sel], r, dims=(2, 3))
            x = out
        return x, y
    return x, y


def _grad_norms(model: nn.Module) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(model, (FlyLatticeA, FlexRecurrentA)):
        for name, mod in (("E", model.E), ("L", model.L_ff), ("D", model.D)):
            sq = sum(
                float(p.grad.detach().float().pow(2).sum().item())
                for p in mod.parameters()
                if p.grad is not None
            )
            out[f"grad/{name}"] = float(np.sqrt(sq))
    else:
        sq = sum(
            float(p.grad.detach().float().pow(2).sum().item())
            for p in model.parameters()
            if p.grad is not None
        )
        out["grad/total"] = float(np.sqrt(sq))
    return out


def _step_weights(t_len: int) -> list[float]:
    """Ramped anytime-loss weights over t=1..T (later steps weigh more)."""
    if t_len == 4:
        return [0.15, 0.20, 0.25, 0.40]
    if t_len == 2:
        return [0.30, 0.70]
    total = t_len * (t_len + 1) / 2
    return [(k + 1) / total for k in range(t_len)]


def _compute_loss(
    model: nn.Module,
    logits: torch.Tensor,
    y: torch.Tensor,
    cfg: V3TrainConfig,
) -> torch.Tensor:
    loss = _task_loss(logits, y, cfg)
    tar = getattr(model, "last_tar_loss", None)
    if cfg.tar_weight > 0.0 and tar is not None:
        loss = loss + cfg.tar_weight * tar
    return loss


def _task_loss(logits: torch.Tensor, y: torch.Tensor, cfg: V3TrainConfig) -> torch.Tensor:
    if cfg.regime == "B2":
        return F.cross_entropy(logits.float(), y.long(), ignore_index=255)
    if cfg.dataset == "m_bigearthnet":
        return F.binary_cross_entropy_with_logits(logits.float(), y.float())
    if logits.dim() == 3:
        # Anytime / sequential loss: 0.7 * L_T + 0.3 * mean(L_{t<T})
        t_len = logits.shape[0]
        loss_t = F.cross_entropy(logits[-1].float(), y.long(), label_smoothing=cfg.label_smoothing)
        if t_len == 1:
            return loss_t
        if cfg.step_loss_mode == "ramped":
            w = _step_weights(t_len)
            return sum(
                w[k]
                * F.cross_entropy(logits[k].float(), y.long(), label_smoothing=cfg.label_smoothing)
                for k in range(t_len)
            )
        if cfg.step_loss_mode != "legacy":
            raise ValueError(f"Unknown step_loss_mode: {cfg.step_loss_mode!r}")
        aux = sum(
            F.cross_entropy(logits[k].float(), y.long(), label_smoothing=cfg.label_smoothing)
            for k in range(t_len - 1)
        ) / (t_len - 1)
        return 0.7 * loss_t + 0.3 * aux
    return F.cross_entropy(logits.float(), y.long(), label_smoothing=cfg.label_smoothing)


def _evaluate_val(
    model: nn.Module,
    val_split: Split,
    cfg: V3TrainConfig,
    meta: dict[str, Any],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    adtype: torch.dtype | None,
    *,
    full_ood: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    metrics: dict[str, float] = {}
    preds_out: dict[str, np.ndarray] = {}

    if cfg.regime == "B2":
        m = eval_segmentation_v3(
            model,
            val_split.x,
            val_split.y,
            mean=mean,
            std=std,
            num_classes=meta["num_classes"],
            thin_classes=meta["thin_classes"],
            large_classes=meta["large_classes"],
            batch_size=cfg.eval_batch_size,
            autocast_dtype=adtype,
        )
        metrics["val/primary"] = m["miou"]
        for k, v in m.items():
            metrics[f"val/{k}"] = v
        return metrics, preds_out

    if cfg.regime == "A2":
        gen = torch.Generator(device="cpu").manual_seed(42)
        seq_fn = (
            make_saccadic_sequence if cfg.seq_mode == "saccade" else make_dynamic_clutter_sequence
        )
        kw = {"crop_size": 32} if cfg.seq_mode == "saccade" else {"out_size": 48}
        x_seq = seq_fn(val_split.x, T=cfg.seq_steps, gen=gen, **kw)
        m, preds_out = eval_classification_v3(
            model,
            x_seq,
            val_split.y,
            mean=mean,
            std=std,
            batch_size=cfg.eval_batch_size,
            steps=cfg.seq_steps,
            sequential=True,
            autocast_dtype=adtype,
        )
        metrics["val/primary"] = m["primary"]
        for k, v in m.items():
            if k != "primary":
                metrics[f"val/{k}"] = v
        return metrics, preds_out

    # Clean validation (A1, B1, C1, C2)
    m, preds_out = eval_classification_v3(
        model,
        val_split.x,
        val_split.y,
        mean=mean,
        std=std,
        batch_size=cfg.eval_batch_size,
        autocast_dtype=adtype,
        multilabel=meta["multilabel"],
    )
    metrics["val/primary"] = m["primary"]
    for k, v in m.items():
        if k != "primary":
            metrics[f"val/{k}"] = v
    if cfg.principle == "C":
        metrics["val/clean"] = m["primary"]

    if not full_ood:
        return metrics, preds_out

    # OOD / Shift evaluations on validation split only
    if cfg.regime == "A1":
        gen = torch.Generator(device="cpu").manual_seed(123)
        x_occ = make_occluded(val_split.x, (0.2, 0.4), gen=gen)
        m_occ, _ = eval_classification_v3(
            model,
            x_occ,
            val_split.y,
            mean=mean,
            std=std,
            batch_size=cfg.eval_batch_size,
            autocast_dtype=adtype,
        )
        metrics["val/occluded"] = m_occ["top1"]
    elif cfg.regime == "B1":
        shifts = make_scale_shift(val_split.x, scales=(0.5, 0.75, 1.0, 1.25, 1.5))
        scale_accs = []
        for s, xs in shifts.items():
            ms, _ = eval_classification_v3(
                model,
                xs,
                val_split.y,
                mean=mean,
                std=std,
                batch_size=cfg.eval_batch_size,
                autocast_dtype=adtype,
            )
            metrics[f"val/scale_{s}"] = ms["top1"]
            scale_accs.append(ms["top1"])
        metrics["val/scale_mean"] = float(np.mean(scale_accs))
    elif cfg.principle == "C":
        # Photometric shift (brightness + contrast + haze) on raw scale before normalization
        white_scalar = float(
            torch.quantile(val_split.x[: min(256, len(val_split.x))].float(), 0.99).item()
        )
        white_scalar = max(white_scalar, 1.0)
        photo_scores = []
        x_photo_base = val_split.x.float()
        white_per_ch = (
            torch.quantile(
                x_photo_base[: min(256, len(x_photo_base))].permute(1, 0, 2, 3).flatten(1),
                0.99,
                dim=1,
            )
            .clamp_min(1.0)
            .view(1, -1, 1, 1)
        )
        for mode in ("brightness", "contrast", "haze"):
            if mode == "haze" and x_photo_base.shape[1] > 3:
                xp = x_photo_base * 0.75 + white_per_ch * 0.25
            else:
                xp = make_photometric_shift(x_photo_base, mode=mode, white_level=white_scalar)
            mp, _ = eval_classification_v3(
                model,
                xp,
                val_split.y,
                mean=mean,
                std=std,
                batch_size=cfg.eval_batch_size,
                autocast_dtype=adtype,
                multilabel=meta["multilabel"],
            )
            metrics[f"val/photo_{mode}"] = mp["primary"]
            photo_scores.append(mp["primary"])
        metrics["val/photo_shift"] = float(np.mean(photo_scores))

        # Band dropout (1-group and 2-group) on normalized tensors
        groups = meta["bands"]
        gen1 = torch.Generator(device="cpu").manual_seed(77)
        gen2 = torch.Generator(device="cpu").manual_seed(78)
        m1, _ = eval_classification_v3(
            model,
            val_split.x,
            val_split.y,
            mean=mean,
            std=std,
            batch_size=cfg.eval_batch_size,
            autocast_dtype=adtype,
            input_transform=lambda t: make_band_dropout(t, groups, drop_groups=1, gen=gen1),
            multilabel=meta["multilabel"],
        )
        m2, _ = eval_classification_v3(
            model,
            val_split.x,
            val_split.y,
            mean=mean,
            std=std,
            batch_size=cfg.eval_batch_size,
            autocast_dtype=adtype,
            input_transform=lambda t: make_band_dropout(t, groups, drop_groups=2, gen=gen2),
            multilabel=meta["multilabel"],
        )
        metrics["val/band_drop_1"] = m1["primary"]
        metrics["val/band_drop_2"] = m2["primary"]
        metrics["val/band_drop"] = 0.5 * (m1["primary"] + m2["primary"])

    return metrics, preds_out


def is_run_complete(run_path: Path) -> bool:
    """Return True if a v3 run directory has a finished manifest, best.pt, history, and units."""
    manifest_path = run_path / "manifest.json"
    if not manifest_path.is_file():
        return False
    if not (
        (run_path / "best.pt").is_file()
        and (run_path / "history.parquet").is_file()
        and (run_path / "units.parquet").is_file()
    ):
        return False
    try:
        m = load_manifest(run_path)
    except Exception:
        return False
    return bool(
        m.get("timestamps", {}).get("finished")
        and isinstance(m.get("summary"), dict)
        and "best_val_primary" in m["summary"]
    )


def train_v3_run(
    cfg: V3TrainConfig,
    *,
    device: torch.device | str | None = None,
    train_split: Split | None = None,
    val_split: Split | None = None,
    skip_completed: bool = False,
    prereg_lock: Path | None = None,
) -> dict[str, Any]:
    """Execute one v3 training run with V3RunTracker logging and end-of-run XAI probes."""
    if cfg.phase == "pilot" and cfg.seed not in PILOT_SEEDS:
        raise ValueError(f"Pilot phase only allows seeds {PILOT_SEEDS}, got {cfg.seed}")

    base_dir = Path(cfg.base_dir) if cfg.base_dir is not None else V3_ROOT
    target_dir = v3_run_dir(cfg.grid, cfg.arm, cfg.seed, base_dir=base_dir)
    if skip_completed and is_run_complete(target_dir):
        m = load_manifest(target_dir)
        return {
            "run_dir": str(target_dir),
            "skipped": True,
            "budget": {"params": int(m.get("params", 0)), "flops": int(m.get("flops", 0))},
            "summary": dict(m["summary"]),
        }

    dev = _pick_device(device)
    adtype = _autocast_dtype(dev, cfg.autocast)
    seed_everything(cfg.seed)
    if not cfg.deterministic and dev.type == "cuda":
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = True
    meta = _dataset_meta(cfg)
    root = Path(cfg.data_dir) if cfg.data_dir is not None else data_root()

    if train_split is None:
        train_split = _to_cpu_split(
            load_memmap(cfg.dataset, "train", subset=cfg.subset, protocol=cfg.protocol, root=root),
            max_samples=cfg.max_train_samples,
        )
    if val_split is None:
        val_split = _to_cpu_split(
            load_memmap(cfg.dataset, "val", protocol=cfg.protocol, root=root),
            max_samples=cfg.max_val_samples,
        )

    model = build_v3_model(
        cfg.arm,
        in_ch=meta["in_ch"],
        num_classes=meta["num_classes"],
        seed=cfg.seed,
        bands=meta["bands"],
        segmentation=meta["segmentation"],
        regime=cfg.regime,
    ).to(dev)
    init_model = copy.deepcopy(model).cpu()

    budget = measure(
        lambda: build_v3_model(
            cfg.arm,
            in_ch=meta["in_ch"],
            num_classes=meta["num_classes"],
            seed=cfg.seed,
            bands=meta["bands"],
            segmentation=meta["segmentation"],
            regime=cfg.regime,
        ),
        meta["input_shape"],
    )

    tracker = V3RunTracker(
        cfg.grid,
        cfg.arm,
        cfg.seed,
        phase=cfg.phase,
        principle=cfg.principle,
        regime=cfg.regime,
        config={k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        base_dir=Path(cfg.base_dir) if cfg.base_dir is not None else V3_ROOT,
        enabled=cfg.trackio_enabled,
        prereg_lock=prereg_lock,
    ).start()

    mean = torch.tensor(meta["mean"], device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    std = torch.tensor(meta["std"], device=dev, dtype=torch.float32).view(1, -1, 1, 1)

    n_train = len(train_split)
    steps_per_epoch = max(1, n_train // cfg.batch_size)
    opt = _make_optimizer(model, cfg)
    sched = _make_scheduler(opt, cfg.warmup_epochs * steps_per_epoch, cfg.epochs * steps_per_epoch)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    best_primary = -float("inf")
    best_metrics: dict[str, float] = {}
    best_preds: dict[str, np.ndarray] = {}
    nan_events = 0

    for epoch in range(cfg.epochs):
        t0 = time.time()
        model.train()
        gen = epoch_rng(cfg.seed, epoch, "cpu")
        perm = torch.randperm(n_train, generator=gen)
        loss_sum = 0.0
        n_batches = 0
        last_grads: dict[str, float] = {}

        for start in range(
            0,
            n_train - (n_train % cfg.batch_size if n_train >= cfg.batch_size else 0),
            cfg.batch_size,
        ):
            idx = perm[start : start + cfg.batch_size]
            xb = train_split.x[idx].to(dev)
            if cfg.regime != "A2":
                xb = xb.float()
            yb = train_split.y[idx].to(dev)
            xb, yb = _augment_batch(xb, yb, cfg, gen)

            if cfg.regime == "A2":
                seq_fn = (
                    make_saccadic_sequence
                    if cfg.seq_mode == "saccade"
                    else make_dynamic_clutter_sequence
                )
                kw = {"crop_size": 32} if cfg.seq_mode == "saccade" else {"out_size": 48}
                xb = seq_fn(xb, T=cfg.seq_steps, gen=gen, **kw)
                xb = (xb.float() - mean.unsqueeze(1)) / std.unsqueeze(1)
            else:
                xb = (xb.float() - mean) / std
                if cfg.band_drop_p > 0 and meta["bands"] is not None:
                    hit = torch.rand(xb.shape[0], generator=gen) < cfg.band_drop_p
                    if hit.any():
                        xb_drop = make_band_dropout(xb[hit], meta["bands"], drop_groups=1, gen=gen)
                        xb = xb.clone()
                        xb[hit] = xb_drop

            with torch.autocast(
                dev.type, dtype=adtype or torch.float32, enabled=adtype is not None
            ):
                if cfg.regime == "A2":
                    if isinstance(model, (FlyLatticeA, FlexRecurrentA)) and model.recurrent:
                        logits = model.forward_all_steps(xb, steps=cfg.seq_steps)
                    else:
                        b, t_len = xb.shape[:2]
                        per_t = model(xb.flatten(0, 1)).view(b, t_len, -1).transpose(0, 1)
                        logits = torch.stack(
                            [per_t[: k + 1].mean(dim=0) for k in range(t_len)], dim=0
                        )
                else:
                    logits = model(xb)

            loss = _compute_loss(model, logits, yb, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if torch.isfinite(gn):
                if (epoch % cfg.mech_every == 0 or epoch == cfg.epochs - 1) and n_batches == 0:
                    last_grads = _grad_norms(model)
                opt.step()
                loss_sum += float(loss.detach().item())
                n_batches += 1
            else:
                nan_events += 1
            sched.step()

        is_ood_ep = (epoch % cfg.eval_ood_every == 0) or (epoch == cfg.epochs - 1)
        val_metrics, val_preds = _evaluate_val(
            model, val_split, cfg, meta, mean, std, dev, adtype, full_ood=is_ood_ep
        )
        epoch_s = time.time() - t0
        row: dict[str, Any] = {
            "train/loss": loss_sum / max(1, n_batches),
            "train/lr": opt.param_groups[0]["lr"],
            "train/epoch_sec": epoch_s,
            "sys/peak_vram_mb": _peak_vram_mb(dev),
            **val_metrics,
        }
        if epoch % cfg.mech_every == 0 or epoch == cfg.epochs - 1:
            is_flex = isinstance(model, FlexRecurrentA)
            if hasattr(model, "mech_telemetry") and not is_flex:
                row.update(model.mech_telemetry())
            if isinstance(model, (FlyLatticeA, FlexRecurrentA, SwitchboardC)):
                model.eval()
                with torch.no_grad():
                    x_m = (val_split.x[: min(8, len(val_split.x))].to(dev).float() - mean) / std
                    model.trace = {}
                    if is_flex:
                        model.record_ei_stats = True
                    try:
                        _ = model(x_m)
                    finally:
                        if is_flex:
                            model.record_ei_stats = False
                    if is_flex:
                        # E/I stats are filled by the record_ei_stats forward above
                        row.update(model.mech_telemetry())
                    if (
                        isinstance(model, (FlyLatticeA, FlexRecurrentA))
                        and "h_states" in model.trace
                    ):
                        t_last = max(t for t, _ in model.trace["h_states"])
                        acts = torch.cat(
                            [
                                model.trace["h_states"][(t_last, li)].mean(dim=(2, 3))
                                for li in range(model.core_layers)
                            ],
                            dim=1,
                        )
                        re, _ = effective_rank(acts)
                        row["mech/r_ent_L"] = re
                    elif isinstance(model, SwitchboardC) and "z_to_h_rms" in model.trace:
                        vals = model.trace["z_to_h_rms"]
                        if vals:
                            row["mech/bottleneck_z_to_h_rms"] = float(np.mean(vals))
                    model.trace = None
            row.update(last_grads)

        tracker.log_epoch(epoch, row)

        if val_metrics["val/primary"] >= best_primary:
            best_primary = val_metrics["val/primary"]
            best_metrics = dict(val_metrics)
            if val_preds:
                best_preds = val_preds
            tracker.save_best_checkpoint(model.state_dict(), epoch=epoch, val_primary=best_primary)

        if (epoch + 1) % 10 == 0 or epoch == cfg.epochs - 1:
            tracker.save_last_checkpoint(model.state_dict(), epoch=epoch, nan_events=nan_events)

    # Final OOD evaluation & XAI probe suite on best.pt
    best_ckpt = tracker.load_checkpoint("best", map_location=dev)
    if best_ckpt is not None:
        model.load_state_dict(best_ckpt["model"])
    final_val, final_preds = _evaluate_val(
        model, val_split, cfg, meta, mean, std, dev, adtype, full_ood=True
    )
    best_metrics.update(final_val)
    if final_preds:
        tracker.save_predictions(
            final_preds["y_true"],
            final_preds["y_pred"],
            final_preds["top1_logit"],
            final_preds["margin"],
            split_name="val",
        )
    elif best_preds:
        tracker.save_predictions(
            best_preds["y_true"],
            best_preds["y_pred"],
            best_preds["top1_logit"],
            best_preds["margin"],
            split_name="val",
        )

    # Deterministic XAI probes on best.pt
    n_probe = min(cfg.probe_samples, len(val_split.x))
    x_probe = (val_split.x[:n_probe].to(dev).float() - mean) / std
    units_df, xai_arrays = run_all_probes(
        model,
        init_model,
        x_probe,
        principle=cfg.principle,
        bands=meta["bands"],
        device=dev,
    )
    tracker.save_units(units_df)
    tracker.save_xai_probes(**xai_arrays)

    summary = {
        "best_val_primary": best_primary,
        "nan_events": nan_events,
        **best_metrics,
    }
    peak_mb = _peak_vram_mb(dev)
    tracker.finish(
        summary,
        params=budget["params"],
        flops=budget["flops"],
        peak_vram_mb=peak_mb,
    )
    out = {
        "run_dir": str(tracker.dir),
        "budget": budget,
        "summary": summary,
        "peak_vram_mb": peak_mb,
        "units_shape": list(units_df.shape),
        "xai_keys": sorted(xai_arrays.keys()),
    }
    del model, init_model, opt, sched, x_probe
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def sweep_v3_lr(
    cfg_template: V3TrainConfig,
    lrs: list[float] | None = None,
    seeds: tuple[int, ...] = PILOT_SEEDS,
    *,
    device: torch.device | str | None = None,
    skip_completed: bool = False,
) -> dict[str, Any]:
    """Run a fair per-arm 3-point LR sweep on pilot seeds (100, 101) validation only."""
    if lrs is None:
        lrs = [5e-4, 1e-3, 2e-3] if cfg_template.optimizer == "adamw" else [0.05, 0.1, 0.2]

    dev = _pick_device(device)
    root = Path(cfg_template.data_dir) if cfg_template.data_dir is not None else data_root()
    base_dir = Path(cfg_template.base_dir) if cfg_template.base_dir is not None else V3_ROOT
    train_split: Split | None = None
    val_split: Split | None = None

    records: list[dict[str, Any]] = []
    for lr in lrs:
        vals = []
        for s in seeds:
            run_cfg = copy.deepcopy(cfg_template)
            run_cfg.grid = f"{cfg_template.grid}_lr{lr:g}"
            run_cfg.seed = s
            run_cfg.lr = lr
            rdir = v3_run_dir(run_cfg.grid, run_cfg.arm, run_cfg.seed, base_dir=base_dir)
            if not (skip_completed and is_run_complete(rdir)):
                if train_split is None:
                    train_split = _to_cpu_split(
                        load_memmap(
                            cfg_template.dataset,
                            "train",
                            subset=cfg_template.subset,
                            protocol=cfg_template.protocol,
                            root=root,
                        ),
                        max_samples=cfg_template.max_train_samples,
                    )
                if val_split is None:
                    val_split = _to_cpu_split(
                        load_memmap(
                            cfg_template.dataset,
                            "val",
                            protocol=cfg_template.protocol,
                            root=root,
                        ),
                        max_samples=cfg_template.max_val_samples,
                    )
            out = train_v3_run(
                run_cfg,
                device=dev,
                train_split=train_split,
                val_split=val_split,
                skip_completed=skip_completed,
            )
            vals.append(out["summary"]["best_val_primary"])
        records.append({"lr": lr, "vals": vals, "median": float(np.median(vals))})

    best = max(records, key=lambda r: r["median"])
    return {"arm": cfg_template.arm, "best_lr": best["lr"], "candidates": records}
