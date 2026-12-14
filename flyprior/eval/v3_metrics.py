"""Evaluation metrics for FlyPrior v3 (SPEC_v3.md Sections 3 & 4).

Provides:
- Anytime multi-step & sequential classification accuracy (`eval_classification_v3`)
- Multi-label Average Precision (`multilabel_map_macro_micro`) for BigEarthNet (C2)
- Semantic segmentation `mIoU`, `Boundary IoU` (2-3 px band), `mIoU_thin`, `mIoU_large` (B2)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from flyprior.models.v3.principle_a import FlyLatticeA
from flyprior.models.v3.principle_a_flex import FlexRecurrentA


def _boundary_band(mask: torch.Tensor, width: int = 2, ignore_index: int = 255) -> torch.Tensor:
    """Return boolean mask of pixels within `width` px of an interior object boundary."""
    # mask: (B, H, W) int64
    if width <= 0:
        return torch.zeros(mask.shape, dtype=torch.bool, device=mask.device)
    valid = mask != ignore_index
    k = 2 * width + 1
    mf = mask.float().unsqueeze(1)  # (B, 1, H, W)
    m_max = F.max_pool2d(mf, kernel_size=k, stride=1, padding=width)
    m_min = -F.max_pool2d(-mf, kernel_size=k, stride=1, padding=width)
    return (m_max != m_min).squeeze(1) & valid


@torch.no_grad()
def eval_segmentation_v3(
    model: nn.Module,
    x: torch.Tensor,
    masks: torch.Tensor,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    num_classes: int,
    thin_classes: tuple[int, ...] = (),
    large_classes: tuple[int, ...] = (),
    boundary_width: int = 2,
    ignore_index: int = 255,
    batch_size: int = 32,
    autocast_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Evaluate mIoU, Boundary IoU, mIoU_thin, and mIoU_large (in percentage points)."""
    model.eval()
    dev = mean.device
    conf_flat = torch.zeros(num_classes * num_classes, dtype=torch.int64, device=dev)
    bnd_inter_d = torch.zeros(num_classes, dtype=torch.int64, device=dev)
    bnd_gt_d = torch.zeros(num_classes, dtype=torch.int64, device=dev)
    bnd_pr_d = torch.zeros(num_classes, dtype=torch.int64, device=dev)

    n = len(masks)
    for start in range(0, n, batch_size):
        xb = (x[start : start + batch_size].to(dev).float() - mean) / std
        yb = masks[start : start + batch_size].to(dev).long()
        with torch.autocast(
            dev.type,
            dtype=autocast_dtype or torch.float32,
            enabled=autocast_dtype is not None,
        ):
            logits = model(xb)
        pred = logits.argmax(dim=1)
        valid = (yb != ignore_index) & (yb >= 0) & (yb < num_classes)
        valid_pred = (pred >= 0) & (pred < num_classes)
        valid_both = valid & valid_pred
        conf_flat += torch.bincount(
            yb[valid_both] * num_classes + pred[valid_both],
            minlength=num_classes * num_classes,
        )

        gt_bnd = _boundary_band(yb, width=boundary_width, ignore_index=ignore_index) & valid
        pr_bnd = _boundary_band(pred, width=boundary_width, ignore_index=ignore_index) & valid
        bnd_gt_d += torch.bincount(yb[gt_bnd], minlength=num_classes)
        bnd_pr_d += torch.bincount(pred[pr_bnd & valid_pred], minlength=num_classes)
        both = gt_bnd & pr_bnd & (yb == pred)
        bnd_inter_d += torch.bincount(yb[both], minlength=num_classes)

    conf = conf_flat.cpu().view(num_classes, num_classes)
    bnd_inter = bnd_inter_d.cpu().double()
    bnd_gt_cnt = bnd_gt_d.cpu().double()
    bnd_pr_cnt = bnd_pr_d.cpu().double()

    inter = conf.diag().double()
    union = conf.sum(0).double() + conf.sum(1).double() - inter
    present = union > 0
    iou_per_class = torch.where(present, inter / union.clamp(min=1.0), torch.nan)
    miou = 100.0 * float(torch.nanmean(iou_per_class).item()) if present.any() else 0.0

    bnd_union = bnd_gt_cnt + bnd_pr_cnt - bnd_inter
    bnd_present = bnd_union > 0
    bnd_iou_per_class = torch.where(bnd_present, bnd_inter / bnd_union.clamp(min=1.0), torch.nan)
    boundary_iou = (
        100.0 * float(torch.nanmean(bnd_iou_per_class).item()) if bnd_present.any() else 0.0
    )

    def _subset_miou(cls_ids: tuple[int, ...]) -> float:
        vals = [iou_per_class[c].item() for c in cls_ids if c < num_classes and present[c]]
        return 100.0 * float(np.mean(vals)) if vals else float("nan")

    return {
        "miou": miou,
        "boundary_iou": boundary_iou,
        "miou_thin": _subset_miou(thin_classes),
        "miou_large": _subset_miou(large_classes),
    }


def _average_precision_1d(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = int(y_true.sum())
    if pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    tp = y_true[order]
    cum_tp = np.cumsum(tp)
    precision = cum_tp / (np.arange(len(tp), dtype=np.float64) + 1.0)
    return float((precision * tp).sum() / pos)


def multilabel_map_macro_micro(y_true: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    """Compute multi-label macro and micro mAP (in percentage points 0..100)."""
    aps = [_average_precision_1d(y_true[:, c], logits[:, c]) for c in range(y_true.shape[1])]
    valid_aps = [a for a in aps if not np.isnan(a)]
    macro = 100.0 * float(np.mean(valid_aps)) if valid_aps else 0.0
    micro = 100.0 * _average_precision_1d(y_true.ravel(), logits.ravel())
    return {"map_macro": macro, "map_micro": micro}


@torch.no_grad()
def eval_classification_v3(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    batch_size: int = 256,
    steps: int | None = None,
    sequential: bool = False,
    autocast_dtype: torch.dtype | None = None,
    input_transform=None,
    multilabel: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Evaluate classification (clean, anytime t=1..T, sequential, or multi-label mAP).

    Returns `(metrics_dict, predictions_dict)` where `predictions_dict` matches
    `V3RunTracker.save_predictions` fields (`y_true`, `y_pred`, `top1_logit`, `margin`).
    """
    model.eval()
    dev = mean.device
    n = len(y)
    is_lattice = isinstance(model, (FlyLatticeA, FlexRecurrentA)) and model.recurrent
    n_steps = (steps or model.timesteps) if is_lattice else (steps if sequential else 1)

    step_correct = np.zeros(n_steps, dtype=np.int64)
    all_logits: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_top1: list[np.ndarray] = []
    all_margin: list[np.ndarray] = []
    all_y: list[np.ndarray] = []

    for start in range(0, n, batch_size):
        xb = x[start : start + batch_size].to(dev).float()
        if sequential or xb.dim() == 5:
            # xb: (B, T, C, H, W)
            xb = (xb - mean.unsqueeze(1)) / std.unsqueeze(1)
        else:
            xb = (xb - mean) / std
        if input_transform is not None:
            xb = input_transform(xb)
        yb = y[start : start + batch_size]

        with torch.autocast(
            dev.type,
            dtype=autocast_dtype or torch.float32,
            enabled=autocast_dtype is not None,
        ):
            if is_lattice:
                # returns (T, B, C)
                logits_seq = model.forward_all_steps(xb, steps=n_steps)
            elif xb.dim() == 5:
                # Frame-averaging baseline for FF/dense controls on A2 sequences
                b, t_len = xb.shape[:2]
                per_t = model(xb.flatten(0, 1)).view(b, t_len, -1).transpose(0, 1)  # (T, B, C)
                logits_seq = torch.stack([per_t[: k + 1].mean(dim=0) for k in range(t_len)], dim=0)
            else:
                logits_seq = model(xb).unsqueeze(0)

        logits_seq_f = logits_seq.float()
        yb_dev = yb.to(dev)
        if not multilabel:
            for ti in range(logits_seq_f.shape[0]):
                step_correct[ti] += int((logits_seq_f[ti].argmax(dim=1) == yb_dev).sum().item())

        final_logits = logits_seq_f[-1].cpu()
        if multilabel:
            all_logits.append(final_logits.numpy())
            all_y.append(yb.cpu().numpy())
            preds = (final_logits > 0).long().numpy()
            all_preds.append(preds.argmax(axis=1))
            top1_val = final_logits.max(dim=1).values.numpy()
            all_top1.append(top1_val)
            all_margin.append(final_logits.abs().mean(dim=1).numpy())
        else:
            top2 = final_logits.topk(k=min(2, final_logits.shape[1]), dim=1).values
            top1_val = top2[:, 0].numpy()
            margin = (
                (top2[:, 0] - top2[:, 1]).numpy() if top2.shape[1] > 1 else np.zeros_like(top1_val)
            )
            all_preds.append(final_logits.argmax(dim=1).numpy())
            all_top1.append(top1_val)
            all_margin.append(margin)
            all_y.append(yb.cpu().numpy())

    preds_dict = {
        "y_true": np.concatenate(all_y, axis=0),
        "y_pred": np.concatenate(all_preds, axis=0),
        "top1_logit": np.concatenate(all_top1, axis=0).astype(np.float16),
        "margin": np.concatenate(all_margin, axis=0).astype(np.float16),
    }

    metrics: dict[str, float] = {}
    if multilabel:
        scores = np.concatenate(all_logits, axis=0)
        targets = preds_dict["y_true"]
        m = multilabel_map_macro_micro(targets, scores)
        metrics.update(m)
        metrics["primary"] = m["map_macro"]
    else:
        for ti in range(n_steps):
            metrics[f"acc_t{ti + 1}"] = 100.0 * float(step_correct[ti]) / max(1, n)
        metrics["top1"] = metrics[f"acc_t{n_steps}"]
        metrics["primary"] = metrics["top1"]
        if n_steps > 1:
            metrics["delta_t"] = metrics[f"acc_t{n_steps}"] - metrics["acc_t1"]

    return metrics, preds_dict
