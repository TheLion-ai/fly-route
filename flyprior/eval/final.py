"""Final test-set evaluation of one trained run (SPEC section 12). Called only by
scripts/evaluate_final.py, the one entrypoint that passes final=True.

  A: CIFAR-100 top-1; CIFAR-100-C severity-3 drop over 15 corruptions.
  B: Tiny-ImageNet top-1; top-1 on 2x-downsampled images; Pet test mIoU of the fine-tune.
  C: EuroSAT top-1; top-1 with one and with two band groups zeroed after normalization.
"""

from pathlib import Path

import torch
from loguru import logger

from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline
from flyprior.eval.classify import top1
from flyprior.eval.robustness import band_dropout, cifar100c, downsample_2x
from flyprior.eval.segmentation import miou
from flyprior.models.principle_b import SegModel
from flyprior.models.registry import build_model
from flyprior.train import checkpoint
from flyprior.util.config import cfg_from_record
from flyprior.util.record import RunRecord, now


def evaluate(record: RunRecord, ckpt: Path, device=None) -> dict:
    if record["kind"] != "runs":
        raise PermissionError(
            f"{record['run_id']} is a {record['kind']} run; only clean runs touch the test set"
        )
    if not record.get("timestamps", {}).get("finished"):
        raise RuntimeError(f"{record['run_id']}: training has not finished")
    cfg = cfg_from_record(record)
    if cfg.principle == "B" and not (ckpt / "seg_final.pt").exists():
        raise RuntimeError(f"{record['run_id']}: run scripts/seg_finetune.py first")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    bf16, bs = cfg.train.bf16 and device.type == "cuda", cfg.train.eval_batch_size
    model = build_model(cfg)
    model.load_state_dict(checkpoint.load(ckpt / "final.pt", "cpu")["model"])
    model.to(device)
    pipe = Pipeline(cfg.dataset, device)
    test = load(cfg.dataset, "test", device, final=True, record=record)
    out = {"top1": top1(model, test.x, test.y, pipe, bs, bf16)}

    if cfg.principle == "A":
        out["cifar100c_sev3"] = cifar100c(
            model, pipe, out["top1"], device, bs, bf16, final=True, record=record
        )
    elif cfg.principle == "B":
        out["downsample_2x_top1"] = top1(model, test.x, test.y, pipe, bs, bf16, downsample_2x)
        seg = SegModel(build_model(cfg))
        seg.load_state_dict(checkpoint.load(ckpt / "seg_final.pt", "cpu")["model"])
        seg.to(device)
        pet = load("oxford_pet", "test", device, target="mask", final=True, record=record)
        pet_miou = miou(seg, pet.x, pet.y, Pipeline("oxford_pet", device), bs, bf16)
    else:
        out["band_dropout"] = band_dropout(model, test, pipe, dict(cfg.eurosat["groups"]), bs, bf16)
    out["evaluated_at"] = now()
    record.set_once("test", out)  # both write-once fields only after everything is computed
    if cfg.principle == "B":
        record.set_once("pet_miou", pet_miou, "segmentation")
    logger.info(f"{record['run_id']}: test top-1 {out['top1']:.2f}")
    return out
