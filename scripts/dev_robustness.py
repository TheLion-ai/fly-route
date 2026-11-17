"""Validation-split corruption proxies for development (never the test set, never CIFAR-100-C).

Usage: python scripts/dev_robustness.py results/dev/<run>.json [more records ...]

Applies five synthetic corruptions to the CIFAR-100 validation images, written here after the
CIFAR-100-C recipes at severity 3 (contrast 0.4, brightness +0.15, fog-like low-frequency veil
0.75, Gaussian noise sd 0.08, Gaussian blur sd 1), and writes validation top-1 for each to
results/dev_robustness/<run_id>.json. For a EuroSAT record it writes the band-dropout protocol on
the validation images instead. For a Tiny-ImageNet record it writes validation top-1 on images
downsampled 2x and upsampled back and, when the Pet fine-tune of that record has finished, the
IoU of every trimap class on the Pet validation split; a dev fine-tune record
(scripts/seg_finetune.py with overrides) gets the Pet numbers only. These numbers pick designs in
pilots; claims come only from scripts/evaluate_final.py.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline
from flyprior.eval.classify import top1
from flyprior.eval.robustness import band_dropout, downsample_2x
from flyprior.eval.segmentation import class_iou
from flyprior.models.frontend import blur, gaussian_kernel
from flyprior.models.principle_b import SegModel
from flyprior.models.registry import build_model
from flyprior.train import checkpoint
from flyprior.util.config import RESULTS, cfg_from_record
from flyprior.util.record import RunRecord


def corruptions(device) -> dict:
    gen = torch.Generator(device=device).manual_seed(0)

    def contrast(i):
        m = i.mean(dim=(2, 3), keepdim=True)
        return (i - m) * 0.4 + m

    def fog(i):
        veil = torch.rand(i.shape[0], 1, 4, 4, generator=gen, device=device)
        veil = F.interpolate(veil, size=i.shape[-2:], mode="bicubic", align_corners=False)
        return (i + 0.75 * veil.clamp(0, 1)) / 1.75

    def noise(i):
        return i + 0.08 * torch.randn(i.shape, generator=gen, device=device)

    return {
        "contrast": contrast,
        "brightness": lambda i: i + 0.15,
        "fog": fog,
        "noise": noise,
        "blur": lambda i: blur(i, gaussian_kernel(1.0).to(device)),
    }


def on_pixels(f, pipe):
    """Corruptions act on [0, 1] intensities and are clipped like an image."""

    def g(xn):
        i = (xn * pipe.std + pipe.mean) / 255
        return (f(i).clamp(0, 1) * 255 - pipe.mean) / pipe.std

    return g


def pet_iou(cfg, model, ckpt, device, bf16: bool) -> dict:
    """Validation IoU per trimap class, in points, of a finished Pet fine-tune."""
    seg = SegModel(model)
    seg.load_state_dict(checkpoint.load(ckpt, "cpu")["model"])
    seg.to(device)
    val = load("oxford_pet", "val", device, target="mask")
    pipe = Pipeline("oxford_pet", device)
    iou = 100 * class_iou(seg, val.x, val.y, pipe, cfg.train.eval_batch_size, bf16)
    res = {f"iou_{name}": v for name, v in zip(("pet", "background", "border"), iou.tolist())}
    return {**res, "miou": iou.mean().item()}


def tiny_imagenet(cfg, record, device, bf16: bool) -> dict:
    ckpt = RESULTS / "checkpoints" / record["run_id"]
    res = {}
    if "source" not in record:  # a training record; a dev fine-tune has no classifier of its own
        model = build_model(cfg)
        model.load_state_dict(checkpoint.load(ckpt / "final.pt", "cpu")["model"])
        model.to(device)
        pipe = Pipeline(cfg.dataset, device)
        val = load(cfg.dataset, "val", device)
        bs = cfg.train.eval_batch_size
        res["clean"] = top1(model, val.x, val.y, pipe, bs, bf16)
        res["down2x"] = top1(model, val.x, val.y, pipe, bs, bf16, downsample_2x)
        res["down2x_drop"] = res["clean"] - res["down2x"]
    if (ckpt / "seg_final.pt").exists():
        res.update(pet_iou(cfg, build_model(cfg), ckpt / "seg_final.pt", device, bf16))
    return res


def save(out_dir: Path, record, res: dict) -> None:
    res.update(arm=record["arm"], seed=record["seed"], overrides=record["overrides"])
    (out_dir / f"{record['run_id']}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(record["run_id"], {k: round(v, 2) for k, v in res.items() if isinstance(v, float)})


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = RESULTS / "dev_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:]:
        record = RunRecord.load(Path(path))
        cfg = cfg_from_record(record)
        if cfg.dataset == "tiny_imagenet":
            bf16 = cfg.train.bf16 and device.type == "cuda"
            save(out_dir, record, tiny_imagenet(cfg, record, device, bf16))
            continue
        model = build_model(cfg)
        ckpt = RESULTS / "checkpoints" / record["run_id"] / "final.pt"
        model.load_state_dict(checkpoint.load(ckpt, "cpu")["model"])
        model.to(device)
        pipe = Pipeline(cfg.dataset, device)
        val = load(cfg.dataset, "val", device)
        bf16, bs = cfg.train.bf16 and device.type == "cuda", cfg.train.eval_batch_size

        res = {"clean": top1(model, val.x, val.y, pipe, bs, bf16)}
        if cfg.dataset == "eurosat":
            drop = band_dropout(model, val, pipe, dict(cfg.eurosat["groups"]), bs, bf16)
            res.update(one_group=drop["one_group"]["mean"], two_groups=drop["two_groups"]["mean"])
            res["band_dropout"] = drop
        else:
            for name, f in corruptions(device).items():
                res[name] = top1(model, val.x, val.y, pipe, bs, bf16, on_pixels(f, pipe))
            res["mean_drop"] = res["clean"] - sum(v for k, v in res.items() if k != "clean") / 5
        save(out_dir, record, res)


if __name__ == "__main__":
    main()
