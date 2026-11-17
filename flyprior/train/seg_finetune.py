"""Pet segmentation fine-tune of a trained Principle B model (SPEC section 6.4).

Loads the arm's final checkpoint, replaces the classifier with SegHead, and fine-tunes all
weights for seg.epochs on Oxford-IIIT Pet trainval at the Tiny-ImageNet LR times
seg.lr_scale, with the shared optimizer and a seg.warmup_epochs warm-up then cosine.
Plain cross-entropy over the three trimap classes. Validation mIoU every epoch, written under
the run record's `segmentation` field; the test mIoU is left to scripts/evaluate_final.py.
"""

import time

import torch
import torch.nn.functional as F
from loguru import logger
from torch import nn

from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline, batches
from flyprior.eval.segmentation import miou
from flyprior.models.principle_b import SegModel
from flyprior.models.registry import build_model
from flyprior.train import checkpoint
from flyprior.train.loop import make_optimizer, make_schedule
from flyprior.util.config import RunCfg
from flyprior.util.record import RunRecord, now
from flyprior.util.seed import epoch_rng, seed_everything


def finetune(cfg: RunCfg, record: RunRecord, ckpt_dir, device=None, backbone=None) -> RunRecord:
    """`backbone` (dev fine-tunes only): the trained classifier's checkpoint when it is not
    `ckpt_dir / "final.pt"`; the fine-tune's own checkpoints always go to `ckpt_dir`."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seg = record.setdefault("segmentation", {"pet_miou": None})
    if seg.get("finished"):
        logger.info(f"{record['run_id']}: segmentation already finished")
        return record
    if not record.get("timestamps", {}).get("finished"):
        raise RuntimeError(f"{record['run_id']}: classification training has not finished")
    seed_everything(cfg.seed)
    net = build_model(cfg)
    net.load_state_dict(checkpoint.load(backbone or ckpt_dir / "final.pt", "cpu")["model"])
    model = SegModel(net).to(device)

    lr = cfg.train.lr[cfg.dataset] * cfg.seg.lr_scale
    epochs, bs = cfg.seg.epochs, cfg.train.batch_size
    bf16 = cfg.train.bf16 and device.type == "cuda"
    train_split = load("oxford_pet", "train", device, target="mask")
    val_split = load("oxford_pet", "val", device, target="mask")
    pipe = Pipeline("oxford_pet", device)
    steps = max(1, len(train_split) // bs)
    opt = make_optimizer(model, lr, cfg)
    sched = make_schedule(opt, cfg.seg.warmup_epochs * steps, epochs * steps)

    seg.update({"lr": lr, "epochs": epochs, "val_miou": seg.get("val_miou", []), "nan_events": 0})
    start = 0
    state = checkpoint.load(ckpt_dir / "seg_last.pt", device)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start = state["epoch"] + 1
        seg["val_miou"] = seg["val_miou"][:start]
    seed_offset = 10_000  # keeps fine-tune data order apart from the classification run's
    for epoch in range(start, epochs):
        t0 = time.time()
        model.train()
        gen = epoch_rng(cfg.seed + seed_offset, epoch, device)
        for idx in batches(len(train_split), bs, device, gen, drop_last=len(train_split) > bs):
            x, m = pipe.augment(train_split.x[idx], gen, train_split.y[idx])
            with torch.autocast(device.type, torch.bfloat16, enabled=bf16):
                logits = model(pipe.normalize(x))
            loss = F.cross_entropy(logits.float(), m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)):
                opt.step()
            else:
                seg["nan_events"] += 1
            sched.step()
        seg["val_miou"].append(
            miou(model, val_split.x, val_split.y, pipe, cfg.train.eval_batch_size, bf16)
        )
        record.save()
        if (epoch + 1) % cfg.train.checkpoint_every == 0 or epoch == epochs - 1:
            checkpoint.save(
                ckpt_dir / "seg_last.pt",
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                epoch=epoch,
            )
        logger.info(
            f"{record['run_id']} seg epoch {epoch + 1}/{epochs} val mIoU "
            f"{seg['val_miou'][-1]:.2f} ({time.time() - t0:.1f}s)"
        )
    checkpoint.save(ckpt_dir / "seg_final.pt", model=model.state_dict())
    seg["finished"] = now()
    record.save()
    return record
