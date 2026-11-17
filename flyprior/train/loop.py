"""The shared training loop (SPEC section 6.2).

SGD with momentum, weight decay on weights only (not BatchNorm, biases or gate floors),
linear warm-up then cosine to zero (stepped per iteration), label smoothing, global-norm
gradient clipping, bf16 autocast on CUDA. Loss is cross-entropy on the final readout.
Validation every epoch; the run record is written after every epoch; checkpoints every
`checkpoint_every` epochs. A step with a non-finite gradient norm is skipped and counted.
"""

import math
import os
import platform
import subprocess
import time

import torch
import torch.nn.functional as F
from loguru import logger
from torch import nn

from flyprior.budget.count import measure
from flyprior.budget.match import rel_delta, target_budget
from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline, batches
from flyprior.eval.classify import top1
from flyprior.models.registry import build_model, input_shape
from flyprior.train import checkpoint
from flyprior.util.config import ROOT, RunCfg, RunPaths, config_hash
from flyprior.util.freeze import freeze_status
from flyprior.util.record import RunRecord, now
from flyprior.util.seed import epoch_rng, seed_everything


class MatchFailed(RuntimeError):
    pass


def git_state() -> tuple[str, bool]:
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout

    return git("rev-parse", "HEAD").strip(), bool(git("status", "--porcelain").strip())


def make_optimizer(model: nn.Module, lr: float, cfg: RunCfg) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim > 1], "weight_decay": cfg.train.weight_decay},
        {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
    ]
    return torch.optim.SGD(groups, lr=lr, momentum=cfg.train.momentum, nesterov=cfg.train.nesterov)


def make_schedule(opt, warmup_steps: int, total_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def drop_one_group(x: torch.Tensor, p: float, groups: list[list[int]], gen) -> torch.Tensor:
    """With probability p per image, one uniformly drawn band group is set to zero after
    normalization (its training mean), the condition of the band-dropout evaluation."""
    n, dev = x.shape[0], x.device
    hit = torch.rand(n, generator=gen, device=dev) < p
    which = torch.randint(0, len(groups), (n,), generator=gen, device=dev)
    keep = torch.ones(n, x.shape[1], device=dev, dtype=x.dtype)
    for g, idx in enumerate(groups):
        rows = (hit & (which == g)).nonzero().squeeze(1)
        keep[rows[:, None], torch.tensor(idx, device=dev)] = 0
    return x * keep[:, :, None, None]


def budget_entry(cfg: RunCfg, model_seed: int) -> dict:
    m = measure(lambda: build_model(cfg, model_seed), input_shape(cfg))
    target = target_budget(cfg.principle)
    d = rel_delta(m, target)
    return {
        **m,
        "match": {
            "target": cfg.match.target,
            "dims": list(cfg.match.dims),
            "delta_params": d["params"],
            "delta_flops": d["flops"],
        },
    }


def check_budget(cfg: RunCfg, budget: dict, strict: bool) -> None:
    bad = [d for d in cfg.match.dims if abs(budget["match"][f"delta_{d}"]) > cfg.match.tol]
    if cfg.match.target and bad:
        msg = f"{cfg.arm} seed {cfg.seed}: out of tolerance on {bad}: {budget['match']}"
        if strict:
            raise MatchFailed(msg + "; run scripts/check_match.py --rematch")
        logger.warning(msg)


def new_record(cfg: RunCfg, paths: RunPaths, overrides: list[str], model, device) -> RunRecord:
    sha, dirty = git_state()
    frozen = freeze_status(cfg)
    budget = budget_entry(cfg, cfg.seed)
    check_budget(cfg, budget, strict=paths.kind == "runs")
    if hasattr(model, "kind_split"):
        budget["kind_split"] = model.kind_split()
    dev = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
    return RunRecord.load_or_new(
        paths.record,
        run_id=paths.run_id,
        kind=paths.kind,
        arm=cfg.arm,
        principle=cfg.principle,
        dataset=cfg.dataset,
        seed=cfg.seed,
        job=cfg.job,
        overrides=overrides,
        git_sha=sha,
        git_dirty=dirty,
        config_hash=config_hash(cfg),
        frozen=frozen,
        post_freeze=cfg.post_freeze,
        realization=model.realization,
        budget=budget,
        train={
            "lr": cfg.train.lr[cfg.dataset],
            "epochs": cfg.train.epochs[cfg.dataset],
            "batch_size": cfg.train.batch_size,
            "device": dev,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "val_top1": [],
            "train_loss": [],
            "lr_at_epoch": [],
            "epoch_s": [],
            "nan_events": 0,
            "wall_s": 0.0,
        },
    )


def init_wandb(cfg: RunCfg, record: RunRecord):
    """Mirror to wandb. The WANDB_MODE environment variable wins over `wandb.mode`."""
    mode = os.environ.get("WANDB_MODE", cfg.wandb.mode)
    if mode == "disabled":
        return None
    from dataclasses import asdict

    import wandb

    tags = [
        cfg.principle,
        cfg.dataset,
        record["kind"],
        "frozen" if record["frozen"] else "unfrozen",
    ]
    return wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        mode=mode,
        name=record["run_id"],
        group=cfg.arm,
        job_type=cfg.job,
        tags=tags,
        id=f"{record['run_id']}-{record['config_hash'][:8]}",
        resume="allow",
        dir=str(ROOT / "results"),
        config={
            **asdict(cfg),
            "config_hash": record["config_hash"],
            "git_sha": record["git_sha"],
            "overrides": record["overrides"],
            "realization": record["realization"],
            "budget": record["budget"],
        },
    )


def train(cfg: RunCfg, paths: RunPaths, overrides: list[str], device=None) -> RunRecord:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if cfg.dataset not in cfg.train.lr:
        raise KeyError(
            f"no learning rate for {cfg.dataset} in configs/harness.lr.yaml; run "
            f"scripts/sweep_lr.py or pass +train.lr.{cfg.dataset}=<lr>"
        )
    seed_everything(cfg.seed)
    model = build_model(cfg).to(device)
    record = new_record(cfg, paths, overrides, model, device)
    if record.get("timestamps", {}).get("finished"):
        logger.info(f"{paths.run_id}: already finished")
        return record

    lr, epochs, bs = cfg.train.lr[cfg.dataset], cfg.train.epochs[cfg.dataset], cfg.train.batch_size
    bf16 = cfg.train.bf16 and device.type == "cuda"
    train_split = load(cfg.dataset, "train", device)
    val_split = load(cfg.dataset, "val", device)
    pipe = Pipeline(cfg.dataset, device)
    steps = len(train_split) // bs
    opt = make_optimizer(model, lr, cfg)
    sched = make_schedule(opt, cfg.train.warmup_epochs * steps, epochs * steps)

    # Follow-up training option (docs/decisions.md, 17 Nov): probability of a training image
    # losing one random band group. Absent for every SPEC arm.
    group_drop = cfg.explore.get("group_drop", 0.0)

    start = 0
    state = checkpoint.load(paths.checkpoints / "last.pt", device)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start = state["epoch"] + 1
        logger.info(f"{paths.run_id}: resuming at epoch {start}")
    # Also without a checkpoint: a run stopped before its first one starts again from epoch 0.
    for key in ("val_top1", "train_loss", "lr_at_epoch", "epoch_s"):
        record["train"][key] = record["train"][key][:start]
    # Learned gate strengths of the follow-up options (principle_a.py): entry 0 is the
    # initialization, entry e the value after epoch e. Absent for every SPEC arm.
    alphas = model.gate_strengths() if hasattr(model, "gate_strengths") else {}
    if alphas:
        record["train"]["gate_alpha"] = (record["train"].get("gate_alpha") or [alphas])[: start + 1]
    record["train"]["nan_events"] = state["nan_events"] if state is not None else 0
    run = init_wandb(cfg, record)

    for epoch in range(start, epochs):
        t0 = time.time()
        model.train()
        gen = epoch_rng(cfg.seed, epoch, device)
        loss_sum = torch.zeros((), device=device)
        for idx in batches(len(train_split), bs, device, gen, drop_last=True):
            x = pipe.normalize(pipe.augment(train_split.x[idx], gen))
            if group_drop:
                x = drop_one_group(x, group_drop, list(cfg.eurosat["groups"].values()), gen)
            with torch.autocast(device.type, torch.bfloat16, enabled=bf16):
                logits = model(x)
            y = train_split.y[idx]
            aux = None
            if isinstance(logits, tuple):  # per-tower training-only classifiers (principle_c.py)
                logits, aux = logits
            if logits.dim() == 3:  # (steps, batch, classes): the loss is averaged over steps
                y, logits = y.repeat(logits.shape[0]), logits.flatten(0, 1)
            loss = F.cross_entropy(logits.float(), y, label_smoothing=cfg.train.label_smoothing)
            if aux is not None:  # mean cross-entropy of the towers, weighted
                loss = loss + model.aux_weight * F.cross_entropy(
                    aux.flatten(0, 1).float(),
                    y.repeat(aux.shape[0]),
                    label_smoothing=cfg.train.label_smoothing,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            if torch.isfinite(gn):
                opt.step()
                loss_sum += loss.detach()
            else:
                record["train"]["nan_events"] += 1
            sched.step()
        val = top1(model, val_split.x, val_split.y, pipe, cfg.train.eval_batch_size, bf16)
        tr = record["train"]
        tr["val_top1"].append(val)
        tr["train_loss"].append(loss_sum.item() / steps)
        tr["lr_at_epoch"].append(opt.param_groups[0]["lr"])
        tr["epoch_s"].append(time.time() - t0)
        tr["wall_s"] = sum(tr["epoch_s"])
        if alphas:
            tr["gate_alpha"].append(model.gate_strengths())
        record.save()
        if run is not None:
            run.log(
                {
                    "epoch": epoch,
                    "val/top1": val,
                    "train/loss": tr["train_loss"][-1],
                    "lr": tr["lr_at_epoch"][-1],
                    "nan_events": tr["nan_events"],
                    "epoch_s": tr["epoch_s"][-1],
                },
                step=epoch,
            )
        last = epoch == epochs - 1
        if (epoch + 1) % cfg.train.checkpoint_every == 0 or last:
            checkpoint.save(
                paths.checkpoints / "last.pt",
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                epoch=epoch,
                nan_events=tr["nan_events"],
            )
        logger.info(
            f"{paths.run_id} epoch {epoch + 1}/{epochs} val {val:.2f} "
            f"loss {tr['train_loss'][-1]:.3f} ({tr['epoch_s'][-1]:.1f}s)"
        )

    checkpoint.save(paths.checkpoints / "final.pt", model=model.state_dict())
    record["timestamps"]["finished"] = now()
    record.save()
    if run is not None:
        run.summary.update({"final_val_top1": record["train"]["val_top1"][-1]})
        run.finish()
    return record
