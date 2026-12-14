"""Fast GPU-resident directional pilot for Principle A v4 (FlexRecurrentA).

Strictly uses pilot seeds (100, 101) and VALIDATION splits only (never touches test sets
or CIFAR-100-C). Saves incrementally after every run to results/v3/pilot_a_flex/summary.json
and supports --phases & resume.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from flyprior.budget.count import measure
from flyprior.data.v3_datasets import load_memmap
from flyprior.data.v3_transforms import (
    make_dynamic_clutter_sequence,
    make_occluded,
    make_photometric_shift,
    make_saccadic_sequence,
)
from flyprior.models.v3.principle_a import FlyLatticeA
from flyprior.models.v3.principle_a_flex import FlexRecurrentA
from flyprior.train.v3_trainer import RGB_STATS, _make_scheduler, _to_cpu_split
from flyprior.util.seed import seed_everything, structure_rng

DATA_ROOT = Path(os.environ.get("FLYPRIOR_DATA", "/home/neuroai/aleksander/.cache/flyprior-data"))


def _gpu_augment_cifar(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Fast GPU-native random crop (pad=4) + horizontal flip on (B, 3, 32, 32) float tensor."""
    b, _, h, w = x.shape
    pad = 4
    xp = F.pad(x, (pad, pad, pad, pad))
    dy = torch.randint(0, 2 * pad + 1, (b,), generator=gen, device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (b,), generator=gen, device=x.device)
    rows = (dy[:, None] + torch.arange(h, device=x.device))[:, :, None]
    cols = (dx[:, None] + torch.arange(w, device=x.device))[:, None, :]
    bi = torch.arange(b, device=x.device)[:, None, None]
    out = xp.permute(0, 2, 3, 1)[bi, rows, cols].permute(0, 3, 1, 2)
    flip = torch.rand(b, generator=gen, device=x.device) < 0.5
    return torch.where(flip.view(-1, 1, 1, 1), out.flip(-1), out)


def _make_flex_optimizer(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    rec_weight_decay: float,
    momentum: float = 0.9,
) -> torch.optim.Optimizer:
    rec_tokens = (
        "lat_cells",
        "fb_cells",
        "modulators",
        "carries",
        "readout_carry",
        "lat_mods",
        "fb_mods",
    )
    decay, rec_decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "gate_logits" in name:
            no_decay.append(p)
        elif any(tok in name for tok in rec_tokens):
            rec_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": rec_decay, "weight_decay": rec_weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=True)


@torch.no_grad()
def _eval_acc(
    model: nn.Module,
    x_gpu: torch.Tensor,
    y_gpu: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    steps: int | None = None,
    batch_size: int = 512,
    record_ei: bool = False,
) -> dict[str, float]:
    model.eval()
    if hasattr(model, "record_ei_stats"):
        model.record_ei_stats = record_ei

    n = len(x_gpu)
    correct_per_t: list[int] | None = None
    ei_accum: dict[str, list[float]] = {}

    for start in range(0, n, batch_size):
        xb = (x_gpu[start : start + batch_size].float() - mean) / std
        yb = y_gpu[start : start + batch_size]
        with torch.autocast(
            x_gpu.device.type, dtype=torch.bfloat16, enabled=x_gpu.device.type == "cuda"
        ):
            if hasattr(model, "forward_all_steps"):
                logits_all = model.forward_all_steps(xb, steps=steps)
            else:
                logits_all = model(xb).unsqueeze(0)
        t_len = logits_all.shape[0]
        if correct_per_t is None:
            correct_per_t = [0] * t_len
        for ti in range(t_len):
            correct_per_t[ti] += int((logits_all[ti].argmax(dim=1) == yb).sum().item())
        if record_ei and hasattr(model, "ei_telemetry"):
            for k, v in model.ei_telemetry().items():
                ei_accum.setdefault(k, []).append(v)

    if hasattr(model, "record_ei_stats"):
        model.record_ei_stats = False

    assert correct_per_t is not None
    out = {f"acc_t{ti + 1}": 100.0 * c / n for ti, c in enumerate(correct_per_t)}
    out["top1"] = out[f"acc_t{len(correct_per_t)}"]
    out["delta_t"] = out["top1"] - out["acc_t1"]
    if ei_accum:
        for k, vals in ei_accum.items():
            out[f"ei/{k}"] = float(np.mean(vals))
    return out


def _eval_erf_radius(
    model: nn.Module,
    x_gpu: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    steps: int,
) -> dict[str, float]:
    model.eval()
    device = x_gpu.device
    xb = (x_gpu[:16].float() - mean) / std
    out: dict[str, float] = {}
    for st in sorted({1, steps}):
        x_req = xb.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            if hasattr(model, "forward_all_steps"):
                logits = model.forward_all_steps(x_req, steps=st)[-1]
            else:
                logits = model(x_req)
            loss = logits.max(dim=1).values.sum()
            grad = torch.autograd.grad(loss, x_req)[0]
        mag = grad.detach().float().pow(2).sum(dim=1).sqrt()
        h, w = mag.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        mass = mag.flatten(1).sum(dim=1).clamp_min(1e-12)
        cy = (mag * yy).flatten(1).sum(dim=1) / mass
        cx = (mag * xx).flatten(1).sum(dim=1) / mass
        r2 = ((yy[None] - cy[:, None, None]).pow(2) + (xx[None] - cx[:, None, None]).pow(2)) * mag
        rad = (r2.flatten(1).sum(dim=1) / mass).sqrt().mean().item()
        out[f"erf_t{st}"] = float(rad)
    if f"erf_t{steps}" in out and "erf_t1" in out and out["erf_t1"] > 0:
        out["erf_ratio"] = out[f"erf_t{steps}"] / out["erf_t1"]
    return out


def _make_val_corruptions(val_x_cpu: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    g1 = torch.Generator(device="cpu").manual_seed(123)
    g2 = torch.Generator(device="cpu").manual_seed(124)
    g3 = torch.Generator(device="cpu").manual_seed(125)
    g4 = torch.Generator(device="cpu").manual_seed(126)

    def add_noise(x: torch.Tensor, sigma: float, gen: torch.Generator) -> torch.Tensor:
        n = torch.randn(x.shape, generator=gen, dtype=torch.float32) * sigma
        return (x.float() + n).clamp(0.0, 255.0).to(torch.uint8)

    return {
        "occ30": make_occluded(val_x_cpu, (0.2, 0.4), gen=g1).to(device),
        "occ50": make_occluded(val_x_cpu, (0.4, 0.6), gen=g2).to(device),
        "noise25": add_noise(val_x_cpu, 25.0, g3).to(device),
        "noise45": add_noise(val_x_cpu, 45.0, g4).to(device),
        "contrast": make_photometric_shift(val_x_cpu, mode="contrast", strength=0.5).to(device),
        "fog": make_photometric_shift(val_x_cpu, mode="fog", strength=0.35).to(device),
    }


def run_cifar100_experiment(
    name: str,
    model_fn,
    *,
    train_x_gpu: torch.Tensor,
    train_y_gpu: torch.Tensor,
    val_x_gpu: torch.Tensor,
    val_y_gpu: torch.Tensor,
    val_corruptions: dict[str, torch.Tensor],
    device: torch.device,
    seed: int = 100,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 0.15,
    weight_decay: float = 5e-4,
    rec_weight_decay: float = 0.0,
    tar_weight: float = 0.0,
    aux_step_weight: float = 0.15,
    train_steps: int = 2,
) -> dict[str, Any]:
    seed_everything(seed)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True

    model = model_fn(seed).to(device)
    budget = measure(lambda: model_fn(seed), (1, 3, 32, 32))

    mean_l, std_l = RGB_STATS["cifar100"]
    mean = torch.tensor(mean_l, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(std_l, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    n_train = len(train_x_gpu)
    steps_per_ep = n_train // batch_size
    opt = _make_flex_optimizer(
        model, lr=lr, weight_decay=weight_decay, rec_weight_decay=rec_weight_decay
    )
    sched = _make_scheduler(opt, 5 * steps_per_ep, epochs * steps_per_ep)

    t0 = time.time()
    best_val = -1.0
    best_state = None
    gpu_gen = torch.Generator(device=device)

    for ep in range(epochs):
        model.train()
        gpu_gen.manual_seed(seed * 10000 + ep)
        perm = torch.randperm(n_train, generator=gpu_gen, device=device)
        for start in range(0, n_train - (n_train % batch_size), batch_size):
            idx = perm[start : start + batch_size]
            xb = _gpu_augment_cifar(train_x_gpu[idx].float(), gpu_gen)
            xb = (xb - mean) / std
            yb = train_y_gpu[idx]

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(xb)
            if logits.dim() == 3:
                t_len = logits.shape[0]
                loss_last = F.cross_entropy(logits[-1].float(), yb, label_smoothing=0.1)
                if t_len > 1 and aux_step_weight > 0.0:
                    aux = sum(
                        F.cross_entropy(logits[k].float(), yb, label_smoothing=0.1)
                        for k in range(t_len - 1)
                    ) / (t_len - 1)
                    loss = (1.0 - aux_step_weight) * loss_last + aux_step_weight * aux
                else:
                    loss = loss_last
            else:
                loss = F.cross_entropy(logits.float(), yb, label_smoothing=0.1)

            if tar_weight > 0.0 and getattr(model, "last_tar_loss", None) is not None:
                loss = loss + tar_weight * model.last_tar_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            vm = _eval_acc(model, val_x_gpu, val_y_gpu, mean, std)
            if vm["top1"] >= best_val:
                best_val = vm["top1"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    is_rec = bool(getattr(model, "recurrent", False))
    clean_res = _eval_acc(model, val_x_gpu, val_y_gpu, mean, std, record_ei=True)
    res: dict[str, Any] = {
        "name": name,
        "seed": seed,
        "params": budget["params"],
        "flops": budget["flops"],
        "elapsed_s": round(elapsed, 1),
        "clean": clean_res["top1"],
        "clean_t1": clean_res["acc_t1"],
        "clean_dt": clean_res["delta_t"],
    }
    for k, v in clean_res.items():
        if k.startswith("ei/"):
            res[k] = round(v, 4)

    corr_scores = []
    for cname, cx in val_corruptions.items():
        cm = _eval_acc(model, cx, val_y_gpu, mean, std)
        res[cname] = cm["top1"]
        corr_scores.append(cm["top1"])
    res["corrupt_mean"] = float(np.mean(corr_scores))

    if is_rec and train_steps == 2:
        if not any(
            isinstance(m, nn.BatchNorm2d) for m in getattr(model, "L_ff", nn.ModuleList()).modules()
        ):
            c4 = _eval_acc(model, val_x_gpu, val_y_gpu, mean, std, steps=4)
            res["clean_extrap_t4"] = c4["top1"]
            n4 = _eval_acc(model, val_corruptions["noise45"], val_y_gpu, mean, std, steps=4)
            res["noise45_extrap_t4"] = n4["top1"]
            o4 = _eval_acc(model, val_corruptions["occ50"], val_y_gpu, mean, std, steps=4)
            res["occ50_extrap_t4"] = o4["top1"]

    res.update(_eval_erf_radius(model, val_x_gpu, mean, std, steps=train_steps if is_rec else 1))
    extrap_s = (
        f" | t4={res['clean_extrap_t4']:5.2f}/n45={res['noise45_extrap_t4']:4.2f}"
        if "clean_extrap_t4" in res
        else ""
    )
    print(
        f"[{name:22s}] p={budget['params']:>7,d} f={budget['flops'] / 1e6:>5.1f}M "
        f"({elapsed:4.1f}s) | "
        f"clean={res['clean']:5.2f} (dt={res['clean_dt']:+4.2f}) | "
        f"occ30={res['occ30']:5.2f} occ50={res['occ50']:5.2f} "
        f"n25={res['noise25']:5.2f} n45={res['noise45']:5.2f} | "
        f"c_mean={res['corrupt_mean']:5.2f} | erf={res.get('erf_ratio', 1.0):.2f}{extrap_s}",
        flush=True,
    )
    return res


def run_a2_quick(
    arms: dict[str, Any],
    *,
    device: torch.device,
    seed: int = 100,
    epochs: int = 15,
    seq_mode: str = "clutter",
    seq_steps: int = 4,
    max_train: int = 25000,
) -> list[dict[str, Any]]:
    train_split = _to_cpu_split(
        load_memmap("tiny_imagenet", "train", protocol="labeled", root=DATA_ROOT),
        max_samples=max_train,
    )
    val_split = _to_cpu_split(
        load_memmap("tiny_imagenet", "val", protocol="labeled", root=DATA_ROOT),
        max_samples=4000,
    )
    tr_x = train_split.x.to(device)
    tr_y = train_split.y.to(device)
    mean_l, std_l = RGB_STATS["tiny_imagenet"]
    mean = torch.tensor(mean_l, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
    std = torch.tensor(std_l, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)

    seq_fn = make_saccadic_sequence if seq_mode == "saccade" else make_dynamic_clutter_sequence
    seq_kw = {"crop_size": 32} if seq_mode == "saccade" else {"out_size": 48}
    val_seq = seq_fn(
        val_split.x, T=seq_steps, gen=torch.Generator("cpu").manual_seed(42), **seq_kw
    ).to(device)
    val_y = val_split.y.to(device)

    results = []
    batch_size = 256
    n_train = len(tr_x)
    steps_per_ep = n_train // batch_size

    for name, (model_fn, rec_wd, tar_w) in arms.items():
        seed_everything(seed)
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = True
        model = model_fn(seed).to(device)
        is_rec = bool(getattr(model, "recurrent", False))
        opt = _make_flex_optimizer(model, lr=0.15, weight_decay=5e-4, rec_weight_decay=rec_wd)
        sched = _make_scheduler(opt, 3 * steps_per_ep, epochs * steps_per_ep)
        t0 = time.time()
        best_acc = -1.0
        best_metrics: dict[str, float] = {}
        gpu_gen = torch.Generator(device=device)

        for ep in range(epochs):
            model.train()
            gpu_gen.manual_seed(seed * 10000 + ep)
            perm = torch.randperm(n_train, generator=gpu_gen, device=device)
            for start in range(0, n_train - (n_train % batch_size), batch_size):
                idx = perm[start : start + batch_size]
                xb = seq_fn(tr_x[idx], T=seq_steps, gen=gpu_gen, **seq_kw)
                xb = (xb.float() - mean) / std
                yb = tr_y[idx]
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    if is_rec:
                        logits = model.forward_all_steps(xb, steps=seq_steps)
                    else:
                        b, t_len = xb.shape[:2]
                        per_t = model(xb.flatten(0, 1)).view(b, t_len, -1).transpose(0, 1)
                        logits = torch.stack(
                            [per_t[: k + 1].mean(dim=0) for k in range(t_len)], dim=0
                        )
                loss_last = F.cross_entropy(logits[-1].float(), yb, label_smoothing=0.1)
                aux = sum(
                    F.cross_entropy(logits[k].float(), yb, label_smoothing=0.1)
                    for k in range(seq_steps - 1)
                ) / (seq_steps - 1)
                loss = 0.75 * loss_last + 0.25 * aux
                if tar_w > 0.0 and getattr(model, "last_tar_loss", None) is not None:
                    loss = loss + tar_w * model.last_tar_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()

            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                model.eval()
                c_t = [0] * seq_steps
                with torch.no_grad():
                    for start in range(0, len(val_seq), 256):
                        xb = (val_seq[start : start + 256].float() - mean) / std
                        yb = val_y[start : start + 256]
                        with torch.autocast(
                            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                        ):
                            if is_rec:
                                lg = model.forward_all_steps(xb, steps=seq_steps)
                            else:
                                b, t_len = xb.shape[:2]
                                per_t = model(xb.flatten(0, 1)).view(b, t_len, -1).transpose(0, 1)
                                lg = torch.stack(
                                    [per_t[: k + 1].mean(dim=0) for k in range(t_len)], dim=0
                                )
                        for ti in range(seq_steps):
                            c_t[ti] += int((lg[ti].argmax(dim=1) == yb).sum().item())
                accs = [100.0 * c / len(val_seq) for c in c_t]
                if accs[-1] >= best_acc:
                    best_acc = accs[-1]
                    best_metrics = {
                        "acc_t1": accs[0],
                        f"acc_t{seq_steps}": accs[-1],
                        "delta_t": accs[-1] - accs[0],
                    }

        elapsed = time.time() - t0
        row = {"name": name, "seq_mode": seq_mode, "elapsed_s": round(elapsed, 1), **best_metrics}
        results.append(row)
        print(
            f"[A2 {seq_mode:7s} | {name:20s}] ({elapsed:4.1f}s) | "
            f"t1={row['acc_t1']:5.2f} -> t{seq_steps}={row[f'acc_t{seq_steps}']:5.2f} "
            f"(dt={row['delta_t']:+5.2f})",
            flush=True,
        )
    return results


def _load_or_init(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text())
    return {"a1": [], "a2_clutter": [], "a2_saccade": [], "meta": {}}


def _save(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phases", default="1,2,3,4", help="Comma-separated phases to run")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=Path("results/v3/pilot_a_flex/summary.json"))
    args = p.parse_args()

    phases = {int(x.strip()) for x in args.phases.split(",") if x.strip()}
    device = torch.device(args.device)
    data = _load_or_init(args.out)
    done_a1 = {r["name"]: r for r in data["a1"]}

    if phases & {1, 2, 3}:
        tr_sp = _to_cpu_split(load_memmap("cifar100", "train", root=DATA_ROOT))
        va_sp = _to_cpu_split(load_memmap("cifar100", "val", root=DATA_ROOT))
        tr_x, tr_y = tr_sp.x.to(device), tr_sp.y.to(device)
        va_x, va_y = va_sp.x.to(device), va_sp.y.to(device)
        val_corrs = _make_val_corruptions(va_sp.x, device)

        def run_list(specs):
            for name, fn, rwd, tarw, ts in specs:
                if name in done_a1:
                    print(f"[SKIP] {name}", flush=True)
                    continue
                r = run_cifar100_experiment(
                    name,
                    fn,
                    train_x_gpu=tr_x,
                    train_y_gpu=tr_y,
                    val_x_gpu=va_x,
                    val_y_gpu=va_y,
                    val_corruptions=val_corrs,
                    device=device,
                    seed=args.seed,
                    epochs=args.epochs,
                    rec_weight_decay=rwd,
                    tar_weight=tarw,
                    train_steps=ts,
                )
                data["a1"].append(r)
                done_a1[name] = r
                _save(args.out, data)

        if 1 in phases:
            print(
                "=== PHASE 1: Width (bw=24 vs bw=16) & Wiring (post_res vs mid vs v3) @ T=2 ===",
                flush=True,
            )
            run_list(
                [
                    (
                        "bw24_ff_params",
                        lambda s: FlexRecurrentA(base_width=26, recurrent=False, ei_mode="none"),
                        0.0,
                        0.0,
                        1,
                    ),
                    (
                        "bw24_ff_flops_wide",
                        lambda s: FlexRecurrentA(base_width=30, recurrent=False, ei_mode="none"),
                        0.0,
                        0.0,
                        1,
                    ),
                    (
                        "bw24_ff_flops_deep",
                        lambda s: FlexRecurrentA(
                            base_width=24, recurrent=False, unshared_depth=2, ei_mode="none"
                        ),
                        0.0,
                        0.0,
                        1,
                    ),
                    (
                        "bw24_v3_fly_T2",
                        lambda s: FlyLatticeA(
                            in_ch=3,
                            num_classes=100,
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            gates="fly",
                            recurrent=True,
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                    (
                        "bw24_flex_post",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            wiring="post_res",
                            ei_mode="shunting_film",
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                    (
                        "bw24_flex_mid",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            wiring="mid",
                            ei_mode="shunting_film",
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                    (
                        "bw16_ff_params",
                        lambda s: FlexRecurrentA(base_width=17, recurrent=False, ei_mode="none"),
                        0.0,
                        0.0,
                        1,
                    ),
                    (
                        "bw16_ff_flops_wide",
                        lambda s: FlexRecurrentA(base_width=20, recurrent=False, ei_mode="none"),
                        0.0,
                        0.0,
                        1,
                    ),
                    (
                        "bw16_ff_flops_deep",
                        lambda s: FlexRecurrentA(
                            base_width=16, recurrent=False, unshared_depth=2, ei_mode="none"
                        ),
                        0.0,
                        0.0,
                        1,
                    ),
                    (
                        "bw16_flex_post",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=16,
                            timesteps=2,
                            wiring="post_res",
                            ei_mode="shunting_film",
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                    (
                        "bw16_flex_mid",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=16,
                            timesteps=2,
                            wiring="mid",
                            ei_mode="shunting_film",
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                ]
            )

        r_post = done_a1.get("bw24_flex_post")
        r_mid = done_a1.get("bw24_flex_mid")
        best_wiring = (
            "mid"
            if (
                r_mid
                and r_post
                and (r_mid["clean"] + r_mid["corrupt_mean"])
                > (r_post["clean"] + r_post["corrupt_mean"])
            )
            else "post_res"
        )
        data["meta"]["best_wiring"] = best_wiring

        if 2 in phases:
            print(
                f"\n=== PHASE 2: Learnable E/I & Controls (bw=24, wiring={best_wiring}, T=2) ===",
                flush=True,
            )
            run_list(
                [
                    (
                        "bw24_ei_softmax",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            wiring=best_wiring,
                            ei_mode="softmax_mix",
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                    (
                        "bw24_additive_rec",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            wiring=best_wiring,
                            ei_mode="additive",
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                    (
                        "bw24_fly_fixed",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            wiring=best_wiring,
                            ei_mode="fly_fixed",
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                    (
                        "bw24_stateless",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            wiring=best_wiring,
                            ei_mode="shunting_film",
                            stateless=True,
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                ]
            )

        r_shunt = done_a1.get("bw24_flex_mid" if best_wiring == "mid" else "bw24_flex_post")
        r_soft = done_a1.get("bw24_ei_softmax")
        best_ei = (
            "softmax_mix"
            if (
                r_soft
                and r_shunt
                and (r_soft["clean"] + r_soft["corrupt_mean"])
                > (r_shunt["clean"] + r_shunt["corrupt_mean"])
            )
            else "shunting_film"
        )
        data["meta"]["best_ei"] = best_ei

        if 3 in phases:
            print(
                "\n=== PHASE 3: RNN Regularization Ablation + T=4 "
                f"(bw=24, {best_wiring}, {best_ei}) ===",
                flush=True,
            )
            run_list(
                [
                    (
                        "bw24_reg_lockdrop",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            wiring=best_wiring,
                            ei_mode=best_ei,
                            locked_drop_p=0.10,
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                    (
                        "bw24_reg_zoneout",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            wiring=best_wiring,
                            ei_mode=best_ei,
                            zoneout_p=0.15,
                        ),
                        0.0,
                        0.0,
                        2,
                    ),
                    (
                        "bw24_reg_tar_wd",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            wiring=best_wiring,
                            ei_mode=best_ei,
                        ),
                        5e-4,
                        0.05,
                        2,
                    ),
                    (
                        "bw24_reg_full",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=2,
                            wiring=best_wiring,
                            ei_mode=best_ei,
                            locked_drop_p=0.10,
                            zoneout_p=0.10,
                        ),
                        5e-4,
                        0.02,
                        2,
                    ),
                    (
                        "bw24_ff_wide_drop",
                        lambda s: FlexRecurrentA(
                            base_width=30, recurrent=False, ei_mode="none", locked_drop_p=0.10
                        ),
                        0.0,
                        0.0,
                        1,
                    ),
                    (
                        "bw24_reg_full_T4",
                        lambda s: FlexRecurrentA(
                            gen=structure_rng(s),
                            base_width=24,
                            timesteps=4,
                            wiring=best_wiring,
                            ei_mode=best_ei,
                            locked_drop_p=0.10,
                            zoneout_p=0.10,
                        ),
                        5e-4,
                        0.02,
                        4,
                    ),
                ]
            )

    if 4 in phases:
        best_wiring = data["meta"].get("best_wiring", "post_res")
        best_ei = data["meta"].get("best_ei", "shunting_film")
        print(
            "\n=== PHASE 4: Quick A2 Sequential Check "
            f"(bw=24, {best_wiring}, {best_ei}, 15 ep) ===",
            flush=True,
        )
        a2_arms = {
            "bw24_ff_A2": (
                lambda s: FlexRecurrentA(
                    in_ch=3, num_classes=200, base_width=24, recurrent=False, ei_mode="none"
                ),
                0.0,
                0.0,
            ),
            "bw24_stateless_A2": (
                lambda s: FlexRecurrentA(
                    in_ch=3,
                    num_classes=200,
                    gen=structure_rng(s),
                    base_width=24,
                    timesteps=4,
                    wiring=best_wiring,
                    ei_mode=best_ei,
                    stateless=True,
                ),
                0.0,
                0.0,
            ),
            "bw24_flex_A2": (
                lambda s: FlexRecurrentA(
                    in_ch=3,
                    num_classes=200,
                    gen=structure_rng(s),
                    base_width=24,
                    timesteps=4,
                    wiring=best_wiring,
                    ei_mode=best_ei,
                    locked_drop_p=0.10,
                    zoneout_p=0.10,
                ),
                5e-4,
                0.02,
            ),
            "bw24_flex_A2_T2": (
                lambda s: FlexRecurrentA(
                    in_ch=3,
                    num_classes=200,
                    gen=structure_rng(s),
                    base_width=24,
                    timesteps=2,
                    wiring=best_wiring,
                    ei_mode=best_ei,
                    locked_drop_p=0.10,
                    zoneout_p=0.10,
                ),
                5e-4,
                0.02,
            ),
        }
        data["a2_clutter"] = run_a2_quick(
            a2_arms, device=device, seed=args.seed, epochs=15, seq_mode="clutter"
        )
        data["a2_saccade"] = run_a2_quick(
            a2_arms, device=device, seed=args.seed, epochs=15, seq_mode="saccade"
        )
        _save(args.out, data)

    data["meta"].update({"epochs_a1": args.epochs, "seed": args.seed})
    _save(args.out, data)
    print(f"\nSaved pilot results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
