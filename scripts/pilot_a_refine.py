"""Quick refinement pilot for Principle A v4 (FlexRecurrentA):
1. A1: mild backbone locked_drop_p (0.03, 0.05) + rec_drop_p=0.10 + GlobalReadoutCarry.
2. A2 (clutter & saccade): ramped T=4 step weights [0.15, 0.20, 0.25, 0.40] + GlobalReadoutCarry.

Strictly uses pilot seeds (100, 101) and VALIDATION splits only.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from flyprior.data.v3_datasets import load_memmap
from flyprior.data.v3_transforms import (
    make_dynamic_clutter_sequence,
    make_saccadic_sequence,
)
from flyprior.models.v3.principle_a_flex import FlexRecurrentA
from flyprior.train.v3_trainer import RGB_STATS, _make_scheduler, _to_cpu_split
from flyprior.util.seed import seed_everything, structure_rng
from scripts.pilot_a_flex import _make_flex_optimizer, _make_val_corruptions
from scripts.pilot_a_sweetspot import run_a1_arm

DATA_ROOT = Path(os.environ.get("FLYPRIOR_DATA", "/home/neuroai/aleksander/.cache/flyprior-data"))


def run_a2_ramped_arm(
    name: str,
    model_fn,
    *,
    tr_x: torch.Tensor,
    tr_y: torch.Tensor,
    val_seq: torch.Tensor,
    val_y: torch.Tensor,
    seq_fn,
    seq_kw: dict[str, Any],
    seq_mode: str,
    train_seq_steps: int,
    eval_seq_steps: int,
    step_weights: list[float],
    device: torch.device,
    seed: int,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 0.15,
    rec_wd: float = 0.0,
    tar_w: float = 0.0,
) -> dict[str, Any]:
    assert len(step_weights) == train_seq_steps
    seed_everything(seed)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True

    mean_l, std_l = RGB_STATS["tiny_imagenet"]
    mean = torch.tensor(mean_l, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
    std = torch.tensor(std_l, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)

    model = model_fn(seed).to(device)
    is_rec = bool(getattr(model, "recurrent", False))
    opt = _make_flex_optimizer(model, lr=lr, weight_decay=5e-4, rec_weight_decay=rec_wd)
    n_train = len(tr_x)
    steps_per_ep = n_train // batch_size
    sched = _make_scheduler(opt, 3 * steps_per_ep, epochs * steps_per_ep)

    t0 = time.time()
    best_acc = -1.0
    best_metrics: dict[str, Any] = {}
    gpu_gen = torch.Generator(device=device)

    for ep in range(epochs):
        model.train()
        gpu_gen.manual_seed(seed * 10000 + ep)
        perm = torch.randperm(n_train, generator=gpu_gen, device=device)
        for start in range(0, n_train - (n_train % batch_size), batch_size):
            idx = perm[start : start + batch_size]
            xb = seq_fn(tr_x[idx], T=train_seq_steps, gen=gpu_gen, **seq_kw)
            xb = (xb.float() - mean) / std
            yb = tr_y[idx]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if is_rec:
                    logits = model.forward_all_steps(xb, steps=train_seq_steps)
                else:
                    b, t_len = xb.shape[:2]
                    per_t = model(xb.flatten(0, 1)).view(b, t_len, -1).transpose(0, 1)
                    logits = torch.stack(
                        [per_t[: k + 1].mean(dim=0) for k in range(t_len)], dim=0
                    )
            loss = sum(
                w * F.cross_entropy(logits[k].float(), yb, label_smoothing=0.1)
                for k, w in enumerate(step_weights)
            )
            if tar_w > 0.0 and getattr(model, "last_tar_loss", None) is not None:
                loss = loss + tar_w * model.last_tar_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            model.eval()
            c_raw = [0] * eval_seq_steps
            c_avg = [0] * eval_seq_steps
            with torch.no_grad():
                for start in range(0, len(val_seq), 256):
                    xb = (val_seq[start : start + 256].float() - mean) / std
                    yb = val_y[start : start + 256]
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        if is_rec:
                            lg_raw = model.forward_all_steps(xb, steps=eval_seq_steps)
                        else:
                            b, t_len = xb.shape[:2]
                            lg_raw = model(xb.flatten(0, 1)).view(b, t_len, -1).transpose(0, 1)
                        lg_avg = torch.stack(
                            [lg_raw[: k + 1].mean(dim=0) for k in range(eval_seq_steps)], dim=0
                        )
                    for ti in range(eval_seq_steps):
                        c_raw[ti] += int((lg_raw[ti].argmax(dim=1) == yb).sum().item())
                        c_avg[ti] += int((lg_avg[ti].argmax(dim=1) == yb).sum().item())
            accs_raw = [100.0 * c / len(val_seq) for c in c_raw]
            accs_avg = [100.0 * c / len(val_seq) for c in c_avg]
            primary = accs_raw[-1] if is_rec else accs_avg[-1]
            if primary >= best_acc:
                best_acc = primary
                best_metrics = {
                    "acc_t1": accs_raw[0],
                    "acc_t2": accs_raw[1],
                    "acc_t4": accs_raw[-1],
                    "delta_t1_t4": accs_raw[-1] - accs_raw[0],
                    "avg_t2": accs_avg[1],
                    "avg_t4": accs_avg[-1],
                    "delta_avg_t1_t4": accs_avg[-1] - accs_avg[0],
                }

    elapsed = time.time() - t0
    row = {
        "name": name,
        "seed": seed,
        "seq_mode": seq_mode,
        "train_T": train_seq_steps,
        "elapsed_s": round(elapsed, 1),
        **best_metrics,
    }
    print(
        f"[A2 {seq_mode:7s} s={seed} | {name:20s}] ({elapsed:4.1f}s) | "
        f"raw: t1={row['acc_t1']:5.2f} t2={row['acc_t2']:5.2f} t4={row['acc_t4']:5.2f} "
        f"(dt={row['delta_t1_t4']:+5.2f}) | avg: t4={row['avg_t4']:5.2f}",
        flush=True,
    )
    return row


def _load_or_init(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text())
    return {"a1": [], "a2_clutter": [], "a2_saccade": []}


def _save(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["a1", "a2_clutter", "a2_saccade"], required=True)
    p.add_argument("--seeds", default="100,101")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=Path("results/v3/pilot_a_refine/summary.json"))
    args = p.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device(args.device)
    data = _load_or_init(args.out)

    if args.part == "a1":
        tr_sp = _to_cpu_split(load_memmap("cifar100", "train", root=DATA_ROOT))
        va_sp = _to_cpu_split(load_memmap("cifar100", "val", root=DATA_ROOT))
        tr_x, tr_y = tr_sp.x.to(device), tr_sp.y.to(device)
        va_x, va_y = va_sp.x.to(device), va_sp.y.to(device)
        val_corrs = _make_val_corruptions(va_sp.x, device)

        done = {(r["name"], r["seed"]) for r in data["a1"]}
        specs = [
            (
                "ff_wide_ld03",
                lambda s: FlexRecurrentA(
                    base_width=30, recurrent=False, ei_mode="none", locked_drop_p=0.03
                ),
                0.0,
                0.0,
                1,
            ),
            (
                "flex_ld03_T2",
                lambda s: FlexRecurrentA(
                    gen=structure_rng(s),
                    base_width=24,
                    timesteps=2,
                    wiring="mid",
                    ei_mode="shunting_film",
                    locked_drop_p=0.03,
                    rec_drop_p=0.10,
                    zoneout_p=0.05,
                ),
                5e-4,
                0.02,
                2,
            ),
            (
                "flex_ld05_T2",
                lambda s: FlexRecurrentA(
                    gen=structure_rng(s),
                    base_width=24,
                    timesteps=2,
                    wiring="mid",
                    ei_mode="shunting_film",
                    locked_drop_p=0.05,
                    rec_drop_p=0.10,
                    zoneout_p=0.05,
                ),
                5e-4,
                0.02,
                2,
            ),
            (
                "flex_ld03_gcarry_T2",
                lambda s: FlexRecurrentA(
                    gen=structure_rng(s),
                    base_width=24,
                    timesteps=2,
                    wiring="mid",
                    ei_mode="shunting_film",
                    locked_drop_p=0.03,
                    rec_drop_p=0.10,
                    zoneout_p=0.05,
                    global_readout_carry=True,
                ),
                5e-4,
                0.02,
                2,
            ),
        ]
        for seed in seeds:
            print(f"\n=== A1 Refinement (seed={seed}, ep=40) ===", flush=True)
            for name, fn, rwd, tarw, ts in specs:
                if (name, seed) in done:
                    print(f"[SKIP] {name} s={seed}", flush=True)
                    continue
                r = run_a1_arm(
                    name,
                    fn,
                    train_x_gpu=tr_x,
                    train_y_gpu=tr_y,
                    val_x_gpu=va_x,
                    val_y_gpu=va_y,
                    val_corruptions=val_corrs,
                    device=device,
                    seed=seed,
                    epochs=40,
                    rec_weight_decay=rwd,
                    tar_weight=tarw,
                    train_steps=ts,
                )
                data["a1"].append(r)
                done.add((name, seed))
                _save(args.out, data)
    else:
        seq_mode = "clutter" if args.part == "a2_clutter" else "saccade"
        train_split = _to_cpu_split(
            load_memmap("tiny_imagenet", "train", protocol="labeled", root=DATA_ROOT),
            max_samples=25000,
        )
        val_split = _to_cpu_split(
            load_memmap("tiny_imagenet", "val", protocol="labeled", root=DATA_ROOT),
            max_samples=4000,
        )
        tr_x = train_split.x.to(device)
        tr_y = train_split.y.to(device)
        seq_fn = make_saccadic_sequence if seq_mode == "saccade" else make_dynamic_clutter_sequence
        seq_kw = {"crop_size": 32} if seq_mode == "saccade" else {"out_size": 48}
        val_seq = seq_fn(
            val_split.x, T=4, gen=torch.Generator("cpu").manual_seed(42), **seq_kw
        ).to(device)
        val_y = val_split.y.to(device)

        key = args.part
        done = {(r["name"], r["seed"]) for r in data[key]}
        w_t4 = [0.15, 0.20, 0.25, 0.40]
        w_t2 = [0.30, 0.70]
        a2_specs = [
            (
                "ff_bw24_ramp",
                lambda s: FlexRecurrentA(
                    in_ch=3, num_classes=200, base_width=24, recurrent=False, ei_mode="none"
                ),
                4,
                w_t4,
                0.0,
                0.0,
            ),
            (
                "flex_ramp_T4",
                lambda s: FlexRecurrentA(
                    in_ch=3,
                    num_classes=200,
                    gen=structure_rng(s),
                    base_width=24,
                    timesteps=4,
                    wiring="mid",
                    ei_mode="shunting_film",
                    rec_drop_p=0.10,
                    zoneout_p=0.05,
                ),
                4,
                w_t4,
                5e-4,
                0.02,
            ),
            (
                "flex_ramp_gcarry_T4",
                lambda s: FlexRecurrentA(
                    in_ch=3,
                    num_classes=200,
                    gen=structure_rng(s),
                    base_width=24,
                    timesteps=4,
                    wiring="mid",
                    ei_mode="shunting_film",
                    rec_drop_p=0.10,
                    zoneout_p=0.05,
                    global_readout_carry=True,
                ),
                4,
                w_t4,
                5e-4,
                0.02,
            ),
            (
                "flex_gcarry_T2tr",
                lambda s: FlexRecurrentA(
                    in_ch=3,
                    num_classes=200,
                    gen=structure_rng(s),
                    base_width=24,
                    timesteps=2,
                    wiring="mid",
                    ei_mode="shunting_film",
                    rec_drop_p=0.10,
                    zoneout_p=0.05,
                    global_readout_carry=True,
                ),
                2,
                w_t2,
                5e-4,
                0.02,
            ),
        ]
        for seed in seeds:
            print(f"\n=== A2 {seq_mode} Refinement (seed={seed}, ep=25) ===", flush=True)
            for name, fn, tr_t, sw, rwd, tarw in a2_specs:
                if (name, seed) in done:
                    print(f"[SKIP] {name} s={seed}", flush=True)
                    continue
                row = run_a2_ramped_arm(
                    name,
                    fn,
                    tr_x=tr_x,
                    tr_y=tr_y,
                    val_seq=val_seq,
                    val_y=val_y,
                    seq_fn=seq_fn,
                    seq_kw=seq_kw,
                    seq_mode=seq_mode,
                    train_seq_steps=tr_t,
                    eval_seq_steps=4,
                    step_weights=sw,
                    device=device,
                    seed=seed,
                    epochs=25,
                    rec_wd=rwd,
                    tar_w=tarw,
                )
                data[key].append(row)
                done.add((name, seed))
                _save(args.out, data)

    print(f"\nSaved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
