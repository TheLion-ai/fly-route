"""Full n=8 Confirmation Runner & Statistical Report for Principle A Flex (v4).

Isolated in `results/v3_a_flex` and gated by `hypotheses_v3_A_flex.lock`.
Runs parallel CUDA workers (`spawn`) across:
  1. confirm_a1         (CIFAR-100, 100 ep, 8 arms x 8 seeds = 64 runs + CIFAR-100-C)
  2. confirm_a2_saccade (Tiny-ImageNet labeled, 25 ep, 4 arms x 8 seeds = 32 runs + T=4 & T=6 test)
  3. confirm_a2_clutter (Tiny-ImageNet labeled, 25 ep, 4 arms x 8 seeds = 32 runs + T=4 & T=6 test)

Resumable via `--skip-completed` (default True). Writes live progress to
`results/v3_a_flex/progress.json` and final statistics + figures to `results/v3_a_flex/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from flyprior.eval.v3_confirm_eval import evaluate_confirm_run
from flyprior.train.tracker import load_history, load_manifest, load_xai_probes, run_dir
from flyprior.train.v3_trainer import V3TrainConfig, is_run_complete, train_v3_run

DEFAULT_BASE = Path("results/v3_a_flex")
DEFAULT_LOCK = Path("hypotheses_v3_A_flex.lock")
DEFAULT_DATA = Path(
    os.environ.get("FLYPRIOR_DATA", "/home/neuroai/aleksander/.cache/flyprior-data")
)

A1_ARMS = [
    "A-flex-T2",
    "A-flex-T4",
    "A-flex-ff-params",
    "A-flex-ff-wide",
    "A-flex-ff-deep",
    "A-flex-stateless",
    "A-flex-additive",
    "A-flex-fly-fixed",
]

A2_SACCADE_ARMS = [
    "A-flex-T4-gcarry",
    "A-flex-T4",
    "A-flex-ff-wide",
    "A-flex-stateless",
]

A2_CLUTTER_ARMS = [
    "A-flex-T4",
    "A-flex-T4-gcarry",
    "A-flex-ff-wide",
    "A-flex-stateless",
]


def build_jobs(
    steps: list[str],
    seeds: list[int],
    base_dir: Path,
    data_dir: Path,
    lock_path: Path,
    device: str,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    if "A1" in steps or "confirm_a1" in steps:
        for seed in seeds:
            for arm in A1_ARMS:
                is_rec = "-ff-" not in arm
                jobs.append(
                    {
                        "grid": "confirm_a1",
                        "arm": arm,
                        "seed": seed,
                        "base_dir": str(base_dir),
                        "data_dir": str(data_dir),
                        "lock_path": str(lock_path),
                        "device": device,
                        "cfg": dict(
                            grid="confirm_a1",
                            arm=arm,
                            seed=seed,
                            principle="A",
                            regime="A1",
                            dataset="cifar100",
                            phase="confirm",
                            epochs=100,
                            batch_size=256,
                            eval_batch_size=256,
                            lr=0.15,
                            optimizer="sgd",
                            weight_decay=5e-4,
                            rec_weight_decay=5e-4 if is_rec else 0.0,
                            tar_weight=0.02 if is_rec else 0.0,
                            step_loss_mode="ramped",
                            warmup_epochs=5,
                            grad_clip=5.0,
                            deterministic=False,
                            eval_ood_every=10,
                            mech_every=10,
                            base_dir=str(base_dir),
                            data_dir=str(data_dir),
                            trackio_enabled=False,
                        ),
                    }
                )

    if "A2" in steps or "confirm_a2_saccade" in steps:
        for seed in seeds:
            for arm in A2_SACCADE_ARMS:
                is_rec = "-ff-" not in arm
                jobs.append(
                    {
                        "grid": "confirm_a2_saccade",
                        "arm": arm,
                        "seed": seed,
                        "base_dir": str(base_dir),
                        "data_dir": str(data_dir),
                        "lock_path": str(lock_path),
                        "device": device,
                        "cfg": dict(
                            grid="confirm_a2_saccade",
                            arm=arm,
                            seed=seed,
                            principle="A",
                            regime="A2",
                            dataset="tiny_imagenet",
                            protocol="labeled",
                            phase="confirm",
                            epochs=25,
                            batch_size=256,
                            eval_batch_size=128,
                            lr=0.15,
                            optimizer="sgd",
                            weight_decay=5e-4,
                            rec_weight_decay=5e-4 if is_rec else 0.0,
                            tar_weight=0.02 if is_rec else 0.0,
                            step_loss_mode="ramped",
                            warmup_epochs=4,
                            grad_clip=5.0,
                            seq_mode="saccade",
                            seq_steps=4,
                            deterministic=False,
                            eval_ood_every=5,
                            mech_every=5,
                            base_dir=str(base_dir),
                            data_dir=str(data_dir),
                            trackio_enabled=False,
                        ),
                    }
                )

    if "A2" in steps or "confirm_a2_clutter" in steps:
        for seed in seeds:
            for arm in A2_CLUTTER_ARMS:
                is_rec = "-ff-" not in arm
                jobs.append(
                    {
                        "grid": "confirm_a2_clutter",
                        "arm": arm,
                        "seed": seed,
                        "base_dir": str(base_dir),
                        "data_dir": str(data_dir),
                        "lock_path": str(lock_path),
                        "device": device,
                        "cfg": dict(
                            grid="confirm_a2_clutter",
                            arm=arm,
                            seed=seed,
                            principle="A",
                            regime="A2",
                            dataset="tiny_imagenet",
                            protocol="labeled",
                            phase="confirm",
                            epochs=25,
                            batch_size=256,
                            eval_batch_size=128,
                            lr=0.15,
                            optimizer="sgd",
                            weight_decay=5e-4,
                            rec_weight_decay=5e-4 if is_rec else 0.0,
                            tar_weight=0.02 if is_rec else 0.0,
                            step_loss_mode="ramped",
                            warmup_epochs=4,
                            grad_clip=5.0,
                            seq_mode="clutter",
                            seq_steps=4,
                            deterministic=False,
                            eval_ood_every=5,
                            mech_every=5,
                            base_dir=str(base_dir),
                            data_dir=str(data_dir),
                            trackio_enabled=False,
                        ),
                    }
                )

    return jobs


def _run_one_job(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    base_dir = Path(job["base_dir"])
    data_dir = Path(job["data_dir"])
    lock_path = Path(job["lock_path"])
    rdir = run_dir(job["grid"], job["arm"], job["seed"], base_dir=base_dir)

    cfg_dict = dict(job["cfg"])
    cfg_dict["base_dir"] = base_dir
    cfg_dict["data_dir"] = data_dir
    cfg = V3TrainConfig(**cfg_dict)

    trained_now = False
    if not is_run_complete(rdir):
        train_v3_run(cfg, device=job["device"], skip_completed=True)
        trained_now = True

    manifest = load_manifest(rdir)
    evaluated_now = False
    if manifest.get("test") is None:
        evaluate_confirm_run(
            rdir,
            device=job["device"],
            data_dir=data_dir,
            lock_path=lock_path,
            eval_cifar100c=True,
        )
        evaluated_now = True
        manifest = load_manifest(rdir)

    elapsed = round(time.time() - t0, 1)
    test = manifest.get("test") or {}
    return {
        "grid": job["grid"],
        "arm": job["arm"],
        "seed": job["seed"],
        "trained_now": trained_now,
        "evaluated_now": evaluated_now,
        "elapsed_s": elapsed,
        "params": int(manifest.get("params", 0)),
        "flops": int(manifest.get("flops", 0)),
        "val_primary": float(manifest.get("summary", {}).get("val/primary", float("nan"))),
        "test_primary": float(test.get("test/primary", float("nan"))),
        "test_occluded": float(test.get("test/occluded", float("nan"))),
        "test_c100c_mca": float(test.get("test/cifar100c_abs_mca", float("nan"))),
        "test_delta_t": float(test.get("test/delta_t", float("nan"))),
        "test_acc_t6": float(test.get("test/acc_t6_gen", float("nan"))),
    }


def _paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 10000) -> dict[str, float]:
    diff = a - b
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    cohen_d = float(mean_d / sd_d) if sd_d > 1e-12 else 0.0
    rng = np.random.default_rng(42)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    if n >= 2 and sd_d > 1e-12:
        t_res = stats.ttest_rel(a, b)
        p_t_two = float(t_res.pvalue)
        p_t_gt = float(t_res.pvalue / 2.0 if t_res.statistic > 0 else 1.0 - t_res.pvalue / 2.0)
    else:
        p_t_two, p_t_gt = 1.0, 1.0
    try:
        w_res = stats.wilcoxon(diff, alternative="greater")
        p_w_gt = float(w_res.pvalue)
    except Exception:
        p_w_gt = p_t_gt
    return {
        "n": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "diff": mean_d,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "cohen_d": cohen_d,
        "p_t_two": p_t_two,
        "p_t_gt": p_t_gt,
        "p_wilcoxon_gt": p_w_gt,
    }


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def generate_report(base_dir: Path, seeds: list[int]) -> dict[str, Any]:
    report: dict[str, Any] = {"grids": {}, "comparisons": []}
    grids_arms = [
        ("confirm_a1", A1_ARMS),
        ("confirm_a2_saccade", A2_SACCADE_ARMS),
        ("confirm_a2_clutter", A2_CLUTTER_ARMS),
    ]

    raw_by_grid: dict[str, dict[str, dict[int, dict[str, float]]]] = {}
    for grid, arms in grids_arms:
        grid_table: dict[str, Any] = {}
        raw_by_grid[grid] = defaultdict(dict)
        for arm in arms:
            rows = []
            for seed in seeds:
                rdir = run_dir(grid, arm, seed, base_dir=base_dir)
                if not (rdir / "manifest.json").is_file():
                    continue
                m = load_manifest(rdir)
                test = m.get("test") or {}
                rec: dict[str, float] = {
                    "params": float(m.get("params", 0)),
                    "flops": float(m.get("flops", 0)),
                    "val_primary": float(m.get("summary", {}).get("val/primary", float("nan"))),
                }
                for k, v in test.items():
                    if isinstance(v, (int, float)):
                        rec[k] = float(v)
                try:
                    hist = load_history(rdir)
                    for col in (
                        "mech/ei/L1/fb_inh_delta_frac",
                        "mech/ei/L2/fb_inh_delta_frac",
                        "mech/ei/L1/lat_inh_delta_frac",
                        "mech/r_ent_L",
                    ):
                        if col in hist.columns:
                            s = hist[col].dropna()
                            if len(s) > 0:
                                rec[col] = float(s.iloc[-1])
                except Exception:
                    pass
                try:
                    xai = load_xai_probes(rdir)
                    if "erf_trained" in xai:
                        from flyprior.probes.neurophys import erf_radius

                        erfs = [erf_radius(e) for e in xai["erf_trained"]]
                        rec["erf_t1"] = float(erfs[0])
                        rec["erf_tlast"] = float(erfs[-1])
                        if erfs[0] > 0:
                            rec["erf_ratio"] = float(erfs[-1] / erfs[0])
                    if "erf_inh_ablated" in xai:
                        from flyprior.probes.neurophys import erf_radius

                        rec["erf_inh_abl"] = float(erf_radius(xai["erf_inh_ablated"][-1]))
                except Exception:
                    pass
                rows.append(rec)
                raw_by_grid[grid][arm][seed] = rec
            if rows:
                agg: dict[str, Any] = {"n": len(rows)}
                all_keys = sorted({k for r in rows for k in r})
                for k in all_keys:
                    vals = [r[k] for r in rows if k in r and np.isfinite(r[k])]
                    if vals:
                        agg[k] = {
                            "mean": float(np.mean(vals)),
                            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                        }
                grid_table[arm] = agg
        report["grids"][grid] = grid_table

    # Key paired comparisons
    comp_specs = [
        ("confirm_a1", "test/primary", "A-flex-T2", "A-flex-ff-params"),
        ("confirm_a1", "test/primary", "A-flex-T2", "A-flex-ff-wide"),
        ("confirm_a1", "test/primary", "A-flex-T2", "A-flex-ff-deep"),
        ("confirm_a1", "test/primary", "A-flex-T4", "A-flex-ff-wide"),
        ("confirm_a1", "test/cifar100c_abs_mca", "A-flex-T2", "A-flex-ff-params"),
        ("confirm_a1", "test/cifar100c_abs_mca", "A-flex-T2", "A-flex-ff-wide"),
        ("confirm_a1", "test/cifar100c_abs_mca", "A-flex-T2", "A-flex-ff-deep"),
        ("confirm_a1", "test/cifar100c_abs_mca", "A-flex-T2", "A-flex-stateless"),
        ("confirm_a1", "test/cifar100c_abs_mca", "A-flex-T2", "A-flex-additive"),
        ("confirm_a1", "test/cifar100c_abs_mca", "A-flex-T2", "A-flex-fly-fixed"),
        ("confirm_a1", "test/cifar100c_abs_mca", "A-flex-T4", "A-flex-ff-wide"),
        ("confirm_a1", "test/cifar100c_abs_mca", "A-flex-T4", "A-flex-fly-fixed"),
        ("confirm_a1", "test/occluded", "A-flex-T2", "A-flex-ff-params"),
        ("confirm_a1", "test/occluded", "A-flex-T2", "A-flex-ff-wide"),
        ("confirm_a1", "test/occluded", "A-flex-T4", "A-flex-ff-wide"),
        ("confirm_a2_saccade", "test/primary", "A-flex-T4-gcarry", "A-flex-ff-wide"),
        ("confirm_a2_saccade", "test/primary", "A-flex-T4-gcarry", "A-flex-stateless"),
        ("confirm_a2_saccade", "test/primary", "A-flex-T4-gcarry", "A-flex-T4"),
        ("confirm_a2_saccade", "test/acc_t6_gen", "A-flex-T4-gcarry", "A-flex-ff-wide"),
        ("confirm_a2_saccade", "test/acc_t6_gen", "A-flex-T4-gcarry", "A-flex-stateless"),
        ("confirm_a2_clutter", "test/primary", "A-flex-T4", "A-flex-ff-wide"),
        ("confirm_a2_clutter", "test/primary", "A-flex-T4", "A-flex-stateless"),
        ("confirm_a2_clutter", "test/acc_t6_gen", "A-flex-T4", "A-flex-ff-wide"),
        ("confirm_a2_clutter", "test/acc_t6_gen", "A-flex-T4", "A-flex-stateless"),
    ]
    comps = []
    for grid, metric, arm_a, arm_b in comp_specs:
        da = raw_by_grid.get(grid, {}).get(arm_a, {})
        db = raw_by_grid.get(grid, {}).get(arm_b, {})
        common = sorted(
            s for s in set(da) & set(db) if metric in da[s] and metric in db[s]
        )
        if len(common) >= 2:
            va = np.array([da[s][metric] for s in common], dtype=float)
            vb = np.array([db[s][metric] for s in common], dtype=float)
            st = _paired_stats(va, vb)
            comps.append({"grid": grid, "metric": metric, "arm_a": arm_a, "arm_b": arm_b, **st})
    if comps:
        adj_gt = _holm_bonferroni([c["p_t_gt"] for c in comps])
        for c, padj in zip(comps, adj_gt):
            c["p_holm_gt"] = padj
    report["comparisons"] = comps

    (base_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", default="A1,A2", help="Comma-separated: A1, A2, or grid names")
    p.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.base_dir.mkdir(parents=True, exist_ok=True)

    if not args.lock_path.is_file():
        raise SystemExit(f"Missing pre-registration lock: {args.lock_path}")

    if args.report_only:
        rep = generate_report(args.base_dir, seeds)
        print(f"Wrote {args.base_dir / 'report.json'} ({len(rep['comparisons'])} comparisons)")
        return

    jobs = build_jobs(steps, seeds, args.base_dir, args.data_dir, args.lock_path, args.device)
    total = len(jobs)
    t_start = time.time()
    print(
        f"=== Principle A Flex Confirmation: {total} jobs | workers={args.workers} | "
        f"device={args.device} | base={args.base_dir} ===",
        flush=True,
    )

    progress_path = args.base_dir / "progress.json"
    done_rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(_run_one_job, job): job for job in jobs}
        for fut in concurrent.futures.as_completed(futs):
            job = futs[fut]
            try:
                res = fut.result()
                done_rows.append(res)
                tag = "RUN" if (res["trained_now"] or res["evaluated_now"]) else "SKIP"
                extra = (
                    f"c100c={res['test_c100c_mca']:5.2f} occ={res['test_occluded']:5.2f}"
                    if res["grid"] == "confirm_a1"
                    else f"dt={res['test_delta_t']:+5.2f} t6={res['test_acc_t6']:5.2f}"
                )
                print(
                    f"[{len(done_rows):3d}/{total:3d} {tag:4s}] {res['grid']:18s} "
                    f"{res['arm']:17s} s={res['seed']} ({res['elapsed_s']:5.1f}s) | "
                    f"val={res['val_primary']:5.2f} test={res['test_primary']:5.2f} | {extra}",
                    flush=True,
                )
            except Exception as exc:
                err = {
                    "grid": job["grid"],
                    "arm": job["arm"],
                    "seed": job["seed"],
                    "err": repr(exc),
                }
                failed.append(err)
                print(f"[ERROR] {err}", flush=True)

            elapsed_tot = round(time.time() - t_start, 1)
            progress_path.write_text(
                json.dumps(
                    {
                        "completed": len(done_rows),
                        "failed": len(failed),
                        "total": total,
                        "elapsed_s": elapsed_tot,
                        "errors": failed,
                    },
                    indent=2,
                )
                + "\n"
            )

    rep = generate_report(args.base_dir, seeds)
    print(
        f"\n=== FINISHED {len(done_rows)}/{total} jobs (failed={len(failed)}) in "
        f"{(time.time() - t_start) / 60:.1f} min -> {args.base_dir / 'report.json'} "
        f"({len(rep['comparisons'])} comparisons) ===",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
