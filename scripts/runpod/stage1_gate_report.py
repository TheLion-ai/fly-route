"""Inspect Stage 1 Pilot Gate results: A gates/delta_t/ERF, C mAP/band_drop, B2 VRAM & Stage 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from flyprior.probes.neurophys import erf_radius
from flyprior.train.tracker import (
    V3_ROOT,
    _write_json,
    load_history,
    load_manifest,
    load_units,
    load_xai_probes,
)
from flyprior.train.v3_trainer import PILOT_SEEDS


def _last_mech(hist, col: str) -> float:
    if col not in hist.columns:
        return float("nan")
    s = hist[col].dropna()
    return float(s.iloc[-1]) if len(s) else float("nan")


def _summarize_run(rdir: Path) -> dict[str, Any] | None:
    if not (rdir / "manifest.json").is_file():
        return None
    m = load_manifest(rdir)
    if not m.get("timestamps", {}).get("finished"):
        return None
    sm = dict(m.get("summary", {}))
    hist = load_history(rdir)
    ep_sec = float(hist["train/epoch_sec"].mean()) if "train/epoch_sec" in hist else float("nan")
    row: dict[str, Any] = {
        **{k: float(v) for k, v in sm.items() if isinstance(v, (int, float))},
        "lr": float(m.get("config", {}).get("lr", float("nan"))),
        "epoch_sec_mean": ep_sec,
        "peak_vram_mb": float(m.get("peak_vram_mb", float("nan"))),
        "mech/lat_gain": _last_mech(hist, "mech/lat_gain"),
        "mech/fb_inh_gain": _last_mech(hist, "mech/fb_inh_gain"),
        "mech/fb_exc_gain": _last_mech(hist, "mech/fb_exc_gain"),
        "mech/free_fb_inh_frac": _last_mech(hist, "mech/free_fb_inh_frac"),
        "mech/r_ent_L": _last_mech(hist, "mech/r_ent_L"),
        "mech/opp_gamma": _last_mech(hist, "mech/opp_gamma"),
        "mech/bottleneck_z_to_h_rms": _last_mech(hist, "mech/bottleneck_z_to_h_rms"),
    }
    if (rdir / "units.parquet").is_file():
        u = load_units(rdir)
        for col in ("erf_t1", "erf_t2", "erf_t3", "erf_t4"):
            if col in u.columns:
                row[col] = float(u[col].mean())
        if "erf_t1" in row and "erf_t4" in row and row["erf_t1"] > 0:
            row["erf_ratio_t4_t1"] = row["erf_t4"] / row["erf_t1"]
    if (rdir / "xai_probes.npz").is_file():
        xai = load_xai_probes(rdir)
        for key, out_key in (
            ("erf_trained", "erf_trained_t4_rad"),
            ("erf_inh_ablated", "erf_inh_abl_t4_rad"),
            ("erf_exc_ablated", "erf_exc_abl_t4_rad"),
        ):
            if key in xai and len(xai[key]) > 0:
                row[out_key] = float(erf_radius(xai[key][-1]))
    return row


def _agg_runs(run_dirs: list[Path]) -> dict[str, float]:
    rows = [r for d in run_dirs if (r := _summarize_run(d)) is not None]
    if not rows:
        return {}
    keys = sorted({k for r in rows for k in r})
    out: dict[str, float] = {"n_runs": float(len(rows))}
    for k in keys:
        vals = [r[k] for r in rows if k in r and not np.isnan(r[k])]
        if vals:
            out[k] = float(np.mean(vals))
    return out


def _fmt(val: float | None, fmt: str = ".2f") -> str:
    if val is None or np.isnan(val):
        return "—"
    return format(val, fmt)


def build_gate_report(
    *,
    base_dir: Path = V3_ROOT,
    usd_per_hour: float = 0.30,
    seeds: tuple[int, ...] = PILOT_SEEDS,
) -> dict[str, Any]:
    base_dir = Path(base_dir)
    lrs_path = base_dir / "stage1_best_lrs.json"
    best_lrs = json.loads(lrs_path.read_text()) if lrs_path.is_file() else {}

    def _sweep_agg(regime: str, base_grid: str, arm: str) -> dict[str, float]:
        lr = best_lrs.get(regime, {}).get(arm, {}).get("best_lr")
        if lr is None:
            return {}
        grid = f"{base_grid}_lr{float(lr):g}"
        res = _agg_runs([base_dir / grid / arm / f"seed_{s}" for s in seeds])
        if res:
            res["best_lr"] = float(lr)
        return res

    def _fixed_agg(grid: str, arm: str) -> dict[str, float]:
        return _agg_runs([base_dir / grid / arm / f"seed_{s}" for s in seeds])

    a1_arms = ["A-fly", "A-ff-flops", "A-ff-params", "A-stateless-mod", "A-null-sign", "A-free"]
    a1_gate = {
        arm: (_fixed_agg("pilot_a1_gate", arm) or _sweep_agg("A1", "pilot_a1", arm))
        for arm in a1_arms
    }
    a2_sacc = {
        arm: _sweep_agg("A2", "pilot_a2_saccade", arm)
        for arm in ("A-fly", "A-ff-flops", "A-stateless-mod", "A-null-sign")
    }
    a2_clut = {
        arm: _fixed_agg("pilot_a2_clutter", arm)
        for arm in ("A-fly", "A-ff-flops", "A-stateless-mod")
    }

    c_arms = ["C-fly", "C-dense-early", "C-dense-late", "C-null"]
    c1_clean = {arm: _sweep_agg("C1", "pilot_c1_2k", arm) for arm in c_arms}
    c1_bd = {arm: _fixed_agg("pilot_c1_2k_bd", arm) for arm in c_arms}
    c2 = {arm: _sweep_agg("C2", "pilot_c2", arm) for arm in c_arms}

    b_arms = ["B-fly", "B-pyramid", "B-uniform", "B-anti-fly"]
    b1 = {arm: _sweep_agg("B1", "pilot_b1", arm) for arm in b_arms}
    b2 = {arm: _sweep_agg("B2", "pilot_b2_sanity", arm) for arm in b_arms}

    checks: dict[str, dict[str, Any]] = {}
    af = a1_gate.get("A-fly", {})
    if af:
        lat_g = af.get("mech/lat_gain", float("nan"))
        inh_g = af.get("mech/fb_inh_gain", float("nan"))
        exc_g = af.get("mech/fb_exc_gain", float("nan"))
        dt_a1 = af.get("val/delta_t", float("nan"))
        erf_r = af.get("erf_ratio_t4_t1", float("nan"))
        tr_rad = af.get("erf_trained_t4_rad", float("nan"))
        inh_rad = af.get("erf_inh_abl_t4_rad", float("nan"))
        checks["A1_lat_gate_open"] = {
            "value": lat_g,
            "pass": bool(lat_g >= 1e-3),
            "note": "target >= 1e-3 (micro-pilot was 2e-4)",
        }
        checks["A1_fb_inh_gate_open"] = {
            "value": inh_g,
            "pass": bool(inh_g >= 5e-4),
            "note": "target >= 5e-4 (micro-pilot was 4.5e-5)",
        }
        checks["A1_fb_exc_gain"] = {
            "value": exc_g,
            "pass": bool(exc_g >= 5e-4),
            "note": "reference exc gain",
        }
        checks["A1_delta_t_positive"] = {
            "value": dt_a1,
            "pass": bool(dt_a1 > 0.0),
            "note": "acc_t4 - acc_t1 > 0",
        }
        checks["A1_erf_narrows"] = {
            "value": erf_r,
            "pass": bool(erf_r < 1.0),
            "note": "erf_t4 / erf_t1 < 1.0",
        }
        if not np.isnan(tr_rad) and not np.isnan(inh_rad):
            checks["A1_inh_ablation_widens_erf"] = {
                "value": inh_rad - tr_rad,
                "pass": bool(inh_rad > tr_rad),
                "note": "erf_inh_ablated - erf_trained at t=4 (>0 confirms Hoeller sharpening)",
            }

    if a2_sacc.get("A-fly") and a2_sacc.get("A-stateless-mod"):
        d_sacc = a2_sacc["A-fly"].get("val/acc_t4", np.nan) - a2_sacc["A-stateless-mod"].get(
            "val/acc_t4", np.nan
        )
        checks["A2_saccade_fly_vs_stateless"] = {
            "value": d_sacc,
            "pass": bool(d_sacc > 0.0),
            "note": "val/acc_t4 A-fly - A-stateless-mod",
        }
    if a2_clut.get("A-fly") and a2_clut.get("A-stateless-mod"):
        d_clut = a2_clut["A-fly"].get("val/acc_t4", np.nan) - a2_clut["A-stateless-mod"].get(
            "val/acc_t4", np.nan
        )
        checks["A2_clutter_fly_vs_stateless"] = {
            "value": d_clut,
            "pass": bool(d_clut > 0.0),
            "note": "val/acc_t4 A-fly - A-stateless-mod",
        }

    if c2.get("C-fly") and c2.get("C-dense-late"):
        d_map = c2["C-fly"].get("val/map_macro", np.nan) - c2["C-dense-late"].get(
            "val/map_macro", np.nan
        )
        d_bd2 = c2["C-fly"].get("val/band_drop", np.nan) - c2["C-dense-late"].get(
            "val/band_drop", np.nan
        )
        checks["C2_fly_vs_dense_late_map_macro"] = {
            "value": d_map,
            "pass": bool(d_map > 0.0),
            "note": "C-fly - C-dense-late mAP_macro",
        }
        checks["C2_fly_vs_dense_late_band_drop"] = {
            "value": d_bd2,
            "pass": bool(d_bd2 > 0.0),
            "note": "C-fly - C-dense-late band_drop",
        }

    if c1_bd.get("C-fly") and c1_bd.get("C-dense-late"):
        d_bd1 = c1_bd["C-fly"].get("val/band_drop", np.nan) - c1_bd["C-dense-late"].get(
            "val/band_drop", np.nan
        )
        checks["C1_bdp0.2_fly_vs_dense_late_band_drop"] = {
            "value": d_bd1,
            "pass": bool(d_bd1 > -1.0),
            "note": "C-fly vs C-dense-late band_drop when trained with band_drop_p=0.2",
        }

    b2_vram = max([r.get("peak_vram_mb", 0.0) for r in b2.values()] or [0.0])
    if b2:
        checks["B2_vram_under_24gb"] = {
            "value": b2_vram,
            "pass": bool(0 < b2_vram < 21_500.0),
            "note": "MB peak VRAM at bs=32 (<21.5 GB safe)",
        }

    def _mean_ep_sec(d: dict[str, dict[str, float]], default: float) -> float:
        vals = [
            v["epoch_sec_mean"]
            for v in d.values()
            if "epoch_sec_mean" in v and not np.isnan(v["epoch_sec_mean"])
        ]
        return float(np.mean(vals)) if vals else default

    c1_sec = _mean_ep_sec(c1_clean, 2.0)
    c2_sec = _mean_ep_sec(c2, 15.0)
    a1_sec = _mean_ep_sec(a1_gate, 10.0)
    a2_sec = _mean_ep_sec(a2_sacc, 14.0) * 3.0
    b1_sec = _mean_ep_sec(b1, 4.5) * 3.0
    b2_sec = _mean_ep_sec(b2, 14.0) * (20210.0 / 4000.0)

    stage2_plan = [
        ("confirm_c1_2k (4x8x60)", 4 * 8 * 60 * c1_sec / 3600.0),
        ("confirm_c1_2k_bd (4x8x60)", 4 * 8 * 60 * c1_sec / 3600.0),
        ("confirm_c1_500 (4x8x60)", 4 * 8 * 60 * (c1_sec * 0.35) / 3600.0),
        ("confirm_c2 (4x8x25)", 4 * 8 * 25 * c2_sec / 3600.0),
        ("confirm_a1 (6x8x100 + cifar100c)", 6 * 8 * 100 * a1_sec / 3600.0 + 0.65),
        ("confirm_a2_saccade (4x8x25)", 4 * 8 * 25 * a2_sec / 3600.0),
        ("confirm_a2_clutter (3x8x25)", 3 * 8 * 25 * (a2_sec * 1.25) / 3600.0),
        ("confirm_b1 (4x8x45)", 4 * 8 * 45 * b1_sec / 3600.0),
        ("confirm_b2 (4x8x30)", 4 * 8 * 30 * b2_sec / 3600.0),
    ]
    total_s2_h = sum(h for _, h in stage2_plan)

    lines = [
        "# FlyPrior v3 — Stage 1 Pilot Gate Report",
        "",
        "## 1. Automated Gate Checks",
        "| Check | Value | Status | Note |",
        "| :--- | ---: | :---: | :--- |",
    ]
    for name, c in checks.items():
        st = "PASS" if c["pass"] else "CHECK"
        lines.append(f"| `{name}` | `{_fmt(c['value'], '.4g')}` | **{st}** | {c['note']} |")

    lines += [
        "",
        "## 2. Principle A: A1 (`pilot_a1_gate`, 60 ep) & A2 (`saccade` / `clutter`)",
        "| Arm | Best LR | Top-1 | Occl | acc_t1 -> acc_t4 (delta_t) | "
        "lat_gain | fb_inh | fb_exc | erf_t1 -> erf_t4 (ratio) | ERF trained vs inh-abl |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for arm, r in a1_gate.items():
        if not r:
            continue
        lr_s = _fmt(r.get("best_lr", r.get("lr")), ".3g")
        t1_s, t4_s = _fmt(r.get("val/acc_t1")), _fmt(r.get("val/acc_t4"))
        dt_s = _fmt(r.get("val/delta_t"), "+.2f")
        lat_s = _fmt(r.get("mech/lat_gain"), ".2e")
        inh_s = _fmt(r.get("mech/fb_inh_gain"), ".2e")
        exc_s = _fmt(r.get("mech/fb_exc_gain"), ".2e")
        e1_s, e4_s = _fmt(r.get("erf_t1")), _fmt(r.get("erf_t4"))
        er_s = _fmt(r.get("erf_ratio_t4_t1"), ".3f")
        tr_s = _fmt(r.get("erf_trained_t4_rad"))
        ab_s = _fmt(r.get("erf_inh_abl_t4_rad"))
        lines.append(
            f"| `{arm}` | `{lr_s}` | {_fmt(r.get('val/top1'))} | {_fmt(r.get('val/occluded'))} "
            f"| {t1_s} -> {t4_s} ({dt_s}) | {lat_s} | {inh_s} | {exc_s} "
            f"| {e1_s} -> {e4_s} ({er_s}) | {tr_s} vs {ab_s} |"
        )

    lines += [
        "",
        "### A2 Saccadic & Dynamic-Clutter (`tiny_imagenet`)",
        "| Grid | Arm | acc_t1 | acc_t4 | delta_t | s/ep |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for gname, d in (("A2 saccade", a2_sacc), ("A2 clutter", a2_clut)):
        for arm, r in d.items():
            if not r:
                continue
            lines.append(
                f"| {gname} | `{arm}` | {_fmt(r.get('val/acc_t1'))} | {_fmt(r.get('val/acc_t4'))} "
                f"| {_fmt(r.get('val/delta_t'), '+.2f')} | {_fmt(r.get('epoch_sec_mean'), '.1f')} |"
            )

    lines += [
        "",
        "## 3. Principle C: C2 (`m_bigearthnet`) & C1 (`m_eurosat 2k`, `p=0.0` vs `p=0.2`)",
        "| Grid | Arm | Best LR | Clean / mAP_macro | mAP_micro | "
        "Photo | BandDrop (1 / 2 / mean) | opp_gamma | z/h rms |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for gname, d in (
        ("C2 bigearthnet", c2),
        ("C1 2k (p=0.0)", c1_clean),
        ("C1 2k (p=0.2)", c1_bd),
    ):
        for arm, r in d.items():
            if not r:
                continue
            main_m = r.get("val/map_macro", r.get("val/clean", float("nan")))
            lr_s = _fmt(r.get("best_lr", r.get("lr")), ".3g")
            bd1 = _fmt(r.get("val/band_drop_1"))
            bd2 = _fmt(r.get("val/band_drop_2"))
            bdm = _fmt(r.get("val/band_drop"))
            og_s = _fmt(r.get("mech/opp_gamma"), ".3f")
            zh_s = _fmt(r.get("mech/bottleneck_z_to_h_rms"), ".2f")
            lines.append(
                f"| {gname} | `{arm}` | `{lr_s}` | {_fmt(main_m)} | {_fmt(r.get('val/map_micro'))} "
                f"| {_fmt(r.get('val/photo_shift'))} | {bd1} / {bd2} / **{bdm}** "
                f"| {og_s} | {zh_s} |"
            )

    lines += [
        "",
        "## 4. Principle B: B2 (`ade20k` `bs=32` Sanity) & B1 (`tiny_imagenet`)",
        "| Grid | Arm | Best LR | mIoU / Top-1 | Bnd IoU / Scale mean | "
        "Thin | Large | Peak VRAM (MB) | s/ep |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, r in b2.items():
        if not r:
            continue
        lr_s = _fmt(r.get("best_lr"), ".3g")
        lines.append(
            f"| B2 ade20k (4k) | `{arm}` | `{lr_s}` | {_fmt(r.get('val/miou'))} "
            f"| {_fmt(r.get('val/boundary_iou'))} | {_fmt(r.get('val/miou_thin'))} "
            f"| {_fmt(r.get('val/miou_large'))} | {r.get('peak_vram_mb', 0.0):.0f} "
            f"| {_fmt(r.get('epoch_sec_mean'), '.1f')} |"
        )
    for arm, r in b1.items():
        if not r:
            continue
        lr_s = _fmt(r.get("best_lr"), ".3g")
        lines.append(
            f"| B1 tiny (30k) | `{arm}` | `{lr_s}` | {_fmt(r.get('val/top1'))} "
            f"| {_fmt(r.get('val/scale_mean'))} | — | — | {r.get('peak_vram_mb', 0.0):.0f} "
            f"| {_fmt(r.get('epoch_sec_mean'), '.1f')} |"
        )

    lines += [
        "",
        f"## 5. Projected Stage 2 Cost (8 seeds `0..7`, @ ${usd_per_hour:.2f}/h)",
        "| Block | Est. GPU-h | Est. USD |",
        "| :--- | ---: | ---: |",
    ]
    for label, hrs in stage2_plan:
        lines.append(f"| `{label}` | {hrs:.2f} h | ${hrs * usd_per_hour:.2f} |")
    total_usd = total_s2_h * usd_per_hour
    lines.append(f"| **TOTAL STAGE 2** | **{total_s2_h:.2f} h** | **${total_usd:.2f}** |")

    md = "\n".join(lines) + "\n"
    md_path = base_dir / "stage1_gate_report.md"
    json_path = base_dir / "stage1_gate_report.json"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md)
    payload = {
        "checks": checks,
        "a1_gate": a1_gate,
        "a2_saccade": a2_sacc,
        "a2_clutter": a2_clut,
        "c1_clean": c1_clean,
        "c1_bd": c1_bd,
        "c2": c2,
        "b1": b1,
        "b2": b2,
        "stage2_projected_hours": total_s2_h,
        "stage2_projected_usd": total_usd,
    }
    _write_json(json_path, payload)
    print(md, flush=True)
    print(f"Wrote Stage 1 gate report -> {md_path} and {json_path}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", type=Path, default=V3_ROOT)
    p.add_argument("--usd-per-hour", type=float, default=0.30)
    p.add_argument("--seeds", default="100,101")
    args = p.parse_args()
    seeds = tuple(int(s.strip()) for s in args.seeds.split(","))
    build_gate_report(base_dir=args.base_dir, usd_per_hour=args.usd_per_hour, seeds=seeds)


if __name__ == "__main__":
    main()
