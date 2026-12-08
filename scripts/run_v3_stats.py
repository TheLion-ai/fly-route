"""Run confirmatory FlyPrior v3 statistics (paired bootstrap, 80% MDD, Holm-Bonferroni)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from flyprior.stats.v3_stats import evaluate_family, holm_bonferroni
from flyprior.train.tracker import V3_ROOT, _write_json, load_manifest


def _c(cid: str, grid: str, arm_a: str, arm_b: str, metric: str) -> dict[str, str]:
    return {"id": cid, "grid": grid, "arm_a": arm_a, "arm_b": arm_b, "metric": metric}


FAMILY_CONTRASTS: dict[str, list[dict[str, str]]] = {
    "A": [
        _c("H-A1a_params", "confirm_a1", "A-fly", "A-ff-params", "test/top1"),
        _c("H-A1a_flops_parity", "confirm_a1", "A-fly", "A-ff-flops", "test/top1"),
        _c("H-A1b_mca_ff", "confirm_a1", "A-fly", "A-ff-flops", "test/cifar100c_abs_mca"),
        _c(
            "H-A1b_mca_stateless",
            "confirm_a1",
            "A-fly",
            "A-stateless-mod",
            "test/cifar100c_abs_mca",
        ),
        _c("H-A1b_mca_null", "confirm_a1", "A-fly", "A-null-sign", "test/cifar100c_abs_mca"),
        _c("H-A1b_occ_ff", "confirm_a1", "A-fly", "A-ff-flops", "test/occluded"),
        _c("H-A1b_occ_stateless", "confirm_a1", "A-fly", "A-stateless-mod", "test/occluded"),
        _c("H-A1b_occ_null", "confirm_a1", "A-fly", "A-null-sign", "test/occluded"),
        _c("H-A1c_sacc_t4_ff", "confirm_a2_saccade", "A-fly", "A-ff-flops", "test/acc_t4"),
        _c(
            "H-A1c_sacc_t4_stateless",
            "confirm_a2_saccade",
            "A-fly",
            "A-stateless-mod",
            "test/acc_t4",
        ),
        _c("H-A1c_sacc_dt_ff", "confirm_a2_saccade", "A-fly", "A-ff-flops", "test/delta_t"),
        _c(
            "H-A1c_sacc_dt_stateless",
            "confirm_a2_saccade",
            "A-fly",
            "A-stateless-mod",
            "test/delta_t",
        ),
        _c("H-A1c_clut_t4_ff", "confirm_a2_clutter", "A-fly", "A-ff-flops", "test/acc_t4"),
        _c(
            "H-A1c_clut_t4_stateless",
            "confirm_a2_clutter",
            "A-fly",
            "A-stateless-mod",
            "test/acc_t4",
        ),
        _c("H-A1c_clut_dt_ff", "confirm_a2_clutter", "A-fly", "A-ff-flops", "test/delta_t"),
        _c(
            "H-A1c_clut_dt_stateless",
            "confirm_a2_clutter",
            "A-fly",
            "A-stateless-mod",
            "test/delta_t",
        ),
    ],
    "B": [
        _c("H-B1_bnd_pyr", "confirm_b2", "B-fly", "B-pyramid", "test/boundary_iou"),
        _c("H-B1_thin_pyr", "confirm_b2", "B-fly", "B-pyramid", "test/miou_thin"),
        _c("H-B1_miou_pyr", "confirm_b2", "B-fly", "B-pyramid", "test/miou"),
        _c("H-B1_large_anti", "confirm_b2", "B-fly", "B-anti-fly", "test/miou_large"),
        _c("H-B1_large_uni", "confirm_b2", "B-fly", "B-uniform", "test/miou_large"),
        _c("H-B1_scale_anti", "confirm_b1", "B-fly", "B-anti-fly", "test/scale_mean"),
        _c("H-B1_scale_uni", "confirm_b1", "B-fly", "B-uniform", "test/scale_mean"),
    ],
    "C": [
        _c("H-C1_c2_map_late", "confirm_c2", "C-fly", "C-dense-late", "test/map_macro"),
        _c("H-C1_c2_photo_early", "confirm_c2", "C-fly", "C-dense-early", "test/photo_shift"),
        _c("H-C1_c2_photo_null", "confirm_c2", "C-fly", "C-null", "test/photo_shift"),
        _c("H-C1_c2_bd_early", "confirm_c2", "C-fly", "C-dense-early", "test/band_drop"),
        _c("H-C1_c1_2k_clean_late", "confirm_c1_2k", "C-fly", "C-dense-late", "test/clean"),
        _c(
            "H-C1_c1_2k_photo_early",
            "confirm_c1_2k",
            "C-fly",
            "C-dense-early",
            "test/photo_shift",
        ),
        _c("H-C1_c1_2k_photo_null", "confirm_c1_2k", "C-fly", "C-null", "test/photo_shift"),
        _c("H-C1_c1_2k_bd_early", "confirm_c1_2k", "C-fly", "C-dense-early", "test/band_drop"),
        _c(
            "H-C1_c1_2k_bdp02_early",
            "confirm_c1_2k_bd",
            "C-fly",
            "C-dense-early",
            "test/band_drop",
        ),
        _c("H-C1_c1_500_clean_late", "confirm_c1_500", "C-fly", "C-dense-late", "test/clean"),
    ],
}


def _contrast_ready(base_dir: Path, c: dict[str, str], seeds: tuple[int, ...]) -> bool:
    for arm in (c["arm_a"], c["arm_b"]):
        for s in seeds:
            rdir = base_dir / c["grid"] / arm / f"seed_{s}"
            if not (rdir / "manifest.json").is_file():
                return False
            sm = load_manifest(rdir).get("summary", {})
            if c["metric"] not in sm:
                return False
    return True


def run_stats(
    *,
    base_dir: Path = V3_ROOT,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7),
    families: tuple[str, ...] = ("A", "B", "C"),
    alternative: str = "two-sided",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    lines = [
        f"# FlyPrior v3 Confirmatory Statistics (`n={len(seeds)}` seeds `{list(seeds)}`)",
        "",
    ]

    for fam in families:
        ready = [c for c in FAMILY_CONTRASTS[fam] if _contrast_ready(base_dir, c, seeds)]
        if not ready:
            continue
        per_grid: dict[str, list[dict[str, str]]] = {}
        for c in ready:
            per_grid.setdefault(c["grid"], []).append(c)

        raw_rows: list[dict[str, Any]] = []
        for grid, clist in per_grid.items():
            raw_rows.extend(
                evaluate_family(
                    grid, clist, seeds=seeds, base_dir=base_dir, alternative=alternative
                )
            )

        holm = holm_bonferroni([r["p_raw"] for r in raw_rows])
        rows = [{**r, **h} for r, h in zip(raw_rows, holm)]
        out[fam] = rows

        lines += [
            f"## Family {fam}",
            "| ID | Grid | Contrast | Metric | Mean A vs B | Diff [95% CI] | "
            "MDD(80%) | p_raw | p_holm | Reject |",
            "| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: |",
        ]
        for r in rows:
            ci = r["ci95"]
            parity_note = ""
            if r["id"] == "H-A1a_flops_parity":
                in_margin = ci[0] >= -0.75 and ci[1] <= 0.75
                parity_note = f" (equiv<=0.75:{'YES' if in_margin else 'NO'})"
            rej = "YES" if r["reject"] else "NO"
            lines.append(
                f"| `{r['id']}` | `{r['grid']}` | `{r['arm_a']} - {r['arm_b']}` | "
                f"`{r['metric']}` | {r['mean_a']:.2f} vs {r['mean_b']:.2f} "
                f"| {r['mean_diff']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]{parity_note} "
                f"| {r['mdd_80']:.2f} | {r['p_raw']:.4f} | {r['p_holm']:.4f} | **{rej}** |"
            )
        lines.append("")

    md_path = base_dir / "confirm_stats.md"
    json_path = base_dir / "confirm_stats.json"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n")
    _write_json(json_path, out)
    print("\n".join(lines), flush=True)
    print(f"Saved confirmatory stats -> {md_path} and {json_path}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", type=Path, default=V3_ROOT)
    p.add_argument("--seeds", default="0,1,2,3,4,5,6,7")
    p.add_argument("--families", default="A,B,C")
    p.add_argument("--alternative", choices=["two-sided", "greater"], default="two-sided")
    args = p.parse_args()
    seeds = tuple(int(s.strip()) for s in args.seeds.split(","))
    families = tuple(f.strip().upper() for f in args.families.split(",") if f.strip())
    run_stats(
        base_dir=args.base_dir, seeds=seeds, families=families, alternative=args.alternative
    )


if __name__ == "__main__":
    main()
