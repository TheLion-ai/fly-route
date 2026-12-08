"""Generate FlyPrior v3 figures (PNG/SVG) from Parquet and NPZ artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from flyprior.figures.v3_plots import plot_pilot_curves_and_bars, plot_xai_summary
from flyprior.train.tracker import V3_ROOT, find_runs


def main() -> None:
    p = argparse.ArgumentParser(description="Generate v3 figures from results/v3/<grid>")
    p.add_argument("--grid", required=True)
    p.add_argument("--regime", required=True, choices=["A1", "A2", "B1", "B2", "C1", "C2"])
    p.add_argument("--base-dir", type=Path, default=V3_ROOT)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    base_dir = Path(args.base_dir)
    out_dir = args.out or (base_dir / args.grid / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    bars_map = {
        "A1": [
            ("val/top1", "Clean"),
            ("val/occluded", "Occluded"),
            ("val/acc_t1", "t=1"),
            ("val/acc_t4", "t=4"),
        ],
        "A2": [("val/acc_t1", "t=1"), ("val/acc_t4", "t=4"), ("val/delta_t", "Δ(T-1)")],
        "B1": [
            ("val/top1", "Clean"),
            ("val/scale_0.5", "0.5x"),
            ("val/scale_1.5", "1.5x"),
            ("val/scale_mean", "Scale mean"),
        ],
        "B2": [
            ("val/miou", "mIoU"),
            ("val/boundary_iou", "Bnd IoU"),
            ("val/miou_thin", "Thin"),
            ("val/miou_large", "Large"),
        ],
        "C1": [
            ("val/clean", "Clean"),
            ("val/photo_shift", "Photo"),
            ("val/band_drop_1", "Drop-1"),
            ("val/band_drop_2", "Drop-2"),
        ],
        "C2": [
            ("val/map_macro", "mAP macro"),
            ("val/map_micro", "mAP micro"),
            ("val/photo_shift", "Photo"),
            ("val/band_drop", "Drop"),
        ],
    }
    fig = plot_pilot_curves_and_bars(
        args.grid, metric_bars=bars_map[args.regime], base_dir=base_dir
    )
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"summary.{ext}", dpi=200)

    for run in find_runs(grid=args.grid, base_dir=base_dir):
        xfig = plot_xai_summary(run)
        xfig.savefig(out_dir / f"xai_{run.parent.name}_{run.name}.png", dpi=200)

    print(f"Wrote v3 figures to {out_dir}")


if __name__ == "__main__":
    main()
