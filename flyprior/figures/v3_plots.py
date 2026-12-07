"""Figure builders for FlyPrior v3 using Rosé Pine Dawn house style and Parquet/NPZ records."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from flyprior.train.tracker import V3_ROOT, collect, find_runs, load_manifest, load_xai_probes

# Rosé Pine Dawn muted pastels + typography
RP_TEXT = "#575279"
RP_MUTED = "#797593"
RP_SUBTLE = "#9893a5"
RP_PINE = "#286983"  # -fly arm (primary biological prior)
RP_ROSE = "#b4637a"  # key negative / dense-early / anti-fly contrast
RP_GOLD = "#ea9d34"  # focus / secondary contrast
RP_FOAM = "#56949f"  # auxiliary
RP_IRIS = "#907aa9"  # auxiliary
RP_BG = "#ffffff"

V3_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Lato", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "text.color": RP_TEXT,
    "axes.labelcolor": RP_TEXT,
    "xtick.labelcolor": RP_MUTED,
    "ytick.labelcolor": RP_MUTED,
    "axes.edgecolor": RP_SUBTLE,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.facecolor": RP_BG,
    "savefig.facecolor": RP_BG,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}


def _arm_color(arm: str) -> str:
    if any(k in arm for k in ("dense-early", "anti-fly", "ff-flops")):
        return RP_ROSE
    if arm.endswith("-fly"):
        return RP_PINE
    if any(k in arm for k in ("stateless", "pyramid", "dense-late")):
        return RP_GOLD
    return RP_SUBTLE


def plot_pilot_curves_and_bars(
    grid: str,
    *,
    metric_bars: list[tuple[str, str]],
    base_dir: Path = V3_ROOT,
) -> Figure:
    """Two-panel summary figure for a v3 grid: (a) val/primary curves, (b) clean vs OOD bars."""
    with matplotlib.rc_context(V3_RC):
        hist = collect("history", grid=grid, base_dir=base_dir)
        runs = find_runs(grid=grid, base_dir=base_dir)
        fig = Figure(figsize=(9.6, 4.0))
        ax1, ax2 = fig.subplots(1, 2)

        arms = sorted({r.parent.name for r in runs})
        # Panel A: learning curves with vertical label de-overlapping
        max_ep = float(hist["epoch"].max()) if not hist.empty else 1.0
        endpoints: list[tuple[float, float, str, str]] = []
        y_vals_all: list[float] = []
        for arm in arms:
            sub = hist[hist["arm"] == arm]
            if sub.empty:
                continue
            grp = sub.groupby("epoch")["val/primary"]
            ep = np.asarray(sorted(grp.groups.keys()))
            mu = grp.mean().to_numpy()
            y_vals_all.extend([float(mu.min()), float(mu.max())])
            col = _arm_color(arm)
            lw = 2.0 if arm.endswith("-fly") and "anti-fly" not in arm else 1.4
            ax1.plot(ep, mu, color=col, linewidth=lw, label=arm)
            endpoints.append((float(mu[-1]), float(ep[-1]), arm, col))
        endpoints.sort(key=lambda t: t[0])
        y_span = (max(y_vals_all) - min(y_vals_all)) if y_vals_all else 100.0
        min_gap = max(0.7, 0.065 * y_span)
        placed_y: list[float] = []
        for y_val, x_val, arm, col in endpoints:
            y_pos = y_val
            if placed_y and y_pos - placed_y[-1] < min_gap:
                y_pos = placed_y[-1] + min_gap
            placed_y.append(y_pos)
            ax1.text(
                x_val + max(0.2, 0.03 * max_ep),
                y_pos,
                f"{arm} ({y_val:.1f})",
                color=col,
                va="center",
                fontsize=7.5,
            )
        ax1.set_title("Validation trajectory", loc="left", fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Primary validation metric")
        ax1.set_xlim(right=max_ep * 1.5 + 0.8)

        # Panel B: grouped bars across requested summary metrics
        manifests = [load_manifest(r) for r in runs]
        x = np.arange(len(metric_bars))
        width = 0.80 / max(1, len(arms))
        max_bar = 0.0
        bar_fs = 5.5 if len(arms) >= 6 else 6.5
        for i, arm in enumerate(arms):
            m_arm = [m["summary"] for m in manifests if m["arm"] == arm]
            vals = [float(np.mean([s.get(k, np.nan) for s in m_arm])) for k, _ in metric_bars]
            offs = x + (i - (len(arms) - 1) / 2.0) * width
            col = _arm_color(arm)
            bars = ax2.bar(offs, vals, width=width * 0.9, color=col, alpha=0.92, label=arm)
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    max_bar = max(max_bar, v)
                    ax2.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + 0.8,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=bar_fs,
                        color=col,
                    )
        ax2.set_xticks(x, [lbl for _, lbl in metric_bars])
        ax2.set_ylim(0, max(100.0, max_bar * 1.18))
        title_pad = 30 if len(arms) > 4 else 22
        ax2.set_title("Clean vs robustness breakdown", loc="left", fontweight="bold", pad=title_pad)
        ax2.set_ylabel("Score (%)")
        ax2.legend(
            frameon=False,
            fontsize=7.0,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncol=3 if len(arms) > 4 else min(4, max(1, len(arms))),
            columnspacing=0.9,
            handlelength=1.4,
        )
        fig.subplots_adjust(
            left=0.07,
            right=0.98,
            top=0.79 if len(arms) > 4 else 0.82,
            bottom=0.14,
            wspace=0.24,
        )
        return fig


def plot_xai_summary(run_dir: Path) -> Figure:
    """Plot mechanistic XAI probes (signed ERF or 5x5 spectral synergy) for a run."""
    with matplotlib.rc_context(V3_RC):
        xai = load_xai_probes(run_dir)
        m = load_manifest(run_dir)
        if "synergy_5x5" in xai:
            fig = Figure(figsize=(4.4, 3.8), layout="constrained")
            ax = fig.subplots(1, 1)
            mat = xai["synergy_5x5"]
            lim = max(1e-4, float(np.abs(mat).max()))
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim)
            labels = ["Vis", "RE", "NIR", "SWIR", "Coast"]
            ax.set_xticks(range(5), labels)
            ax.set_yticks(range(5), labels)
            for i in range(5):
                for j in range(5):
                    txt_col = "#ffffff" if abs(mat[i, j]) > 0.55 * lim else RP_TEXT
                    ax.text(
                        j,
                        i,
                        f"{mat[i, j]:+.2f}",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color=txt_col,
                    )
            ax.set_title(f"{m['arm']} spectral synergy S_ij", loc="left", fontweight="bold")
            fig.colorbar(im, ax=ax, shrink=0.8)
            return fig

        erf = xai["erf_trained"]
        t_steps = erf.shape[0]
        fig = Figure(figsize=(2.4 * t_steps, 2.6), layout="constrained")
        axes = fig.subplots(1, t_steps)
        if t_steps == 1:
            axes = [axes]
        lim = max(1e-5, float(np.abs(erf).max()))
        for t, ax in enumerate(axes):
            ax.imshow(erf[t], cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"t={t + 1}", fontsize=8.5)
        fig.suptitle(f"{m['arm']} signed ERF(t)", fontweight="bold")
        return fig
