"""Figure 3 of the FlyBrain paper as used in the manuscript: spatial resolution (Principle B in the code), 8 seeds.

    python paper_figures/fig3_spatial_compact.py

Every number is read from `results/summary/v3/confirm_b_flex_b1_n8.json` (Tiny-ImageNet) and
`results/summary/v3/confirm_b_flex_b2_n8.json` (ADE20K) of this repository. It shows only the five models of
Table 1 of the manuscript; `fig3_spatial.py` is the full version with Scalar-gated multi-scale and all metrics.

A) paired differences, Gated multi-scale minus Sequential pyramid and minus Ungated multi-scale: mean over seeds with
   its percentile bootstrap 95% confidence interval.
B) mean Boundary IoU (axis 0-5%, all scores are below 5%) and mean accuracy over five test scales (axis 0-100%),
   with the number of parameters of each model on that task.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from figstyle import AXIS, BAR_H, FOAM, GOLD, INK, INK2, IRIS, ROSE, bar_kw, bare, interval, panel, save, use_style
from paths import HERE, REPO

W, H = 6.7, 4.2
ROW = 0.19  # inches per row
LEFT = 1.86  # width of the column of row names
PW, GAP, NUMW, SEP = 1.06, 0.12, 1.22, 0.06  # plot, gap, number column, space between the two halves

ARMS = [  # manuscript name, code arm, colour
    ("Gated multi-scale", "B-flex-spatial", FOAM),
    ("Ungated multi-scale", "B-fly", IRIS),
    ("Sequential pyramid", "B-pyramid", ROSE),
    ("Equal-width streams", "B-uniform", GOLD),
    ("Fine-heavy streams", "B-anti-fly", GOLD.lighter()),
]
METRICS = [
    ("ADE20K Boundary IoU", "B2", "boundary_iou"),
    ("ADE20K thin-object mIoU", "B2", "miou_thin"),
    ("ADE20K overall mIoU", "B2", "miou"),
    ("ADE20K large-surface mIoU", "B2", "miou_large"),
    ("Tiny-ImageNet five-scale mean", "B1", "scale_mean"),
]
RESULTS = {
    r: json.loads((REPO / f"results/summary/v3/confirm_b_flex_{r.lower()}_n8.json").read_text()) for r in ("B1", "B2")
}


def runs(regime, arm):
    found = [r for r in RESULTS[regime]["runs"] if r["arm"] == arm]
    assert len(found) == 8, (regime, arm, len(found))
    return found


def contrast(regime, control, metric):
    (c,) = [
        c
        for c in RESULTS[regime]["contrasts"][regime]
        if (c["arm"], c["control"], c["metric"]) == ("B-flex-spatial", control, metric)
    ]
    return c["mean_diff"], *c["ci95"]


def signed(v):
    return f"{v:+.2f}".replace("-", "−")


def text_at(fig, x, top, s, **kw):
    kw = {"ha": "left", "va": "baseline", "fontsize": 8, "color": INK2, **kw}
    return fig.text(x / W, 1 - top / H, s, **kw)


def plot_at(fig, x, top, names):
    ax = fig.add_axes([x / W, 1 - (top + 5 * ROW) / H, PW / W, 5 * ROW / H])
    ax.set_ylim(4.5, -0.5)
    ax.set_yticks(range(5), names or [""] * 5)
    return ax


def finish(ax, names, xlabel):
    ax.set_xlabel(xlabel, fontsize=7.5, labelpad=4)
    ax.tick_params(axis="x", length=3, labelsize=7.5)
    bare(ax, keep_x=True)
    if not names:
        ax.tick_params(axis="y", length=0)


def build():
    use_style()
    fig = plt.figure(figsize=(W, H))
    xs = [LEFT + g * (PW + GAP + NUMW + SEP) for g in range(2)]

    # ------------------------------------------------ A: paired differences
    top = 0.68
    text_at(
        fig,
        LEFT,
        0.17,
        panel("a", "Paired differences: Gated multi-scale minus control"),
        fontsize=9.5,
        fontweight="bold",
        color=INK,
    )
    for g, (x, (name, control, hue)) in enumerate(zip(xs, (ARMS[2], ARMS[1]))):
        names = [m[0] for m in METRICS] if g == 0 else None
        text_at(fig, x, 0.40, name, color=INK, fontsize=8.5)
        text_at(fig, x + PW + GAP, top - 0.06, "Difference (95% CI)", fontsize=7.5)
        ax = plot_at(fig, x, top, names)
        ax.axvline(0, color=AXIS, linewidth=1.2, zorder=1)
        for y, (_, regime, metric) in enumerate(METRICS):
            mean, lo, hi = contrast(regime, control, metric)
            interval(ax, mean, lo, hi, y, hue)
            text_at(
                fig,
                x + PW + GAP,
                top + (y + 0.5) * ROW,
                f"{signed(mean)} ({signed(lo)}, {signed(hi)})",
                va="center",
                color=hue.line,
            )
        ax.set_xlim(-1.5, 1.5)
        ax.set_xticks([-1, 0, 1], ["−1", "0", "+1"])
        finish(ax, names, "Difference (percentage points)")

    # ------------------------------------------------ B: scores and parameters
    top = 2.82
    text_at(fig, LEFT, top - 0.51, panel("b", "Scores at matched FLOPs"), fontsize=9.5, fontweight="bold", color=INK)
    columns = [
        ("ADE20K Boundary IoU", "B2", "boundary_iou", 5, [0, 2.5, 5], "IoU (%)", 2),
        ("Tiny-ImageNet five-scale mean", "B1", "scale_mean", 100, [0, 50, 100], "Accuracy (%)", 1),
    ]
    for g, (x, (head, regime, metric, xmax, ticks, xlabel, digits)) in enumerate(zip(xs, columns)):
        names = [a[0] for a in ARMS] if g == 0 else None
        text_at(fig, x, top - 0.28, head, color=INK, fontsize=8.5)
        x_num = x + PW + 0.50
        text_at(fig, x_num, top - 0.06, "Parameters", fontsize=7.5)
        ax = plot_at(fig, x, top, names)
        for y, (_, arm, hue) in enumerate(ARMS):
            value = float(np.mean([r["metrics"][f"test/{metric}"] for r in runs(regime, arm)]))
            (params,) = {r["budget"]["params"] for r in runs(regime, arm)}
            ax.barh(y, value, height=BAR_H, **bar_kw(hue))
            ax.annotate(
                f"{value:.{digits}f}",
                xy=(value, y),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=hue.line,
            )
            text_at(fig, x_num, top + (y + 0.5) * ROW, f"{params / 1e6:.2f} M", va="center")
            print(head, arm, round(value, 3), params)
        ax.set_xlim(0, xmax)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        finish(ax, names, xlabel)

    plt.rcParams["savefig.bbox"] = None
    save(fig, HERE, "fig3_spatial_compact", formats=("png", "svg", "pdf"))


if __name__ == "__main__":
    build()
