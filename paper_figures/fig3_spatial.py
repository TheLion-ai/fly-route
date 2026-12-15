"""Figure 3 of the FlyBrain paper: spatial resolution (Principle B in the code), evaluation runs with 8 seeds.

    python paper_figures/fig3_spatial.py

Every number is read from `results/summary/v3/confirm_b_flex_b1_n8.json` (Tiny-ImageNet) and
`results/summary/v3/confirm_b_flex_b2_n8.json` (ADE20K) of this repository: held-out scores of six models, seeds
0-7, and the paired contrasts written by `scripts/run_b_flex.py`. Set FLYPRIOR_REPO to read another checkout.
Model names are the names of Table 2 of the manuscript; the code names of the arms are in ARMS.

A) ADE20K: mean Boundary IoU, thin-object mIoU, overall mIoU and large-surface mIoU.
B) Tiny-ImageNet: mean top-1 accuracy at the original scale and averaged over five test scales.
C) paired differences between models: mean over seeds with its percentile bootstrap 95% confidence interval, on the
   primary metrics (left) and on the secondary metrics (right) of the locked protocol.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from figstyle import AXIS, BAR_H, FOAM, GOLD, INK, INK2, IRIS, ROSE, bar_kw, bare, interval, panel, save, use_style
from paths import HERE, REPO

W, H = 7.2, 6.84
ROW = 0.19  # inches per row, the same in all panels
LEFT = 2.14  # width of the column of model names

ARMS = [  # manuscript name, code arm, colour: the fixed row order of the paper
    ("Gated multi-scale", "B-flex-spatial", FOAM),
    ("Scalar-gated multi-scale", "B-flex-global", FOAM.lighter()),
    ("Ungated multi-scale", "B-fly", IRIS),
    ("Sequential pyramid", "B-pyramid", ROSE),
    ("Equal-width streams", "B-uniform", GOLD),
    ("Fine-heavy streams", "B-anti-fly", GOLD.lighter()),
]
HUE = {arm: hue for _, arm, hue in ARMS}
PAIRS = [  # row label, model, control; a row has the colour of its control
    ("Gated − Sequential pyramid", "B-flex-spatial", "B-pyramid"),
    ("Scalar-gated − Sequential pyramid", "B-flex-global", "B-pyramid"),
    ("Gated − Scalar-gated", "B-flex-spatial", "B-flex-global"),
    ("Gated − Ungated", "B-flex-spatial", "B-fly"),
]
RESULTS = {
    regime: json.loads((REPO / f"results/summary/v3/confirm_b_flex_{regime.lower()}_n8.json").read_text())
    for regime in ("B1", "B2")
}


def mean_score(regime, arm, metric):
    values = [r["metrics"][f"test/{metric}"] for r in RESULTS[regime]["runs"] if r["arm"] == arm]
    assert len(values) == 8, (regime, arm, len(values))
    return float(np.mean(values))


def contrast(regime, arm, control, metric):
    (c,) = [
        c
        for c in RESULTS[regime]["contrasts"][regime]
        if (c["arm"], c["control"], c["metric"]) == (arm, control, metric)
    ]
    return c["mean_diff"], *c["ci95"]


def axes_at(fig, x, top, w, h):
    """An axes placed in inches: left edge x, upper edge `top` inches below the top of the figure."""
    return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H])


def text_at(fig, x, top, s, **kw):
    kw.setdefault("ha", "left")
    kw.setdefault("va", "baseline")
    kw.setdefault("fontsize", 8)
    kw.setdefault("color", INK2)
    return fig.text(x / W, 1 - top / H, s, **kw)


def title_at(fig, x, top, letter, text):
    text_at(fig, x, top, panel(letter, text), fontsize=9.5, fontweight="bold", color=INK)


def signed(v):
    return f"{v:+.2f}".replace("-", "−")


def bars(ax, regime, metric, labels, xlabel):
    """One column of bars on a whole 0-100% axis in the fixed model order, the mean after each bar."""
    for y, (_, arm, hue) in enumerate(ARMS):
        value = mean_score(regime, arm, metric)
        ax.barh(y, value, height=BAR_H, **bar_kw(hue))
        ax.annotate(
            f"{value:.1f}",
            xy=(value, y),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=hue.line,
        )
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_ylim(len(ARMS) - 0.5, -0.5)
    ax.set_yticks(range(len(ARMS)), [name for name, _, _ in ARMS] if labels else [])
    ax.set_xlabel(xlabel, fontsize=7.5)
    ax.tick_params(axis="x", length=3, labelsize=7.5)
    bare(ax, keep_x=True)
    if not labels:
        ax.tick_params(axis="y", length=0)


def build():
    use_style()
    fig = plt.figure(figsize=(W, H))

    # ------------------------------------------------ A, B: mean scores on the two benchmarks
    cw, gap, group_gap, top = 0.54, 0.30, 0.36, 0.86
    groups = [
        (
            "ADE20K scene segmentation",
            "B2",
            [
                ("Boundary\nIoU", "boundary_iou", "IoU (%)"),
                ("Thin-object\nmIoU", "miou_thin", "mIoU (%)"),
                ("Overall\nmIoU", "miou", "mIoU (%)"),
                ("Large-surface\nmIoU", "miou_large", "mIoU (%)"),
            ],
        ),
        (
            "Tiny-ImageNet",
            "B1",
            [("Original\nscale", "top1", "Accuracy (%)"), ("Five-scale\nmean", "scale_mean", "Accuracy (%)")],
        ),
    ]
    x = LEFT
    for g, (title, regime, columns) in enumerate(groups):
        title_at(fig, x, 0.24, "ab"[g], title)
        for j, (head, metric, xlabel) in enumerate(columns):
            text_at(fig, x, top - 0.08, head, color=INK, linespacing=1.15)
            bars(axes_at(fig, x, top, cw, len(ARMS) * ROW), regime, metric, labels=g == 0 and j == 0, xlabel=xlabel)
            x += cw + gap
        x += group_gap - gap

    # ------------------------------------------------ C: paired differences
    top = 3.40
    title_at(fig, LEFT, top - 0.58, "c", "Paired differences between models")
    sides = [
        (
            "Primary metrics",
            [
                ("B2", "boundary_iou", "ADE20K, Boundary IoU"),
                ("B2", "miou_thin", "ADE20K, thin-object mIoU"),
                ("B1", "scale_mean", "Tiny-ImageNet, five-scale mean"),
            ],
        ),
        (
            "Secondary metrics",
            [
                ("B2", "miou", "ADE20K, overall mIoU"),
                ("B2", "miou_large", "ADE20K, large-surface mIoU"),
                ("B1", "top1", "Tiny-ImageNet, original scale"),
            ],
        ),
    ]
    n_rows = 3 * (len(PAIRS) + 1)  # a header row before the pairs of each metric
    pw, numw = 1.06, 1.26
    for g, (heading, metrics) in enumerate(sides):
        x = LEFT + g * (pw + 0.12 + numw + 0.06)
        x_num = x + pw + 0.12
        text_at(fig, x, top - 0.30, heading, color=INK, fontsize=8.5)
        text_at(fig, x_num, top - 0.08, "Difference (95% CI)", fontsize=7.5)
        ax = axes_at(fig, x, top, pw, n_rows * ROW)
        ticks = []
        for m, (regime, metric, label) in enumerate(metrics):
            y0 = m * (len(PAIRS) + 1)
            ax.vlines(0, y0 + 0.5, y0 + len(PAIRS) + 0.5, color=AXIS, linewidth=1.2, zorder=1)
            text_at(fig, x, top + (y0 + 0.5) * ROW, label, va="center")
            for k, (_, arm, control) in enumerate(PAIRS):
                y = y0 + 1 + k
                ticks.append(y)
                mean, lo, hi = contrast(regime, arm, control, metric)
                hue = HUE[control]
                interval(ax, mean, lo, hi, y, hue)
                text_at(
                    fig,
                    x_num,
                    top + (y + 0.5) * ROW,
                    f"{signed(mean)} ({signed(lo)}, {signed(hi)})",
                    va="center",
                    color=hue.line,
                )
        ax.set_xlim(-1.5, 1.5)
        ax.set_xticks([-1, 0, 1], ["−1", "0", "+1"])
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_yticks(ticks, [name for name, _, _ in PAIRS] * len(metrics) if g == 0 else [])
        ax.set_xlabel("Difference (percentage points)", fontsize=7.5)
        ax.tick_params(axis="x", length=3, labelsize=7.5)
        bare(ax, keep_x=True)
        if g:
            ax.tick_params(axis="y", length=0)

    plt.rcParams["savefig.bbox"] = None
    save(fig, HERE, "fig3_spatial", formats=("png", "svg", "pdf"))


if __name__ == "__main__":
    build()
