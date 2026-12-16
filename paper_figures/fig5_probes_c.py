"""Figure 5 of the FlyBrain paper: probes of the trained spectral-routing networks (Principle C in the code),
confirmation runs with 8 seeds.

    python paper_figures/fig5_probes_c.py

Every number is read from `data/fig5_probes_c.json`: the probe outputs of the Principle C confirmation runs
(`results/v3_c_rev/<grid>/<arm>/seed_<0-7>/xai_probes.npz`), written by `export_inputs.py`. They are the
numbers behind Table 10 of the manuscript. The interaction was corrected on 16 December 2026 (docs/decisions.md);
a table made before that date holds the old values.
Model names are the names of Table 2 of the manuscript; the code names of the arms are in ARMS.

A) Integrated Gradients: share of the input attribution that falls on each band group (`group_ig`, normalised
   per seed, then averaged over seeds), for EuroSAT with 2,000 training patches and for BigEarthNet.
B) pairwise interaction of band groups on EuroSAT with 2,000 training patches (`synergy_5x5`): mean and
   standard deviation over seeds of R(i+j) - R(i) - R(j) + R(0), where R is the mean absolute logit with only the
   named band groups present. 0 means no interaction. The matrix is symmetric, so each of the 10 pairs is one row;
   the last row is the mean of the 10 pairs, the "off-diagonal interaction" of Table 10. The colour is the size of
   the mean on a fixed scale from 0 to 1 logit; R(0) is 1.1 to 1.5 here.
C) maximum flow through the four-channel switchboard of Stage 3 (`max_flow`): mean and standard deviation
   over seeds, for the two models that have a switchboard.
"""

import json
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from figstyle import (
    BAR_H,
    FOAM,
    GOLD,
    INK,
    INK2,
    IRIS,
    ROSE,
    SEQ,
    bar_kw,
    bare,
    dot_grid,
    interval,
    panel,
    save,
    use_style,
)
from paths import DATA, HERE

GRIDS = json.loads((DATA / "fig5_probes_c.json").read_text())["grids"]

W, H = 7.2, 8.70
ROW = 0.19  # inches per row, the same in all panels
LEFT = 2.02  # width of the column of model names

ARMS = [  # manuscript name, code arm, colour: the order and colours of Figure 4
    ("Spectral switchboard", "C-fly", FOAM),
    ("Early fusion", "C-dense-early", ROSE),
    ("Late fusion", "C-dense-late", GOLD),
    ("Shuffled-band switchboard", "C-null", IRIS),
]
GROUPS = ["visible", "red edge", "near infrared", "short-wave infrared", "coastal / atmospheric"]
HEADS = ["Visible", "Red edge", "Near\ninfrared", "Short-wave\ninfrared", "Coastal /\natmospheric"]


def probes(grid, arm, key):
    """One probe output for the eight confirmation seeds, stacked along the first axis."""
    return np.array(GRIDS[grid][arm][key], dtype=np.float32)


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


def minus(s):
    return s.replace("-", "−")


def build():
    use_style()
    fig = plt.figure(figsize=(W, H))

    # ------------------------------------------------ A: input attribution by band group
    title_at(fig, LEFT, 0.24, "a", "Input attribution by band group")
    cw, gap = 0.78, 0.22
    for g, (dataset, grid, top) in enumerate(
        (("EuroSAT, 2,000 training patches", "confirm_c1_2k", 0.86), ("BigEarthNet", "confirm_c2", 2.50))
    ):
        text_at(fig, LEFT - 0.09, top - 0.08, dataset, ha="right", fontsize=8.5)
        share = {}
        for name, arm, _ in ARMS:
            ig = probes(grid, arm, "group_ig")
            share[name] = (100 * ig / ig.sum(axis=1, keepdims=True)).mean(axis=0)
        for j, head in enumerate(HEADS):
            x = LEFT + j * (cw + gap)
            if g == 0:
                text_at(fig, x, top - 0.08, head, color=INK, linespacing=1.15)
            ax = axes_at(fig, x, top, cw, len(ARMS) * ROW)
            dot_grid(ax, range(0, 101, 10), span=(len(ARMS) - 0.5, -0.5))
            for y, (name, _, hue) in enumerate(ARMS):
                ax.barh(y, share[name][j], height=BAR_H, **bar_kw(hue))
                ax.annotate(
                    f"{share[name][j]:.1f}",
                    xy=(share[name][j], y),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=hue.line,
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"),
                )
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 50, 100])
            ax.set_ylim(len(ARMS) - 0.5, -0.5)
            ax.set_yticks(range(len(ARMS)), [name for name, _, _ in ARMS] if j == 0 else [])
            ax.set_xlabel("Attribution (%)", fontsize=7.5)
            ax.tick_params(axis="x", length=3, labelsize=7.5)
            bare(ax, keep_x=True)
            if j:
                ax.tick_params(axis="y", length=0)

    # ------------------------------------------------ B: pairwise interaction of band groups
    top = 4.76
    title_at(fig, LEFT, top - 0.66, "b", "Pairwise interaction of band groups, EuroSAT with 2,000 training patches")
    pairs = list(combinations(range(len(GROUPS)), 2))
    by_pair = np.array(  # pair, model, seed
        [[probes("confirm_c1_2k", arm, "synergy_5x5")[:, i, j] for _, arm, _ in ARMS] for i, j in pairs]
    )
    by_pair = np.concatenate([by_pair, by_pair.mean(axis=0, keepdims=True)])
    grid, sd = by_pair.mean(axis=2), by_pair.std(axis=2, ddof=1)
    rows = [f"{GROUPS[i].capitalize()} + {GROUPS[j]}" for i, j in pairs] + ["Mean of the 10 pairs"]
    ys = list(range(len(pairs))) + [len(pairs) + 0.35]  # the mean stands apart from the pairs
    x0, colw = 2.86, 0.92
    ax = axes_at(fig, x0, top, colw * len(ARMS), (ys[-1] + 1) * ROW)
    norm = Normalize(0, 1)
    pad_x, pad_y = 1 / 72 / colw, 1 / 72 / ROW  # a white gap of 2 pt between cells
    for r, y in enumerate(ys):
        for c in range(len(ARMS)):
            ax.add_patch(
                Rectangle(
                    (c + pad_x, y + pad_y),
                    1 - 2 * pad_x,
                    1 - 2 * pad_y,
                    facecolor=SEQ(norm(abs(grid[r, c]))),
                    edgecolor="none",
                )
            )
            mean = f"{grid[r, c] + 0.0:.2f}".replace("-0.00", "0.00")
            label = minus(f"{mean} ({sd[r, c]:.2f})")
            ax.text(c + 0.5, y + 0.5, label, ha="center", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, len(ARMS))
    ax.set_ylim(ys[-1] + 1, 0)
    ax.set_xticks(
        [c + 0.5 for c in range(len(ARMS))],
        [name.replace(" switchboard", "\nswitchboard").replace(" fusion", "\nfusion") for name, _, _ in ARMS],
        fontsize=8,
        color=INK,
        linespacing=1.15,
    )
    ax.xaxis.tick_top()
    ax.set_yticks([y + 0.5 for y in ys], rows)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_ylabel("Band-group pair", fontweight="bold", color=INK)
    text_at(
        fig,
        x0 + colw * len(ARMS) / 2,
        top - 0.42,
        "Mean (SD), logits",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color=INK,
    )

    # ------------------------------------------------ C: capacity of the switchboard
    top = 7.86
    title_at(fig, LEFT, top - 0.60, "c", "Maximum flow through the Stage 3 switchboard")
    switched = [a for a in ARMS if a[1] in ("C-fly", "C-null")]
    pw, numw, group_gap = 0.90, 0.60, 0.12
    for g, (dataset, grid_name) in enumerate(
        (
            ("EuroSAT, 500 patches", "confirm_c1_500"),
            ("EuroSAT, 2,000 patches", "confirm_c1_2k"),
            ("BigEarthNet", "confirm_c2"),
        )
    ):
        x = LEFT + g * (pw + 0.08 + numw + group_gap)
        text_at(fig, x, top - 0.30, dataset, color=INK)
        text_at(fig, x + pw + 0.08, top - 0.08, "Mean (SD)", fontsize=7.5)
        ax = axes_at(fig, x, top, pw, len(switched) * ROW)
        for y, (_, arm, hue) in enumerate(switched):
            flow = probes(grid_name, arm, "max_flow")[:, 0]
            mean, sd = flow.mean(), flow.std(ddof=1)
            interval(ax, mean, mean - sd, mean + sd, y, hue)
            text_at(fig, x + pw + 0.08, top + (y + 0.5) * ROW, f"{mean:.1f} ({sd:.1f})", va="center", color=hue.line)
        ax.set_xlim(0, 110)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(len(switched) - 0.5, -0.5)
        ax.set_yticks(range(len(switched)), [name for name, _, _ in switched] if g == 0 else [])
        ax.set_xlabel("Maximum flow", fontsize=7.5)
        ax.tick_params(axis="x", length=3, labelsize=7.5)
        bare(ax, keep_x=True)
        if g:
            ax.tick_params(axis="y", length=0)

    plt.rcParams["savefig.bbox"] = None
    save(fig, HERE, "fig5_probes_c", formats=("png", "svg", "pdf"))


if __name__ == "__main__":
    build()
