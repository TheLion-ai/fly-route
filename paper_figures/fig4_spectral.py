"""Figure 4 of the FlyBrain paper: spectral routing (Principle C in the code) on Sentinel-2, confirmation runs
with 8 seeds.

    python paper_figures/fig4_spectral.py

Every number is read from `data/fig4_spectral.json`: the test metrics of the Principle C confirmation runs
(`results/v3_c_rev/confirm_c*`, test split, seeds 0-7), written by `export_inputs.py`.
Model names are the names of Table 2 of the manuscript; the code names of the arms are in ARMS.

A) EuroSAT with 2,000 training patches: mean top-1 accuracy, clean, under photometric shift and under band
   dropout at test time.
B) BigEarthNet: mean macro mAP in the same three conditions.
C) paired differences Spectral switchboard minus control in the six conditions of A and B: mean over seeds with
   its percentile bootstrap 95% confidence interval. The bootstrap is the one of `flyprior.stats.bootstrap.diff`
   (10,000 resamples, seed 0), so the planned contrasts carry the numbers of Table 9 of the manuscript.
D) EuroSAT: clean accuracy with 500 and with 2,000 training patches, and band-dropout accuracy of models
   trained without and with band dropout (2,000 training patches).
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from figstyle import AXIS, BAR_H, FOAM, GOLD, INK, INK2, IRIS, ROSE, bar_kw, bare, interval, panel, save, use_style
from paths import DATA, HERE

W, H = 7.2, 8.02
ROW = 0.19  # inches per row, the same in all panels
LEFT = 2.02  # width of the column of model names

ARMS = [  # manuscript name, code arm, colour: the fixed row order of the paper
    ("Spectral switchboard", "C-fly", FOAM),
    ("Early fusion", "C-dense-early", ROSE),
    ("Late fusion", "C-dense-late", GOLD),
    ("Shuffled-band switchboard", "C-null", IRIS),
]
CONDITIONS = [("Clean", "Clean"), ("Photometric\nshift", "Photometric shift"), ("Band\ndropout", "Band dropout")]
GRIDS = json.loads((DATA / "fig4_spectral.json").read_text())["grids"]


def per_seed(grid, key):
    """{model: [value per seed]} for one test metric of one confirmation grid."""
    return {name: GRIDS[grid][arm][f"test/{key}"] for name, arm, _ in ARMS}


def paired_diff(model, ctrl, n_boot=10_000, seed=0):
    """Mean seed-matched difference model - control with a percentile bootstrap 95% confidence interval."""
    d = np.asarray(model, float) - np.asarray(ctrl, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return d.mean(), lo, hi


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


def bars(ax, values, labels, xlabel):
    """One column of bars on a whole 0-100% axis in the fixed model order, the mean after each bar."""
    for y, (name, _, hue) in enumerate(ARMS):
        value = float(np.mean(values[name]))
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
    datasets = [  # heading, values per condition, title of the value axis
        ("EuroSAT", [per_seed("confirm_c1_2k", k) for k in ("clean", "photo_shift", "band_drop")], "Accuracy (%)"),
        ("BigEarthNet", [per_seed("confirm_c2", k) for k in ("map_macro", "photo_shift", "band_drop")], "mAP (%)"),
    ]

    # ------------------------------------------------ A, B: mean values in three test conditions
    cw, gap, group_gap, top = 0.56, 0.32, 0.36, 0.86
    group_w = 3 * cw + 2 * gap
    for g, ((_, source, xlabel), title) in enumerate(
        zip(datasets, ("Sentinel-2 EuroSAT, top-1 accuracy", "Sentinel-2 BigEarthNet, macro mAP"))
    ):
        x0 = LEFT + g * (group_w + group_gap)
        title_at(fig, x0, 0.24, "ab"[g], title)
        for j, ((head, _), values) in enumerate(zip(CONDITIONS, source)):
            x = x0 + j * (cw + gap)
            text_at(fig, x, top - 0.08, head, color=INK, linespacing=1.15)
            bars(axes_at(fig, x, top, cw, len(ARMS) * ROW), values, labels=g == 0 and j == 0, xlabel=xlabel)

    # ------------------------------------------------ C: paired differences against each control
    top = 3.12
    title_at(fig, LEFT, top - 0.58, "c", "Paired differences, Spectral switchboard minus control")
    controls = ARMS[1:]
    n_rows = len(CONDITIONS) * (len(controls) + 1)  # a header row before the controls of each condition
    pw, numw = 1.10, 1.30
    for g, (dataset, source, _) in enumerate(datasets):
        x = LEFT + g * (pw + 0.12 + numw + 0.06)
        x_num = x + pw + 0.12
        text_at(fig, x, top - 0.30, dataset if g else "EuroSAT, 2,000 training patches", color=INK)
        text_at(fig, x_num, top - 0.08, "Difference (95% CI)", fontsize=7.5)
        ax = axes_at(fig, x, top, pw, n_rows * ROW)
        ax.axvline(0, color=AXIS, linewidth=1.2, zorder=1)
        ticks = []
        for c, ((_, condition), values) in enumerate(zip(CONDITIONS, source)):
            y0 = c * (len(controls) + 1)
            if g == 0:
                text_at(fig, LEFT - 0.09, top + (y0 + 0.5) * ROW, condition, ha="right", va="center", fontsize=8.5)
            for k, (name, _, hue) in enumerate(controls):
                y = y0 + 1 + k
                ticks.append(y)
                mean, lo, hi = paired_diff(values[ARMS[0][0]], values[name])
                interval(ax, mean, lo, hi, y, hue)
                text_at(
                    fig,
                    x_num,
                    top + (y + 0.5) * ROW,
                    f"{signed(mean)} ({signed(lo)}, {signed(hi)})",
                    va="center",
                    color=hue.line,
                )
        ax.set_xlim(-10, 22)
        ax.set_xticks([-10, 0, 10, 20], ["−10", "0", "+10", "+20"])
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_yticks(ticks, [name for name, _, _ in controls] * len(CONDITIONS) if g == 0 else [])
        ax.set_xlabel("Difference (percentage points)", fontsize=7.5)
        ax.tick_params(axis="x", length=3, labelsize=7.5)
        bare(ax, keep_x=True)
        if g:
            ax.tick_params(axis="y", length=0)

    # ------------------------------------------------ D: training patches and band-dropout training
    top = 6.82
    title_at(fig, LEFT, top - 0.62, "d", "Sentinel-2 EuroSAT, top-1 accuracy")
    cw, gap, group_gap = 0.90, 0.30, 0.50
    groups = [
        (
            "Clean, by training patches",
            [
                ("500 patches", per_seed("confirm_c1_500", "clean")),
                ("2,000 patches", per_seed("confirm_c1_2k", "clean")),
            ],
        ),
        (
            "Band dropout at test, by band-dropout training",
            [
                ("Without", per_seed("confirm_c1_2k", "band_drop")),
                ("With", per_seed("confirm_c1_2k_bd", "band_drop")),
            ],
        ),
    ]
    x = LEFT
    for g, (heading, columns) in enumerate(groups):
        text_at(fig, x, top - 0.33, heading, color=INK, fontsize=8.5)
        for j, (head, values) in enumerate(columns):
            text_at(fig, x, top - 0.08, head, fontsize=7.5)
            bars(axes_at(fig, x, top, cw, len(ARMS) * ROW), values, labels=g == 0 and j == 0, xlabel="Accuracy (%)")
            x += cw + gap
        x += group_gap - gap

    plt.rcParams["savefig.bbox"] = None
    save(fig, HERE, "fig4_spectral", formats=("png", "svg", "pdf"))


if __name__ == "__main__":
    build()
