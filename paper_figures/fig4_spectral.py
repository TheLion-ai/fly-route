"""Figure 4 of the FlyBrain paper: Approach C (spectral routing) on Sentinel-2, confirmation runs with 8 seeds.

    python paper_figures/fig4_spectral.py

Every number is read from `data/fig4_spectral.json`: the test metrics of the Approach C confirmation runs
(`results/v3_c_rev/confirm_c*`, test split, seeds 0-7), written by `export_inputs.py`.
Model names are the names of Table 2 of the manuscript; the code names of the arms are in ARMS.

A) EuroSAT with 2,000 training patches: mean top-1 accuracy, clean, under photometric shift and under band
   dropout at test time.
B) BigEarthNet: mean macro mAP in the same three conditions.
C) paired differences Fly switchboard minus control under the columns of A and B: mean over seeds with its
   percentile bootstrap 95% confidence interval (10,000 resamples).
D) EuroSAT: clean accuracy with 500 and with 2,000 training patches, and band-dropout accuracy without and
   with band-dropout training.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from figstyle import BAR_H, FOAM, GOLD, GREY, INK, INK2, IRIS, ROSE, bar_kw, bare, dot_grid, panel, save, use_style
from paths import DATA, HERE

WIDTH = 7.2  # inches, full page width
ARMS = [  # manuscript name, code arm, colour: the fixed row order of the paper
    ("Fly switchboard", "C-fly", FOAM),
    ("Early dense fusion", "C-dense-early", ROSE),
    ("Late global fusion", "C-dense-late", GOLD),
    ("Permuted-band switchboard", "C-null", IRIS),
]
ROWS = [(name, hue) for name, _, hue in ARMS]
GRIDS = json.loads((DATA / "fig4_spectral.json").read_text())["grids"]


def per_seed(grid, key):
    """{model: [value per seed]} for one test metric of one confirmation grid."""
    return {name: GRIDS[grid][arm][f"test/{key}"] for name, arm, _ in ARMS}


def means(values):
    return {name: float(np.mean(v)) for name, v in values.items()}


def paired_diff(fly, ctrl, n_boot=10_000, seed=0):
    """Mean seed-matched difference fly - control with a percentile bootstrap 95% confidence interval."""
    d = np.asarray(fly, float) - np.asarray(ctrl, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d.mean(), lo, hi


def arm_bars(ax, values, title, labels=True):
    """Mean values as horizontal bars in the fixed model order, the value after each bar in its colour."""
    for y, (name, hue) in enumerate(ROWS):
        ax.barh(y, values[name], height=BAR_H, **bar_kw(hue))
        ax.annotate(
            f"{values[name]:.1f}",
            xy=(values[name], y),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8,
            color=hue.line,
        )
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.set_xlim(0, 145)
    ax.set_yticks(range(len(ROWS)), [name for name, _ in ROWS] if labels else [])
    if not labels:
        ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="normal", color=INK, pad=4)
    bare(ax)


def nice_tick(lim):
    """Largest of 50, 20, 10, ... inside 80% of the half-range, so neighbouring columns never touch."""
    for t in (50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1):
        if t <= 0.8 * lim:
            return t
    return lim


def delta_grid(fig, spec, controls, metrics, deltas, title, lim, label_rows=True):
    """Paired differences: one column per metric, one row per control, a dot (mean) and a line (95% CI) in the
    control's colour around a grey zero line. deltas: {(control, metric): (mean, lo, hi)}."""
    sub = spec.subgridspec(1, len(metrics), wspace=0.3)
    axes = []
    for j, metric in enumerate(metrics):
        ax = fig.add_subplot(sub[0, j])
        ax.axvline(0, color=GREY.fill, lw=1.2, zorder=0)
        for y, (name, hue) in enumerate(controls):
            m, lo, hi = deltas[(name, metric)]
            ax.plot([lo, hi], [y, y], color=hue.fill, lw=2.4, solid_capstyle="round", zorder=2)
            ax.plot(m, y, "o", ms=4.6, color=hue.line, zorder=3)
        ax.set_ylim(len(controls) - 0.5, -0.5)
        ax.set_xlim(-lim, lim)
        t = nice_tick(lim)
        ax.set_xticks([-t, 0, t])
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:+g}".replace("-", "−") if x else "0")
        ax.tick_params(axis="x", length=3, labelsize=7.5)
        bare(ax, keep_x=True)
        if j == 0 and label_rows:
            ax.set_yticks(range(len(controls)), [f"vs. {c}" for c, _ in controls])
        else:
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
        axes.append(ax)
    if title:
        axes[0].annotate(
            title,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 8),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color=INK,
            ha="left",
            va="bottom",
        )
    return axes


def dumbbell(ax, left, right, left_label, right_label, title, labels=True, lim=(40, 100)):
    """Two values per model joined by a line: an open circle (left) and a filled circle (right, labelled)."""
    for y, (name, hue) in enumerate(ROWS):
        a, b = left[name], right[name]
        ax.plot([a, b], [y, y], color=hue.fill, lw=2.4, solid_capstyle="round", zorder=1)
        ax.plot(a, y, "o", ms=5, mfc="white", mec=hue.line, mew=1.1, zorder=2)
        ax.plot(b, y, "o", ms=5, color=hue.line, zorder=2)
        ax.annotate(
            f"{b:.1f}",
            xy=(max(a, b), y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=hue.line,
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"),
        )
    first = ROWS[0][0]
    for x, text in ((left[first], left_label), (right[first], right_label)):
        ax.annotate(
            text,
            xy=(x, 0),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=INK2,
        )
    ax.set_ylim(len(ROWS) - 0.5, -0.9)
    ax.set_xlim(*lim)
    ax.set_xticks(range(lim[0], lim[1] + 1, 20), [f"{t}%" for t in range(lim[0], lim[1] + 1, 20)])
    dot_grid(ax, range(lim[0], lim[1] + 1, 10), span=(len(ROWS) - 0.5, -0.5))
    ax.set_yticks(range(len(ROWS)), [name for name, _ in ROWS] if labels else [])
    bare(ax, keep_x=True)
    ax.tick_params(axis="x", length=3, labelsize=7.5)
    if not labels:
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="normal", color=INK, pad=16)


def build():
    use_style()
    e = {k: per_seed("confirm_c1_2k", k) for k in ("clean", "photo_shift", "band_drop")}
    b = {k: per_seed("confirm_c2", k) for k in ("map_macro", "photo_shift", "band_drop")}
    bd = per_seed("confirm_c1_2k_bd", "band_drop")
    small = means(per_seed("confirm_c1_500", "clean"))

    n_arm, n_ctrl = len(ROWS), len(ROWS) - 1
    fig = plt.figure(figsize=(WIDTH, 6.9))
    outer = fig.add_gridspec(
        5, 2, height_ratios=[n_arm, 1.5, n_ctrl, 4.6, n_arm], hspace=0, wspace=0.10, left=0.24, right=0.98
    )

    # A, B: mean values in the fixed model order; the same columns continue below as paired differences (C)
    heads = ("Clean", "Photometric\nshift", "Band\ndropout")
    for spec, source, title, labels in (
        (outer[0, 0], e, panel("a", "Sentinel-2 EuroSAT, top-1 accuracy"), True),
        (outer[0, 1], b, panel("b", "Sentinel-2 BigEarthNet, macro mAP"), False),
    ):
        sub = spec.subgridspec(1, 3, wspace=0.3)
        axes = []
        for j, (head, values) in enumerate(zip(heads, source.values())):
            ax = fig.add_subplot(sub[0, j])
            arm_bars(ax, means(values), head, labels=labels and j == 0)
            axes.append(ax)
        axes[0].annotate(
            title,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 30),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color=INK,
            ha="left",
            va="bottom",
        )

    # C: paired differences, one column under each bar column
    controls = ROWS[1:]
    deltas, metrics_e, metrics_b = {}, [], []
    for regime, source, metrics in (("E", e, metrics_e), ("B", b, metrics_b)):
        for key, values in source.items():
            metric = f"{regime} {key}"
            metrics.append(metric)
            for control, _ in controls:
                deltas[(control, metric)] = paired_diff(values["Fly switchboard"], values[control])
    lim = np.ceil(max(abs(x) for v in deltas.values() for x in v) * 1.1 / 5) * 5
    ax_e = delta_grid(fig, outer[2, 0], controls, metrics_e, deltas, panel("c", "Paired differences"), lim)
    delta_grid(fig, outer[2, 1], controls, metrics_b, deltas, "", lim, label_rows=False)
    ax_e[0].annotate(
        "Fly switchboard − control, percentage points",
        xy=(0.61, 0),
        xycoords=("figure fraction", "axes fraction"),
        xytext=(0, -26),
        textcoords="offset points",
        ha="center",
        va="top",
        color=INK2,
        fontsize=8.5,
    )

    # D: training samples and band-dropout training, EuroSAT
    sub = outer[4, :].subgridspec(1, 2, wspace=0.2)
    a1, a2 = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
    # 500 and 2,000 patches are 6 points apart: on a 40-100% axis their labels would sit on top of each other
    dumbbell(a1, small, means(e["clean"]), "500", "2,000", "Clean accuracy by training samples", lim=(80, 100))
    dumbbell(
        a2,
        means(e["band_drop"]),
        means(bd),
        "off",
        "on",
        "Band-dropout accuracy without and with dropout training",
        labels=False,
    )
    a1.annotate(
        panel("d", "Sentinel-2 EuroSAT: training samples and band-dropout training"),
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, 32),
        textcoords="offset points",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
    )
    save(fig, HERE, "fig4_spectral")


if __name__ == "__main__":
    build()
