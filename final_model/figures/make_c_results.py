"""Pastel results figures for Principle C, group-dropout test split (Extension 3).

Reads results/ext3/test/*.json only. Standard-training means (no group dropout) are
not in this checkout; they are typed in below from the slide deck and marked as such.
Run from the repo root: .venv/Scripts/python.exe figs/c_results/make_c_results.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from flyprior.stats.bootstrap import diff, mean_ci

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ARMS = ["C-fly", "C-null", "C-dense-early", "C-dense-late"]
LABEL = {
    "C-fly": "Fly network",
    "C-null": "Shuffled control",
    "C-dense-early": "Mix early",
    "C-dense-late": "Mix late",
}
FILL = {"C-fly": "#9ED9CC", "C-null": "#CDBDF0", "C-dense-early": "#F5B9BF", "C-dense-late": "#F8D9A0"}
EDGE = {"C-fly": "#4FA595", "C-null": "#8E78C4", "C-dense-early": "#D07E88", "C-dense-late": "#D4A24C"}
INK, MUTE, GRID = "#33415C", "#7B879C", "#E6E9F0"
BAND = "#E3F4F0"
# From the slide deck, standard training, test split, in ARMS order. No intervals available here.
STD_ONE = [78.2, 76.9, 55.6, 86.2]
STD_TWO = [52.6, 53.2, 36.8, 64.1]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.edgecolor": MUTE,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def load():
    rows = {a: {} for a in ARMS}
    for p in sorted((ROOT / "results/ext3/test").glob("*-gd-s*.json")):
        d = json.loads(p.read_text())
        arm = d["arm"].removesuffix("-gd")
        rows[arm][d["seed"]] = d["test"]
    for a in ARMS:
        assert sorted(rows[a]) == list(range(8)), (a, sorted(rows[a]))
    return rows


R = load()


def vec(arm, getter):
    return np.array([getter(R[arm][s]) for s in range(8)])


METRIC = {
    "clean": lambda t: t["top1"],
    "one": lambda t: t["band_dropout"]["one_group"]["mean"],
    "two": lambda t: t["band_dropout"]["two_groups"]["mean"],
    "worst": lambda t: min(t["band_dropout"]["one_group"]["per_group"].values()),
}


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=1)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1. accuracy by condition, bars with 95% CI and one dot per seed
def fig_accuracy():
    conds = [("clean", "Clean images"), ("one", "1 group missing"), ("two", "2 groups missing")]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    w = 0.2
    rng = np.random.default_rng(0)
    for i, (c, _) in enumerate(conds):
        for j, a in enumerate(ARMS):
            v = vec(a, METRIC[c])
            m, (lo, hi) = mean_ci(v)
            x = i + (j - 1.5) * w * 1.08
            ax.bar(x, m, w, color=FILL[a], edgecolor=EDGE[a], lw=1.4, label=LABEL[a] if i == 0 else None)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color=INK, capsize=4, lw=1.4)
            ax.scatter(x + rng.uniform(-0.05, 0.05, 8), v, s=14, color="white", edgecolor=EDGE[a], lw=1, zorder=3)
            ax.text(x, 101.2, f"{m:.1f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold" if a == "C-fly" else "normal")
    ax.set_ylim(80, 104)
    ax.set_yticks([80, 85, 90, 95, 100])
    ax.set_xticks(range(3), [n for _, n in conds], fontsize=13, fontweight="bold")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("With group dropout, every design is near 99% unless two groups go missing", loc="left", fontsize=14, fontweight="bold")
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.2))
    grid(ax)
    fig.text(0.01, -0.09, "Bars: mean of 8 seeds. Whiskers: 95% bootstrap CI over seeds. Dots: single seeds. Test split, opened once.", fontsize=9.5, color=MUTE)
    save(fig, "1_accuracy_by_condition.png")


# 2. paired differences against C-fly with the +-1 point equivalence band
def fig_differences():
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.axvspan(-1, 1, color=BAND, zorder=0)
    ax.axvline(0, color=INK, lw=1.6, zorder=1)
    rows = []
    for cond, title in [("two", "2 groups missing"), ("one", "1 group missing")]:
        rows.append((None, title))
        for a in ["C-dense-late", "C-null", "C-dense-early"]:
            rows.append((a, cond))
    y = len(rows)
    tr = ax.get_yaxis_transform()
    for a, cond in rows:
        y -= 1
        if a is None:
            ax.text(-0.02, y, cond, transform=tr, fontweight="bold", color=MUTE, va="center", ha="right", fontsize=12.5)
            continue
        m, (lo, hi) = diff(vec(a, METRIC[cond]), vec("C-fly", METRIC[cond]))
        ax.plot([lo, hi], [y, y], color=EDGE[a], lw=4, solid_capstyle="round", zorder=2)
        ax.scatter([m], [y], s=190, color=FILL[a], edgecolor=EDGE[a], lw=2, zorder=3)
        ax.text(1.02, y, f"{m:+.2f}  [{lo:+.2f}, {hi:+.2f}]", transform=tr, va="center", fontsize=10.5, family="monospace")
        ax.text(-0.02, y, LABEL[a], transform=tr, va="center", ha="right", fontsize=12)
    ax.set_xlim(-3.2, 9.2)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([-2, 0, 2, 4, 6, 8])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Control minus fly network (accuracy points)")
    ax.set_title("Two missing groups separate the designs; one missing group does not", loc="left", fontsize=13.5, fontweight="bold", x=-0.3, pad=30)
    ax.text(0.0, len(rows) - 0.3, "shaded band = ±1 point (Z1 margin)", fontsize=9.5, color=MUTE, ha="center")
    ax.text(1.02, len(rows) - 0.3, "difference [95% CI]", transform=tr, fontsize=9.5, color=MUTE)
    grid(ax, "x")
    save(fig, "2_difference_vs_fly.png")


# 3. standard training -> group dropout
def fig_slope():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    for ax, (cond, std, title) in zip(axes, [("one", STD_ONE, "1 group missing"), ("two", STD_TWO, "2 groups missing")]):
        for k, a in enumerate(ARMS):
            gd = vec(a, METRIC[cond]).mean()
            y = len(ARMS) - k
            ax.annotate("", xy=(gd, y), xytext=(std[k], y), arrowprops=dict(arrowstyle="-|>", color=EDGE[a], lw=2.4, shrinkA=9, shrinkB=9))
            ax.scatter([std[k]], [y], s=170, facecolor="white", edgecolor=EDGE[a], lw=2.4, zorder=3)
            ax.scatter([gd], [y], s=170, color=FILL[a], edgecolor=EDGE[a], lw=2.4, zorder=3)
            ax.text(std[k], y + 0.28, f"{std[k]:.1f}", ha="center", fontsize=11)
            ax.text(gd, y + 0.28, f"{gd:.1f}", ha="center", fontsize=11, fontweight="bold")
        ax.set_title(title, fontweight="bold", fontsize=13)
        ax.set_xlim(30, 104)
        ax.set_ylim(0.4, 4.9)
        ax.set_xlabel("Test accuracy (%)")
        grid(ax, "x")
    axes[0].set_yticks([4, 3, 2, 1], [LABEL[a] for a in ARMS], fontsize=12)
    axes[0].spines["left"].set_visible(False)
    axes[0].tick_params(left=False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec=MUTE, mew=2, ms=11, label="standard training"),
        plt.Line2D([], [], marker="o", ls="", color="#D6DBE6", mec=MUTE, mew=2, ms=11, label="group dropout"),
    ]
    fig.legend(handles=handles, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.55, -0.06))
    fig.suptitle("Group dropout lifts every design; mix late stays ahead with two groups missing", x=0.02, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.02, -0.1, "Standard-training means typed from the slide deck (run records are not on this machine, no CI). Group-dropout means: 8 seeds, results/ext3/test.", fontsize=9.5, color=MUTE)
    save(fig, "3_standard_vs_group_dropout.png")


# 4. which pairs fail: two-group accuracy per pair
def fig_pairs():
    pairs = list(R["C-fly"][0]["band_dropout"]["two_groups"]["per_pair"])
    M = np.array([[np.mean([R[a][s]["band_dropout"]["two_groups"]["per_pair"][p] for s in range(8)]) for p in pairs] for a in ARMS])
    order = np.argsort(M[0])
    M, pairs = M[:, order], [pairs[i] for i in order]
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("pastel", ["#F5B9BF", "#FBE3C4", "#FFF8E1", "#CDEBDD", "#9ED9CC"])
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    im = ax.imshow(M, cmap=cmap, vmin=50, vmax=100, aspect="auto")
    for i in range(len(ARMS)):
        for j in range(len(pairs)):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=11, fontweight="bold" if M[i, j] < 90 else "normal")
    ax.set_xticks(range(len(pairs)), [p.replace("coastal_atmos", "coastal").replace("red_edge", "red-edge").replace("+", "\n+ ") for p in pairs], fontsize=9.5)
    ax.set_yticks(range(len(ARMS)), [LABEL[a] for a in ARMS], fontsize=12)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("The fly network's weak spot is red-edge + near-infrared; mix late has no weak pair", loc="left", fontsize=13.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("accuracy (%)")
    cb.outline.set_visible(False)
    fig.text(0.01, -0.04, "Mean test accuracy over 8 seeds with group dropout, for each of the 10 pairs of missing groups (sorted by the fly network).", fontsize=9.5, color=MUTE)
    save(fig, "4_two_group_pairs.png")


# 4b. the same heatmap, sized for the results slide (7.4 x 1.95 in, no title or colour bar)
def fig_pairs_slide():
    from matplotlib.colors import LinearSegmentedColormap

    pairs = list(R["C-fly"][0]["band_dropout"]["two_groups"]["per_pair"])
    M = np.array([[np.mean([R[a][s]["band_dropout"]["two_groups"]["per_pair"][p] for s in range(8)]) for p in pairs] for a in ARMS])
    order = np.argsort(M[0])
    M, pairs = M[:, order], [pairs[i] for i in order]
    short = {"visible": "vis", "red_edge": "RE", "nir": "NIR", "swir": "SWIR", "coastal_atmos": "coast"}
    rows = ["Fly network", "Shuffled control", "Mix early", "Mix late"]
    cmap = LinearSegmentedColormap.from_list("pastel", ["#F5B9BF", "#FBE3C4", "#FFF8E1", "#CDEBDD", "#9ED9CC"])
    fig, ax = plt.subplots(figsize=(7.4, 1.95))
    ax.imshow(M, cmap=cmap, vmin=50, vmax=100, aspect="auto")
    for i in range(len(ARMS)):
        for j in range(len(pairs)):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=10.5, fontweight="bold" if M[i, j] < 90 else "normal")
    ax.set_xticks(range(len(pairs)), ["\n+ ".join(short[g] for g in p.split("+")) for p in pairs], fontsize=9.5)
    ax.set_yticks(range(len(ARMS)), rows, fontsize=10.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.subplots_adjust(left=0.205, right=0.995, top=0.99, bottom=0.2)
    fig.savefig(OUT / "4b_two_group_pairs_slide.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_accuracy()
    fig_differences()
    fig_slope()
    fig_pairs()
    fig_pairs_slide()
    print("ok")
