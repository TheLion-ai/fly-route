"""Figures for Principle C in the layout of the FlyBrain methods document, filled with our
EuroSAT results (not the document's illustrative numbers).

  5_pathways.png        what C-fly is (document Fig 8, redrawn from flyprior/models/principle_c.py)
  6_seed_table.png      per-seed fly minus control (document Fig 9), test split, group dropout
  7_band_shares.png     which band groups each C-fly tower depends on (document Fig 13), validation split

Run from the repo root: python figs/c_results/make_c_doc_style.py   (PYTHONPATH=.)
Reads results/ext3/test and results/ext3/val only.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from flyprior.stats.bootstrap import diff

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
INK, MUTE, HEAD = "#33415C", "#7B879C", "#6C5B9E"
FLY, LATE = "#9ED9CC", "#F8D9A0"
GROUPS = ["visible", "red_edge", "nir", "swir", "coastal_atmos"]
GLABEL = {"visible": "Visible", "red_edge": "Red-edge", "nir": "Near-infrared", "swir": "Short-wave IR", "coastal_atmos": "Coastal / air"}
GCOL = {"visible": "#F5B9BF", "red_edge": "#F8D9A0", "nir": "#9ED9CC", "swir": "#CDBDF0", "coastal_atmos": "#C5D3E8"}

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "figure.facecolor": "white"})


def load(split, arm):
    out = {}
    for p in sorted((ROOT / f"results/ext3/{split}").glob(f"{arm}-gd-s*.json")):
        d = json.loads(p.read_text())
        out[d["seed"]] = d
    assert sorted(out) == list(range(8)), (arm, split, sorted(out))
    return out


def blank(w, h):
    fig = plt.figure(figsize=(w, h + 0.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(-0.4, h)
    ax.axis("off")
    return fig, ax


# 5. what the network is
def fig_pathways():
    fig, ax = blank(12.6, 6.4)
    ax.text(0.4, 6.0, "After the first layer", color=HEAD, fontsize=16, fontweight="bold", va="center")
    ax.text(5.6, 6.0, "Five pathways", color=HEAD, fontsize=16, fontweight="bold", va="center")
    rows = [
        ("Visible", "B02, B03, B04", "Visible alone", "pure"),
        ("Coastal / air", "B01, B09, B10", "Coastal / air alone", "pure"),
        ("Red-edge + near-infrared", "B05–B07, B08, B8A", "Pair 1", "mix"),
        ("Red-edge + short-wave IR", "B05–B07, B11, B12", "Pair 2", "mix"),
        ("Near-infrared + short-wave IR", "B08, B8A, B11, B12", "Pair 3", "mix"),
    ]
    ys = [4.9, 4.0, 2.7, 1.8, 0.9]
    for (name, bands, path, kind), y in zip(rows, ys):
        ax.text(0.4, y + 0.12, name, fontsize=14, va="center")
        ax.text(0.4, y - 0.25, bands, fontsize=10.5, va="center", color=MUTE)
        ax.annotate("", xy=(5.3, y), xytext=(4.2, y), arrowprops=dict(arrowstyle="-|>", color=HEAD, lw=1.8))
        col = "#E6F5F1" if kind == "pure" else "#FBEFD5"
        ax.add_patch(FancyBboxPatch((5.5, y - 0.3), 2.5, 0.6, boxstyle="round,pad=0.02,rounding_size=0.12", fc=col, ec="none"))
        ax.text(5.65, y, path, fontsize=13.5, va="center")

    def bracket(y0, y1, text):
        x = 8.35
        ax.plot([x, x + 0.18, x + 0.18, x], [y1 + 0.3, y1 + 0.3, y0 - 0.3, y0 - 0.3], color=HEAD, lw=1.8)
        ax.text(x + 0.4, (y0 + y1) / 2, text, color=HEAD, fontsize=14, fontweight="bold", va="center", linespacing=1.4)

    bracket(ys[1], ys[0], "Separate until\nclassification")
    bracket(ys[4], ys[2], "Share one four-channel\nmessage")
    ax.text(0.4, 0.15, "The two pure pathways are the fly choice. The shuffled control picks them at random.\n"
            "Mix early mixes all bands in the first layer; mix late keeps all five apart until the end.", fontsize=10.5, color=MUTE, va="center")
    fig.savefig(OUT / "5_pathways.png", dpi=200)
    plt.close(fig)


# 6. per-seed paired differences
def fig_seed_table():
    fly, late = load("test", "C-fly"), load("test", "C-dense-late")
    spec = [("1 group missing", lambda t: t["test"]["band_dropout"]["one_group"]["mean"], 2),
            ("2 groups missing", lambda t: t["test"]["band_dropout"]["two_groups"]["mean"], 1)]
    fig, ax = blank(13, 7.2)
    for k, (title, get, nd) in enumerate(spec):
        x0 = 0.3 + k * 6.5
        a = np.array([get(fly[s]) for s in range(8)])
        b = np.array([get(late[s]) for s in range(8)])
        m, (lo, hi) = diff(a, b)
        ax.text(x0 + 2.9, 6.35, title, color=INK, fontsize=15, fontweight="bold", ha="center")
        cols = [x0 + 0.4, x0 + 1.6, x0 + 3.0, x0 + 5.0]
        for c, h in zip(cols, ["Seed", "Fly", "Mix late", "Fly minus mix late"]):
            ax.text(c, 5.8, h, color=HEAD, fontsize=12.5, fontweight="bold", ha="center")
        for s in range(8):
            y = 5.2 - s * 0.5
            ax.text(cols[0], y, str(s), fontsize=12.5, ha="center", color=MUTE)
            ax.text(cols[1], y, f"{a[s]:.{nd}f}%", fontsize=12.5, ha="center")
            ax.text(cols[2], y, f"{b[s]:.{nd}f}%", fontsize=12.5, ha="center")
            ax.annotate("", xy=(cols[3] - 0.55, y), xytext=(cols[2] + 0.75, y), arrowprops=dict(arrowstyle="-|>", color="#B9BFCC", lw=1.2))
            ax.text(cols[3] + 0.3, y, f"{a[s] - b[s]:+.{nd}f} pp", fontsize=12.5, ha="center", color="#B05D6A" if a[s] < b[s] else INK)
        ax.plot([x0 + 0.1, x0 + 5.9], [0.95, 0.95], color="#D9DDE6", lw=1.2)
        ax.text(cols[0], 0.55, "Mean", fontsize=12.5, fontweight="bold", ha="center")
        ax.text(cols[1], 0.55, f"{a.mean():.{nd}f}%", fontsize=12.5, fontweight="bold", ha="center")
        ax.text(cols[2], 0.55, f"{b.mean():.{nd}f}%", fontsize=12.5, fontweight="bold", ha="center")
        ax.text(cols[3] + 0.3, 0.55, f"{m:+.{nd}f} pp", fontsize=12.5, fontweight="bold", ha="center")
        ax.text(cols[3] + 0.3, 0.17, f"95% CI [{lo:+.{nd}f}, {hi:+.{nd}f}]", fontsize=10.5, color=MUTE, ha="center")
    ax.text(0.3, -0.05, "", fontsize=1)
    fig.text(0.02, 0.012, "Test split, trained with group dropout, 8 seeds, one run per seed. A negative difference means the fly network scored lower.",
             fontsize=10, color=MUTE)
    fig.savefig(OUT / "6_seed_table.png", dpi=200)
    plt.close(fig)


# 7. which band groups each tower depends on
def fig_band_shares():
    runs = load("val", "C-fly")
    n = 5
    share = np.array([[[runs[s]["attribution"][t]["share"][g] for g in GROUPS] for t in range(n)] for s in range(8)]).mean(0)
    eff = np.array([[runs[s]["attribution"][t]["effective"] for t in range(n)] for s in range(8)]).mean(0)
    names = ["Visible alone", "Coastal / air alone", "Pair 1: red-edge + NIR", "Pair 2: red-edge + SWIR", "Pair 3: NIR + SWIR"]
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for i in range(n):
        left = 0.0
        for j, g in enumerate(GROUPS):
            v = share[i, j]
            ax.barh(n - 1 - i, v, left=left, color=GCOL[g], edgecolor="white", height=0.62, label=GLABEL[g] if i == 0 else None)
            if v > 0.07:
                ax.text(left + v / 2, n - 1 - i, f"{100 * v:.0f}%", ha="center", va="center", fontsize=11)
            left += v
        ax.text(1.03, n - 1 - i, f"{eff[i]:.1f}", va="center", fontsize=13, fontweight="bold" if eff[i] > 1.05 else "normal")
    ax.set_yticks(range(n), names[::-1], fontsize=12.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.text(1.03, n - 0.4, "Effective\nband groups", fontsize=10.5, color=HEAD, fontweight="bold", va="bottom")
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(left=False)
    ax.set_xlabel("Share of the pathway's dependence on each input band group")
    ax.legend(ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.32), fontsize=11)
    ax.set_title("Pure pathways read one band group; the mixed pathways read about two to three", loc="left", fontsize=13.5, fontweight="bold")
    fig.text(0.01, -0.02, "Fly network, trained with group dropout, mean of 8 seeds, validation split (the test path does not compute this). "
             "Share = absolute input gradient of the pathway's features, per band group.", fontsize=9, color=MUTE)
    fig.savefig(OUT / "7_band_shares.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_pathways()
    fig_seed_table()
    fig_band_shares()
    print("ok")
