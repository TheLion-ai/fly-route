"""Figure 2 of the FlyBrain paper: temporal recurrence (Principle A in the code), confirmation runs with 8 seeds.

    python paper_figures/fig2_temporal.py

Every number is read from `results/summary/v3/confirm_stats_A_flex_n8.json` of this repository (test split,
seeds 0-7, 128 runs; runs made by `scripts/run_a_flex_confirm.py`). Set FLYPRIOR_REPO to read another checkout.
Model names are the names of Table 2 of the manuscript; the code names of the arms are in ARM and SEQ_ARMS.
The figure shows the models of the main text only: "Gain-shift recurrence" is the two-step model on static
images (`A-flex-T2`) and the four-frame model with the gated global pooled state on sequences
(`A-flex-T4-gcarry`). The other arms (four steps on static images, additive recurrence, the depth-matched
single-pass network, occlusion, six test frames) are reported in the supplementary tables.

A) static CIFAR-100: mean top-1 accuracy, clean and on CIFAR-100-C (75 conditions).
B) paired contrasts on CIFAR-100-C of Gain-shift recurrence with each of its four static controls: mean
   difference over seeds with its bootstrap 95% confidence interval.
C) share of feedback updates that lower the activation (`mech/ei/L*/fb_inh_delta_frac`), per recurrent stage,
   next to the 69% of feedback connections that are inhibitory in the fly.
D) sequential Tiny-ImageNet: accuracy after the first and after the fourth frame.
"""

import json

import matplotlib.pyplot as plt

from figstyle import (
    AXIS,
    BAR_H,
    FOAM,
    GOLD,
    INK,
    INK2,
    IRIS,
    ROSE,
    bar_kw,
    bare,
    dot_grid,
    interval,
    panel,
    save,
    use_style,
)
from paths import HERE, REPO

STATS = json.loads((REPO / "results/summary/v3/confirm_stats_A_flex_n8.json").read_text())

W, H = 6.9, 6.92
ROW = 0.19  # inches per bar row, the same in all panels
LEFT = 2.05  # width of the column of model names

MODEL = "A-flex-T2"  # Gain-shift recurrence on static images
ARM = {  # static images, manuscript name: (code arm, colour)
    "Gain-shift recurrence": (MODEL, FOAM),
    "Fixed-sign recurrence": ("A-flex-fly-fixed", IRIS),
    "Stateless gating": ("A-flex-stateless", GOLD),
    "Single-pass (width-matched)": ("A-flex-ff-wide", ROSE),
    "Single-pass (parameter-matched)": ("A-flex-ff-params", ROSE.lighter()),
}
BY_CODE = {code: (name, hue) for name, (code, hue) in ARM.items()}
SEQ_MODEL = "A-flex-T4-gcarry"  # Gain-shift recurrence on four-frame sequences
SEQ_ARMS = [  # sequences: the single-pass control averages its predictions over frames
    ("Gain-shift recurrence", SEQ_MODEL, FOAM),
    ("Stateless gating", "A-flex-stateless", GOLD),
    ("Single-pass (frame-averaged)", "A-flex-ff-wide", ROSE),
]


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


def bars(ax, rows, labels=True, xlabel="Accuracy (%)", ys=None):
    """One column of bars on a whole 0-100% axis: rows = [(name, value, Hue)], the value after each bar.
    ys: the row of each bar, when header rows stand between groups of bars."""
    ys = list(range(len(rows))) if ys is None else ys
    for y, (_, value, hue) in zip(ys, rows):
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
    ax.set_ylim(ys[-1] + 0.5, -0.5)
    ax.set_yticks(ys, [name for name, _, _ in rows] if labels else [])
    ax.set_xlabel(xlabel, fontsize=7.5)
    ax.tick_params(axis="x", length=3, labelsize=7.5)
    bare(ax, keep_x=True)
    if not labels:
        ax.tick_params(axis="y", length=0)


def build():
    use_style()
    fig = plt.figure(figsize=(W, H))
    grids = STATS["grids"]

    # ------------------------------------------------------------------ A: static CIFAR-100
    title_at(fig, LEFT, 0.24, "a", "Static CIFAR-100, top-1 accuracy")
    a1 = grids["confirm_a1"]
    cw, gap, top = 1.70, 0.55, 0.62
    for j, (head, key) in enumerate((("Clean", "test/top1"), ("CIFAR-100-C corruptions", "test/cifar100c_abs_mca"))):
        x = LEFT + j * (cw + gap)
        text_at(fig, x, top - 0.08, head, color=INK)
        ax = axes_at(fig, x, top, cw, len(ARM) * ROW)
        bars(ax, [(name, a1[code][key]["mean"], hue) for name, (code, hue) in ARM.items()], labels=j == 0)

    # ------------------------------- B: contrasts with the four static controls on CIFAR-100-C
    top = 2.73
    title_at(fig, LEFT, top - 0.34, "b", "Paired differences on CIFAR-100-C")
    contrasts = {
        c["arm_b"]: c for c in STATS["comparisons"] if c["metric"] == "test/cifar100c_abs_mca" and c["arm_a"] == MODEL
    }
    controls = [code for code, _ in ARM.values() if code != MODEL]  # the order of panel A
    rows = ["Gain-shift recurrence minus"] + [contrasts[code] for code in controls]  # a header row, then the contrasts
    bw = 1.3
    ax = axes_at(fig, LEFT, top, bw, len(rows) * ROW)
    ax.axvline(0, color=AXIS, linewidth=1.2, zorder=1)
    x_num = LEFT + bw + 0.14
    text_at(fig, x_num, top - 0.08, "Difference (95% CI)", fontsize=7.5)

    def signed(v):
        return f"{v:+.2f}".replace("-", "−")

    ticks, names = [], []
    for y, c in enumerate(rows):
        if isinstance(c, str):
            text_at(fig, LEFT - 0.09, top + (y + 0.5) * ROW, c, ha="right", va="center", fontsize=8.5)
            continue
        control, hue = BY_CODE[c["arm_b"]]
        ticks.append(y)
        names.append(control)
        interval(ax, c["diff"], c["ci95_lo"], c["ci95_hi"], y, hue)
        text_at(
            fig,
            x_num,
            top + (y + 0.5) * ROW,
            f"{signed(c['diff'])} ({signed(c['ci95_lo'])}, {signed(c['ci95_hi'])})",
            va="center",
            color=hue.line,
        )
    ax.set_xlim(-2.5, 2.5)
    ax.set_xticks([-2, -1, 0, 1, 2], ["−2", "−1", "0", "+1", "+2"])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(ticks, names)
    ax.set_xlabel("Difference (percentage points)", fontsize=7.5)
    ax.tick_params(axis="x", length=3, labelsize=7.5)
    bare(ax, keep_x=True)

    # ------------------------------------------------ C: learned inhibitory share of feedback
    dx_label, dx, dw = 4.72, 5.83, 0.96
    title_at(fig, dx_label, top - 0.34, "c", "Inhibitory feedback")
    tasks = (
        ("Static", grids["confirm_a1"][MODEL]),
        ("Shifting glimpses", grids["confirm_a2_saccade"][SEQ_MODEL]),
        ("Dynamic clutter", grids["confirm_a2_clutter"][SEQ_MODEL]),
    )
    d_rows, d_ys = [("Fly connectome", 69.0, IRIS)], [0]
    for k, (task, run) in enumerate(tasks):  # a header row with the task, then one bar per recurrent stage
        y0 = 1 + 3 * k
        text_at(fig, dx - 0.09, top + (y0 + 0.5) * ROW, task, ha="right", va="center", fontsize=8.5)
        for stage in (1, 2):
            d_rows.append((f"Stage {stage}", 100 * run[f"mech/ei/L{stage}/fb_inh_delta_frac"]["mean"], FOAM))
            d_ys.append(y0 + stage)
    ax = axes_at(fig, dx, top, dw, (d_ys[-1] + 1) * ROW)
    dot_grid(ax, range(0, 101, 10), span=(d_ys[-1] + 0.5, -0.5))
    bars(ax, d_rows, xlabel="Share of feedback (%)", ys=d_ys)
    for t in ax.texts:  # the values stand over the dot grid
        t.set_bbox(dict(boxstyle="square,pad=0.12", fc="white", ec="none"))

    # ------------------------------------------------------- D: sequential Tiny-ImageNet
    top = 5.91
    title_at(fig, LEFT, top - 0.62, "d", "Sequential Tiny-ImageNet, top-1 accuracy")
    cw, gap, group_gap = 0.80, 0.30, 0.50
    x = LEFT
    for g, (regime, grid) in enumerate(
        (("Shifting glimpses", "confirm_a2_saccade"), ("Dynamic clutter", "confirm_a2_clutter"))
    ):
        text_at(fig, x, top - 0.33, regime, color=INK, fontsize=8.5)
        for j, (head, key) in enumerate((("Frame 1", "test/acc_t1"), ("Frame 4", "test/acc_t4"))):
            text_at(fig, x, top - 0.08, head, fontsize=7.5)
            ax = axes_at(fig, x, top, cw, len(SEQ_ARMS) * ROW)
            bars(
                ax,
                [(name, grids[grid][code][key]["mean"], hue) for name, code, hue in SEQ_ARMS],
                labels=g == 0 and j == 0,
            )
            x += cw + gap
        x += group_gap - gap

    plt.rcParams["savefig.bbox"] = None
    save(fig, HERE, "fig2_temporal", formats=("png", "svg", "pdf"))


if __name__ == "__main__":
    build()
