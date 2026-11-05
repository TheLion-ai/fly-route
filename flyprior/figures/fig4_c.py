"""Figure 4: Principle C (SPEC section 17).

a to c: EuroSAT top-1 clean, with one band group zeroed (mean over the five groups, the C1
metric) and with two zeroed (mean over the ten pairs), for the four C arms with params and
FLOPs. d: effective number of input channels (exp of barcode entropy) by block for
C-dense-early and C-fly, seed mean with its 95% CI, with the fly's optic-lobe and
central-brain values marked.
"""

import numpy as np
from loguru import logger

from flyprior.connectome.fly_reference import FLY
from flyprior.figures import style
from flyprior.figures.panels import MissingData, arm_axis, budget_note, connectome, dot_panel
from flyprior.stats.bootstrap import mean_ci
from flyprior.util.config import ARMS

ARMS_SHOWN = ARMS["C"]
CURVE_ARMS = ["C-dense-early", "C-fly"]
FOCUS = ("C-dense-early",)
METRICS = [
    ("eurosat_top1", "a", "Clean"),
    ("eurosat_top1_one_group_dropped", "b", "One band group dropped"),
    ("eurosat_top1_two_groups_dropped", "c", "Two band groups dropped"),
]


def curve_panel(ax, runs: dict) -> bool:
    drawn = False
    for arm in CURVE_ARMS:
        curves = list(connectome(runs, arm, "eff_channels_by_block").values())
        if not curves:
            continue
        lens = [len(c) for c in curves]
        n_blocks = max(set(lens), key=lens.count)
        if any(len(c) != n_blocks for c in curves):
            logger.warning(f"{arm}: seeds disagree on the number of blocks; using {n_blocks}")
            curves = [c for c in curves if len(c) == n_blocks]
        m = np.asarray(curves, float)
        stats = [mean_ci(m[:, j]) for j in range(n_blocks)]
        mean = np.array([s[0] for s in stats])
        lo, hi = (np.array([s[1][k] for s in stats]) for k in (0, 1))
        x = np.arange(n_blocks)
        color = style.arm_color(arm, FOCUS)
        n = "" if len(curves) >= 8 else f" (n={len(curves)})"
        ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(
            x,
            mean,
            color=color,
            marker=style.arm_marker(arm),
            ms=4,
            mec="white",
            mew=0.6,
            label=arm + n,
        )
        drawn = True
    if not drawn:
        style.not_available(ax)
        return False
    of = FLY["n_input_channels"]
    for key, name in (
        ("eff_channels_optic_lobe", "optic lobe"),
        ("eff_channels_central_brain", "central brain"),
    ):
        ax.axhline(FLY[key], color=style.INK, lw=0.6)
        ax.text(
            1.0,
            FLY[key],
            f"fly {name} {FLY[key]:.1f} (of {of})",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=5.5,
            color=style.INK,
        )
    ax.set_xlabel("block (0 = stem)")
    ax.set_ylabel("effective input channels")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=5.5)
    return True


@style.styled
def figure(runs: dict):
    fig = style.new_figure(style.FULL_WIDTH, 2.4)
    axes = fig.subplots(1, 4, width_ratios=[1, 1, 1, 1.25])
    drawn = False
    for ax, (metric, letter, title) in zip(axes[:3], METRICS):
        if ax is not axes[0]:
            ax.sharey(axes[0])
        drawn |= dot_panel(ax, runs, ARMS_SHOWN, metric, focus=FOCUS)
        style.panel_title(ax, letter, title)
        ax.set_xlabel("top-1 accuracy (%)")
    drawn |= curve_panel(axes[3], runs)
    if not drawn:
        raise MissingData("no C test results and no effective-channel curves yet")
    arm_axis(axes[0], runs, ARMS_SHOWN)
    for ax in axes[1:3]:
        ax.tick_params(labelleft=False)
        ax.spines["left"].set_visible(False)
    style.panel_title(axes[3], "d", "Channel reliance by depth")
    budget_note(fig)
    return fig
