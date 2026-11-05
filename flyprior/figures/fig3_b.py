"""Figure 3: Principle B (SPEC section 17).

a, b: Tiny-ImageNet top-1 and Oxford-IIIT Pet mIoU for B-fly, B-null and B-shuffle (B-null
and B-shuffle are matched on FLOPs only, so params are shown and differ). c: effective
receptive-field area against unit count for every (stage, group) cell of B-fly and
B-shuffle, all seeds, with the pooled log-log fit. d: the same areas against stage index,
the counter-example. Legends give each arm's per-seed Pearson r (mean and 95% CI over
seeds, as in B2) beside the fly's r.
"""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from flyprior.connectome.fly_reference import FLY
from flyprior.figures import style
from flyprior.figures.panels import MissingData, arm_axis, budget_note, connectome, dot_panel
from flyprior.stats.bootstrap import mean_ci

ARMS_SHOWN = ["B-fly", "B-null", "B-shuffle"]
ERF_ARMS = ["B-fly", "B-shuffle"]
FOCUS = ("B-shuffle",)


def _r_label(arm: str, rs: list[float]) -> str:
    mean, ci = mean_ci(rs)
    n = "" if len(rs) >= 8 else f", n={len(rs)}"
    lo, hi = (style.num(c, "+.2f") for c in ci)
    return f"{arm}: r = {style.num(mean, '+.2f')} [{lo}, {hi}]{n}"


def erf_panel(ax, runs: dict, x_key: str, r_key: str, fly_r: float) -> bool:
    """Log area against `x_key` ("units" or "stage") per cell, colored by arm, with the
    pooled least-squares line of log10 area on log10 units (or on stage)."""
    xs, ys = [], []
    for k, arm in enumerate(ERF_ARMS):
        erf = connectome(runs, arm, "erf")
        cells = [c for e in erf.values() for c in e.get("cells") or []]
        if not cells:
            continue
        x = np.array([c[x_key] for c in cells], float)
        y = np.array([c["area"] for c in cells], float)
        shown = x + (k - 0.5) * 0.16 if x_key == "stage" else x
        rs = [e[r_key] for e in erf.values() if e.get(r_key) is not None]
        ax.scatter(
            shown,
            y,
            s=9,
            marker=style.arm_marker(arm),
            color=style.arm_color(arm, FOCUS),
            alpha=0.55,
            linewidths=0,
            label=_r_label(arm, rs) if rs else arm,
        )
        xs.append(np.log10(x) if x_key == "units" else x)
        ys.append(np.log10(y))
    if not xs:
        style.not_available(ax)
        return False
    ax.set_yscale("log")
    lx, ly = np.concatenate(xs), np.concatenate(ys)
    if np.ptp(lx) > 0:
        slope, icpt = np.polyfit(lx, ly, 1)
        grid = np.linspace(lx.min(), lx.max(), 50)
        gx = 10**grid if x_key == "units" else grid
        ax.plot(gx, 10 ** (icpt + slope * grid), color=style.INK, lw=1.0, label="pooled fit")
    if x_key == "units":
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:g}k"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xticks(sorted(set(lx.round().astype(int))))
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], linestyle="none"))
    labels.append(f"fly: r = {style.num(fly_r, '+.2f')}")
    ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(-0.02, -0.23),
        fontsize=5.5,
        handlelength=1.0,
        handletextpad=0.4,
        borderaxespad=0,
    )
    ax.grid(True)
    ax.set_axisbelow(True)
    return True


@style.styled
def figure(runs: dict):
    fig = style.new_figure(style.FULL_WIDTH, 2.75)
    a, b, c, d = fig.subplots(1, 4, width_ratios=[1, 1, 1.05, 0.85])
    b.sharey(a)
    d.sharey(c)
    drawn = dot_panel(a, runs, ARMS_SHOWN, "tinyimagenet_top1", focus=FOCUS)
    drawn |= dot_panel(b, runs, ARMS_SHOWN, "pet_miou", focus=FOCUS)
    drawn |= erf_panel(c, runs, "units", "r_unit_count", FLY["rf_corr_unit_count"])
    drawn |= erf_panel(d, runs, "stage", "r_stage", FLY["rf_corr_layer"])
    if not drawn:
        raise MissingData("no B test results, mIoU or ERF measurements yet")
    arm_axis(a, runs, ARMS_SHOWN)
    b.tick_params(labelleft=False)
    b.spines["left"].set_visible(False)
    a.set_xlabel("top-1 accuracy (%)")
    b.set_xlabel("mIoU, 3 trimap classes (%)")
    c.set_xlabel("units (channels × positions)")
    c.set_ylabel("effective RF area (pixels)")
    d.set_xlabel("stage index")
    d.tick_params(labelleft=False)
    style.panel_title(a, "a", "Tiny-ImageNet")
    style.panel_title(b, "b", "Oxford-IIIT Pet")
    style.panel_title(c, "c", "ERF area vs unit count")
    style.panel_title(d, "d", "ERF area vs stage")
    budget_note(fig)
    return fig
