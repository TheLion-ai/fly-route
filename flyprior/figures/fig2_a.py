"""Figure 2: Principle A (SPEC section 17).

a, b: CIFAR-100 top-1 and the CIFAR-100-C severity-3 accuracy drop for A-fly, A-null and
A-ff, every seed with the seed mean and its 95% CI, each arm labelled with its params and
unrolled FLOPs (A-ff is matched on FLOPs only, so its params differ). c: the trained
feedforward/lateral/feedback share of A-free beside the fly's split (the A3 inset, drawn as
its own panel so it never covers data).
"""

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from flyprior.connectome.fly_reference import FLY
from flyprior.figures import style
from flyprior.figures.panels import MissingData, arm_axis, budget_note, connectome, dot_panel
from flyprior.stats.bootstrap import mean_ci

ARMS_SHOWN = ["A-fly", "A-null", "A-ff"]
KINDS = (("ff", "feedforward"), ("lat", "lateral"), ("fb", "feedback"))


def share_panel(ax, runs: dict) -> bool:
    """A-free's seed-mean share per connection kind with its CI, as bars; the fly's share as
    an ink tick across each bar."""
    shares = connectome(runs, "A-free", "share")
    if not shares:
        style.not_available(ax)
        return False
    top = 0.0
    for j, (key, _) in enumerate(KINDS):
        mean, (lo, hi) = mean_ci([100 * s[key] for s in shares.values()])
        ax.bar(j, mean, 0.5, color=style.FOCUS)
        ax.errorbar(j, mean, yerr=[[mean - lo], [hi - mean]], color=style.INK, lw=0.8)
        fly = 100 * FLY["ff_lat_fb_share"][j]
        ax.plot([j - 0.36, j + 0.36], [fly, fly], color=style.INK, lw=1.2)
        top = max(top, hi, fly)
    ax.set_xticks(range(len(KINDS)), [label for _, label in KINDS])
    ax.set_ylabel("share of normalized weight (%)")
    ax.set_ylim(0, 1.4 * top)  # headroom for the legend
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    n = "" if len(shares) >= 8 else f", n={len(shares)}"
    fly = "/".join(f"{100 * x:.0f}" for x in FLY["ff_lat_fb_share"])
    handles = [
        Patch(color=style.FOCUS, label=f"A-free, trained{n}"),
        Line2D([], [], color=style.INK, lw=1.2, label=f"fly ({fly})"),
    ]
    ax.legend(handles=handles, loc="upper right", handlelength=1.2)
    return True


@style.styled
def figure(runs: dict):
    fig = style.new_figure(style.FULL_WIDTH, 2.3)
    a, b, c = fig.subplots(1, 3, width_ratios=[1, 1, 0.75])
    b.sharey(a)
    drawn = dot_panel(a, runs, ARMS_SHOWN, "cifar100_top1")
    drawn |= dot_panel(b, runs, ARMS_SHOWN, "cifar100c_sev3_drop", lower_is_better=True)
    drawn |= share_panel(c, runs)
    if not drawn:
        raise MissingData("no A test results and no A-free share yet")
    arm_axis(a, runs, ARMS_SHOWN)
    b.tick_params(labelleft=False)
    b.spines["left"].set_visible(False)
    a.set_xlabel("top-1 accuracy (%)")
    b.set_xlabel("accuracy drop (points, lower is better)")
    style.panel_title(a, "a", "CIFAR-100")
    style.panel_title(b, "b", "CIFAR-100-C, severity 3")
    style.panel_title(c, "c", "A-free, trained share")
    budget_note(fig)
    return fig
