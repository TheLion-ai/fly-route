"""Data access and the per-arm dot panel shared by figures 2 to 4.

Every number comes from run records through `flyprior.report.records` and every interval
from `flyprior.stats.bootstrap` (95% percentile bootstrap over seeds, 10,000 resamples,
the settings in hypotheses.yaml). Arms with fewer than eight seeds are drawn with what
they have and their seed count is printed.
"""

import textwrap

import numpy as np
from loguru import logger
from matplotlib.transforms import blended_transform_factory

from flyprior.figures import style
from flyprior.report.records import per_seed
from flyprior.stats.bootstrap import diff, mean_ci
from flyprior.util.seed import SEEDS

BUDGET_NOTE = (
    "Budget: trainable params / unrolled FLOPs (2 per multiply-accumulate), seed mean; "
    "* matched on FLOPs only. Δ: paired difference from the fly arm over seeds, "
    "positive favours the fly arm, with its 95% bootstrap CI."
)


class MissingData(LookupError):
    """None of the data a figure needs is in the run records yet."""


def budget_note(fig, size: float = 5.0) -> None:
    """The budget and difference conventions under the panels, wrapped to the figure."""
    text = textwrap.fill(BUDGET_NOTE, int(fig.get_figwidth() * 72 / (size * 0.53)))
    fig.text(0.005, 0.01, text, fontsize=size, color=style.INK_2, va="bottom", linespacing=1.2)
    bottom = ((text.count("\n") + 1) * size * 1.2 / 72 + 0.05) / fig.get_figheight()
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))


def connectome(runs: dict, arm: str, key: str) -> dict[int, object]:
    """Seed -> `connectome[key]` for the arm's seeds that have it."""
    out = {}
    for seed, rec in runs[arm].items():
        value = (rec.get("connectome") or {}).get(key)
        if value is not None:
            out[seed] = value
    return out


def _flops(f: float) -> str:
    return f"{f / 1e9:.2f} G" if f >= 1e9 else f"{f / 1e6:.0f} M"


def budget_label(runs: dict, arm: str) -> str:
    """Arm name over its seed-mean params and FLOPs; `*` marks a FLOPs-only match."""
    budgets = [r["budget"] for r in runs[arm].values() if r.get("budget")]
    if not budgets:
        return arm
    params = float(np.mean([b["params"] for b in budgets]))
    flops = float(np.mean([b["flops"] for b in budgets]))
    star = "*" if (budgets[0].get("match") or {}).get("dims") == ["flops"] else ""
    return f"{arm}\n{params / 1e6:.2f} M / {_flops(flops)}{star}"


def seed_note(n: int) -> str:
    return "" if n >= len(SEEDS) else f" n={n}"


def dot_panel(
    ax, runs: dict, arms: list[str], metric: str, lower_is_better: bool = False, focus=()
) -> bool:
    """One row per arm, top to bottom in `arms` order (arms[0] is the fly arm): every seed
    as a small dot, the seed mean as a large dot with its CI, and under each control the
    paired difference from the fly arm with its CI. Returns False if no arm has data."""
    fly = per_seed(runs, arms[0], metric)
    right = blended_transform_factory(ax.transAxes, ax.transData)
    drawn = False
    for i, arm in enumerate(arms):
        y = len(arms) - 1 - i
        vals = per_seed(runs, arm, metric)
        if not vals:
            ax.text(
                0.5,
                y,
                "not available yet",
                transform=right,
                ha="center",
                va="center",
                color=style.MUTED,
            )
            continue
        drawn = True
        if len(vals) < len(SEEDS):
            logger.warning(f"{arm} {metric}: {len(vals)} of {len(SEEDS)} seeds")
        color, marker = style.arm_color(arm, focus), style.arm_marker(arm)
        seeds = sorted(vals)
        v = np.array([vals[s] for s in seeds])
        jitter = (np.array(seeds) - 3.5) / 3.5 * 0.14
        ax.scatter(v, y + jitter, s=7, color=color, alpha=0.45, marker=marker, linewidths=0)
        mean, (lo, hi) = mean_ci(v)
        ax.errorbar(
            mean,
            y,
            xerr=[[mean - lo], [hi - mean]],
            fmt=marker,
            color=color,
            ms=5,
            mec="white",
            mew=0.8,
            elinewidth=1.4,
            capsize=0,
            zorder=3,
        )
        if i == 0:
            if len(seeds) < len(SEEDS):
                ax.text(
                    0.99,
                    y - 0.4,
                    seed_note(len(seeds)).strip(),
                    transform=right,
                    ha="right",
                    va="center",
                    fontsize=5.5,
                    color=style.INK_2,
                )
            continue
        common = sorted(set(fly) & set(vals))
        if len(common) < 2:
            continue
        a, b = [fly[s] for s in common], [vals[s] for s in common]
        d, ci = diff(b, a) if lower_is_better else diff(a, b)
        ax.text(
            0.99,
            y - 0.4,
            f"Δ {style.num(d, '+.2f')} [{', '.join(style.num(c, '+.2f') for c in ci)}]"
            f"{seed_note(len(common))}",
            transform=right,
            ha="right",
            va="center",
            fontsize=5.5,
            color=style.INK_2,
        )
    ax.set_ylim(-0.65, len(arms) - 0.4)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.margins(x=0.12)
    return drawn


def arm_axis(ax, runs: dict, arms: list[str]) -> None:
    """Y tick labels: each arm with its budget, top to bottom in `arms` order."""
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([budget_label(runs, a) for a in reversed(arms)])
    ax.spines["left"].set_visible(False)
