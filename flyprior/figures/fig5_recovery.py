"""Figure 5: the recovery table as a figure (SPEC section 17).

Rows are the fly's five statistics, columns every trained arm, cells the seed-mean
measurement. A cell within its tolerance (hypotheses.yaml `recovery:`) is filled and
ticked. The cells come from `flyprior.report.recovery.recovery_table`, the same data as the
supplement table, so the figure and the table cannot disagree. A dash marks a statistic not
measured on that arm, either because it does not apply (barcodes need several input groups;
the ERF is measured on B-fly and B-shuffle) or because the analysis has not run yet.
"""

from matplotlib.patches import Rectangle

from flyprior.connectome.fly_reference import FLY
from flyprior.figures import style
from flyprior.figures.panels import MissingData
from flyprior.report.recovery import recovery_table
from flyprior.util.config import ARMS

STATS = [
    "ff_lat_fb_share",
    "fb_inhibitory_fraction",
    "rf_corr_sign_pattern",
    "eff_channels_narrowing",
    "like_to_like",
]


def cell_text(stat: str, value) -> str:
    num = style.num
    if stat == "ff_lat_fb_share":
        return "/".join(num(100 * value[k], ".0f") for k in ("ff", "lat", "fb"))
    if stat == "fb_inhibitory_fraction":
        return num(value, ".2f")
    if stat == "rf_corr_sign_pattern":
        return f"{num(value['r_unit_count'], '+.2f')}\n{num(value['r_stage'], '+.2f')}"
    if stat == "eff_channels_narrowing":
        after = value[1:] or value  # index 0 is the stem
        return f"{num(after[0], '.1f')}→{num(after[-1], '.1f')}"
    return num(value, "+.2f")


def row_labels(tolerances: dict) -> dict[str, tuple[str, str]]:
    share = tolerances["ff_lat_fb_share"]["tolerance_points"]
    fb = tolerances["fb_inhibitory_fraction"]["tolerance"]
    return {
        "ff_lat_fb_share": ("FF / lateral / FB share (%)", f"within ±{share} points"),
        "fb_inhibitory_fraction": ("Feedback inhibitory fraction", f"within ±{fb}"),
        "rf_corr_sign_pattern": ("RF area r: unit count, stage", "|r unit count| > |r stage|"),
        "eff_channels_narrowing": (
            "Effective input channels",
            "after the stem, first → last; falls",
        ),
        "like_to_like": ("Like-to-like r", "r > 0 and CI above 0 in every seed"),
    }


def fly_text() -> dict[str, str]:
    return {
        "ff_lat_fb_share": "/".join(f"{100 * x:.0f}" for x in FLY["ff_lat_fb_share"]),
        "fb_inhibitory_fraction": f"{FLY['fb_inhibitory']:.2f}",
        "rf_corr_sign_pattern": cell_text(
            "rf_corr_sign_pattern",
            {"r_unit_count": FLY["rf_corr_unit_count"], "r_stage": FLY["rf_corr_layer"]},
        ),
        "eff_channels_narrowing": (
            f"{FLY['eff_channels_optic_lobe']:.1f}→{FLY['eff_channels_central_brain']:.1f}"
        ),
        "like_to_like": "> 0",
    }


def _short(arm: str) -> str:
    name = arm.split("-", 1)[1]
    return name.replace("-", "-\n", 1) if len(name) > 7 else name


@style.styled
def figure(runs: dict, tolerances: dict):
    table = {row["arm"]: row for row in recovery_table(runs, tolerances)}
    if not any(len(row) > 1 for row in table.values()):
        raise MissingData("no connectome measurements in any run record yet")
    width, label_w, fly_w, gap = style.FULL_WIDTH, 1.75, 0.5, 0.08
    header_h, row_h, foot_h = 0.52, 0.36, 0.3
    height = header_h + len(STATS) * row_h + foot_h
    arm_w = (width - label_w - fly_w - gap * (len(ARMS) + 1)) / sum(map(len, ARMS.values()))
    fig = style.new_figure(width, height, layout=None)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    columns = [("fly", label_w, fly_w)]
    x = label_w + fly_w + gap
    for p, arms in ARMS.items():
        x0 = x
        for arm in arms:
            columns.append((arm, x, arm_w))
            ax.text(
                x + arm_w / 2,
                header_h - 0.05,
                _short(arm),
                ha="center",
                va="bottom",
                fontsize=6,
                color=style.INK,
                linespacing=1.0,
            )
            x += arm_w
        ax.text(
            (x0 + x) / 2,
            0.06,
            f"Principle {p}",
            ha="center",
            va="top",
            fontsize=6.5,
            fontweight="bold",
        )
        ax.plot([x0 + 0.03, x - 0.03], [0.2, 0.2], color=style.AXIS, lw=0.6)
        x += gap
    ax.text(
        label_w + fly_w / 2,
        header_h - 0.05,
        "fly",
        ha="center",
        va="bottom",
        fontsize=6,
        fontweight="bold",
    )

    labels, fly = row_labels(tolerances), fly_text()
    for i, stat in enumerate(STATS):
        top = header_h + i * row_h
        ax.plot([0.05, width - 0.05], [top, top], color=style.GRID, lw=0.5)
        name, rule = labels[stat]
        ax.text(0.05, top + row_h / 2 - 0.05, name, fontsize=6.5, va="center")
        ax.text(0.05, top + row_h / 2 + 0.09, rule, fontsize=5, va="center", color=style.INK_2)
        for arm, cx, cw in columns:
            mid = (cx + cw / 2, top + row_h / 2)
            if arm == "fly":
                ax.add_patch(
                    Rectangle(
                        (cx + 0.02, top + 0.03), cw - 0.04, row_h - 0.06, fc=style.FLY_BOX, lw=0
                    )
                )
                ax.text(
                    *mid,
                    fly[stat],
                    ha="center",
                    va="center",
                    fontsize=6,
                    fontweight="bold",
                    linespacing=1.1,
                )
                continue
            cell = table[arm].get(stat)
            if cell is None:
                ax.text(*mid, "–", ha="center", va="center", fontsize=6, color=style.MUTED)
                continue
            if cell["within"]:
                ax.add_patch(
                    Rectangle(
                        (cx + 0.02, top + 0.03), cw - 0.04, row_h - 0.06, fc=style.WITHIN, lw=0
                    )
                )
                ax.text(
                    cx + cw - 0.04,
                    top + 0.05,
                    "✓",
                    ha="right",
                    va="top",
                    fontsize=5.5,
                    color=style.FLY_ARM,
                )
            ax.text(
                *mid,
                cell_text(stat, cell["value"]),
                ha="center",
                va="center",
                fontsize=5.5,
                linespacing=1.1,
            )
    foot = header_h + len(STATS) * row_h
    ax.plot([0.05, width - 0.05], [foot, foot], color=style.GRID, lw=0.5)
    ax.add_patch(Rectangle((0.05, foot + 0.1), 0.14, 0.11, fc=style.WITHIN, lw=0))
    ax.text(
        0.24,
        foot + 0.155,
        "within tolerance (hypotheses.yaml, recovery)   "
        "–  not measured or not applicable   values are seed means",
        fontsize=5.5,
        va="center",
        color=style.INK_2,
    )
    return fig
