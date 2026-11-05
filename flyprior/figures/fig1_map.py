"""Figure 1: source-to-architecture map (SPEC section 17).

One row per principle: on the left the fly statistic with its number, on the right the
architectural element it fixes, and below that the control that keeps the budget and
removes the structure. Drawn from the declarative table `MAP`; every fly number is filled
in from `flyprior.connectome.fly_reference.FLY`, so none is written here.
"""

import textwrap

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from flyprior.connectome.fly_reference import FLY
from flyprior.figures import style

MAP = [
    {
        "principle": "A",
        "name": "Recurrence budget with sign structure",
        "fly": "Optic-lobe synapses are {ff}% feedforward, {lat}% lateral and {fb}% feedback; "
        "feedback is {fb_inh}% inhibitory; feedforward and feedback run through largely "
        "disjoint neurons.",
        "element": "A-fly: parameters split {ff}/{lat}/{fb} across feedforward, lateral and "
        "feedback blocks; {fb_inh}% of feedback channels gated subtractive or divisive; "
        "feedback read from a channel slice that sends no feedforward output.",
        "control": "A-null: the same split permuted across the three kinds, gate signs "
        "random (params and FLOPs matched). A-ff: all feedforward, one timestep "
        "(FLOPs matched).",
    },
    {
        "principle": "B",
        "name": "Abundance sets resolution",
        "fly": "Receptive-field size follows neuron count per cell type (r = {rf_n}) "
        "more than hierarchical layer (r = {rf_l}).",
        "element": "B-fly: four resolution groups in every stage; channels double as "
        "resolution halves, so the full-resolution group holds the most units; "
        "cross-group exchange after every block.",
        "control": "B-null: one resolution per stage, a conventional pyramid. B-shuffle: "
        "the same groups with channel counts permuted across resolutions "
        "(both FLOPs matched).",
    },
    {
        "principle": "C",
        "name": "Channel reliance narrows with depth",
        "fly": "Effective input channels fall from {eff_ol} in optic-lobe projection "
        "neurons to {eff_cb} in central-brain neurons (of {n_ch}).",
        "element": "C-fly: a channel-pure stage-1 tower per band group; a sparse gate lets "
        "each stage-2 block read at most two groups; two routes stay pure to the head; "
        "stage 3 mixes through a four-channel bottleneck.",
        "control": "C-null: the same sparsity with the group assignment drawn at random. "
        "C-dense-early: all bands fused at the input. C-dense-late: one tower per group, "
        "fused at the head (all params and FLOPs matched).",
    },
]


def fly_values() -> dict[str, str]:
    ff, lat, fb = (f"{100 * x:.0f}" for x in FLY["ff_lat_fb_share"])
    return {
        "ff": ff,
        "lat": lat,
        "fb": fb,
        "fb_inh": f"{100 * FLY['fb_inhibitory']:.0f}",
        "rf_n": style.num(FLY["rf_corr_unit_count"], ".2f"),
        "rf_l": style.num(FLY["rf_corr_layer"], ".2f"),
        "eff_ol": f"{FLY['eff_channels_optic_lobe']:.1f}",
        "eff_cb": f"{FLY['eff_channels_central_brain']:.1f}",
        "n_ch": str(FLY["n_input_channels"]),
    }


FS, LINE, HEAD, PAD = 6.0, 6.0 * 1.25 / 72, 0.21, 0.07  # font pt; line, heading, pad in inches


def _wrap(text: str, w: float) -> str:
    return textwrap.fill(text, int((w - 0.16) * 72 / (FS * 0.53)))


def _height(text: str, w: float) -> float:
    return HEAD + _wrap(text, w).count("\n") * LINE + LINE + PAD


def _box(ax, x, y, w, color, head, body) -> float:
    """A filled box in inch coordinates (origin top left), sized to its heading and wrapped
    body text. Returns its height."""
    h = _height(body, w)
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=color, lw=0)
    )
    ax.text(x + 0.08, y + 0.07, head, fontsize=FS, fontweight="bold", va="top")
    ax.text(x + 0.08, y + HEAD, _wrap(body, w), fontsize=FS, va="top", linespacing=1.25)
    return h


def _arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=style.INK_2)
    )


@style.styled
def figure():
    width, title_h, vgap, row_gap = style.FULL_WIDTH, 0.24, 0.14, 0.14
    left_x, left_w = 0.32, 2.05
    right_x = left_x + left_w + 0.3
    right_w = width - right_x - 0.02
    vals = fly_values()
    rows = [row | {k: row[k].format(**vals) for k in ("fly", "element")} for row in MAP]
    heights = [
        title_h
        + max(
            _height(r["fly"], left_w),
            _height(r["element"], right_w) + vgap + _height(r["control"], right_w),
        )
        for r in rows
    ]
    height = sum(heights) + row_gap * (len(rows) - 1)
    fig = style.new_figure(width, height, layout=None)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    top = 0.0
    for row, row_h in zip(rows, heights):
        ax.text(
            0.02,
            top + 0.02,
            row["principle"],
            fontsize=13,
            fontweight="bold",
            va="top",
            color=style.FLY_ARM,
        )
        ax.text(left_x, top + 0.03, row["name"], fontsize=7, fontweight="bold", va="top")
        y = top + title_h
        _box(ax, left_x, y, left_w, style.FLY_BOX, "Fly statistic", row["fly"])
        el_h = _box(
            ax, right_x, y, right_w, style.WITHIN, "Architectural element it fixes", row["element"]
        )
        ctl_y = y + el_h + vgap
        _box(
            ax,
            right_x,
            ctl_y,
            right_w,
            style.CONTROL_BOX,
            "Control: same budget, structure removed",
            row["control"],
        )
        _arrow(
            ax, (left_x + left_w + 0.03, y + HEAD / 2 + 0.03), (right_x - 0.03, y + HEAD / 2 + 0.03)
        )
        _arrow(ax, (right_x + 0.3, y + el_h + 0.01), (right_x + 0.3, ctl_y - 0.01))
        top += row_h + row_gap
    return fig
