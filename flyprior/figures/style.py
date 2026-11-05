"""One style for every paper figure.

Colors follow a role, not a rank: the fly-derived arm of a principle is blue, the arm a
connectome measurement is about (A-free, B-shuffle, C-dense-early) is orange, every other
control is gray, and fly reference values are drawn in ink. Blue and orange pass the
dataviz palette checker for every color-vision deficiency; each arm also keeps one marker
shape, so identity never rests on color alone (print, grayscale). Fonts are embedded as
TrueType (pdf.fonttype 42), and PDFs carry no creation date.
"""

import functools
import math
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure

from flyprior.util.config import ARMS

FLY_ARM = "#2a78d6"
FOCUS = "#eb6834"
CONTROL = "#898781"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
WITHIN = "#cde2fb"  # light step of the blue ramp: a recovery cell within tolerance
FLY_BOX = "#f0efec"
CONTROL_BOX = "#e6e5e0"

FULL_WIDTH = 7.0  # inches; AAAI two-column text width
MARKER_ORDER = ("o", "s", "^", "D")  # fly arm first, then controls in ARMS order

RC = {
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 6.5,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "lines.linewidth": 1.5,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}


def styled(fn):
    """Run a figure builder under the paper style (artists read rcParams when created)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with matplotlib.rc_context(RC):
            return fn(*args, **kwargs)

    return wrapper


def new_figure(width: float, height: float, layout: str | None = "constrained") -> Figure:
    """A pyplot-free figure, so building figures leaves no global state behind."""
    return Figure(figsize=(width, height), layout=layout)


def save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(RC):
        fig.savefig(path, metadata={"CreationDate": None})
    return path


def num(x, fmt: str) -> str:
    """A number with a typographic minus; a dash for a missing or non-finite value."""
    if x is None or not math.isfinite(x):
        return "–"
    return format(x, fmt).replace("-", "−")


def arm_color(arm: str, focus: tuple[str, ...] = ()) -> str:
    if arm.endswith("-fly"):
        return FLY_ARM
    return FOCUS if arm in focus else CONTROL


def arm_marker(arm: str) -> str:
    return MARKER_ORDER[ARMS[arm[0]].index(arm)]


def panel_title(ax, letter: str, text: str) -> None:
    ax.set_title(f"$\\bf{{{letter}}}$  {text}", loc="left", color=INK)


def not_available(ax, text: str = "not available yet") -> None:
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=MUTED)
    ax.set_xticks([])
    ax.set_yticks([])
