"""House style for matplotlib figures: Rosé Pine Dawn pastels, Lato, direct labels, nothing without information.

The default palette is Rosé Pine Dawn (pastel). The Mistral palette (solid brand colours, not pastel) is used only
when it is asked for, with use_style(palette="mistral"); in the Radstral project it is the default.

Copy this file (and the fonts/ folder next to it) into the project. Then:

    from figstyle import *
    use_style()
    fig, ax = plt.subplots(...)
    hbar(ax, [("radiography", 13), ("MRI", 8)], panel("a", "Imaging modality"), hue=FOAM)
    save(fig, "figures", "fig2_overview")

Every colour is a pair: a pastel `fill` for the mark and a stronger `line` tone of the same hue for text that names or
counts the mark from outside it. Text on top of a fill, and text tied to no mark, is ink. Marks have no outline;
stacked segments are separated by a thin white gap. Give each colour ONE meaning across all figures of a paper, e.g.

    METRIC, CLINICIAN, BOTH = FOAM, ROSE, IRIS
    YES, PARTLY, NO, MISSING = FOAM, FOAM.lighter(), LOVE, GREY

ROSE and LOVE are close: never put both in one figure.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_hex, to_rgb
from matplotlib.patches import Circle, ConnectionPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation, offset_copy

FONT_DIR = Path(__file__).with_name("fonts")  # .ttf files here are used before system fonts
for _f in sorted(FONT_DIR.glob("*.ttf")):
    font_manager.fontManager.addfont(str(_f))


def mix(color, amount, base="#ffffff"):
    """`amount` of `color` mixed into `base` (1 = color, 0 = base)."""
    c, b = to_rgb(color), to_rgb(base)
    return to_hex([amount * x + (1 - amount) * y for x, y in zip(c, b)])


class Hue:
    """A colour pair: `fill` for the mark, `line` (a tone of the same hue that reads on white) for labels beside it.

    `on` is the colour of text on top of the fill; None means the ink of the active palette. Only a dark fill needs
    it (white on Mistral slate).
    """

    def __init__(self, fill, line, on=None):
        self.fill, self.line, self.on = fill, line, on

    def lighter(self, amount=0.45):
        """A weaker form of the same category: a lighter fill, the same label colour."""
        return Hue(mix(self.fill, amount), self.line, self.on)


def on_fill(hue):
    """Colour of text on top of a fill of this hue."""
    return hue.on or plt.rcParams["text.color"]


# ---- Rosé Pine Dawn: fill = colour mixed with white, line = the colour itself or a darker tone of it
FOAM = Hue(mix("#56949f", 0.55), "#286983")  # foam fill, pine text
ROSE = Hue(mix("#d7827e", 0.6), "#b85f5a")
IRIS = Hue(mix("#907aa9", 0.55), "#7a6496")
LOVE = Hue(mix("#b4637a", 0.5), "#b4637a")
GOLD = Hue(mix("#ea9d34", 0.5), "#b8771c")
GREY = Hue("#e4dfde", "#9893a5")  # missing / other / not determinable, always

# ---- ink: Rosé Pine Dawn
INK, INK2, MUTED, AXIS = "#575279", "#797593", "#9893a5", "#cecacd"
PAPER = "#ffffff"
DOT = mix(MUTED, 0.7)  # the dots of a reading grid

# sequential scale for counts in a grid (white -> iris tint), light enough for ink text on every cell
SEQ = LinearSegmentedColormap.from_list("seq", [PAPER, mix(IRIS.line, 0.12), mix(IRIS.line, 0.3), mix(IRIS.line, 0.5)])

# ---- Alternative palette: Mistral. Only on request, via use_style(palette="mistral"); the default in Radstral.
# Mistral is NOT pastel: the fills are the solid brand colours. Text on a fill is ink, white on slate.
MISTRAL_INK, MISTRAL_INK2, MISTRAL_MUTED, MISTRAL_AXIS = "#1a1a1d", "#57565e", "#8c8a92", "#d8d5ce"
MISTRAL_ORANGE = Hue("#ff892b", "#c8530a")  # brand orange: the main / trained model
MISTRAL_GOLD = Hue("#ffc549", "#a16a00")  # brand yellow: a second category, or training objectives
MISTRAL_RED = Hue("#ff5429", "#b81d18")  # brand vermilion: a failure mode, disagreement
MISTRAL_SLATE = Hue("#303033", "#303033", on="#ffffff")  # charcoal: frozen parts, the base model, baselines
MISTRAL_CREAM = Hue("#efeae0", "#7a7468")  # warm cream: neutral data, missing, other
MISTRAL_SEQ = LinearSegmentedColormap.from_list(
    "mistral_seq", [PAPER, mix("#ff892b", 0.12), mix("#ff892b", 0.28), mix("#ff892b", 0.45)]
)


def seq_norm(vmax):
    """Square-root norm, so one large count does not wash out the small ones."""
    return PowerNorm(0.5, vmin=0, vmax=vmax)


FONT = ["Lato", "Arial", "DejaVu Sans"]
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": FONT,
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.titlepad": 8,
    "axes.labelsize": 8.5,
    "axes.labelpad": 6,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "xtick.color": AXIS,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "legend.columnspacing": 1.4,
    "svg.fonttype": "none",
    "figure.dpi": 100,
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": PAPER,
    "svg.hashsalt": "figstyle",  # fixed clip-path ids, so the same data give the same file
}
MISTRAL_STYLE = {
    **STYLE,
    "axes.titlecolor": MISTRAL_INK,
    "axes.edgecolor": MISTRAL_AXIS,
    "axes.labelcolor": MISTRAL_INK2,
    "xtick.color": MISTRAL_AXIS,
    "ytick.color": MISTRAL_MUTED,
    "xtick.labelcolor": MISTRAL_INK2,
    "ytick.labelcolor": MISTRAL_INK,
    "text.color": MISTRAL_INK,
}
BAR_H = 0.6  # bar thickness in row units
GAP = 1.5  # white gap between stacked segments, in points
ROW_IN = 0.19  # inches per bar row


def use_style(palette="rose-pine", **overrides):
    base = MISTRAL_STYLE if palette == "mistral" else STYLE
    plt.rcParams.update({**base, **overrides})


def save(fig, out, name, formats=("png", "svg")):
    """Write the figure without dates in the metadata, so the same data give the same files."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"png": {"Software": None}, "svg": {"Date": None}, "pdf": {"CreationDate": None, "ModDate": None}}
    for fmt in formats:
        fig.savefig(out / f"{name}.{fmt}", metadata=meta.get(fmt))
    plt.close(fig)


def bar_kw(hue, gap=False):
    """Solid fill, no outline; gap=True draws the white separator used between stacked segments."""
    return dict(facecolor=hue.fill, edgecolor=PAPER if gap else "none", linewidth=GAP if gap else 0)


def bare(ax, keep_x=False):
    """Remove the frame. Category labels keep a short tick. keep_x=True keeps the value axis: every chart keeps it;
    False is for tables and other axes without a value scale."""
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=3, width=0.8, pad=3)
    if not keep_x:
        ax.spines["bottom"].set_visible(False)
        ax.xaxis.set_visible(False)


def hbar(ax, items, title=None, hue=FOAM, hues=None, rows=None, xmax=None, ylabel=None, xlabel=None):
    """Ranked horizontal bars on a value axis from zero, each with its count 3 pt after the end, in the bar's colour.

    items: [(label, count)], in the order to draw (largest first; 'other' last).
    hues: {label: Hue} for single rows that mean something else (e.g. GREY for 'not determinable').
    rows: number of row slots, so panels side by side get the same bar thickness and top alignment.
    xmax: shared scale for panels that count the same thing.
    xlabel: title of the value axis, a short noun ("Studies"); every axis has one, and every panel has its own axis.
    """
    items = list(items)
    xmax = xmax or max(v for _, v in items)
    for y, (k, v) in enumerate(items):
        h = (hues or {}).get(k, hue)
        ax.barh(y, v, height=BAR_H, **bar_kw(h))
        ax.annotate(
            str(v),
            xy=(v, y),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8,
            color=h.line,
        )
    ax.set_yticks(range(len(items)), [k for k, _ in items])
    ax.set_xlim(0, xmax * 1.1)
    ax.set_ylim((rows or len(items)) - 0.5, -0.5)
    if title:
        ax.set_title(title)
    if ylabel:  # only when the title does not already name the categories
        ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.tick_params(axis="x", length=3)
    if xlabel:
        ax.set_xlabel(xlabel)
    bare(ax, keep_x=True)


def stacked(ax, y, segments, total, min_label=5.0):
    """One 100% bar: segments = [(count, Hue), ...]; the count in ink inside the segment when it fits."""
    left = 0.0
    for v, h in segments:
        if not v:
            continue
        w = 100 * v / total
        ax.barh(y, w, left=left, height=BAR_H, **bar_kw(h, gap=True))
        if w >= min_label:
            ax.text(left + w / 2, y, str(v), ha="center", va="center", fontsize=8, color=on_fill(h))
        left += w


def panel(letter, text):
    """Panel title: 'A) Text'."""
    return f"{letter.upper()}) {text}"


def interval(ax, x, lo, hi, y, hue=FOAM, size=32):
    """An estimate with its interval, on a horizontal value axis: a dot at x and an ordinary error bar with caps from
    lo to hi. Where the error bar crosses the dot it is drawn again on top of it, in the colour of text on that fill,
    so the dot never hides a narrow interval and the error bar never hides the dot.
    Write the numbers next to the plot as "x (lo–hi)"; the place of that label must not depend on hi."""
    ax.scatter([x], [y], s=size, color=hue.fill, edgecolor="none", zorder=4, clip_on=False)
    if hi <= lo:
        return
    # the dot as a clip path: a circle of the dot's radius (in inches) around the data point
    fig = ax.figure
    dot = Circle((0, 0), size**0.5 / 2 / 72, transform=fig.dpi_scale_trans + ScaledTranslation(x, y, ax.transData))
    for color, clip, zorder in ((hue.line, None, 3), (on_fill(hue), dot, 5)):
        _, caps, lines = ax.errorbar(
            x,
            y,
            xerr=[[x - lo], [hi - x]],
            fmt="none",
            ecolor=color,
            elinewidth=0.9,
            capsize=2.2,
            capthick=0.9,
            zorder=zorder,
        )
        for artist in (*caps, *lines):
            if clip is None:
                artist.set_clip_on(False)
            else:
                artist.set_clip_path(clip)


def dot_grid(ax, xs, span=None):
    """A column of small dots at each x, behind the marks: the reading grid of a percent axis.

    span: (y0, y1) in data units when the dots must stop short of text inside the axes; default the full height.
    """
    style = dict(color=DOT, linewidth=1.7, linestyle=(0, (0.01, 3.4)), zorder=0)
    if span:
        ax.vlines(list(xs), *span, capstyle="round", **style)
    else:
        for x in xs:
            ax.axvline(x, dash_capstyle="round", **style)


def percent_axis(ax, label=None):
    """0-100% axis with ticks every 25% and a dot column every 10%. label is the axis title, a short noun ("Share of
    studies"); every axis has one. The denominators go in the caption."""
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="x", length=3)
    dot_grid(ax, range(0, 101, 10))
    if label:
        ax.set_xlabel(label)


def key_above(ax, entries, gap=0.02):
    """Only when direct labels do not fit: series names in one row above the plot, each in its own colour after a
    small swatch. entries = [(label, Hue)]."""
    handles = [plt.Rectangle((0, 0), 1, 1, **bar_kw(h)) for _, h in entries]
    leg = ax.legend(
        handles,
        [k for k, _ in entries],
        ncol=len(entries),
        loc="lower left",
        bbox_to_anchor=(0, 1 + gap),
        borderaxespad=0,
        handletextpad=0.45,
        handlelength=0.9,
        handleheight=0.9,
    )
    for text, (_, h) in zip(leg.get_texts(), entries):
        text.set_color(h.line)
    return leg


def width_pt(fig, texts, **kw):
    """Widest of the texts, in points, as it will be drawn. Place text columns with this, never with guessed data
    coordinates, so the layout fits any font."""
    r = fig.canvas.get_renderer()
    w = 0
    for s in texts:
        t = fig.text(0, 0, str(s), **kw)
        w = max(w, t.get_window_extent(r).width)
        t.remove()
    return w * 72 / fig.dpi


def rule(ax, x0, x1, dy, dx0=0, dx1=0, color=AXIS):
    """A thin horizontal line at `dy` points above the top of the axes, from axes fraction x0 (+dx0 points) to x1
    (+dx1 points); drawn outside the axes, e.g. under a table header."""
    fig = ax.figure
    a, b = (offset_copy(ax.transAxes, fig=fig, x=d, y=dy, units="points") for d in (dx0, dx1))
    ax.add_artist(ConnectionPatch((x0, 1), (x1, 1), coordsA=a, coordsB=b, color=color, lw=0.8, clip_on=False))


def heatmap(ax, grid, row_labels, col_labels, row_header, col_header, cmap=None):
    """Counts on a grid, as a table: pastel sequential cells with white gaps, ink numbers, '–' for zero, column labels
    on top, and two short noun headers in bold ('Metric family', 'Clinician task'): the column header centred over the
    columns, the row header rotated left of the row labels. No rules under the headers. Long column labels: break them
    into two lines before passing them in. cmap: SEQ by default; pass MISTRAL_SEQ with the Mistral palette."""
    fig = ax.figure
    ink = plt.rcParams["text.color"]
    vmax = max(max(r) for r in grid) or 1
    ax.imshow(grid, cmap=cmap or SEQ, norm=seq_norm(vmax), aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, str(v) if v else "–", ha="center", va="center", fontsize=8.5, color=ink if v else MUTED)
    ax.set_xticks(range(len(col_labels)), col_labels, fontsize=8, color=ink)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(col_labels))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(row_labels))], minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=2)
    ax.tick_params(which="minor", length=0)

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    box = ax.get_window_extent(r)
    px = 72 / fig.dpi
    top = (max(t.get_window_extent(r).y1 for t in ax.get_xticklabels()) - box.y1) * px
    ax.annotate(
        col_header,
        xy=(0.5, 1),
        xycoords="axes fraction",
        xytext=(0, top + 5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontweight="bold",
        color=ink,
    )
    ax.set_ylabel(row_header, fontweight="bold", color=ink)


# ---------------------------------------------------------------- schematics (SKILL.md, section 8)
# A schematic is drawn 1:1: one unit of the axes is one inch of the printed figure. All sizes below are inches.
# Colour is a role (trained, frozen, objective, data), given by the caller as a Hue.
def canvas(width, height):
    """A bare figure whose axes run from 0 to width and 0 to height, in inches. Save it without a tight crop:
    plt.rcParams["savefig.bbox"] = None before save()."""
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_autoscale_on(False)
    ax.axis("off")
    ax._boxed = []  # (text, x, w) of labels that must fit their block; see check_fit
    return fig, ax


def text_in(ax, s, **kw):
    """Width of a text in inches, as it will be drawn. Use it to size chips and to place what follows them."""
    t = ax.text(0, 0, s, **kw)
    w = t.get_window_extent(ax.figure.canvas.get_renderer()).width / ax.figure.dpi
    t.remove()
    return w


def rounded(ax, x, y, w, h, color, r=0.06, zorder=2):
    """A filled rectangle with rounded corners and no outline; x, y is its lower left corner."""
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=color, edgecolor="none", zorder=zorder
    )
    ax.add_patch(p)
    return p


def block(ax, x, yc, w, name, detail=None, hue=FOAM, h=0.52):
    """A module of a schematic: its name in bold and, optionally, one fact under it ('ViT, 24 blocks').
    x is the left edge, yc the vertical centre."""
    ink = on_fill(hue)
    rounded(ax, x, yc - h / 2, w, h, hue.fill)
    t = ax.text(
        x + w / 2,
        yc + (0.09 if detail else 0),
        name,
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=ink,
        zorder=3,
    )
    ax._boxed.append((t, x, w))
    if detail:
        t = ax.text(x + w / 2, yc - 0.10, detail, ha="center", va="center", fontsize=8, color=ink, zorder=3)
        ax._boxed.append((t, x, w))


def chip(ax, x, yc, name, hue=GOLD, w=None, h=0.26):
    """A small named thing attached to a representation, such as a training objective. Returns its width, so the
    next thing can be placed after it."""
    kw = dict(fontsize=8, fontweight="bold")
    w = w or text_in(ax, name, **kw) + 0.20
    rounded(ax, x, yc - h / 2, w, h, hue.fill, r=0.05)
    ax.text(x + w / 2, yc, name, ha="center", va="center", color=on_fill(hue), zorder=3, **kw)
    return w


def flow(ax, p0, p1, color=None, lw=1.0, head=8, style="-|>"):
    """A solid arrow: data flows from p0 to p1."""
    ax.annotate(
        "",
        p1,
        p0,
        zorder=4,
        arrowprops=dict(
            arrowstyle=style,
            color=color or plt.rcParams["ytick.color"],
            linewidth=lw,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=head,
        ),
    )


def link(ax, xs, ys, hue=GOLD):
    """A dashed line from a representation to what is computed on it (an objective), in that thing's line colour."""
    ax.plot(xs, ys, color=hue.line, linewidth=0.8, linestyle=(0, (2.2, 1.8)), zorder=1, solid_capstyle="butt")


def tokens(ax, x, y, size, n=20, hue=GREY):
    """An n x n grid of tokens, drawn with as many cells as the model has (do not draw 10 x 10 for 20 x 20)."""
    ax.add_patch(Rectangle((x, y), size, size, facecolor=hue.fill, edgecolor="none", zorder=2))
    for i in range(1, n):
        d = i * size / n
        ax.plot([x + d, x + d], [y, y + size], color=PAPER, linewidth=0.45, zorder=3, solid_capstyle="butt")
        ax.plot([x, x + size], [y + d, y + d], color=PAPER, linewidth=0.45, zorder=3, solid_capstyle="butt")


def vector(ax, x, yc, cells=6, cell=0.10, horizontal=False, hue=GREY):
    """An embedding, as a strip of cells: vertical from x and centred on yc, or horizontal from x."""
    for i in range(cells):
        xy = (x + i * cell, yc - cell / 2) if horizontal else (x, yc - cells * cell / 2 + i * cell)
        ax.add_patch(Rectangle(xy, cell, cell, facecolor=hue.fill, edgecolor=PAPER, linewidth=0.7, zorder=2))


def category(ax, x0, x1, y_top, text, hue=GOLD):
    """What the marks from x0 to x1 are for, in plain words: a thin bracket under all of them (y_top is their lower
    edge) and the words centred under the bracket, in the marks' line colour. Use it also for a single mark, so
    that a reader never wonders which marks a label covers."""
    y = y_top - 0.07
    ax.plot(
        [x0 + 0.03, x0 + 0.03, x1 - 0.03, x1 - 0.03],
        [y + 0.035, y, y, y + 0.035],
        color=hue.line,
        linewidth=0.8,
        solid_joinstyle="miter",
        solid_capstyle="butt",
        zorder=1,
    )
    ax.text((x0 + x1) / 2, y - 0.04, text, fontsize=8, color=hue.line, ha="center", va="top")


def role_key(ax, entries, x_right, y, swatch=0.11):
    """The key of a schematic: a small square and a word per role, [(word, Hue), ...], in one row that ends at
    x_right. Put it in the top right corner, on the line of the first stage title."""
    x = x_right
    for word, hue in reversed(entries):
        x -= text_in(ax, word, fontsize=8)
        ax.text(x, y, word, fontsize=8, color=plt.rcParams["axes.labelcolor"], va="center")
        x -= swatch + 0.05
        rounded(ax, x, y - swatch / 2, swatch, swatch, hue.fill, r=0.02)
        x -= 0.16


def stage_title(ax, y, name, what):
    """One bold line at the left edge that says what the stage trains: 'Stage 1: Training the image and text
    encoders'. Write `what` with a capital letter."""
    ax.text(0, y, f"{name}: {what}", va="top", fontsize=9.5, fontweight="bold")


# ---- the method overview figure (SKILL.md, section 8a): one example followed through the method
def card(ax, x, y, w, h, r=0.07, zorder=1):
    """A white card with a thin outline that groups content (the input, what is extracted from it, one objective).
    The only outline of the style: a card is not a mark."""
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=PAPER,
        edgecolor=plt.rcParams["axes.edgecolor"],
        linewidth=0.8,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def status_box(ax, x, y, w, h, form, hue=GREY, r=0.04):
    """A box whose form carries a distinction that is not a role (colour stays a role): 'filled', 'outlined' or
    'dashed'. For example a finding that a report states as present, as absent, or leaves uncertain. Give the data
    hue of the figure; use the same form wherever the distinction appears."""
    if form == "filled":
        rounded(ax, x, y, w, h, hue.fill, r=r)
        return
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=PAPER,
        edgecolor=plt.rcParams["axes.labelcolor"],
        linewidth=0.7,
        zorder=2,
        linestyle="-" if form == "outlined" else (0, (2.4, 1.6)),
    )
    ax.add_patch(p)


def rich_text(ax, x, y, width, spans, size=8.5, lead=None, hue=GREY, altered=LOVE):
    """Running text in which some spans stand in a status_box. spans = [(text, form), ...] with form None,
    'filled', 'outlined', 'dashed' or 'altered' (bold, in the line colour of `altered`: the one word that differs).
    A span that does not start with a space is glued to the one before it; a boxed span is not broken across lines
    when it fits on one. y is the middle of the first line; returns the middle of the last line."""
    forms = ("filled", "outlined", "dashed")
    lead = lead or 1.57 * size / 72
    pad = 0.024

    def width_of(s, form):
        return text_in(ax, s, fontsize=size, fontweight="bold" if form in ("filled", "altered") else "normal")

    space = width_of("a a", None) - width_of("aa", None)
    words = [
        (word, form, k, i == 0 and k > 0 and not s.startswith(" "))
        for k, (s, form) in enumerate(spans)
        for i, word in enumerate(w for w in s.split(" ") if w)
    ]
    lines, cur, cx = [], [], 0.0
    for word, form, k, glue in words:
        boxed = form in forms or (cur and cur[-1][1] in forms)
        first = not cur or cur[-1][2] != k
        if not cur:
            gap = 0.0
        elif glue:
            gap = pad + 0.006 if boxed else 0.0
        else:
            gap = space + (pad if boxed and first else 0.0)
        w = width_of(word, form)
        need = width_of(" ".join(spans[k][0].split()), form) if form in forms and first else w
        if cur and not glue and cx + gap + min(need, width - 2 * pad) > width - 2 * pad:
            lines.append(cur)
            cur, cx, gap = [], 0.0, 0.0
        cur.append((word, form, k, gap))
        cx += gap + w
    lines.append(cur)
    for n, line in enumerate(lines):
        yb = y - n * lead - 0.35 * size / 72  # the baseline
        runs = []
        for word, form, k, gap in line:
            if runs and runs[-1][2] == k:
                runs[-1][0] += " " + word
            else:
                runs.append([word, form, k, gap])
        cx = x + (pad if runs and runs[0][1] in forms else 0.0)
        for text, form, _, gap in runs:
            cx += gap
            w = width_of(text, form)
            if form in forms:
                status_box(ax, cx - pad, yb - 0.30 * size / 72, w + 2 * pad, 1.26 * size / 72, form, hue, r=0.03)
            ax.text(
                cx,
                yb,
                text,
                fontsize=size,
                va="baseline",
                zorder=3,
                color=altered.line if form == "altered" else plt.rcParams["text.color"],
                fontweight="bold" if form in ("filled", "altered") else "normal",
            )
            cx += w
    return y - (len(lines) - 1) * lead


def check_fit(ax, margin=0.05):
    """Call before saving: every block label must fit its block with `margin` inches to spare. Fails loudly, so a
    renamed module or another font cannot silently overflow."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    for t, x, w in ax._boxed:
        e = t.get_window_extent(r)
        if e.x0 / fig.dpi < x + margin or e.x1 / fig.dpi > x + w - margin:
            raise ValueError(f"label does not fit its block: {t.get_text()!r}")
