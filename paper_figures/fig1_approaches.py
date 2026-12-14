"""Figure 1 of the FlyBrain paper: the three connectome rules (time, space, spectrum; Principles A, B, C in the
code), each followed with one example.

    python paper_figures/fig1_approaches.py

Every panel reads left to right: what the fly connectome shows (card), then the network that carries
this rule, drawn as the real data path of one example input with the sizes of the code
(`flyprior/models/v3/principle_a_flex.py`, `principle_b.py`, `principle_c.py`, `registry.py`).
The arms drawn are `A-flex-T4-gcarry` on dynamic clutter (the arm whose results the main text reports for both
sequence tasks; `hypotheses_v3_A_flex.yaml` freezes it for shifting glimpses and `A-flex-T4`, the same network
without the global state, for dynamic clutter),
`B-flex-spatial` (`hypotheses_v3_B_flex.yaml`: `B-fly` with a learned gain on the message from the
1/2 stream into the full-resolution stream, in every exchange) and `C-fly`.
Checked at commit b088b3c (14 Dec 2026) by building the three models: every size on the
figure is the size of a tensor in the forward pass. In A the lateral and feedback signals modulate the
output of a core stage's first convolution, before its second one (`wiring="mid"`). The global state of A is
`GlobalReadoutCarry`: the output stage averaged over space (96 values) is mixed with the state of the previous
frame by a learned gate, g_t = (1 - z) g_{t-1} + z g_cand, and the classifier reads g_t. It is not a connectome
rule, so its boxes and arrows are grey.

The example inputs are real training images, copied by `data/fig1_approaches/fetch_examples.py`.
Three things on the figure are illustrations and not what the network computes on:
- B: the scene at four resolutions is the input averaged over 2 x 2, 4 x 4 and 8 x 8 pixels; the
  coarser streams of the network hold feature maps, opened by strided convolutions.
- C: the six pathway pictures apply each pathway's operation (5 x 5 mean, local contrast, difference
  of two band groups) to the standardized input bands; the network applies them to the 20-channel
  feature maps of stage 1.
- The fly cards of B and C are pictograms; only the numbers written on a card are data.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from figstyle import (
    AXIS,
    FOAM,
    GREY,
    INK,
    INK2,
    LOVE,
    PAPER,
    canvas,
    card,
    check_fit,
    flow,
    role_key,
    rounded,
    save,
    text_in,
    use_style,
    vector,
)

HERE = Path(__file__).parent
DATA = HERE / "data/fig1_approaches"

RULE, LAYER, SIGN = FOAM, GREY, LOVE  # the roles of colour, the same in all panels
# The sign of a connection has one colour and two forms: inhibition is filled, excitation is outlined. Rose and
# gold are not used here: in the result figures of the paper they stand for the control models.
W = 6.9  # full width of a two-column page, in inches
FLY_W = 1.45  # width of the fly card
NX = FLY_W + 0.15  # left edge of the network zone
TITLE_H, PANEL_GAP = 0.30, 0.22
H_A, H_B, H_C = 2.59, 2.10, 2.72
SMALL, TINY = 7.0, 6.5


# ---------------------------------------------------------------------------------------------- helpers
def label(ax, x, y, s, size=SMALL, color=INK2, **kw):
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def box(ax, xc, yc, w, h, text, hue=LAYER, size=SMALL, bold=True):
    """A layer of the network: a filled box with its name or its number of channels."""
    rounded(ax, xc - w / 2, yc - h / 2, w, h, hue.fill, r=0.04)
    t = ax.text(
        xc,
        yc - 0.004,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=INK,
        zorder=3,
        fontweight="bold" if bold else "normal",
    )
    ax._boxed.append((t, xc - w / 2, w))


def picture(ax, img, x, y, w, h, r=0.035):
    """A raster image with slightly rounded corners; lower left corner at x, y."""
    clip = rounded(ax, x, y, w, h, GREY.fill, r=r)
    im = ax.imshow(
        img, extent=(x, x + w, y, y + h), interpolation="nearest", aspect="auto", zorder=2, cmap="gray", vmin=0, vmax=1
    )
    im.set_clip_path(clip)


def rule_flow(ax, p0, p1, style="-|>", lw=0.9, head=6):
    """An arrow that belongs to the connectome rule (a lateral, feedback or routing connection)."""
    flow(ax, p0, p1, color=RULE.line, lw=lw, head=head, style=style)


def fly_card(ax, top, height):
    card(ax, 0, top - height, FLY_W, height)
    ax.text(0.10, top - 0.17, "Fly connectome", fontsize=8, fontweight="bold", va="center")


def panel_title(ax, y, letter, text):
    ax.text(0, y, f"{letter}) {text}", fontsize=9.5, fontweight="bold", va="top")


def zone_title(ax, top, text):
    ax.text(NX, top - 0.17, text, fontsize=8, fontweight="bold", va="center")


def mini_bars(ax, x, y, rows, scale, pitch=0.19, h=0.115):
    """Share bars of a fly card: [(percent, name, Hue), ...], one per row, value and name after the bar."""
    for i, (pct, name, hue) in enumerate(rows):
        yc = y - i * pitch
        ax.add_patch(Rectangle((x, yc - h / 2), pct * scale, h, facecolor=hue.fill, edgecolor="none", zorder=2))
        label(ax, x + pct * scale + 0.05, yc - 0.004, f"{pct}% {name}", color=hue.line)


def gate_mark(ax, x, y, r=0.047):
    """The sign of a learned gate on a connection: the message is multiplied by a gain."""
    ax.add_patch(Circle((x, y), r, facecolor=PAPER, edgecolor=INK2, linewidth=0.7, zorder=5))
    d = r * 0.45
    for sx in (-1, 1):
        ax.plot([x - d, x + d], [y - sx * d, y + sx * d], color=INK2, linewidth=0.7, solid_capstyle="round", zorder=6)


def sign_rect(ax, x, y, w, h, excite):
    """A bar or swatch for the sign of a connection: filled for inhibition, outlined for excitation."""
    if not excite:
        return ax.add_patch(Rectangle((x, y), w, h, facecolor=SIGN.fill, edgecolor="none", zorder=2))
    lw = 0.8 / 72  # the outline stays inside the box
    return ax.add_patch(
        Rectangle(
            (x + lw / 2, y + lw / 2), w - lw, h - lw, facecolor=PAPER, edgecolor=SIGN.line, linewidth=0.8, zorder=2
        )
    )


def stretch(a, lo=2, hi=98):
    p0, p1 = np.percentile(a, lo), np.percentile(a, hi)
    return np.clip((a - p0) / (p1 - p0 + 1e-9), 0, 1)


def signed(a):
    """A signed map on grey: zero is mid-grey."""
    return np.clip(0.5 + 0.5 * a / np.percentile(np.abs(a), 98), 0, 1)


def local_mean(a, k=5):
    """k x k mean that ignores the padding, as avg_pool2d(..., count_include_pad=False) in the model."""
    p = k // 2
    pad = [(p, p), (p, p)] + [(0, 0)] * (a.ndim - 2)
    ap, cnt = np.pad(a, pad), np.pad(np.ones(a.shape[:2]), p)
    rows, cols = a.shape[:2]
    total = sum(ap[i : i + rows, j : j + cols] for i in range(k) for j in range(k))
    n = sum(cnt[i : i + rows, j : j + cols] for i in range(k) for j in range(k))
    return total / (n[..., None] if a.ndim == 3 else n)


def pooled(img, f):
    """The image averaged over f x f pixels."""
    rows, cols, c = img.shape
    return img.reshape(rows // f, f, cols // f, f, c).mean(axis=(1, 3))


# ------------------------------------------------------------------------------- A: temporal recurrence
def panel_a(ax, top):
    frames = np.load(DATA / "a_frames.npy") / 255.0  # (4, 48, 48, 3)

    fly_card(ax, top, H_A)
    x, scale = 0.10, 0.0080  # inches per percent
    label(ax, x, top - 0.46, "Connections")
    mini_bars(
        ax,
        x,
        top - 0.68,
        [(45, "feedforward", LAYER), (43, "lateral", RULE), (12, "feedback", RULE)],
        scale,
        pitch=0.21,
    )
    label(ax, x, top - 1.62, "Feedback connections")
    for i, (pct, name) in enumerate(((69, "inhibitory"), (31, "excitatory"))):
        yc = top - 1.84 - i * 0.21
        sign_rect(ax, x, yc - 0.0575, pct * scale, 0.115, excite=bool(i))
        label(ax, x + pct * scale + 0.05, yc - 0.004, f"{pct}% {name}", color=SIGN.line)

    zone_title(ax, top, "Gain-shift recurrence (recurrent network)")
    lab_w, pitch, bw, bh = 0.88, 0.72, 0.46, 0.18
    cols = [NX + lab_w + bw / 2 + k * pitch for k in range(4)]
    thumb = 0.50
    y_img = top - 0.40 - thumb
    rows = {name: top - 1.11 - i * 0.29 for i, name in enumerate(("E", "L1", "L2", "D", "G"))}
    y_out = rows["G"] - 0.29
    # the keys are the names of the modules in the code (G: the global readout carry); the boxes carry the words
    # of the manuscript
    shown = {"E": "stem", "L1": "stage 1", "L2": "stage 2", "D": "output", "G": "state"}

    for name, dims, yc in (
        ("4 frames", "48 × 48 pixels", y_img + thumb / 2),
        ("Input stem", "24 channels, 48 × 48", rows["E"]),
        ("Recurrent stage 1", "48 channels, 24 × 24", rows["L1"]),
        ("Recurrent stage 2", "96 channels, 12 × 12", rows["L2"]),
        ("Output stage", "96 channels, 6 × 6", rows["D"]),
        ("Global state", "96 values, gated", rows["G"]),
        ("Prediction", "200 classes", y_out),
    ):
        label(ax, NX, yc + 0.052, name, color=INK)
        label(ax, NX, yc - 0.058, dims, size=TINY - 0.3)

    for k, xc in enumerate(cols):
        label(ax, xc, y_img + thumb + 0.065, f"frame {k + 1}", size=TINY, ha="center")
        picture(ax, frames[k], xc - thumb / 2, y_img, thumb, thumb)
        flow(ax, (xc, y_img - 0.02), (xc, rows["E"] + bh / 2 + 0.015), head=5)
        for name in ("E", "L1", "L2", "D", "G"):
            box(ax, xc, rows[name], bw, bh, shown[name], RULE if name in ("L1", "L2") else LAYER)
        for a, b in (("E", "L1"), ("L1", "L2"), ("L2", "D"), ("D", "G")):
            flow(ax, (xc, rows[a] - bh / 2 - 0.012), (xc, rows[b] + bh / 2 + 0.012), head=5)
        flow(ax, (xc, rows["G"] - bh / 2 - 0.012), (xc, y_out + 0.045), head=5)
        vector(ax, xc - 0.15, y_out, cells=5, cell=0.06, horizontal=True)
        if k:  # from frame 2 on: lateral and feedback, and the global state of the previous frame
            x0, x1 = cols[k - 1] + bw / 2 + 0.02, xc - bw / 2 - 0.02
            flow(ax, (x0, rows["G"]), (x1, rows["G"]), lw=0.9, head=6)
            for name in ("L1", "L2"):
                rule_flow(ax, (x0, rows[name]), (x1, rows[name]))
            rule_flow(ax, (x0, rows["L2"] + bh / 2 - 0.01), (x1, rows["L1"] - bh / 2 + 0.01))

    # tile: what the lateral and feedback signals do
    tx = cols[-1] + bw / 2 + 0.16
    tw = W - tx
    card(ax, tx, top - H_A, tw, H_A)
    ax.text(tx + 0.10, top - 0.17, "Learned modulation", fontsize=8, fontweight="bold", va="center")
    lx = tx + 0.10
    rule_flow(ax, (lx, top - 0.44), (lx + 0.22, top - 0.44))
    label(ax, lx + 0.29, top - 0.444, "lateral: same stage", color=RULE.line)
    rule_flow(ax, (lx, top - 0.68), (lx + 0.22, top - 0.58))
    label(ax, lx + 0.29, top - 0.634, "feedback: stage 2 to 1", color=RULE.line)

    # where the two signals act: inside a core stage, between its two convolutions ("mid" wiring)
    cx, y_m, cw, ch = tx + tw / 2, top - 1.03, 0.46, 0.17
    label(ax, cx, top - 0.86, "inside each recurrent stage", size=TINY, ha="center")
    for side, name in ((-1, "conv 1"), (1, "conv 2")):
        box(ax, cx + side * (0.22 + cw / 2), y_m, cw, ch, name, RULE, size=TINY, bold=False)
    flow(ax, (cx - 0.22 + 0.015, y_m), (cx - 0.065, y_m), head=4.5)
    flow(ax, (cx + 0.065, y_m), (cx + 0.22 - 0.015, y_m), head=4.5)
    ax.add_patch(Circle((cx, y_m), 0.045, facecolor=RULE.line, edgecolor="none", zorder=5))
    y_f = top - 1.31
    rule_flow(ax, (cx, y_f + 0.08), (cx, y_m - 0.06), head=5)
    label(ax, cx, y_f, "response × gain + shift", size=7.5, color=INK, ha="center")

    x_bar = lx + 0.34
    w_half = (tx + tw - 0.10 - x_bar) / 2
    for yc, name, words, ticks in (
        (top - 1.70, "gain", ("suppresses", "amplifies"), ("× 0.14", "× 1", "× 7.4")),
        (top - 2.14, "shift", ("subtracts", "adds"), ("−", "0", "+")),
    ):
        label(ax, lx, yc - 0.004, name, color=INK)
        for i, word in enumerate(words):
            xb = x_bar + i * w_half
            sign_rect(ax, xb + (0.01 if i else 0), yc - 0.075, w_half - 0.01, 0.15, excite=bool(i))
            label(ax, xb + w_half / 2, yc - 0.004, word, size=TINY, color=INK, ha="center", zorder=3)
        for i, tick in enumerate(ticks):
            label(ax, x_bar + i * w_half, yc - 0.15, tick, size=TINY, ha=("left", "center", "right")[i])


# -------------------------------------------------------------------------------- B: spatial resolution
def panel_b(ax, top):
    scene = np.load(DATA / "b_scene.npy") / 255.0  # (128, 256, 3)
    rows_px, cols_px = scene.shape[:2]
    channels = (12, 24, 48, 96)

    fly_card(ax, top, H_B)
    x = 0.10
    label(ax, x, top - 0.40, "many cells with a small field")
    y = top - 0.50
    for n, d, gap in ((8, 0.105, 0.047), (4, 0.23, 0.092), (2, 0.47, 0.20)):
        for i in range(n):
            ax.add_patch(
                Circle((x + d / 2 + i * (d + gap), y - d / 2), d / 2, facecolor=RULE.fill, edgecolor="none", zorder=2)
            )
        y -= d + 0.07
    label(ax, x, y - 0.045, "few cells with a wide field")
    label(ax, x, top - H_B + 0.17, "count against field size: r = −0.36", size=TINY - 0.2)

    zone_title(ax, top, "Gated multi-scale (multi-resolution network)")
    tw, th, pitch = 0.72, 0.36, 0.46
    ys = [top - 0.66 - g * pitch for g in range(4)]
    sx = [NX + 1.70 + 0.48 * j for j in range(4)]
    bw, bh = 0.32, 0.20
    y_head = top - 0.37
    label(ax, NX + tw / 2, y_head, "resolution", size=TINY, ha="center")
    for j, name in enumerate(("stem", "stage 1", "stage 2", "stage 3")):
        label(ax, sx[j], y_head, name, size=TINY, ha="center")
    ux, u_max = sx[-1] + bw / 2 + 0.30, 1.02
    label(ax, ux, y_head, "units (channels × positions)", size=TINY)

    for g, yc in enumerate(ys):
        f = 2**g
        picture(ax, pooled(scene, f), NX, yc - th / 2, tw, th, r=0.03)
        label(ax, NX + tw + 0.06, yc - 0.004, f"{rows_px // f} × {cols_px // f}", size=TINY)
        for j in range(g, 4):
            box(ax, sx[j], yc, bw, bh, str(channels[g]))
            if j > g:
                flow(ax, (sx[j - 1] + bw / 2 + 0.015, yc), (sx[j] - bw / 2 - 0.015, yc), head=5)
            if j > g and g < 3:  # exchange with the next coarser resolution
                y_hi, y_lo = yc - bh / 2 - 0.015, ys[g + 1] + bh / 2 + 0.015
                if g:
                    flow(ax, (sx[j], y_hi), (sx[j], y_lo), head=4.5, style="<|-|>", lw=0.8)
                else:  # the message into full resolution is gated
                    flow(ax, (sx[j] - 0.045, y_hi), (sx[j] - 0.045, y_lo), head=4.5, lw=0.8)
                    flow(ax, (sx[j] + 0.085, y_lo), (sx[j] + 0.085, y_hi), head=4.5, lw=0.8)
                    gate_mark(ax, sx[j] + 0.085, y_lo + 0.085)
        if g:  # this resolution opens from the one above
            flow(
                ax,
                (sx[g - 1] + bw / 2 - 0.02, ys[g - 1] - bh / 2 - 0.015),
                (sx[g] - bw / 2 + 0.015, yc + bh / 2 + 0.015),
                head=5,
            )
        units = channels[g] * (rows_px // f) * (cols_px // f)
        length = u_max * units / (channels[0] * rows_px * cols_px)
        ax.add_patch(Rectangle((ux, yc - 0.07), length, 0.14, facecolor=RULE.fill, edgecolor="none", zorder=2))
        label(ax, ux + length + 0.05, yc - 0.004, f"{units:,}", color=RULE.line)
    flow(ax, (NX + tw + 0.56, ys[0]), (sx[0] - bw / 2 - 0.015, ys[0]), head=5)

    # tile: the learned gate on the message from the 1/2 stream into the full-resolution stream
    gx, gw = NX + 1.24, 1.12
    g_top, g_bot = ys[1] - 0.26, ys[3] - th / 2
    card(ax, gx, g_bot, gw, g_top - g_bot)
    ax.text(gx + 0.09, g_top - 0.14, "Learned gate", fontsize=7.5, fontweight="bold", va="center")
    gate_mark(ax, gx + 0.09 + 0.047, g_top - 0.32)
    label(ax, gx + 0.24, g_top - 0.324, "message × gain", color=INK)
    note = "one gain per pixel"
    assert text_in(ax, note, fontsize=TINY) <= gw - 0.16, "the gate tile is too narrow"
    label(ax, gx + 0.09, g_top - 0.46, note, size=TINY)
    x0, x1, y_line = gx + 0.16, gx + gw - 0.16, g_top - 0.62
    ax.plot([x0, x1], [y_line, y_line], color=AXIS, linewidth=0.8, zorder=2)
    for i, tick in enumerate(("× 0", "× 1", "× 2")):
        xt = x0 + i * (x1 - x0) / 2
        ax.plot([xt, xt], [y_line, y_line - 0.035], color=AXIS, linewidth=0.8, zorder=2)
        label(ax, xt, y_line - 0.105, tick, size=TINY, ha="center")


# ---------------------------------------------------------------------------------- C: spectral routing
def panel_c(ax, top):
    patch = np.load(DATA / "c_patch.npy").astype(float)  # (13, 64, 64), GEO-Bench band order
    stats = json.loads((DATA / "c_stats.json").read_text())
    z = (patch - np.array(stats["mean"])[:, None, None]) / np.array(stats["std"])[:, None, None]
    group = {name: z[idx].mean(axis=0) for name, idx in stats["band_groups"].items()}
    order = stats["band_order"]
    rgb = np.stack([patch[order.index(b)] for b in ("B04", "B03", "B02")], axis=-1)
    rgb = stretch(rgb)
    vis = group["visible"]
    difference = vis - local_mean(vis)
    contrast = difference / (local_mean(np.abs(difference)) + 0.1)

    fly_card(ax, top, H_C)
    ix, iw = 0.12, 0.30
    for i, (kind, lines) in enumerate(
        (
            ("pure", ("peripheral channels", "stay isolated")),
            ("pair", ("pairs are compared", "point by point")),
            ("neck", ("paired signals share", "a narrow switchboard")),
        )
    ):
        yc = top - 0.58 - i * 0.78
        kw = dict(color=RULE.line, linewidth=1.1, solid_capstyle="round", zorder=2)
        if kind == "pure":
            for d in (-0.09, 0, 0.09):
                ax.plot([ix, ix + iw], [yc + d, yc + d], **kw)
        elif kind == "pair":
            for d in (-0.09, 0.09):
                ax.plot([ix, ix + iw * 0.55], [yc + d, yc], **kw)
            ax.plot([ix + iw * 0.55, ix + iw], [yc, yc], **kw)
        else:
            for d in (-0.10, 0, 0.10):
                ax.plot(
                    [ix, ix + iw * 0.4, ix + iw * 0.6, ix + iw], [yc + d, yc + d * 0.12, yc + d * 0.12, yc + d], **kw
                )
        for n, s in enumerate(lines):
            label(ax, ix + iw + 0.09, yc + 0.055 - n * 0.115, s, size=TINY + 0.2, color=INK)

    zone_title(ax, top, "Spectral switchboard (six-pathway network)")
    th, pitch = 0.27, 0.32
    y0 = top - 0.76
    yp = [y0, y0 - pitch, y0 - 2 * pitch]
    yp += [yp[2] - 0.50, yp[2] - 0.50 - pitch, yp[2] - 0.50 - 2 * pitch]
    yg = {"visible": (yp[0] + yp[1]) / 2, "coastal_atmos": yp[2], "red_edge": yp[3], "nir": yp[4], "swir": yp[5]}
    names = {
        "visible": "visible",
        "coastal_atmos": "coastal / atmospheric",
        "red_edge": "red edge",
        "nir": "near infrared",
        "swir": "short-wave infrared",
    }
    x_gt = NX + 1.00  # group pictures
    x_s1 = x_gt + th + 0.10 + 0.14  # centre of the stage 1 boxes
    x_pt = x_s1 + 0.14 + 0.42  # pathway pictures
    x_pl = x_pt + th + 0.06  # pathway labels
    x_s2 = x_pl + 0.97 + 0.13
    x_s3 = x_s2 + 0.42
    x_cl = x_s3 + 0.13 + 0.36  # left edge of the classifier
    bw, bh = 0.26, 0.18

    y_head = top - 0.40
    label(ax, NX, y_head, "13 bands in 5 groups", size=TINY)
    for xc, name, res in ((x_s1, "stage 1", "64 × 64"), (x_s2, "stage 2", "32 × 32"), (x_s3, "stage 3", "16 × 16")):
        label(ax, xc, y_head + 0.05, name, size=TINY, ha="center")
        label(ax, xc, y_head - 0.06, res, size=TINY - 0.3, ha="center")

    for key, yc in yg.items():
        n_bands = len(stats["band_groups"][key])
        label(ax, NX, yc + 0.052, names[key], size=TINY + 0.2, color=INK)
        label(ax, NX, yc - 0.058, f"{n_bands} bands", size=TINY - 0.3)
        picture(ax, rgb if key == "visible" else stretch(group[key]), x_gt, yc - th / 2, th, th, r=0.03)
        flow(ax, (x_gt + th + 0.015, yc), (x_s1 - bw / 2 - 0.015, yc), head=4.5)
        box(ax, x_s1, yc, bw, bh, "20")

    pathways = (
        ("visible", "low-pass", local_mean(rgb), ("visible",)),
        ("visible", "local contrast", signed(contrast), ("visible",)),
        ("coastal /", "atmospheric", stretch(group["coastal_atmos"]), ("coastal_atmos",)),
        ("red edge −", "near infrared", signed(group["red_edge"] - group["nir"]), ("red_edge", "nir")),
        ("red edge −", "short-wave infrared", signed(group["red_edge"] - group["swir"]), ("red_edge", "swir")),
        ("near infrared −", "short-wave infrared", signed(group["nir"] - group["swir"]), ("nir", "swir")),
    )
    for (line1, line2, img, sources), yc in zip(pathways, yp):
        for s in sources:
            rule_flow(ax, (x_s1 + bw / 2 + 0.015, yg[s]), (x_pt - 0.02, yc), lw=0.8, head=5)
        picture(ax, img, x_pt, yc - th / 2, th, th, r=0.03)
        label(ax, x_pl, yc + 0.052, line1, size=TINY, color=INK)
        label(ax, x_pl, yc - 0.058, line2, size=TINY, color=INK)
        flow(ax, (x_s2 - bw / 2 - 0.10, yc), (x_s2 - bw / 2 - 0.015, yc), head=4.5)
        box(ax, x_s2, yc, bw, bh, "40")
        flow(ax, (x_s2 + bw / 2 + 0.015, yc), (x_s3 - bw / 2 - 0.015, yc), head=4.5)
        box(ax, x_s3, yc, bw, bh, "80")
        flow(ax, (x_s3 + bw / 2 + 0.015, yc), (x_cl - 0.015, yc), head=4.5)

    for text, yc in (("three isolated pathways", yp[0] + 0.235), ("three paired pathways", yp[3] + 0.235)):
        label(ax, x_pt, yc, text, size=TINY + 0.2, color=RULE.line, fontweight="bold")

    # the switchboard: one 4-channel message shared by the three mixed pathways
    name = "4-channel switchboard"
    cw = text_in(ax, name, fontsize=TINY + 0.2, fontweight="bold") + 0.14
    cy = yp[3] + 0.235
    cx = min(x_s3 - cw / 2, x_cl - 0.06 - cw)
    rounded(ax, cx, cy - 0.085, cw, 0.17, RULE.fill, r=0.04)
    ax.text(
        cx + cw / 2,
        cy - 0.004,
        name,
        ha="center",
        va="center",
        fontsize=TINY + 0.2,
        fontweight="bold",
        color=INK,
        zorder=3,
    )
    rule_flow(ax, (x_s3, cy - 0.085 - 0.012), (x_s3, yp[3] + bh / 2 + 0.012), style="<|-|>", head=4.5, lw=0.8)
    for a, b in ((3, 4), (4, 5)):
        rule_flow(ax, (x_s3, yp[a] - bh / 2 - 0.012), (x_s3, yp[b] + bh / 2 + 0.012), style="<|-|>", head=4.5, lw=0.8)

    rounded(ax, x_cl, yp[5] - bh / 2, 0.13, yp[0] - yp[5] + bh, LAYER.fill, r=0.04)
    yc = (yp[0] + yp[5]) / 2
    for n, s in enumerate(("linear", "classifier,", "10 classes")):
        label(ax, x_cl + 0.18, yc + 0.11 - n * 0.11, s, size=TINY)
    assert x_cl + 0.18 + text_in(ax, "10 classes", fontsize=TINY) <= W, "panel C exceeds the width"


# ------------------------------------------------------------------------------------------------- build
def build():
    use_style(**{"pdf.fonttype": 42})
    plt.rcParams["savefig.bbox"] = None
    H = 3 * TITLE_H + H_A + H_B + H_C + 2 * PANEL_GAP + 0.02
    fig, ax = canvas(W, H)
    y = H
    for letter, text, height, draw in (
        ("A", "Temporal recurrence", H_A, panel_a),
        ("B", "Spatial resolution", H_B, panel_b),
        ("C", "Spectral routing", H_C, panel_c),
    ):
        panel_title(ax, y - 0.04, letter, text)
        draw(ax, y - TITLE_H)
        y -= TITLE_H + height + PANEL_GAP
    y_key, x_key, sw = H - 0.115, W - 0.02, 0.11  # the key: two roles, then the two forms of the sign
    for word, excite in (("excitation", True), ("inhibition", False)):
        x_key -= text_in(ax, word, fontsize=8)
        ax.text(x_key, y_key, word, fontsize=8, color=INK2, va="center")
        x_key -= sw + 0.05
        sign_rect(ax, x_key, y_key - sw / 2, sw, sw, excite)
        x_key -= 0.16
    role_key(ax, [("connectome rule", RULE), ("standard layer", LAYER)], x_key, y_key)
    check_fit(ax, margin=0.02)
    save(fig, HERE, "fig1_approaches", formats=("png", "svg", "pdf"))


if __name__ == "__main__":
    build()
