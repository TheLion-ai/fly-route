"""Weight graphs of the trained networks (SPEC.md section 11.1).

`build_weight_graph(model, input_groups, signed=False, ...)` turns a model into a sparse
channel graph ``W[source, target]`` (row = source, as in `flow.py`) with node metadata as
numpy arrays. One builder per model type (PlainNet, PrincipleA, MultiRes, BandTowers,
LateFusion) mirrors that type's forward pass; every Conv2d, Linear and BatchNorm2d of the
model must be used exactly once, which catches a builder falling out of step with its
model.

Nodes
-----
- One node per input band, tagged with its input group (``kind == "input"``).
- One node per output channel of every convolution or linear layer, with two exceptions
  where the layer's output only feeds a sum: the last convolution of a ConvBlock body, an
  Exchange path's last convolution, and Principle A's feedforward block, whose edges go
  straight into the node of the sum they feed (the block output, the exchange output, the
  recurrent state). So a ConvBlock gives a hidden node set and an output node set, and
  the residual identity is an edge from block input channel c to block output channel c.
- Principle A has one state node set per stage, shared by all timesteps: a static graph
  with cycles, each module once, lateral and feedback blocks included, no unrolling.

Edges
-----
- Convolution with kernel (O, I, kh, kw): edge i -> o of weight sum |k| over the kernel,
  within groups for grouped convolutions. Linear: |w|. Biases are ignored.
- BatchNorm is folded into the incoming edges of the channels it normalizes: every
  incoming edge of channel o is scaled by |gamma_o| / sqrt(var_o + eps) (``fold_bn``). For
  Principle A's per-timestep state BatchNorms the factor is the mean over timesteps; it
  scales every input of the state alike, so it cancels under input normalization. The
  BatchNorms inside Principle A's blocks share gamma and keep a variance per timestep; their
  factor is the mean over timesteps too.
- Parameter-free connections of an existing node into a sum weigh `identity_weight` per
  channel: residual identity shortcuts, an Exchange's own-group path, Principle A's gate
  pass-throughs (lateral and feedback block output channel c to state channel c; also
  for A-free, whose plain sums are treated as + gates so all A arms share one topology),
  and Principle C's bottleneck accumulation (z <- z + projections).
- Slicing, concatenation, pooling and bilinear resampling keep channel identity and add no
  node: the next weighted layer's edges come from the original nodes. Activations are
  ignored.
- ``signed=True`` stores sign(sum k) times the magnitude. The sign is that of the
  BatchNorm-folded kernel sum, sign(gamma) * sign(sum k); gate pass-throughs carry the
  gate's sign (additive +, subtractive and divisive -); identities are +.

Seeds and calibration
---------------------
`seeds` marks layer 0 for the flow model: the input nodes and the stem (the layers that
read the input; for MultiRes also the stride-2 convolutions that open the lower groups).
`calibration` marks the channels of the first post-stem block (hidden and output nodes;
for multi-tower models the first block of every tower): SPEC section 20 item 13 sets the
mean layer of these to 1.0.

Block-level graph
-----------------
`block_level(G)` keeps only the channels between blocks (`between`): input bands, stems,
ConvBlock outputs (for Principle A the states h_s, where the FF, lateral and feedback
blocks write), Exchange outputs, the C bottleneck, the head. Block-internal nodes (ConvBlock
hidden channels, Exchange stride-2 intermediates, Principle A's lateral and feedback block
outputs) are eliminated: each edge u -> v between kept nodes weighs the sum over paths
through internal nodes of the product of edge weights, residual identity and gate
pass-through included. So lateral block s gives edges h_s -> h_s and feedback block s
edges from the fb slice of h_{s+1} to h_s. The FF/lateral/feedback share and the
inhibitory fractions are measured on this graph (decided 4 Nov).
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from flyprior.models.backbone import PlainNet, Pyramid
from flyprior.models.blocks import ConvBlock
from flyprior.models.gates import ADD, SignGate
from flyprior.models.principle_a import PrincipleA
from flyprior.models.principle_b import Exchange, MultiRes
from flyprior.models.principle_c import GROUP_NAMES, BandTowers, LateFusion

META = ("module", "block", "channel", "depth", "stage", "group", "kind", "between")


@dataclass(frozen=True)
class WeightGraph:
    W: sp.csr_matrix  # W[source, target]; magnitudes, or signed weights if `signed`
    signed: bool
    module: np.ndarray  # node set name (model module path, "input", "state.s", ...)
    block: np.ndarray  # enclosing block (ConvBlock, exchange, head, ...)
    channel: np.ndarray  # channel index within the node set
    depth: np.ndarray  # longest feedforward path from the input, in node sets
    stage: np.ndarray  # 0 input and stem, 1..3 stages, 4 head
    group: np.ndarray  # input group, resolution group (B), tower (C), else ""
    kind: np.ndarray  # input, stem, head; A: ff, lat, fb, state; C: bottleneck; else ""
    between: np.ndarray  # bool, node lies between blocks (kept by `block_level`)
    seeds: np.ndarray  # bool, layer-0 nodes of the flow model
    calibration: np.ndarray  # bool, first post-stem block

    @property
    def n_nodes(self) -> int:
        return self.W.shape[0]

    @property
    def input_nodes(self) -> np.ndarray:
        return np.flatnonzero(self.kind == "input")


@dataclass(frozen=True)
class Pending:
    """Incoming edges of `n` channels whose nodes do not exist yet (dst = channel index)."""

    src: np.ndarray
    dst: np.ndarray
    w: np.ndarray
    sign: np.ndarray
    n: int


def _cat(*parts: Pending) -> Pending:
    n = {p.n for p in parts}
    if len(n) != 1:
        raise ValueError(f"summing tensors with different channel counts {sorted(n)}")
    return Pending(
        np.concatenate([p.src for p in parts]),
        np.concatenate([p.dst for p in parts]),
        np.concatenate([p.w for p in parts]),
        np.concatenate([p.sign for p in parts]),
        n.pop(),
    )


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to("cpu", torch.float64).numpy()


class _Builder:
    def __init__(self, identity_weight: float, fold_bn: bool):
        self.identity_weight = identity_weight
        self.fold_bn = fold_bn
        self.meta = {k: [] for k in META}
        self.n = 0
        self.edges: list[Pending] = []  # src and dst are node ids here
        self.used: Counter = Counter()

    def alloc(self, n: int, *, module, depth, block=None, stage=0, group="", kind="", between=True):
        ids = np.arange(self.n, self.n + n)
        self.n += n
        values = {
            "module": module,
            "block": block or module,
            "depth": depth,
            "stage": stage,
            "group": group,
            "kind": kind,
            "between": between,
        }
        for k, v in values.items():
            self.meta[k].extend([v] * n)
        self.meta["channel"].extend(range(n))
        return ids

    def connect(self, p: Pending, ids: np.ndarray) -> None:
        if p.n != ids.size:
            raise ValueError(f"{p.n} channels into {ids.size} nodes")
        self.edges.append(Pending(p.src, ids[p.dst], p.w, p.sign, p.n))

    def emit(self, p: Pending, **meta) -> np.ndarray:
        depth = 1 + max((self.meta["depth"][i] for i in np.unique(p.src)), default=-1)
        ids = self.alloc(p.n, depth=depth, **meta)
        self.connect(p, ids)
        return ids

    def _bn_factor(self, bns) -> tuple[np.ndarray, np.ndarray]:
        bns = bns if isinstance(bns, list | tuple) else [bns]
        for bn in bns:
            self.used[id(bn)] += 1
        g = np.concatenate(  # one row per timestep of a per-timestep BatchNorm
            [
                np.atleast_2d(
                    (_np(bn.weight) if bn.weight is not None else 1.0)
                    / np.sqrt(_np(bn.running_var) + bn.eps)
                )
                for bn in bns
            ]
        )
        if not self.fold_bn:
            return np.ones(g.shape[1]), np.ones(g.shape[1], dtype=np.int8)
        return np.abs(g).mean(axis=0), np.where(g.mean(axis=0) < 0, -1, 1).astype(np.int8)

    def conv(self, x: np.ndarray, conv: nn.Conv2d | nn.Linear, bn=None) -> Pending:
        """Edges of a convolution (or linear layer) reading nodes x, BatchNorm folded."""
        self.used[id(conv)] += 1
        K = _np(conv.weight)
        if K.ndim == 4:
            mag, tot = np.abs(K).sum(axis=(2, 3)), K.sum(axis=(2, 3))
            groups = conv.groups
        else:
            mag, tot, groups = np.abs(K), K, 1
        out, in_per = mag.shape
        if in_per * groups != x.size:
            raise ValueError(
                f"{type(conv).__name__} reads {in_per * groups} channels, got {x.size}"
            )
        out_per = out // groups
        dst = np.repeat(np.arange(out), in_per)
        src = x[(dst // out_per) * in_per + np.tile(np.arange(in_per), out)]
        w, sign = mag.ravel(), np.where(tot.ravel() < 0, -1, 1).astype(np.int8)
        if bn is not None:
            f, s = self._bn_factor(bn)
            w, sign = w * f[dst], sign * s[dst]
        return Pending(src, dst, w, sign, out)

    def bn(self, p: Pending, bns) -> Pending:
        """Fold BatchNorm(s) applied after a sum into the sum's incoming edges."""
        f, s = self._bn_factor(bns)
        return Pending(p.src, p.dst, p.w * f[p.dst], p.sign * s[p.dst], p.n)

    def identity(self, x: np.ndarray, sign: np.ndarray | None = None) -> Pending:
        n = x.size
        sign = np.ones(n, dtype=np.int8) if sign is None else np.asarray(sign, dtype=np.int8)
        return Pending(x, np.arange(n), np.full(n, self.identity_weight), sign, n)

    def graph(self, signed: bool, seeds, calibration) -> WeightGraph:
        src = np.concatenate([e.src for e in self.edges])
        dst = np.concatenate([e.dst for e in self.edges])
        w = np.concatenate([e.w for e in self.edges])
        if signed:
            w = w * np.concatenate([e.sign for e in self.edges])
        W = sp.csr_matrix((w, (src, dst)), shape=(self.n, self.n))  # sums parallel edges
        W.eliminate_zeros()
        mask = np.zeros(self.n, dtype=bool)
        cal = mask.copy()
        mask[np.concatenate([np.asarray(s, dtype=np.int64) for s in seeds])] = True
        cal[np.asarray(calibration, dtype=np.int64)] = True
        arrays = {k: np.asarray(v) for k, v in self.meta.items()}
        return WeightGraph(W=W, signed=signed, seeds=mask, calibration=cal, **arrays)


def _conv_block(b: _Builder, blk: ConvBlock, x: np.ndarray, name: str, **meta) -> Pending:
    """Hidden nodes of a ConvBlock emitted; returns its output (last conv + shortcut)."""
    h = x
    layers = list(blk.body)
    inner = {**meta, "between": False}
    for i, layer in enumerate(layers[:-1]):
        h = b.emit(b.conv(h, layer[0], layer[1]), module=f"{name}.body.{i}", block=name, **inner)
    last = b.conv(h, layers[-1][0], layers[-1][1])
    short = b.identity(x) if isinstance(blk.shortcut, nn.Identity) else b.conv(x, blk.shortcut)
    return _cat(last, short)


def _block(b: _Builder, blk: ConvBlock, x: np.ndarray, name: str, **meta) -> np.ndarray:
    return b.emit(_conv_block(b, blk, x, name, **meta), module=name, **meta)


def _pyramid(b: _Builder, pyr: Pyramid, x: np.ndarray, prefix: str, group: str = ""):
    """Stem plus its stages; returns (output nodes, stem nodes, first-block nodes)."""
    stem = b.emit(
        b.conv(x, pyr.stem[0], pyr.stem[1]), module=f"{prefix}stem", group=group, kind="stem"
    )
    h, calib = stem, None
    for i, st in enumerate(pyr.stages):
        for j, blk in enumerate(st):
            start = b.n
            h = _block(b, blk, h, f"{prefix}stages.{i}.{j}", stage=i + 1, group=group)
            if calib is None:
                calib = np.arange(start, b.n)
    return h, stem, calib


def _plain(b: _Builder, m: PlainNet, x: np.ndarray):
    out, stem, calib = _pyramid(b, m.body, x, "body.")
    head_stage = len(m.body.stages) + 1
    b.emit(b.conv(out, m.head.fc), module="head.fc", block="head", stage=head_stage, kind="head")
    return [x, stem], calib


def _gate_sign(gate: SignGate | None, n: int) -> np.ndarray:
    if gate is None:
        return np.ones(n, dtype=np.int8)
    return np.where(gate.kinds.cpu().numpy() == ADD, 1, -1).astype(np.int8)


def _principle_a(b: _Builder, m: PrincipleA, x: np.ndarray):
    stem = b.emit(b.conv(x, m.stem[0], m.stem[1]), module="stem", kind="stem")
    w, fb = m.widths, m.fb_ch
    state, into, calib = [], [], None
    for s in range(3):
        src = stem if s == 0 else state[s - 1]
        if s > 0 and fb[s - 1]:
            src = src[: src.size - fb[s - 1]]
        start = b.n
        p = _conv_block(b, m.ff[s], src, f"ff.{s}", stage=s + 1, kind="ff")
        depth = 1 + max(b.meta["depth"][i] for i in np.unique(p.src))
        state.append(b.alloc(w[s], module=f"state.{s}", depth=depth, stage=s + 1, kind="state"))
        into.append([p])
        if calib is None:
            calib = np.concatenate([np.arange(start, b.n - w[s]), state[0]])
    # Lateral and feedback block outputs are inside the block's path into the state.
    for s in range(3):
        out = _block(b, m.lat[s], state[s], f"lat.{s}", stage=s + 1, kind="lat", between=False)
        gate = m.lat_gate[s] if m.lat_gate is not None else None
        into[s].append(b.identity(out, _gate_sign(gate, out.size)))
    for s in range(2):
        above = state[s + 1]
        if fb[s + 1]:
            above = above[above.size - fb[s + 1] :]
        out = _block(b, m.fb[s], above, f"fb.{s}", stage=s + 1, kind="fb", between=False)
        gate = m.fb_gate[s] if m.fb_gate is not None else None
        into[s].append(b.identity(out, _gate_sign(gate, out.size)))
    for s in range(3):
        b.connect(b.bn(_cat(*into[s]), list(m.bn[s])), state[s])
    b.emit(b.conv(state[2], m.head.fc), module="head.fc", block="head", stage=4, kind="head")
    return [x, stem], calib


def _exchange(b: _Builder, ex: Exchange, xs: list[np.ndarray], name: str, stage: int):
    out = []
    for j, row in enumerate(ex.paths):
        parts = [b.identity(xs[j])]
        for i, path in enumerate(row):
            if i > j:  # 1x1 projection + BatchNorm, then upsampled (no node)
                parts.append(b.conv(xs[i], path[0], path[1]))
            elif i < j:  # chain of stride-2 conv_bn
                h = xs[i]
                for k, step in enumerate(list(path)[:-1]):
                    h = b.emit(
                        b.conv(h, step[0], step[1]),
                        module=f"{name}.paths.{j}.{i}.{k}",
                        block=name,
                        stage=stage,
                        group=str(j),
                        between=False,
                    )
                parts.append(b.conv(h, path[-1][0], path[-1][1]))
        out.append(
            b.emit(_cat(*parts), module=f"{name}.out.{j}", block=name, stage=stage, group=str(j))
        )
    return out


def _multires(b: _Builder, m: MultiRes, x: np.ndarray):
    xs = [b.emit(b.conv(x, m.stem[0], m.stem[1]), module="stem", group="0", kind="stem")]
    for g, d in enumerate(m.down, 1):
        xs.append(
            b.emit(b.conv(xs[-1], d[0], d[1]), module=f"down.{g - 1}", group=str(g), kind="stem")
        )
    seeds = [x, *xs]
    calib = []
    for si, reps in enumerate(m.stages):
        for ri, (blocks, ex) in enumerate(reps):
            outs = []
            for g, blk in enumerate(blocks):
                start = b.n
                outs.append(
                    _block(b, blk, xs[g], f"stages.{si}.{ri}.0.{g}", stage=si + 1, group=str(g))
                )
                if si == ri == 0:
                    calib.append(np.arange(start, b.n))
            xs = _exchange(b, ex, outs, f"stages.{si}.{ri}.1", si + 1)
    xs = _exchange(b, m.final, xs, "final", 4)
    b.emit(b.conv(np.concatenate(xs), m.fc), module="fc", block="head", stage=4, kind="head")
    return seeds, np.concatenate(calib)


def _band_towers(b: _Builder, m: BandTowers, x: np.ndarray):
    seeds, calib, s1 = [x], [], []
    for g, (tower, idx) in enumerate(zip(m.stage1, m.band_idx, strict=True)):
        name = GROUP_NAMES[g]
        stem = b.emit(
            b.conv(x[np.asarray(idx)], tower[0][0], tower[0][1]),
            module=f"stage1.{g}.0",
            group=name,
            kind="stem",
        )
        seeds.append(stem)
        h = stem
        for j, blk in enumerate(tower[1]):
            start = b.n
            h = _block(b, blk, h, f"stage1.{g}.1.{j}", stage=1, group=name)
            if j == 0:
                calib.append(np.arange(start, b.n))
        s1.append(h)
    rows = ["+".join(GROUP_NAMES[j] for j in r) for r in m.rows]
    h = []
    for r, (st, row) in enumerate(zip(m.stage2, m.rows, strict=True)):
        t = np.concatenate([s1[j] for j in row])
        for j, blk in enumerate(st):
            t = _block(b, blk, t, f"stage2.{r}.{j}", stage=2, group=rows[r])
        h.append(t)
    h = [
        _block(b, t, y, f"transition.{r}", stage=3, group=rows[r])
        for r, (t, y) in enumerate(zip(m.transition, h, strict=True))
    ]
    z = None
    for bi, (blocks, projs) in enumerate(zip(m.stage3, m.proj, strict=True)):
        parts = [b.conv(t, p) for p, t, mixed in zip(projs, h, m.mixed, strict=True) if mixed]
        if z is not None:
            parts.append(b.identity(z))
        z = b.emit(
            _cat(*parts), module=f"bottleneck.{bi}", stage=3, group="bottleneck", kind="bottleneck"
        )
        h = [
            _block(
                b,
                blk,
                np.concatenate([t, z]) if mixed else t,
                f"stage3.{bi}.{r}",
                stage=3,
                group=rows[r],
            )
            for r, (blk, t, mixed) in enumerate(zip(blocks, h, m.mixed, strict=True))
        ]
    b.emit(b.conv(np.concatenate(h), m.fc), module="fc", block="head", stage=4, kind="head")
    return seeds, np.concatenate(calib)


def _late_fusion(b: _Builder, m: LateFusion, x: np.ndarray):
    seeds, calib, feats = [x], [], []
    for g, (tower, idx) in enumerate(zip(m.towers, m.band_idx, strict=True)):
        out, stem, first = _pyramid(b, tower, x[np.asarray(idx)], f"towers.{g}.", GROUP_NAMES[g])
        seeds.append(stem)
        calib.append(first)
        feats.append(out)
    b.emit(b.conv(np.concatenate(feats), m.fc), module="fc", block="head", stage=4, kind="head")
    return seeds, np.concatenate(calib)


BUILDERS = {
    PlainNet: _plain,
    PrincipleA: _principle_a,
    MultiRes: _multires,
    BandTowers: _band_towers,
    LateFusion: _late_fusion,
}


def input_labels(input_groups: dict[str, list[int]]) -> np.ndarray:
    """Group label of every input band from {group: band indices}; each band exactly once."""
    bands = sorted(i for idx in input_groups.values() for i in idx)
    if bands != list(range(len(bands))):
        raise ValueError(f"input groups must cover bands 0..n-1 once each, got {bands}")
    labels = np.empty(len(bands), dtype=object)
    for name, idx in input_groups.items():
        labels[list(idx)] = name
    return labels.astype(str)


@torch.no_grad()
def build_weight_graph(
    model: nn.Module,
    input_groups: dict[str, list[int]],
    signed: bool = False,
    identity_weight: float = 1.0,
    fold_bn: bool = True,
) -> WeightGraph:
    """Channel graph of `model` (conventions in the module docstring).

    `input_groups` maps a group name to its band indices, e.g. ``{"rgb": [0, 1, 2]}`` or
    the EuroSAT groups of ``cfg.eurosat["groups"]``. Pass the frozen settings
    ``cfg.connectome.identity_edge_weight`` and ``fold_batchnorm``.
    """
    builder = BUILDERS.get(type(model))
    if builder is None:
        raise TypeError(f"no weight-graph builder for {type(model).__name__}")
    labels = input_labels(input_groups)
    b = _Builder(identity_weight, fold_bn)
    x = np.concatenate([b.alloc(1, module="input", depth=0, group=g, kind="input") for g in labels])
    seeds, calib = builder(b, model, x)
    layers = [m for m in model.modules() if isinstance(m, nn.Conv2d | nn.Linear | nn.BatchNorm2d)]
    missing = [type(m).__name__ for m in layers if b.used[id(m)] != 1]
    if missing or sum(b.used.values()) != len(layers):
        raise RuntimeError(f"builder for {type(model).__name__} out of step with the model")
    return b.graph(signed, seeds, calib)


def _eliminate(W: sp.spmatrix, keep: np.ndarray, drop: np.ndarray) -> sp.csr_matrix:
    """Edges between kept nodes, summed over all paths through dropped (acyclic) nodes."""
    W = sp.csr_matrix(W)
    out = W[keep][:, keep]
    X, Y, Z = W[keep][:, drop], W[drop][:, keep], W[drop][:, drop]
    for _ in range(drop.size + 1):
        if X.nnz == 0:
            return out.tocsr()
        out = out + X @ Y
        X = X @ Z
    raise ValueError("block-internal nodes form a cycle")


def block_level(G: WeightGraph, signs_from: WeightGraph | None = None) -> WeightGraph:
    """The block-level graph of an unsigned per-channel graph (module docstring).

    With `signs_from`, the signed per-channel graph of the same model, the result is
    signed: every edge keeps the unsigned path-sum magnitude and takes the sign of the
    summed signed path weight (gate signs included).
    """
    if G.signed:
        raise ValueError("pass the unsigned graph; signs come from `signs_from`")
    keep, drop = np.flatnonzero(G.between), np.flatnonzero(~G.between)
    W = _eliminate(G.W, keep, drop)
    if signs_from is not None:
        coo = W.tocoo()
        s = np.asarray(_eliminate(signs_from.W, keep, drop)[coo.row, coo.col]).ravel()
        W = sp.csr_matrix((np.where(s < 0, -coo.data, coo.data), (coo.row, coo.col)), shape=W.shape)
    W.eliminate_zeros()
    return WeightGraph(
        W=W,
        signed=signs_from is not None,
        seeds=G.seeds[keep],
        calibration=G.calibration[keep],
        **{k: getattr(G, k)[keep] for k in META},
    )
