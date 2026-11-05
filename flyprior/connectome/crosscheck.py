"""Cross-check of the flow pipeline on the Hoeller connectome (SPEC.md section 11.6).

Runs `flow.py` on the male-cns v1.0 neuron-level connectome with Hoeller's settings and
compares against what they published: the per-cell-type layers of the 697 right
optic-lobe instances (visualpathways ``results/tables/TableS1_VPN_in_out_summary.csv``,
column ``layer``) and the 45/43/12 feedforward/lateral/feedback share (Fig. 2d). The
thresholds below are the pre-registered ones and are not to be changed (CLAUDE.md
rule 7).

The matrix
----------
Hoeller's matrix is built by visualpathways ``src/setup_data/malecns.py`` from neuPrint
(male-cns:v1.0), which needs an access token, into a git-ignored cache; the repository
ships no matrix. We rebuild it from the public male-cns v1.0 flat-connectome files (see
``scripts/fetch_hoeller.py``), step for step:

1. Neuron-to-neuron weights between bodies that have a ``type`` (their
   ``fetch_adjacencies(NC(type=NotNull), NC(type=NotNull))``), from
   ``connectome-weights``.
2. Synapses in the lamina, ROIs ``LA(R)`` and ``LA(L)``, removed. neuPrint assigns a
   connection's per-ROI count by the location of the postsynaptic site, so we subtract
   the ``syn-partners`` rows whose ``primary_post`` is a lamina ROI.
3. R7/R8 fill-in edges from visualpathways ``params/`` merged in, with their synthetic
   body IDs and their R7/R8 relabelling (``_remint_r78_bodyids``, ``merge_r78_fill``,
   ``override_r78_metadata``).
4. Instance names rewritten as ``cell_type + "_" + side`` with ``(...)`` and
   ``_indeterminate`` stripped (``finalize_meta``); sign from the consensus
   neurotransmitter.
5. ``prop`` is the raw synapse count, ``inprop`` the count over the target's total.

Their flow then runs on the whole matrix with all neurons of eight right-side visual
input instances as seeds, theta = 0.1 and 20 steps; a cell type's layer is the median over
its neurons. The share sums raw synapse counts over edges whose source neuron belongs to
a right optic-lobe instance (``get_ol_connectivity``), classified by the difference of
type-level layers with margin 0.5.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.ipc as ipc
import scipy.sparse as sp
from loguru import logger
from scipy.stats import pearsonr, spearmanr

from flyprior.connectome.flow import (
    FB,
    FF,
    LAT,
    MARGIN,
    N_STEPS,
    class_shares,
    edge_classes,
    flow_layers,
    group_median,
    inprop,
)
from flyprior.connectome.fly_reference import FLY

SPEARMAN_MIN = 0.95
SHARE_TOL = 0.02
THETA = FLY["t4_saturation_fraction"]

SEED_INSTANCES = ("L1_R", "L2_R", "L3_R", "R7_R", "R8_R", "R7d_R", "R8d_R", "HBeyelet_R")
LAMINA_ROIS = ("LA(R)", "LA(L)")
NT_SIGN = {"acetylcholine": 1, "glutamate": -1, "gaba": -1}  # every other NT: 0

MALECNS = "malecns_v1.0"
ANNOTATIONS = f"{MALECNS}/body-annotations-male-cns-v1.0-minconf-0.5.feather"
NEUROTRANSMITTERS = f"{MALECNS}/body-neurotransmitters-male-cns-v1.0.feather"
WEIGHTS = f"{MALECNS}/connectome-weights-male-cns-v1.0-minconf-0.5.feather"
PARTNERS = f"{MALECNS}/syn-partners-male-cns-v1.0-minconf-0.5-significant-only.feather"
PUBLISHED = "visualpathways/results/tables/TableS1_VPN_in_out_summary.csv"
FILL = {
    "R": "visualpathways/params/edge_list_OLR_filled_in_082925_v1.csv.gz",
    "L": "visualpathways/params/edge_list_OLL_filled_in_082925_v1.csv.gz",
}
INPUTS = (ANNOTATIONS, NEUROTRANSMITTERS, WEIGHTS, PARTNERS, FILL["R"], FILL["L"])
BUILD_VERSION = 1  # bump when the matrix build changes, to invalidate the cache


@dataclass(frozen=True)
class Connectome:
    prop: sp.csr_matrix  # raw synapse counts, prop[pre, post]
    meta: pd.DataFrame  # one row per node: idx, bodyId, cell_type, instance, nt, sign


def _member(sorted_ids: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Whether each x occurs in sorted_ids."""
    pos = np.minimum(np.searchsorted(sorted_ids, x), sorted_ids.size - 1)
    return sorted_ids[pos] == x


def _batches(path: Path, columns: list[str]):
    reader = ipc.open_file(pa.memory_map(str(path)))
    for i in range(reader.num_record_batches):
        batch = reader.get_batch(i)
        yield {c: batch.column(c) for c in columns}


def _typed_matrix(
    path: Path, ids: np.ndarray, typed: np.ndarray, value: str | None
) -> sp.csr_matrix:
    """Sum of `value` (or a count of rows) per typed body pair, indexed by position in ids.

    With value=None, counts the rows whose postsynaptic site is in a lamina ROI.
    """
    n = ids.size
    rows, cols, vals = [], [], []
    columns = ["body_pre", "body_post", value or "primary_post"]
    for b in _batches(path, columns):
        pre, post = b["body_pre"].to_numpy(), b["body_post"].to_numpy()
        if value is None:
            roi = b["primary_post"]
            codes = [k for k, s in enumerate(roi.dictionary.to_pylist()) if s in LAMINA_ROIS]
            sel = np.isin(roi.indices.to_numpy(zero_copy_only=False), codes)
            pre, post, v = pre[sel], post[sel], np.ones(sel.sum(), dtype=np.int32)
        else:
            v = b[value].to_numpy()
        ok = _member(typed, pre) & _member(typed, post)
        rows.append(np.searchsorted(ids, pre[ok]).astype(np.int32))
        cols.append(np.searchsorted(ids, post[ok]).astype(np.int32))
        vals.append(v[ok].astype(np.int32))
    m = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    return m.tocsr()  # sums duplicate pairs


def _remint_r78(df: pd.DataFrame, side: str) -> pd.DataFrame:
    """visualpathways `_remint_r78_bodyids`: synthetic 10-digit IDs for filled-in R7/R8."""
    df = df.copy()
    for inout in ("pre", "post"):
        col = df[f"bodyId_{inout}"].astype(str)
        for r78 in (7, 8):
            marker = r78 if side == "R" else r78 - 2
            mask = col.str.startswith(str(r78) * 6)
            col = col.where(~mask, "1" + str(marker) * 5 + col.str[6:])
            df.loc[mask, f"type_{inout}"] = f"R{r78}"
            df.loc[mask, f"instance_{inout}"] = f"R{r78}_{side}"
        df[f"bodyId_{inout}"] = col.astype(np.int64)
    return df


def _finalize_meta(meta: pd.DataFrame) -> pd.DataFrame:
    """visualpathways `finalize_meta` and the sign rule of `core_data._load_meta_groups`."""
    out = meta.copy()
    out["sign"] = out["nt"].map(NT_SIGN).fillna(0).astype(np.int8)
    na = out["instance"].isna()
    out.loc[na, "instance"] = out.loc[na, "cell_type"] + "_0"
    last = out["instance"].str[-1]
    side = np.where(last == "L", "L", np.where(last == "R", "R", "0"))
    out["instance"] = out["cell_type"] + "_" + side
    for c in ("instance", "cell_type"):
        out[c] = (
            out[c]
            .str.replace(r"\s*\(.*?\)", "", regex=True)
            .str.replace(r"_indeterminate", "", regex=True)
        )
    return out


def build_connectome(hdir: Path) -> Connectome:
    """Neuron-level male-cns v1.0 matrix as Hoeller builds it (module docstring)."""
    ann = feather.read_table(hdir / ANNOTATIONS, columns=["bodyId", "type", "instance"])
    ann = ann.to_pandas().rename(columns={"type": "cell_type"})
    nt = feather.read_table(hdir / NEUROTRANSMITTERS, columns=["body", "consensus_nt"])
    nt = nt.to_pandas().rename(columns={"body": "bodyId", "consensus_nt": "nt"})
    ann = ann.merge(nt, on="bodyId", how="left")
    typed = np.sort(ann.loc[ann["cell_type"].notna(), "bodyId"].to_numpy())

    fills = [_remint_r78(pd.read_csv(hdir / FILL[s]), s) for s in ("R", "L")]
    fill = pd.concat(fills, ignore_index=True).drop_duplicates(
        subset=["bodyId_pre", "bodyId_post"], keep="last"
    )
    ids = np.union1d(typed, fill[["bodyId_pre", "bodyId_post"]].to_numpy().ravel())
    n = ids.size
    logger.info(f"typed bodies: {typed.size:,}; with R7/R8 fill-in bodies: {n:,}")

    total = _typed_matrix(hdir / WEIGHTS, ids, typed, "weight")
    lamina = _typed_matrix(hdir / PARTNERS, ids, typed, None)
    W = total - lamina
    if W.nnz and W.data.min() < 0:
        raise ValueError("a body pair has more lamina synapses than synapses in total")
    W.eliminate_zeros()
    logger.info(
        f"typed pairs: {total.nnz:,}; lamina synapses removed: {lamina.sum():,}; "
        f"pairs left: {W.nnz:,}"
    )
    del total, lamina

    fi = np.searchsorted(ids, fill["bodyId_pre"].to_numpy())
    fj = np.searchsorted(ids, fill["bodyId_post"].to_numpy())
    at_fill = sp.csr_matrix((np.ones(fi.size, dtype=np.int32), (fi, fj)), shape=(n, n))
    replaced = W.multiply(at_fill).tocsr()
    added = sp.csr_matrix((fill["weight"].to_numpy().astype(np.int32), (fi, fj)), shape=(n, n))
    W = (W - replaced + added).tocsr()
    W.eliminate_zeros()
    logger.info(f"R7/R8 fill-in: {replaced.nnz:,} edges replaced, {added.nnz:,} set")

    nodes = np.flatnonzero(np.diff(W.indptr) + np.bincount(W.indices, minlength=n))
    prop = W[nodes][:, nodes].tocsr().astype(np.int32)
    del W

    meta = pd.DataFrame({"idx": np.arange(nodes.size), "bodyId": ids[nodes]})
    meta = meta.merge(ann, on="bodyId", how="left")
    for side, df in zip(("R", "L"), fills, strict=True):
        ref = df[["bodyId_pre", "type_pre"]].drop_duplicates()
        for r78 in (7, 8):
            hit = meta["bodyId"].isin(ref.loc[ref["type_pre"] == f"R{r78}", "bodyId_pre"])
            meta.loc[hit, "cell_type"] = f"R{r78}"
            meta.loc[hit, "instance"] = f"R{r78}_{side}"
            meta.loc[hit, "nt"] = "histamine"
    meta = _finalize_meta(meta)
    logger.info(
        f"connectome: {prop.shape[0]:,} neurons, {prop.nnz:,} edges, {prop.sum():,} synapses"
    )
    return Connectome(prop=prop, meta=meta)


def _input_hashes(hdir: Path) -> dict:
    files = json.loads((hdir / "manifest.json").read_text())["files"]
    return {k: files[k]["sha256"] for k in INPUTS}


def load_connectome(hdir: Path) -> Connectome:
    """`build_connectome`, cached under <hdir>/derived/ and keyed on the input sha256s."""
    cache = hdir / "derived"
    stamp = {"build_version": BUILD_VERSION, "inputs": _input_hashes(hdir)}
    stamp_path = cache / f"{MALECNS}_build.json"
    prop_path, meta_path = cache / f"{MALECNS}_prop.npz", cache / f"{MALECNS}_meta.parquet"
    if stamp_path.exists() and json.loads(stamp_path.read_text()) == stamp:
        logger.info(f"loading cached connectome from {cache}")
        return Connectome(prop=sp.load_npz(prop_path).tocsr(), meta=pd.read_parquet(meta_path))
    con = build_connectome(hdir)
    cache.mkdir(parents=True, exist_ok=True)
    sp.save_npz(prop_path, con.prop)
    con.meta.to_parquet(meta_path, index=False)
    stamp_path.write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n")
    return con


def load_published(hdir: Path) -> pd.DataFrame:
    """TableS1: one row per right optic-lobe instance with its published layer."""
    return pd.read_csv(hdir / PUBLISHED)


def sign_fractions(
    prop: sp.spmatrix, layer: np.ndarray, sign: np.ndarray, source: np.ndarray, margin: float
) -> dict[str, float]:
    """Fig. 2d E/I numbers: excitatory share of ff and lateral, inhibitory share of fb.

    Sign is that of the presynaptic neuron; neurons of other transmitters (sign 0) stay
    in the denominator, as in their code.
    """
    rows, _, w, cls = edge_classes(prop, layer, margin)
    keep = source[rows]
    rows, w, cls = rows[keep], w[keep].astype(np.float64), cls[keep]
    s = sign[rows]

    def frac(c: int, want: int) -> float:
        return float(w[(cls == c) & (s == want)].sum() / w[cls == c].sum())

    return {
        "ff_excitatory": frac(FF, 1),
        "lat_excitatory": frac(LAT, 1),
        "fb_inhibitory": frac(FB, -1),
    }


def run(
    con: Connectome,
    published: pd.DataFrame,
    theta: float = THETA,
    n_steps: int = N_STEPS,
    margin: float = MARGIN,
) -> dict:
    """Layers, Spearman against the published layers, and the FF/lateral/FB share."""
    meta = con.meta
    instance = meta["instance"].to_numpy()
    seeds = np.isin(instance, SEED_INSTANCES)
    logger.info(f"flow: theta={theta}, {n_steps} steps, {seeds.sum():,} seed neurons")
    layers = flow_layers(inprop(con.prop), seeds, theta, n_steps)
    per_type = group_median(layers, instance)
    node_layer = per_type.reindex(instance).to_numpy()

    pub = published.set_index("instance")["layer"]
    ours = per_type.reindex(pub.index)
    both = ours.notna()
    rho = spearmanr(ours[both], pub[both]).statistic
    r = pearsonr(ours[both], pub[both]).statistic

    ol = np.isin(instance, pub.index.to_numpy())
    shares = class_shares(con.prop, node_layer, margin, source_mask=ol)
    signs = sign_fractions(con.prop, node_layer, meta["sign"].to_numpy(), ol, margin)
    table = pd.DataFrame(
        {"instance": pub.index, "published_layer": pub.to_numpy(), "layer": ours.to_numpy()}
    )
    return {
        "theta": theta,
        "n_steps": n_steps,
        "margin": margin,
        "n_neurons": int(len(meta)),
        "n_edges": int(con.prop.nnz),
        "n_seed_neurons": int(seeds.sum()),
        "n_types_published": int(len(pub)),
        "n_types_compared": int(both.sum()),
        "spearman": float(rho),
        "pearson": float(r),
        "max_abs_layer_diff": float(np.abs(ours[both] - pub[both]).max()),
        "shares": shares,
        "sign_fractions": signs,
        "table": table,
    }


def verdict(result: dict) -> dict:
    """Apply the fixed thresholds: Spearman >= 0.95 and each share within 2 points."""
    target = dict(zip(("ff", "lat", "fb"), FLY["ff_lat_fb_share"], strict=True))
    share_err = {k: abs(result["shares"][k] - target[k]) for k in target}
    checks = {
        "spearman": result["spearman"] >= SPEARMAN_MIN,
        **{f"share_{k}": e <= SHARE_TOL for k, e in share_err.items()},
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {"spearman_min": SPEARMAN_MIN, "share_tol": SHARE_TOL},
        "target_shares": target,
        "share_abs_err": share_err,
    }
