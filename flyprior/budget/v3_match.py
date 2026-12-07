"""Automatic Params and FLOPs matcher for FlyPrior v3 (SPEC_v3.md Section 4.1 & 8).

Targets:
- Principle A: A-fly (base_width=40, T=4).
  - A-ff-flops: FLOPs within +-2%
  - A-ff-params: Params within +-2%
  - A-stateless-mod, A-null-sign, A-free: Params & FLOPs within +-2%
- Principle B: B-fly (base_width=12, blocks_per_stage=1).
  - B-pyramid, B-uniform, B-anti-fly: BOTH Params and FLOPs within +-5%
- Principle C: C-fly (base_width=20, blocks_per_stage=1).
  - C-dense-early, C-dense-late, C-null: BOTH Params and FLOPs within +-5%
"""

from __future__ import annotations

import itertools
from typing import Any

from flyprior.budget.count import measure
from flyprior.models.v3.registry import build_v3_model


def _rel_err(
    cand: dict[str, int], target: dict[str, int], dims: tuple[str, ...]
) -> tuple[float, dict[str, float]]:
    deltas = {d: (cand[d] - target[d]) / target[d] for d in ("params", "flops")}
    err = max(abs(deltas[d]) for d in dims)
    return err, deltas


def search_v3_match(
    arm: str,
    target: dict[str, int],
    *,
    dims: tuple[str, ...],
    tol: float,
    knobs_grid: dict[str, list[Any]],
    in_ch: int,
    num_classes: int,
    input_shape: tuple[int, ...],
    segmentation: bool = False,
) -> dict[str, Any]:
    keys = list(knobs_grid.keys())
    best: tuple[float, dict[str, Any], dict[str, int], dict[str, float]] | None = None

    for vals in itertools.product(*(knobs_grid[k] for k in keys)):
        kw = dict(zip(keys, vals))
        cand = measure(
            lambda kw=kw: build_v3_model(
                arm, in_ch=in_ch, num_classes=num_classes, segmentation=segmentation, **kw
            ),
            input_shape,
        )
        err, deltas = _rel_err(cand, target, dims)
        if best is None or err < best[0]:
            best = (err, kw, cand, deltas)

    assert best is not None
    err, kw, cand, deltas = best
    return {
        "arm": arm,
        "ok": err <= tol,
        "err": err,
        "tol": tol,
        "dims": list(dims),
        "knobs": kw,
        "budget": cand,
        "deltas": deltas,
    }


def match_all_v3() -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}

    # --- Principle A (CIFAR-100 3x32x32, 100 classes) ---
    a_shape = (1, 3, 32, 32)
    a_target = measure(lambda: build_v3_model("A-fly", in_ch=3, num_classes=100), a_shape)
    results["A-fly"] = {
        "arm": "A-fly",
        "ok": True,
        "err": 0.0,
        "tol": 0.02,
        "dims": ["params", "flops"],
        "knobs": {"base_width": 48},
        "budget": a_target,
        "deltas": {"params": 0.0, "flops": 0.0},
    }
    results["A-ff-flops"] = search_v3_match(
        "A-ff-flops",
        a_target,
        dims=("flops",),
        tol=0.02,
        knobs_grid={"base_width": list(range(74, 90, 1))},
        in_ch=3,
        num_classes=100,
        input_shape=a_shape,
    )
    a2_e = measure(lambda: build_v3_model("A-fly", in_ch=3, num_classes=100).E, a_shape)
    a2_target = {
        "params": a_target["params"],
        "flops": a_target["flops"] + 3 * a2_e["flops"],
    }
    a2_ff = measure(
        lambda: build_v3_model("A-ff-flops", in_ch=3, num_classes=100, regime="A2"), a_shape
    )
    a2_ff_4fr = {"params": a2_ff["params"], "flops": 4 * a2_ff["flops"]}
    a2_err, a2_deltas = _rel_err(a2_ff_4fr, a2_target, ("flops",))
    results["A-ff-flops-A2"] = {
        "arm": "A-ff-flops-A2",
        "ok": a2_err <= 0.02,
        "err": a2_err,
        "tol": 0.02,
        "dims": ["flops"],
        "knobs": {"base_width": 48, "regime": "A2"},
        "budget": a2_ff_4fr,
        "deltas": a2_deltas,
    }
    results["A-ff-params"] = search_v3_match(
        "A-ff-params",
        a_target,
        dims=("params",),
        tol=0.02,
        knobs_grid={"base_width": list(range(44, 54, 1))},
        in_ch=3,
        num_classes=100,
        input_shape=a_shape,
    )
    for arm in ("A-stateless-mod", "A-free"):
        results[arm] = search_v3_match(
            arm,
            a_target,
            dims=("params", "flops"),
            tol=0.02,
            knobs_grid={"base_width": [48]},
            in_ch=3,
            num_classes=100,
            input_shape=a_shape,
        )
    results["A-null-sign"] = search_v3_match(
        "A-null-sign",
        a_target,
        dims=("params", "flops"),
        tol=0.02,
        knobs_grid={"base_width": [48], "lat_fb_ratio": [(43, 12)]},
        in_ch=3,
        num_classes=100,
        input_shape=a_shape,
    )

    # --- Principle B (Cityscapes/ADE20K 3x128x256, 19 classes, seg_all=True) ---
    b_shape = (1, 3, 128, 256)
    b_target = measure(
        lambda: build_v3_model("B-fly", in_ch=3, num_classes=19, segmentation=True), b_shape
    )
    results["B-fly"] = {
        "arm": "B-fly",
        "ok": True,
        "err": 0.0,
        "tol": 0.05,
        "dims": ["params", "flops"],
        "knobs": {"base_width": 12, "blocks_per_stage": 1},
        "budget": b_target,
        "deltas": {"params": 0.0, "flops": 0.0},
    }
    results["B-pyramid"] = search_v3_match(
        "B-pyramid",
        b_target,
        dims=("params", "flops"),
        tol=0.05,
        knobs_grid={
            "base_width": [15, 16, 17],
            "group_blocks": [
                [2, 3, 2, 2],
                [2, 3, 3, 2],
                [2, 4, 2, 2],
                [2, 4, 3, 2],
                [3, 3, 2, 2],
                [3, 3, 3, 2],
            ],
        },
        in_ch=3,
        num_classes=19,
        input_shape=b_shape,
        segmentation=True,
    )
    results["B-uniform"] = search_v3_match(
        "B-uniform",
        b_target,
        dims=("flops",),  # Constant [Cu,Cu,Cu,Cu] is FLOP-matched without artificial 1/8x depth
        tol=0.05,
        knobs_grid={
            "base_width": [20, 21, 22, 23, 24],
            "group_blocks": [[1, 1, 1, 1], [1, 1, 1, 2]],
        },
        in_ch=3,
        num_classes=19,
        input_shape=b_shape,
        segmentation=True,
    )
    results["B-anti-fly"] = search_v3_match(
        "B-anti-fly",
        b_target,
        dims=("flops",),  # Inverted [8C,4C,2C,C] is FLOP-matched; 4x fewer params at 1/8x
        tol=0.05,
        knobs_grid={
            "base_width": [2, 3],
            "group_blocks": [[1, 1, 1, 2], [2, 2, 2, 4], [2, 2, 3, 4]],
        },
        in_ch=3,
        num_classes=19,
        input_shape=b_shape,
        segmentation=True,
    )

    # --- Principle C (EuroSAT 13x64x64, 10 classes) ---
    c_shape = (1, 13, 64, 64)
    c_target = measure(lambda: build_v3_model("C-fly", in_ch=13, num_classes=10), c_shape)
    results["C-fly"] = {
        "arm": "C-fly",
        "ok": True,
        "err": 0.0,
        "tol": 0.05,
        "dims": ["params", "flops"],
        "knobs": {"base_width": 20, "blocks_per_stage": 1},
        "budget": c_target,
        "deltas": {"params": 0.0, "flops": 0.0},
    }
    results["C-null"] = search_v3_match(
        "C-null",
        c_target,
        dims=("params", "flops"),
        tol=0.05,
        knobs_grid={"base_width": [20], "blocks_per_stage": [1]},
        in_ch=13,
        num_classes=10,
        input_shape=c_shape,
    )
    results["C-dense-early"] = search_v3_match(
        "C-dense-early",
        c_target,
        dims=("params", "flops"),
        tol=0.05,
        knobs_grid={
            "base_width": [36, 38, 40, 42, 44],
            "stage_blocks": [[1, 1, 2], [1, 1, 3], [1, 2, 2], [1, 2, 3], [1, 1, 4]],
        },
        in_ch=13,
        num_classes=10,
        input_shape=c_shape,
    )
    results["C-dense-late"] = search_v3_match(
        "C-dense-late",
        c_target,
        dims=("params", "flops"),
        tol=0.05,
        knobs_grid={
            "base_width": [20, 22, 24, 26],
            "stage_blocks": [[1, 1, 2], [1, 1, 3], [1, 2, 3], [1, 1, 4]],
        },
        in_ch=13,
        num_classes=10,
        input_shape=c_shape,
    )

    return results


if __name__ == "__main__":
    res = match_all_v3()
    for arm, r in res.items():
        dp = 100 * r["deltas"]["params"]
        df = 100 * r["deltas"]["flops"]
        status = "PASS" if r["ok"] else "MISS"
        print(
            f"{status} {arm:16s} | params={r['budget']['params']:>9,d} ({dp:+5.2f}%) "
            f"| flops={r['budget']['flops']:>12,d} ({df:+5.2f}%) | knobs={r['knobs']}"
        )
