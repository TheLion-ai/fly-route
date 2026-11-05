"""The +-3% budget matcher (SPEC section 7.2).

For each non-fly arm, search its `match.knobs` for the candidate closest to the fly arm of
its principle on the dimensions in `match.dims`, by max relative difference. Arms with
`match.per_seed` (A-null, B-shuffle) are matched per seed, because their random structure
changes the budget. For B-shuffle an unmatchable permutation is replaced by the next draw
from the structure RNG (SPEC section 20 item 9). The result goes to configs/matched/<arm>.yaml.
"""

import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from flyprior.budget.count import measure
from flyprior.models.registry import build_model, input_shape
from flyprior.util.config import CONFIG_DIR, FLY_ARM, RunCfg, compose, to_run_cfg
from flyprior.util.seed import SEEDS

MAX_DRAWS = 23  # B-shuffle: as many draws as there are non-identity permutations


class MatchError(RuntimeError):
    pass


def knob_axes(knobs: dict) -> dict[str, list]:
    axes = {}
    for name, spec in knobs.items():
        if "choices" in spec:
            axes[name] = list(spec["choices"])
        elif isinstance(spec["step"], float):
            vals = np.arange(spec["min"], spec["max"] + spec["step"] / 2, spec["step"])
            axes[name] = [round(float(v), 6) for v in vals]
        else:
            axes[name] = list(range(spec["min"], spec["max"] + 1, spec["step"]))
    return axes


def rel_delta(m: dict, target: dict) -> dict:
    return {d: (m[d] - target[d]) / target[d] for d in ("params", "flops")}


def target_budget(principle: str) -> dict:
    fly = to_run_cfg(compose(FLY_ARM[principle], 0))
    return measure(lambda: build_model(fly), input_shape(fly))


def search(cfg: RunCfg, seed: int, target: dict, extra: dict | None = None) -> list[tuple]:
    """Candidates as (error, knobs, budget), best first.

    Params and FLOPs both grow with base_width, so for each combination of the other knobs a
    binary search finds where each matched dimension crosses its target, and every width
    between the crossings (plus one either side) is measured. That contains the best width
    for the max-relative-difference criterion, without measuring the whole width axis.
    """
    axes = knob_axes(cfg.match.knobs)
    widths = axes.pop("base_width")
    dims, out = cfg.match.dims, []
    for combo in itertools.product(*axes.values()):
        fixed = {**dict(zip(axes, combo)), **(extra or {})}
        cache = {}

        def at(i, fixed=fixed, cache=cache):
            if i not in cache:
                knobs = {**fixed, "base_width": widths[i]}
                try:
                    b = measure(lambda: build_model(cfg, seed, knobs), input_shape(cfg))
                except ValueError:  # e.g. the kind split cannot be met at this width
                    b = None
                cache[i] = (knobs, b)
            return cache[i]

        crossings = []
        for d in dims:
            lo, hi = 0, len(widths) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                b = at(mid)[1]
                if b is None or b[d] < target[d]:
                    lo = mid + 1
                else:
                    hi = mid
            crossings.append(lo)
        for i in range(max(min(crossings) - 1, 0), min(max(crossings) + 1, len(widths) - 1) + 1):
            knobs, b = at(i)
            if b is not None:
                d = rel_delta(b, target)
                err = max(abs(d[x]) for x in dims)
                out.append((err, knobs, {**b, **{f"delta_{x}": d[x] for x in d}}))
    return sorted(out, key=lambda r: r[0])


def _best_for(arm: str, seed: int, target: dict) -> tuple:
    torch.set_num_threads(1)
    cfg = to_run_cfg(compose(arm, seed))
    tol = cfg.match.tol
    draws_range = range(1, MAX_DRAWS + 1) if cfg.model.get("shuffle") else [None]
    closest = []
    for draws in draws_range:
        res = search(cfg, seed, target, {"draws": draws} if draws else None)
        if res and res[0][0] <= tol:
            err, knobs, budget = res[0]
            return seed, knobs, budget, build_model(cfg, seed, knobs).realization
        closest = sorted(closest + res[:3], key=lambda r: r[0])[:3]
    lines = "\n".join(f"  err {e:.3f} knobs {k} budget {b}" for e, k, b in closest)
    raise MatchError(f"{arm} seed {seed}: no candidate within {tol}; closest:\n{lines}")


def match_arm(arm: str, workers: int = 8) -> dict:
    cfg = to_run_cfg(compose(arm, 0))
    target = target_budget(cfg.principle)
    header = {
        "target": cfg.match.target,
        "dims": list(cfg.match.dims),
        "tol": cfg.match.tol,
        "target_budget": target,
    }
    if not cfg.match.per_seed:
        _, knobs, budget, _ = _best_for(arm, 0, target)
        return {"model": knobs, "matched": {**header, "budget": budget}}
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_best_for, [arm] * len(SEEDS), SEEDS, [target] * len(SEEDS)))
    per_seed = {
        seed: {"knobs": knobs, "budget": budget, "realization": real}
        for seed, knobs, budget, real in results
    }
    return {"matched": {**header, "per_seed": per_seed}}


def write_matched(arm: str, content: dict) -> Path:
    path = CONFIG_DIR / "matched" / f"{arm}.yaml"
    path.write_text(
        "# @package _global_\n# Written by scripts/check_match.py --rematch. Do not "
        "edit by hand.\n" + yaml.safe_dump(content, sort_keys=False)
    )
    return path
