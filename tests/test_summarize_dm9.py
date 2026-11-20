"""scripts/summarize_dm9.py on made-up evaluation records (CPU)."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "summarize_dm9", ROOT / "scripts" / "summarize_dm9.py"
)
sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm)

POOLS = {"R0": None, "R1": "shared", "R2": "self", "R3": "shuffled"}


def record(arm, seed, epochs, two, untr, clean=98.0):
    ov = ["+explore.group_drop=0.25"] + ([f"++model.dm9={POOLS[arm]}"] if POOLS[arm] else [])
    towers = ["a", "b", "c", "d", "e"]
    return {
        "run_id": f"{arm}-{seed}",
        "seed": seed,
        "epochs": epochs,
        "overrides": ov,
        "clean": clean,
        "one_group_mean_fill": {"mean": 97.0, "worst": 90.0},
        "two_groups_mean_fill": two,
        "one_group_raw_zero": {"mean": untr},
        "one_group_noise": {"mean": untr},
        "shifts": {"haze_0.5": untr, "gain_0.7": 95.0, "gain_1.3": 95.0},
        "budget": {"params": 100, "flops": 1000},
        "coefficients": None
        if arm == "R0"
        else [
            {"tower": t, "mean": 0.01, "mean_abs": 0.02, "max_abs": 0.1, "frac_positive": 0.5}
            for t in towers
        ],
        "attribution": [{"share": dict.fromkeys(towers, 0.2), "effective": 3.0}] * 5,
    }


def write(d, epochs, seeds, two, untr, clean=None):
    for arm in POOLS:
        for s in seeds:
            kw = {"clean": clean[arm]} if clean else {}
            r = record(
                arm, s, epochs, two[arm][s % len(two[arm])], untr[arm][s % len(untr[arm])], **kw
            )
            (d / f"{arm}-{s}.json").write_text(json.dumps(r))


def flat(x):
    return {a: [x] for a in POOLS}


def test_gate_needs_two_points_on_both_controls_and_on_both_seeds(tmp_path):
    two = {"R0": [90, 90], "R1": [93, 93], "R2": [90, 91], "R3": [90, 90]}
    write(tmp_path, 30, (0, 1), two, flat(80))
    runs = sm.load(30, tmp_path)
    g = sm.gate(sm.values(runs, (0, 1)), (0, 1))
    assert g["two_groups_mean"]["pass"] and g["pass"] and not g["untrained_mean"]["pass"]
    two["R1"] = [
        93,
        90.5,
    ]  # second seed below R2 by less than 2 is fine only if still above, mean 1.75
    write(tmp_path, 30, (0, 1), two, flat(80))
    g = sm.gate(sm.values(sm.load(30, tmp_path), (0, 1)), (0, 1))
    assert not g["pass"]


def test_x1_x2_verdicts_and_the_summary_file(tmp_path):
    seeds = tuple(range(8))
    two = {
        "R0": [90.0] * 8,
        "R1": [95.0 + 0.1 * s for s in seeds],
        "R2": [92.0 + 0.1 * s for s in seeds],
        "R3": [91.0 + 0.1 * s for s in seeds],
    }
    untr = {"R0": [80.0], "R1": [85.0 + 0.1 * s for s in seeds], "R2": [80.0] * 8, "R3": [80.0]}
    write(tmp_path, 100, seeds, two, untr)
    v = sm.values(sm.load(100, tmp_path), seeds)
    assert sm.x1(v)["verdict"] == "support" and sm.x1(v)["clean_ok"]
    assert all(r["verdict"] == "support" for r in sm.x2(v).values())
    # clean accuracy of R1 down by 0.5 against R0 fails the clean condition
    write(tmp_path, 100, seeds, two, untr, clean={"R0": 98.0, "R1": 97.5, "R2": 98.0, "R3": 98.0})
    v = sm.values(sm.load(100, tmp_path), seeds)
    assert sm.x1(v)["verdict"] == "inconclusive" and not sm.x1(v)["clean_ok"]
    # wrong epochs are ignored
    assert not any(sm.load(30, tmp_path)[a] for a in POOLS)
