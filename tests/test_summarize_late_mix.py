"""scripts/summarize_late_mix.py on made-up evaluation records (CPU)."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "summarize_late_mix", ROOT / "scripts" / "summarize_late_mix.py"
)
sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm)

ARMS = {
    "R0": ("C-fly", []),
    "L1": ("C-fly", ["++model.mix_stage=3"]),
    "L2": ("C-null", ["++model.mix_stage=3"]),
    "R4": ("C-dense-late", []),
}


def record(arm, seed, epochs, two, clean=98.0):
    name, ov = ARMS[arm]
    return {
        "run_id": f"{arm}-{seed}",
        "arm": name,
        "seed": seed,
        "epochs": epochs,
        "overrides": ["+explore.group_drop=0.25", *ov],
        "clean": clean,
        "one_group_mean_fill": {"mean": 98.0, "worst": 97.0},
        "two_groups_mean_fill": two,
        "one_group_noise": {"mean": 75.0},
        "haze": 80.0,
        "one_group_haze": {"mean": 79.0},
        "pure_groups": ["visible", "nir"],
        "budget": {"params": 100, "flops": 1000},
    }


def write(d, epochs, seeds, two, clean=None):
    for arm in ARMS:
        for s in seeds:
            kw = {"clean": clean[arm]} if clean else {}
            rec = record(arm, s, epochs, two[arm][s], **kw)
            (d / f"{arm}-{s}.json").write_text(json.dumps(rec))


def test_arms_are_told_apart_by_the_arm_and_the_option(tmp_path):
    write(tmp_path, 30, (0, 1), {a: [90.0, 90.0] for a in ARMS})
    runs = sm.load(30, tmp_path)
    assert all(set(runs[a]) == {0, 1} for a in ARMS)
    assert runs["L2"][0]["arm"] == "C-null" and runs["L1"][0]["arm"] == "C-fly"
    assert not any(sm.load(100, tmp_path)[a] for a in ARMS)  # other epochs are ignored


def test_the_gate_needs_two_points_on_each_seed(tmp_path):
    two = {"R0": [90.0, 90.0], "L1": [92.0, 92.5], "L2": [90.0] * 2, "R4": [95.0] * 2}
    write(tmp_path, 30, (0, 1), two)
    assert sm.gate(sm.values(sm.load(30, tmp_path), (0, 1)))["pass"]
    two["L1"] = [94.0, 91.5]  # mean +2.75 but one seed below +2.0
    write(tmp_path, 30, (0, 1), two)
    g = sm.gate(sm.values(sm.load(30, tmp_path), (0, 1)))
    assert not g["pass"] and abs(g["mean"] - 2.75) < 1e-9


def test_y1_y2_verdicts_and_the_clean_condition(tmp_path):
    seeds = tuple(range(8))
    two = {
        "R0": [90.0] * 8,
        "L1": [94.0 + 0.1 * s for s in seeds],
        "L2": [91.0 + 0.1 * s for s in seeds],
        "R4": [96.0] * 8,
    }
    write(tmp_path, 100, seeds, two)
    v = sm.values(sm.load(100, tmp_path), seeds)
    assert sm.y1(v)["verdict"] == "support" and sm.y2(v)["verdict"] == "support"
    write(tmp_path, 100, seeds, two, clean={"R0": 98.0, "L1": 97.5, "L2": 98.0, "R4": 98.0})
    v = sm.values(sm.load(100, tmp_path), seeds)
    assert sm.y1(v)["verdict"] == "inconclusive" and not sm.y1(v)["clean_ok"]
    two["L1"] = [89.0] * 8
    write(tmp_path, 100, seeds, two)
    v = sm.values(sm.load(100, tmp_path), seeds)
    assert sm.y1(v)["verdict"] == "null"
