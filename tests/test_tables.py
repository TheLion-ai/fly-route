import json

import numpy as np
import yaml

from flyprior.report.records import load_runs
from flyprior.report.recovery import recovery_table
from flyprior.report.tables import gate, principle_table, verdicts
from flyprior.util.config import ARMS, ROOT

HYP = yaml.safe_load((ROOT / "hypotheses.yaml").read_text())


def fake_record(arm: str, seed: int, rng) -> dict:
    p = arm[0]
    fly = arm.endswith("fly")
    top1 = 60 + (1.0 if fly else 0.0) + rng.normal(0, 0.2)
    test = {"top1": top1}
    if p == "A":
        test["cifar100c_sev3"] = {"mean_drop": 20 - (2 if fly else 0) + rng.normal(0, 0.2)}
    if p == "B":
        test["downsample_2x_top1"] = top1 - 10
    if p == "C":
        test["band_dropout"] = {"one_group": {"mean": top1 - 5}, "two_groups": {"mean": top1 - 9}}
    conn = {
        "share": {"ff": 0.46, "lat": 0.42, "fb": 0.12},
        "inhibitory_fraction": {"ff": 0.2, "lat": 0.4, "fb": 0.6 + 0.01 * seed},
    }
    if arm in ("B-fly", "B-shuffle"):
        conn["erf"] = {"r_unit_count": -0.5, "r_stage": 0.1 + 0.01 * seed, "cells": []}
    if p == "C":
        conn["eff_channels_by_block"] = [5.0, 4.5, 4.0, 3.5]
        conn["like_to_like"] = {"r": 0.3, "ci": [0.2, 0.4], "control_p975": 0.05}
    return {
        "run_id": f"{arm}-s{seed}",
        "arm": arm,
        "principle": p,
        "seed": seed,
        "kind": "runs",
        "post_freeze": False,
        "timestamps": {"finished": "x"},
        "test": test,
        "segmentation": {"pet_miou": 70.0 + (2 if fly else 0)} if p == "B" else {},
        "budget": {"params": 1, "flops": 1, "match": {"dims": ["flops"]}},
        "connectome": conn,
    }


def write_runs(tmp_path, skip=()):
    rng = np.random.default_rng(0)
    for arms in ARMS.values():
        for arm in arms:
            for seed in range(8):
                if (arm, seed) not in skip:
                    (tmp_path / f"{arm}-s{seed}.json").write_text(
                        json.dumps(fake_record(arm, seed, rng))
                    )


def test_every_row_gets_a_verdict(tmp_path):
    write_runs(tmp_path)
    runs = load_runs(tmp_path)
    rows = verdicts(HYP, runs)
    assert {r["id"] for r in rows} == {h["id"] for h in HYP["hypotheses"]}
    assert all(r["verdict"] in ("support", "inconclusive", "null") for r in rows)
    by_id = {r["id"]: r for r in rows}
    assert by_id["A1"]["verdict"] == "support" and by_id["A2"]["verdict"] == "support"
    assert by_id["C2"]["verdict"] == "support"
    g = gate(rows, runs, {p: True for p in ARMS})
    assert g["criteria_for_long"] and not g["criteria_for_short"]
    for p in ARMS:
        assert len(principle_table(p, runs)) == len(ARMS[p])
    rec = recovery_table(runs, HYP["recovery"])
    assert rec[0]["ff_lat_fb_share"]["within"]


def test_missing_seed_means_no_verdict(tmp_path):
    write_runs(tmp_path, skip={("A-null", 3)})
    runs = load_runs(tmp_path)
    by_id = {r["id"]: r for r in verdicts(HYP, runs)}
    assert by_id["A1"]["verdict"] == "missing" and by_id["B1"]["verdict"] != "missing"
    assert gate(list(by_id.values()), runs, {p: True for p in ARMS})["criteria_for_short"]


def test_post_freeze_and_dev_runs_are_excluded(tmp_path):
    write_runs(tmp_path)
    rec = json.loads((tmp_path / "A-fly-s0.json").read_text())
    rec["post_freeze"] = True
    (tmp_path / "A-fly-s0.json").write_text(json.dumps(rec))
    assert 0 not in load_runs(tmp_path)["A-fly"]
