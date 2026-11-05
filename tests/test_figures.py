"""Every figure renders from synthetic run records in a temp dir and skips cleanly when its
data is not there yet."""

import importlib.util
import json
import sys

import numpy as np
import pytest
import yaml

from flyprior.figures import fig1_map, fig2_a, fig3_b, fig4_c, fig5_recovery, style
from flyprior.figures.panels import MissingData
from flyprior.report.records import load_runs
from flyprior.util.config import ARMS, ROOT

TOL = yaml.safe_load((ROOT / "hypotheses.yaml").read_text())["recovery"]


def fake_record(arm: str, seed: int, rng) -> dict:
    p, fly = arm[0], arm.endswith("-fly")
    top1 = 60 + (1.0 if fly else 0.0) + rng.normal(0, 0.3)
    test = {"top1": top1}
    if p == "A":
        test["cifar100c_sev3"] = {"mean_drop": 20 - (2 if fly else 0) + rng.normal(0, 0.3)}
    if p == "B":
        test["downsample_2x_top1"] = top1 - 10
    if p == "C":
        test["band_dropout"] = {"one_group": {"mean": top1 - 5}, "two_groups": {"mean": top1 - 9}}
    conn = {
        "share": {"ff": 0.5, "lat": 0.38, "fb": 0.12},
        "inhibitory_fraction": {"ff": 0.2, "lat": 0.4, "fb": 0.6 + 0.01 * seed},
    }
    if arm in ("B-fly", "B-shuffle"):
        cells = [
            {"stage": s, "group": g, "units": 16 * 4096 // 2**g, "area": 9.0 * 4**g * s}
            for s in (1, 2, 3)
            for g in range(4)
        ]
        conn["erf"] = {"cells": cells, "r_unit_count": -0.5, "r_stage": 0.1 + 0.01 * seed}
    if p == "C":
        conn["eff_channels_by_block"] = [5.0, 4.5, 4.0, 3.5 + 0.01 * seed]
        conn["like_to_like"] = {"r": 0.3, "ci": [0.2, 0.4], "control_p975": 0.05}
    dims = ["flops"] if arm in ("A-ff", "B-null", "B-shuffle") else ["params", "flops"]
    return {
        "run_id": f"{arm}-s{seed}",
        "arm": arm,
        "principle": p,
        "seed": seed,
        "kind": "runs",
        "post_freeze": False,
        "timestamps": {"finished": "x"},
        "budget": {"params": 1_250_000, "flops": 3.1e8, "match": {"dims": dims}},
        "test": test,
        "segmentation": {"pet_miou": 70.0 + (2 if fly else 0)} if p == "B" else {"pet_miou": None},
        "connectome": conn,
    }


def write_runs(path, arms=None, seeds=range(8)):
    rng = np.random.default_rng(0)
    path.mkdir(parents=True, exist_ok=True)
    for arm in [a for v in ARMS.values() for a in v] if arms is None else arms:
        for seed in seeds:
            (path / f"{arm}-s{seed}.json").write_text(json.dumps(fake_record(arm, seed, rng)))
    return load_runs(path)


BUILDERS = {
    "fig2": fig2_a.figure,
    "fig3": fig3_b.figure,
    "fig4": fig4_c.figure,
    "fig5": lambda runs: fig5_recovery.figure(runs, TOL),
}


def test_every_figure_renders_from_run_records(tmp_path):
    runs = write_runs(tmp_path / "runs")
    figs = {"fig1": fig1_map.figure(), **{k: b(runs) for k, b in BUILDERS.items()}}
    for name, fig in figs.items():
        path = style.save(fig, tmp_path / f"{name}.pdf")
        assert path.read_bytes()[:5] == b"%PDF-"


def test_fig1_numbers_come_from_fly_reference():
    texts = " ".join(t.get_text() for t in fig1_map.figure().axes[0].texts)
    assert "45% feedforward" in texts and "45/43/12" in texts and "4.1" in texts


def test_fig5_marks_cells_from_the_recovery_table(tmp_path):
    runs = write_runs(tmp_path / "runs")
    texts = [t.get_text() for t in fig5_recovery.figure(runs, TOL).axes[0].texts]
    assert "50/38/12" in texts  # seed-mean share of every arm
    assert texts.count("✓") > 0
    assert "–" in texts  # e.g. no ERF on the A arms


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_figures_skip_without_data(tmp_path, name):
    runs = write_runs(tmp_path / "runs", arms=[])
    with pytest.raises(MissingData):
        BUILDERS[name](runs)


def test_partial_data_still_draws(tmp_path):
    runs = write_runs(tmp_path / "runs", arms=["A-fly", "A-null", "C-dense-early"], seeds=[0, 1, 2])
    assert fig2_a.figure(runs) is not None
    assert fig4_c.figure(runs) is not None
    with pytest.raises(MissingData):
        fig3_b.figure(runs)


def test_make_figures_skips_missing_and_writes_the_rest(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts/make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runs = write_runs(tmp_path / "runs", arms=ARMS["C"])
    monkeypatch.setattr(mod, "load_runs", lambda: runs)
    out, paper = tmp_path / "figures", tmp_path / "paper"
    monkeypatch.setattr(
        sys, "argv", ["make_figures.py", "--out", str(out), "--paper-dir", str(paper)]
    )
    mod.main()
    assert sorted(p.name for p in out.glob("*.pdf")) == ["fig1.pdf", "fig4.pdf", "fig5.pdf"]
    assert sorted(p.name for p in paper.glob("*.pdf")) == ["fig1.pdf", "fig4.pdf", "fig5.pdf"]
