"""scripts/analyze.py end to end on tiny models trained for zero epochs (fake data, CPU)."""

import importlib.util
from pathlib import Path

import pytest

from flyprior.stats import verdict
from flyprior.train import loop
from flyprior.util.config import RunPaths, compose, to_run_cfg
from flyprior.util.record import RunRecord

ROOT = Path(__file__).resolve().parents[1]
DS = {"A": "cifar100", "B": "tiny_imagenet", "C": "eurosat"}
TINY = {"A-fly": 8, "B-fly": 2, "C-dense-early": 4}


def analyze_main():
    spec = importlib.util.spec_from_file_location("analyze", ROOT / "scripts" / "analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def trained_for_zero_epochs(tmp_path: Path, arm: str) -> Path:
    ds = DS[arm[0]]
    ov = [
        f"model.base_width={TINY[arm]}",
        f"train.epochs.{ds}=0",
        f"++train.lr.{ds}=0.05",
        "connectome.erf_images=8",
        "wandb.mode=disabled",
    ]
    cfg = to_run_cfg(compose(arm, 0, ov))
    run_id = f"{arm}-s0"
    paths = RunPaths(
        run_id, "dev", tmp_path / "runs" / f"{run_id}.json", tmp_path / "checkpoints" / run_id
    )
    loop.train(cfg, paths, [f"arm={arm}", "seed=0", *ov], device="cpu")
    return paths.record


@pytest.mark.parametrize("arm", list(TINY))
def test_analyze_writes_the_connectome_field(fake_data, tmp_path, arm):
    record = trained_for_zero_epochs(tmp_path, arm)
    main = analyze_main()
    with pytest.raises(SystemExit, match="no passing cross-check"):
        main(["--run", str(record), "--crosscheck", str(tmp_path / "missing"), "--device", "cpu"])
    assert main(["--run", str(record), "--device", "cpu"]) == 0
    rec = RunRecord.load(record)
    c = rec["connectome"]
    assert 1e-4 <= c["theta"] <= 1.0
    assert c["calibration_layer"] == pytest.approx(1.0, abs=1e-5)
    assert set(c["share"]) == {"ff", "lat", "fb"} and sum(c["share"].values()) == pytest.approx(1)
    assert set(c["inhibitory_fraction"]) == {"ff", "lat", "fb"}
    assert set(c["theta_sensitivity"]) == {"half", "double"}
    assert c["theta_sensitivity"]["half"]["theta"] == pytest.approx(c["theta"] / 2)
    assert c["share_weight"].startswith("normalized graph")
    assert c["share_graph"] == "block"
    assert sum(c["share_unit_graph"].values()) == pytest.approx(1)
    assert c["calibration_layer_unit_graph"] == pytest.approx(1.0, abs=1e-5)
    half = c["theta_sensitivity"]["half"]
    assert half["theta_unit_graph"] == pytest.approx(c["theta_unit_graph"] / 2)
    assert c["graph"]["block_n_nodes"] < c["graph"]["n_nodes"]
    # The fields flyprior.stats.verdict reads (SPEC appendix B).
    if arm == "A-fly":
        assert all(v > 0 for v in c["share"].values())  # block graph: all three classes
        verdict.within_10_points_of_fly_share_and_fb_more_inhibitory_than_lateral(
            {"share": [c["share"]] * 2, "inhibitory_fraction": [c["inhibitory_fraction"]] * 2}
        )
        assert c["erf"] is None and c["eff_channels_by_block"] is None
    if arm == "B-fly":
        assert len(c["erf"]["cells"]) == 12 and c["erf"]["n_images"] == 8
        verdict.abs_r_unit_count_exceeds_abs_r_stage(
            {"r_unit_count": [c["erf"]["r_unit_count"]] * 2, "r_stage": [c["erf"]["r_stage"]] * 2}
        )
    if arm == "C-dense-early":
        curve = c["eff_channels_by_block"]
        assert all(isinstance(v, float) for v in curve)
        assert len(curve) == len(c["eff_channels_blocks"]) == 4  # stem and three blocks
        assert all(1.0 <= v <= 5.0 for v in curve)
        assert c["pathway_classes"]["k"] == 9 and sum(c["pathway_classes"]["sizes"]) > 0
        assert {"r", "ci", "control_p975"} <= set(c["like_to_like"])
        verdict.monotone_decrease_after_stem_across_seeds({"eff_channels_by_block": [curve] * 2})
        verdict.positive_r_ci_excludes_zero_and_control({"like_to_like": [c["like_to_like"]] * 2})
    assert len(rec["timestamps"]["analysis_history"]) == 1
    main(["--run", str(record), "--device", "cpu"])
    assert len(RunRecord.load(record)["timestamps"]["analysis_history"]) == 2
