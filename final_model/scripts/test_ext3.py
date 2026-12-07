"""Group-dropout study (hypotheses_ext3.yaml): the new arms and the summary script (CPU)."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from flyprior.budget.count import measure
from flyprior.models.registry import build_model, input_shape
from flyprior.util.config import compose, config_hash, is_clean, run_paths, to_run_cfg

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "summarize_ext3", ROOT / "scripts" / "summarize_ext3.py"
)
sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm)

BASES = ["C-fly", "C-null", "C-dense-early", "C-dense-late"]


@pytest.mark.parametrize("base", BASES)
def test_gd_arm_is_a_clean_run_that_differs_from_its_base_only_by_group_dropout(base):
    ov = ["post_freeze=true"]
    a, b = to_run_cfg(compose(base, 3, ov)), to_run_cfg(compose(base + "-gd", 3, ov))
    assert is_clean(ov) and run_paths(b, ov).kind == "runs"
    assert b.explore == {"group_drop": 0.25} and not a.explore
    assert a.model == b.model and a.train == b.train and a.match == b.match
    assert config_hash(a) != config_hash(b)
    torch.manual_seed(0)
    ma = build_model(a)
    torch.manual_seed(0)
    mb = build_model(b)
    assert all(torch.equal(v, mb.state_dict()[k]) for k, v in ma.state_dict().items())
    assert measure(lambda: build_model(a), input_shape(a)) == measure(
        lambda: build_model(b), input_shape(b)
    )


def write_val(d: Path, delta: dict[str, float], spread=0.0):
    for arm in BASES:
        for s in range(8):
            rec = {
                "run_id": f"{arm}-gd-s{s}",
                "arm": f"{arm}-gd",
                "seed": s,
                "clean": 99.0,
                "one_group_mean_fill": {
                    "mean": 98.0 + delta[arm] + (spread * (s % 2) if arm != "C-fly" else 0.0),
                    "worst": 97.0,
                },
                "two_groups_mean_fill": 92.0,
                "one_group_noise": {"mean": 75.0},
                "one_group_haze": {"mean": 85.0},
                "attribution": None,
                "budget": {"params": 100, "flops": 1000},
            }
            (d / f"{rec['run_id']}.json").write_text(json.dumps(rec))


def test_z1_support_null_and_inconclusive(tmp_path):
    zero = dict.fromkeys(BASES, 0.0)
    write_val(tmp_path, {**zero, "C-null": 0.3, "C-dense-late": -0.4}, spread=0.1)
    v = lambda: {  # noqa: E731
        "one_group_mean": {
            a: [sm.metrics("val", r)["one_group_mean"] for _, r in sorted(rs.items())]
            for a, rs in sm.load("val", tmp_path).items()
        }
    }
    assert sm.z1(v())["verdict"] == "support"
    write_val(tmp_path, {**zero, "C-dense-early": -2.0}, spread=0.1)
    assert sm.z1(v())["verdict"] == "null"
    write_val(tmp_path, {**zero, "C-dense-early": -0.8}, spread=-1.0)  # interval crosses -1.0
    assert sm.z1(v())["verdict"] == "inconclusive"


def test_test_metrics_come_from_the_registered_record_fields():
    rec = {
        "test": {
            "top1": 99.1,
            "band_dropout": {
                "one_group": {"mean": 80.0, "per_group": {"a": 60.0, "b": 90.0}},
                "two_groups": {"mean": 55.0},
            },
        }
    }
    m = sm.metrics("test", rec)
    assert m == {
        "clean": 99.1,
        "one_group_mean": 80.0,
        "two_groups_mean": 55.0,
        "one_group_worst": 60.0,
    }
