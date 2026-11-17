import importlib.util
import json
import sys

import pytest
import torch
from torch import nn

from flyprior.models.backbone import stage_widths
from flyprior.models.principle_b import Exchange, SegModel
from flyprior.models.registry import build_model
from flyprior.train import loop
from flyprior.util.config import ROOT, RunPaths, compose, to_run_cfg


def test_fly_unit_counts_follow_abundance_rule():
    model = build_model(to_run_cfg(compose("B-fly", 0)))
    units = model.unit_counts()
    for s in (1, 2, 3):
        row = [units[(s, g)] for g in range(4)]
        assert row == sorted(row, reverse=True) and len(set(row)) == 4


def test_shuffle_is_a_non_identity_permutation_of_unit_counts():
    fly = build_model(to_run_cfg(compose("B-fly", 0)))
    for seed in range(8):
        cfg = to_run_cfg(compose("B-shuffle", seed))
        m = build_model(cfg)
        perm = m.realization["group_permutation"]
        assert sorted(perm) == [0, 1, 2, 3] and perm != [0, 1, 2, 3]
        ratio = [m.widths[g] / m.widths[0] for g in range(4)]
        assert sorted(ratio) == sorted(2**p / 2 ** perm[0] for p in range(4))
    assert fly.realization["group_permutation"] is None


def test_segmentation_head_outputs_input_resolution():
    for arm in ("B-fly", "B-null", "B-shuffle"):
        seg = SegModel(build_model(to_run_cfg(compose(arm, 0))))
        assert seg(torch.randn(2, 3, 64, 64)).shape == (2, 3, 64, 64)


# Follow-up options of MultiRes (docs/decisions.md, 16 Nov): pool_down, gradual, width_ratio,
# seg_all, and seg_all in the plain backbone.

OPTION_SETS = [
    ["pool_down"],
    ["gradual"],
    ["seg_all"],
    ["width_ratio"],
    ["pool_down", "neighbours"],
    ["pool_down", "neighbours", "gradual"],
    ["pool_down", "neighbours", "gradual", "width_ratio", "seg_all"],
]


def followup(options, arm="B-fly"):
    values = {"width_ratio": "1.5"}
    overrides = [f"++model.{o}={values.get(o, 'true')}" for o in options]
    return build_model(to_run_cfg(compose(arm, 0, overrides)))


def down_paths(model):
    for m in model.modules():
        if isinstance(m, Exchange):
            for j, row in enumerate(m.paths):
                yield from (p for p in row[:j] if not isinstance(p, nn.Identity))


@pytest.mark.parametrize("options", OPTION_SETS, ids="+".join)
def test_followup_options_keep_output_shapes(options):
    model = followup(options)
    x = torch.randn(2, 3, 64, 64)
    assert model(x).shape == (2, 200)
    seg = SegModel(model)
    assert seg(x).shape == (2, 3, 64, 64)
    assert seg.head.conv.in_channels == (sum(model.widths) if "seg_all" in options else 12)


def test_gradual_unit_counts_list_only_existing_groups():
    model = followup(["gradual"])
    units = model.unit_counts()
    assert sorted(units) == [(s, g) for s in (1, 2, 3) for g in range(s + 1)]
    for s in (1, 2, 3):
        row = [units[(s, g)] for g in range(s + 1)]
        assert row == sorted(row, reverse=True) and len(set(row)) == len(row)
    assert [len(reps[0][0]) for reps in model.stages] == [2, 3, 4]
    assert len(model.final.paths) == 4


def test_pool_down_has_no_3x3_convolution_on_the_way_down():
    paths = list(down_paths(followup(["pool_down"])))
    assert len(paths) == 4 * 6  # three stage exchanges and the final one, six down paths each
    for p in paths:
        assert isinstance(p[0], nn.AvgPool2d)
        assert all(m.kernel_size == (1, 1) for m in p.modules() if isinstance(m, nn.Conv2d))
    default = list(down_paths(followup([])))
    convs = [m for p in default for m in p.modules() if isinstance(m, nn.Conv2d)]
    assert convs and all(m.kernel_size == (3, 3) for m in convs)


def test_width_ratio_two_is_the_default_model():
    x = torch.randn(2, 3, 64, 64)
    models = []
    for overrides in ([], ["++model.width_ratio=2.0"]):
        torch.manual_seed(0)
        models.append(build_model(to_run_cfg(compose("B-fly", 0, overrides))).eval())
    a, b = (m.state_dict() for m in models)
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert torch.equal(models[0](x), models[1](x))


@pytest.mark.parametrize("ratio", [1.5, 2.5, 3.0])
def test_width_ratio_keeps_the_abundance_rule(ratio):
    model = build_model(to_run_cfg(compose("B-fly", 0, [f"++model.width_ratio={ratio}"])))
    assert model.widths == stage_widths(12, ratio, 4)
    row = [model.unit_counts()[(1, g)] for g in range(4)]
    assert row == sorted(row, reverse=True) and len(set(row)) == 4


def test_seg_all_reads_every_scale_in_both_backbones():
    x = torch.randn(2, 3, 64, 64)
    for arm in ("B-fly", "B-null"):
        model = followup(["seg_all"], arm)
        widths = model.widths
        feats = model.seg_features(x)
        assert feats.shape == (2, sum(widths), 64, 64) and model.seg_channels == sum(widths)
        assert SegModel(model)(x).shape == (2, 3, 64, 64)
        plain = followup([], arm)  # the option adds no backbone weights: checkpoints still load
        assert list(plain.state_dict()) == list(model.state_dict())


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dev_seg_finetune_writes_to_dev_and_leaves_the_run_alone(fake_data, tmp_path, monkeypatch):
    ov = [
        "train.epochs.tiny_imagenet=1",
        "train.batch_size=32",
        "train.warmup_epochs=1",
        "++train.lr.tiny_imagenet=0.05",
        "seg.epochs=1",
        "wandb.mode=disabled",
    ]
    ckpt = tmp_path / "checkpoints" / "B-null-s0"
    p = RunPaths("B-null-s0", "runs", tmp_path / "runs" / "B-null-s0.json", ckpt)
    loop.train(to_run_cfg(compose("B-null", 0, ov)), p, ["arm=B-null", "seed=0", *ov], "cpu")
    before = p.record.read_bytes(), sorted(f.name for f in ckpt.iterdir())

    seg = script("seg_finetune")
    monkeypatch.setattr(seg, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--run", str(p.record), "++model.seg_all=true"])
    seg.main()
    assert before == (p.record.read_bytes(), sorted(f.name for f in ckpt.iterdir()))
    (dev_path,) = (tmp_path / "dev").glob("*.json")
    dev = json.loads(dev_path.read_text())
    assert dev["source"] == "B-null-s0" and dev["post_freeze"] and dev["kind"] == "dev"
    assert len(dev["segmentation"]["val_miou"]) == 1 and dev["segmentation"]["finished"]

    rob = script("dev_robustness")
    monkeypatch.setattr(rob, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", str(p.record), str(dev_path)])
    rob.main()
    out = tmp_path / "dev_robustness"
    run = json.loads((out / "B-null-s0.json").read_text())
    assert {"clean", "down2x", "down2x_drop"} <= set(run) and "miou" not in run
    pet = json.loads((out / dev_path.name).read_text())
    assert {"iou_pet", "iou_background", "iou_border"} <= set(pet) and "clean" not in pet
    assert pet["miou"] == pytest.approx(dev["segmentation"]["val_miou"][-1])
