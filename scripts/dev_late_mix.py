"""Validation-split evaluation of the late-mixing screen (docs/decisions.md, 20 Nov).

The test set is never used.

Usage: python scripts/dev_late_mix.py results/dev/c_late_mix/<run>.json [...]

For each finished EuroSAT record it writes results/dev/c_late_mix/eval/<run_id>.json: clean top-1;
the band-dropout protocol of `flyprior/eval/robustness.py` (dropped group filled with the training
mean; every group and every pair); one group dropped with the noise fill of scripts/dev_dm9.py; haze
alone (+0.5 standard deviation on all 13 bands); haze with one group dropped (haze on every band,
then the dropped group set to its training mean, since a missing band has nothing to haze). The
raw-zero fill is not evaluated: it is too unstable between seeds.
"""

import importlib.util
import json
import sys
from pathlib import Path

import torch

from flyprior.budget.count import measure
from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline
from flyprior.eval.classify import top1
from flyprior.eval.robustness import band_dropout
from flyprior.models.registry import build_model, input_shape
from flyprior.train import checkpoint
from flyprior.util.config import RESULTS, cfg_from_record, run_paths
from flyprior.util.record import RunRecord

ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS / "dev" / "c_late_mix" / "eval"
HAZE = 0.5

_spec = importlib.util.spec_from_file_location("dev_dm9", ROOT / "scripts" / "dev_dm9.py")
dev_dm9 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dev_dm9)


def haze_then_drop(idx: list[int], delta: float):
    def f(x: torch.Tensor) -> torch.Tensor:
        x = x + delta
        x[:, idx] = 0.0
        return x

    return f


def evaluate(model, val, pipe, groups: dict, bs: int, bf16: bool) -> dict:
    def acc(transform):
        return top1(model, val.x, val.y, pipe, bs, bf16, transform)

    drop = band_dropout(model, val, pipe, groups, bs, bf16)
    per = drop["one_group"]["per_group"]
    haze_drop = {g: acc(haze_then_drop(groups[g], HAZE)) for g in groups}
    return {
        "clean": acc(None),
        "one_group_mean_fill": {
            "mean": drop["one_group"]["mean"],
            "worst": min(per.values()),
            "per_group": per,
        },
        "two_groups_mean_fill": drop["two_groups"]["mean"],
        "one_group_noise": dev_dm9.one_group(acc, groups, pipe, "noise"),
        "haze": acc(dev_dm9.haze(HAZE)),
        "one_group_haze": {
            "mean": sum(haze_drop.values()) / len(haze_drop),
            "worst": min(haze_drop.values()),
            "per_group": haze_drop,
        },
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:]:
        record = RunRecord.load(Path(path))
        if not record.get("timestamps", {}).get("finished") or record["dataset"] != "eurosat":
            continue
        cfg = cfg_from_record(record)
        model = build_model(cfg)
        ckpt = run_paths(cfg, record["overrides"]).checkpoints / "final.pt"
        model.load_state_dict(checkpoint.load(ckpt, "cpu")["model"])
        model.to(device).eval()
        pipe = Pipeline(cfg.dataset, device)
        val = load(cfg.dataset, "val", device)
        bf16, bs = cfg.train.bf16 and device.type == "cuda", cfg.train.eval_batch_size
        res = {
            "run_id": record["run_id"],
            "arm": record["arm"],
            "seed": record["seed"],
            "overrides": record["overrides"],
            "epochs": record["train"]["epochs"],
            "split": "val",
            "pure_groups": record.get("realization", {}).get("pure_groups"),
            **evaluate(model, val, pipe, dict(cfg.eurosat["groups"]), bs, bf16),
        }
        b = measure(lambda cfg=cfg: build_model(cfg), input_shape(cfg))
        res["budget"] = {"params": b["params"], "flops": b["flops"]}
        (OUT / f"{record['run_id']}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(
            record["run_id"],
            *(
                round(v, 2)
                for v in (
                    res["clean"],
                    res["one_group_mean_fill"]["mean"],
                    res["two_groups_mean_fill"],
                    res["one_group_noise"]["mean"],
                    res["haze"],
                    res["one_group_haze"]["mean"],
                )
            ),
        )


if __name__ == "__main__":
    main()
