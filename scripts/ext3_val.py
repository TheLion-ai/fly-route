"""Validation evaluation of the group-dropout study (hypotheses_ext3.yaml). Not the test set.

Usage: python scripts/ext3_val.py results/runs/C-fly-gd-s0.json [...]

For each finished run it evaluates the FINAL-epoch checkpoint (final.pt) on the validation split
with the code of flyprior/eval/robustness.py (clean top-1; one group dropped, mean and worst; two
groups dropped; the dropped group filled with its training mean) and the extra conditions of
scripts/dev_late_mix.py (one group replaced by N(0, 1) noise, seed 1234; haze of +0.5 standard
deviation on every band with one group dropped), plus the effective number of input band groups
per tower (the input-gradient measure of scripts/dev_c.py, on the first 256 validation images).
Writes results/ext3/val/<run_id>.json.
"""

import importlib.util
import json
import sys
from pathlib import Path

import torch

from flyprior.budget.count import measure
from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline
from flyprior.models.registry import build_model, input_shape
from flyprior.train import checkpoint
from flyprior.util.config import RESULTS, cfg_from_record, run_paths
from flyprior.util.record import RunRecord

ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS / "ext3" / "val"


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    dev_c, late = script("dev_c"), script("dev_late_mix")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:]:
        record = RunRecord.load(Path(path))
        if record["kind"] != "runs" or not record.get("timestamps", {}).get("finished"):
            print("skipped (not a finished clean run):", path)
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
            "epochs": record["train"]["epochs"],
            "split": "val",
            "checkpoint": "final.pt (final epoch)",
            **late.evaluate(model, val, pipe, dict(cfg.eurosat["groups"]), bs, bf16),
            "attribution": dev_c.group_attribution(model, pipe.normalize(val.x[:256]))
            if hasattr(model, "features") and hasattr(model, "band_idx")
            else None,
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
                )
            ),
        )


if __name__ == "__main__":
    main()
