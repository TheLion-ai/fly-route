"""Use of the feedback path in trained Principle A dev runs (validation split only).

Usage: python scripts/dev_gates.py results/dev/<run>.json [more records ...]

For each finished run it writes to results/dev_gates/<run_id>.json the learned gate strengths
(if the run has them) and validation top-1 with the feedback term as trained and with it
skipped (`fb_off`). The second number is a diagnostic of whether the trained weights rely on
feedback; BatchNorm statistics downstream were estimated with feedback on. It is not the
no-feedback control, which is a separately trained, FLOPs-matched model (`model.feedback=false`).
"""

import json
import sys
from pathlib import Path

import torch

from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline
from flyprior.eval.classify import top1
from flyprior.models.registry import build_model
from flyprior.train import checkpoint
from flyprior.util.config import RESULTS, cfg_from_record
from flyprior.util.record import RunRecord


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = RESULTS / "dev_gates"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:]:
        record = RunRecord.load(Path(path))
        cfg = cfg_from_record(record)
        model = build_model(cfg)
        ckpt = RESULTS / "checkpoints" / record["run_id"] / "final.pt"
        model.load_state_dict(checkpoint.load(ckpt, "cpu")["model"])
        model.to(device)
        pipe = Pipeline(cfg.dataset, device)
        val = load(cfg.dataset, "val", device)
        bf16, bs = cfg.train.bf16 and device.type == "cuda", cfg.train.eval_batch_size

        res = {"gate_alpha": model.gate_strengths()}
        res["val_top1"] = top1(model, val.x, val.y, pipe, bs, bf16)
        model.fb_off = True
        res["val_top1_fb_off"] = top1(model, val.x, val.y, pipe, bs, bf16)
        res.update(arm=record["arm"], seed=record["seed"], overrides=record["overrides"])
        (out_dir / f"{record['run_id']}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(record["run_id"], res["val_top1"], res["val_top1_fb_off"], res["gate_alpha"])


if __name__ == "__main__":
    main()
