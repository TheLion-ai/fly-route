"""Anytime prediction and feedback gain of trained Principle A dev runs (validation split only).

Usage: python scripts/dev_anytime.py results/dev/<run>.json [more records ...]

For each finished run it writes results/dev_anytime/<run_id>.json (docs/decisions.md, 17 Nov):

- `per_step`: validation top-1 after step k, k = 1..T. The head reads stage 3 after step k with
  the weights and the per-step BatchNorm statistics of the trained model (`timesteps` is
  shortened, nothing else changes). Models without steps (the plain A-ff) have the final
  accuracy only.
- `feedback_gain`: the outputs of the feedback blocks are multiplied by 1 + eps; the gain is the
  mean over validation images of ||dlogits|| / (eps * ||logits||), in float32. With two steps
  the feedback path is not closed inside the horizon, so this is an empirical perturbation gain
  and not a loop eigenvalue. It is 0.0 for a model without feedback blocks and null for a model
  without steps.
"""

import json
import sys
from pathlib import Path

import torch

from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline, batches
from flyprior.eval.classify import top1
from flyprior.models.registry import build_model
from flyprior.train import checkpoint
from flyprior.util.config import RESULTS, cfg_from_record
from flyprior.util.record import RunRecord

EPS = 0.05


def per_step_top1(model, split, pipe, bs: int, bf16: bool) -> list[float]:
    """Top-1 after each step; `timesteps` is restored afterwards."""
    total = model.timesteps
    try:
        out = []
        for k in range(1, total + 1):
            model.timesteps = k
            out.append(top1(model, split.x, split.y, pipe, bs, bf16))
    finally:
        model.timesteps = total
    return out


@torch.no_grad()
def feedback_gain(model, split, pipe, bs: int, eps: float = EPS) -> float:
    """Mean relative change of the logits per unit relative change of the feedback signal."""
    if not len(model.fb):
        return 0.0
    model.eval()
    scale = [1.0]
    hooks = [blk.register_forward_hook(lambda m, i, o: o * scale[0]) for blk in model.fb]
    try:
        gains = []
        for idx in batches(len(split.y), bs, split.x.device):
            x = pipe.normalize(split.x[idx])
            scale[0] = 1.0
            base = model(x).float()
            scale[0] = 1.0 + eps
            moved = model(x).float()
            gains.append((moved - base).norm(dim=1) / (eps * base.norm(dim=1)))
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(gains).mean().item()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = RESULTS / "dev_anytime"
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

        res = {"final": top1(model, val.x, val.y, pipe, bs, bf16)}
        if hasattr(model, "timesteps"):
            res["per_step"] = per_step_top1(model, val, pipe, bs, bf16)
            res["feedback_gain"] = feedback_gain(model, val, pipe, bs)
        else:
            res["per_step"], res["feedback_gain"] = [res["final"]], None
        res.update(arm=record["arm"], seed=record["seed"], overrides=record["overrides"])
        (out_dir / f"{record['run_id']}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(record["run_id"], [round(a, 2) for a in res["per_step"]], res["feedback_gain"])


if __name__ == "__main__":
    main()
