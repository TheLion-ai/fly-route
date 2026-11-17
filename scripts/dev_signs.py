"""Where does the inhibitory share of Principle A's feedback come from? (validation split only)

Usage: python scripts/dev_signs.py results/dev/<A-fly run>.json [more records ...]

Docs/decisions.md, 17 Nov (sign note). For a trained model and for a fresh model of the same
config and seed it writes results/dev_signs/<run_id>.json with, for the feedback path:

- `structural`: fraction of feedback-gate channels that are subtractive or divisive. The kinds are
  fixed buffers of the gate, so training cannot change them.
- `weight_graph`: the block-level inhibitory fraction of the feedback class from
  `flyprior.connectome.analysis.analyze` (BatchNorm gamma times the kernel sum), trained and fresh.
- `drive`: per feedback gate and step, the fraction of channels where feedback lowers the mean
  pre-BatchNorm drive on validation images (output of the gate minus its input u).
  `lowered_by_kind` splits that fraction by gate kind (additive, subtractive, divisive).
- `after_bn`: the same direction after the sign of the stage's BatchNorm weight at that step.
"""

import json
import sys
from pathlib import Path

import torch

from flyprior.connectome.analysis import analyze
from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline, batches
from flyprior.models.registry import build_model
from flyprior.train import checkpoint
from flyprior.util.config import RESULTS, cfg_from_record
from flyprior.util.record import RunRecord

N_IMAGES = 1000


def structural(model) -> float:
    counts = [g.counts() for g in model.fb_gate]
    n = sum(sum(c.values()) for c in counts)
    return sum(c["sub"] + c["div"] for c in counts) / n


@torch.no_grad()
def drive_effect(model, images: torch.Tensor, bs: int) -> dict:
    """Mean change of each channel's drive by the feedback gate, per gate and call (step - 1)."""
    model.eval()
    calls = {s: 0 for s in range(len(model.fb_gate))}
    sums: dict[tuple[int, int], torch.Tensor] = {}
    n_batches = 0

    def hook_for(s):
        def hook(module, inputs, out):
            k = (s, calls[s])
            calls[s] += 1
            sums[k] = sums.get(k, 0) + (out - inputs[0]).float().mean(dim=(0, 2, 3))

        return hook

    hooks = [g.register_forward_hook(hook_for(s)) for s, g in enumerate(model.fb_gate)]
    try:
        for idx in batches(len(images), bs, images.device):
            for s in calls:
                calls[s] = 0
            model(images[idx])
            n_batches += 1
    finally:
        for h in hooks:
            h.remove()
    res = {}
    for (s, c), total in sorted(sums.items()):
        delta = total / n_batches
        gamma_sign = torch.sign(model.bn[s][c + 1].weight.detach().float())
        kinds = model.fb_gate[s].kinds.to(delta.device)
        res[f"stage{s + 1}_step{c + 2}"] = {
            "drive_lowered": (delta < 0).float().mean().item(),
            "after_bn_lowered": (delta * gamma_sign < 0).float().mean().item(),
            "negative_bn_weight": (gamma_sign < 0).float().mean().item(),
            "channels": delta.numel(),
            # fraction lowered within each gate kind: additive, subtractive, divisive
            "lowered_by_kind": {
                name: (delta[kinds == k] < 0).float().mean().item()
                for k, name in enumerate(("add", "sub", "div"))
                if (kinds == k).any()
            },
        }
    return res


def weight_graph(model, cfg) -> float | None:
    return analyze(model, cfg)["inhibitory_fraction"]["fb"]


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = RESULTS / "dev_signs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:]:
        record = RunRecord.load(Path(path))
        cfg = cfg_from_record(record)
        fresh = build_model(cfg)
        trained = build_model(cfg)
        ckpt = RESULTS / "checkpoints" / record["run_id"] / "final.pt"
        trained.load_state_dict(checkpoint.load(ckpt, "cpu")["model"])
        val = load(cfg.dataset, "val", device)
        images = Pipeline(cfg.dataset, device).normalize(val.x[:N_IMAGES])
        res = {"structural": structural(trained), "structural_fresh": structural(fresh)}
        res["weight_graph"] = {
            "fresh": weight_graph(fresh, cfg),
            "trained": weight_graph(trained, cfg),
        }
        res["drive"] = {
            "fresh": drive_effect(fresh.to(device), images, cfg.train.eval_batch_size),
            "trained": drive_effect(trained.to(device), images, cfg.train.eval_batch_size),
        }
        res.update(arm=record["arm"], seed=record["seed"], overrides=record["overrides"])
        (out_dir / f"{record['run_id']}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(record["run_id"], json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
