"""Validation-split evaluation of the Dm9 screen (docs/decisions.md, 20 Nov). Never the test set.

Usage: python scripts/dev_dm9.py results/dev/c_dm9/<run>.json [...]

For each finished EuroSAT record it writes results/dev/c_dm9/eval/<run_id>.json: clean top-1; the
band-dropout protocol of `flyprior/eval/robustness.py` (fill with the training mean, every group
and every pair); the same one-group protocol with the untrained fills below; global shifts of all
bands; the brightness and contrast protocol of scripts/dev_c.py; the learned coefficients of the
Dm9 pool; the effective number of input groups of each tower (dev_c's input-gradient measure).

Untrained fills of a dropped group, all in normalized units (fixed 20 Nov, before any run):
- mean: 0, the training mean (the fill of every earlier screen and of training with group dropout);
- raw_zero: raw intensity 0, i.e. (0 - mean_b) / std_b band by band;
- noise: i.i.d. N(0, 1) per pixel and band, from a generator seeded NOISE_SEED for every
  condition, so every model sees the same noise.
Global shifts, applied to all 13 bands with normalization undone: gain i' = g * i for g in
GAIN_SHIFTS; haze, an additive shift of HAZE standard deviations of each band.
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
from flyprior.models.principle_c import GROUP_NAMES
from flyprior.models.registry import build_model, input_shape
from flyprior.train import checkpoint
from flyprior.util.config import RESULTS, cfg_from_record, run_paths
from flyprior.util.record import RunRecord

ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS / "dev" / "c_dm9" / "eval"
NOISE_SEED = 1234
GAIN_SHIFTS = (0.7, 1.3)
HAZE = 0.5
FILLS = ("raw_zero", "noise")

_spec = importlib.util.spec_from_file_location("dev_c", ROOT / "scripts" / "dev_c.py")
dev_c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dev_c)


def drop_fill(idx: list[int], kind: str, pipe):
    """Transform of a normalized batch: the channels `idx` replaced by the fill `kind`."""
    gen = {}

    def f(x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        if kind == "raw_zero":
            x[:, idx] = (-pipe.mean / pipe.std)[:, idx]
        elif kind == "noise":
            if "g" not in gen:
                gen["g"] = torch.Generator(device=x.device).manual_seed(NOISE_SEED)
            x[:, idx] = torch.randn(x[:, idx].shape, generator=gen["g"], device=x.device)
        else:
            raise ValueError(kind)
        return x

    return f


def gain(g: float, pipe):
    return lambda xn: ((xn * pipe.std + pipe.mean) * g - pipe.mean) / pipe.std


def haze(delta: float):
    return lambda xn: xn + delta  # delta standard deviations of every band, in normalized units


def one_group(acc, groups, pipe, kind: str) -> dict:
    per = {g: acc(drop_fill(groups[g], kind, pipe)) for g in groups}
    return {"mean": sum(per.values()) / len(per), "worst": min(per.values()), "per_group": per}


def coefficients(model) -> list[dict] | None:
    if getattr(model, "dm9", None) is None:
        return None
    out = []
    for name, a in zip(GROUP_NAMES, model.dm9.coef):
        a = a.detach().float().cpu()
        out.append(
            {
                "tower": name,
                "mean": a.mean().item(),
                "mean_abs": a.abs().mean().item(),
                "max_abs": a.abs().max().item(),
                "frac_positive": (a > 0).float().mean().item(),
            }
        )
    return out


def evaluate(model, val, pipe, groups: dict, bs: int, bf16: bool) -> dict:
    def acc(transform):
        return top1(model, val.x, val.y, pipe, bs, bf16, transform)

    drop = band_dropout(model, val, pipe, groups, bs, bf16)
    res = {
        "clean": acc(None),
        "one_group_mean_fill": {
            "mean": drop["one_group"]["mean"],
            "worst": min(drop["one_group"]["per_group"].values()),
            "per_group": drop["one_group"]["per_group"],
        },
        "two_groups_mean_fill": drop["two_groups"]["mean"],
    }
    for kind in FILLS:
        res[f"one_group_{kind}"] = one_group(acc, groups, pipe, kind)
    res["shifts"] = {f"gain_{g}": acc(gain(g, pipe)) for g in GAIN_SHIFTS}
    res["shifts"][f"haze_{HAZE}"] = acc(haze(HAZE))
    res["brightness_contrast"] = dev_c.brightness_contrast(acc, pipe)
    return res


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
            **evaluate(model, val, pipe, dict(cfg.eurosat["groups"]), bs, bf16),
            "coefficients": coefficients(model),
            "attribution": dev_c.group_attribution(model, pipe.normalize(val.x[:256]))
            if hasattr(model, "features")
            else None,
        }
        b = measure(lambda cfg=cfg: build_model(cfg), input_shape(cfg))
        res["budget"] = {"params": b["params"], "flops": b["flops"]}
        (OUT / f"{record['run_id']}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(
            record["run_id"],
            round(res["clean"], 2),
            round(res["one_group_mean_fill"]["mean"], 2),
            round(res["two_groups_mean_fill"], 2),
            round(res["one_group_raw_zero"]["mean"], 2),
            round(res["one_group_noise"]["mean"], 2),
        )


if __name__ == "__main__":
    main()
