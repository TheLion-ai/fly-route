"""Validation-split evaluation and mechanism diagnostics of Principle C runs (never the test set).

Usage: python scripts/dev_c.py results/dev/<run>.json results/runs/C-fly-s0.json [...]

For each finished EuroSAT record it writes results/dev_c/<run_id>.json with, all on the validation
images: clean top-1; the band-dropout protocol of `flyprior/eval/robustness.py` (every group and
every pair, their means and worst cases); the brightness and contrast protocol below; and, for
models with towers, the diagnostics of docs/decisions.md (17 Nov): a linear probe on each tower's
frozen pooled features, the accuracy lost when a tower's features are replaced by their training
mean, interventions on the shared branch, the bottleneck and the reception gates, learned gate
values and message scale, and each tower's effective number of input groups from input gradients.

Brightness and contrast protocol (fixed 17 Nov, the same for every model). On band intensities
i (normalization undone), all 13 bands at once: gain i' = g * i for g in GAINS; contrast
i' = m + c * (i - m) for c in CONTRASTS, with m the image's per-band spatial mean.
"""

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from flyprior.budget.count import measure
from flyprior.data.datasets import load
from flyprior.data.transforms import Pipeline, batches
from flyprior.eval.classify import top1
from flyprior.eval.robustness import band_dropout
from flyprior.models.principle_c import GROUP_NAMES
from flyprior.models.registry import build_model, input_shape
from flyprior.train import checkpoint
from flyprior.util.config import RESULTS, cfg_from_record
from flyprior.util.record import RunRecord

GAINS = (0.6, 0.8, 1.25, 1.6)
CONTRASTS = (0.4, 0.7, 1.4)


def brightness_contrast(acc, pipe) -> dict:
    def gain(g):
        return lambda xn: ((xn * pipe.std + pipe.mean) * g - pipe.mean) / pipe.std

    def contrast(c):
        def f(xn):
            i = xn * pipe.std + pipe.mean
            m = i.mean(dim=(2, 3), keepdim=True)
            return (m + c * (i - m) - pipe.mean) / pipe.std

        return f

    per = {f"gain_{g}": acc(gain(g)) for g in GAINS}
    per.update({f"contrast_{c}": acc(contrast(c)) for c in CONTRASTS})
    return {"mean": sum(per.values()) / len(per), "worst": min(per.values()), "per_condition": per}


@torch.no_grad()
def tower_features(model, split, pipe, bs: int, bf16: bool, transform=None) -> torch.Tensor:
    """(towers, images, width) pooled features in eval mode."""
    model.eval()
    out = []
    for idx in batches(len(split.y), bs, split.x.device):
        x = pipe.normalize(split.x[idx])
        if transform is not None:
            x = transform(x)
        with torch.autocast(x.device.type, torch.bfloat16, enabled=bf16):
            out.append(torch.stack(model.features(x)).float())
    return torch.cat(out, dim=1)


def probe(ftr: torch.Tensor, ytr: torch.Tensor, fva: torch.Tensor, yva: torch.Tensor) -> float:
    """Validation top-1 of multinomial logistic regression on standardized frozen features.
    Fitted on the CPU: L-BFGS makes many tiny updates, which crawl on a GPU shared with training."""
    ftr, ytr, fva, yva = (t.cpu() for t in (ftr, ytr, fva, yva))
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fva = (ftr - mu) / sd, (fva - mu) / sd
    w = torch.zeros(ftr.shape[1], int(ytr.max()) + 1, device=ftr.device, requires_grad=True)
    b = torch.zeros(w.shape[1], device=ftr.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(ftr @ w + b, ytr) + 1e-4 * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return 100.0 * ((fva @ w + b).argmax(1) == yva).float().mean().item()


def group_attribution(model, x: torch.Tensor) -> list[dict]:
    """Per tower: share of the absolute input gradient of its summed features in each band
    group, and exp(entropy) of that share (the effective number of input groups)."""
    model.eval()
    out = []
    for k in range(len(model.features(x[:2]))):
        xg = x.clone().requires_grad_(True)
        model.features(xg)[k].sum().backward()
        g = xg.grad.abs().sum(dim=(0, 2, 3))
        share = torch.stack([g[idx].sum() for idx in model.band_idx])
        share = share / share.sum()
        ent = -(share * torch.log(share.clamp_min(1e-12))).sum().item()
        out.append({"share": dict(zip(GROUP_NAMES, share.tolist())), "effective": math.exp(ent)})
    return out


def diagnostics(model, cfg, train, val, pipe, acc, bs: int, bf16: bool) -> dict:
    groups = dict(cfg.eurosat["groups"])

    def drop(name):
        def f(x):
            x = x.clone()
            x[:, groups[name]] = 0.0
            return x

        return f

    ftr, fva = (tower_features(model, s, pipe, bs, bf16) for s in (train, val))
    names = model.realization.get("towers") or model.realization.get("gate_matrix")
    names = names or [[g] for g in GROUP_NAMES]  # late fusion: one tower per group
    if isinstance(names[0][0], int):  # gate-matrix rows
        names = [[GROUP_NAMES[j] for j in range(5) if row[j]] for row in names]
    res = {"towers": names}
    res["probe"] = [probe(ftr[k], train.y, fva[k], val.y) for k in range(len(ftr))]
    res["probe_all"] = probe(
        ftr.transpose(0, 1).flatten(1), train.y, fva.transpose(0, 1).flatten(1), val.y
    )

    # Mean ablation of one tower at the classifier, on clean images and with visible dropped.
    def head_acc(f):
        return (
            100.0
            * (model.fc(f.transpose(0, 1).flatten(1)).argmax(1) == val.y).float().mean().item()
        )

    with torch.no_grad():
        model.float()
        fvis = tower_features(model, val, pipe, bs, bf16, drop("visible"))
        mean = ftr.mean(1, keepdim=True)
        res["ablate_tower"], res["ablate_tower_visible_dropped"] = [], []
        for k in range(len(ftr)):
            for src, key in ((fva, "ablate_tower"), (fvis, "ablate_tower_visible_dropped")):
                f = src.clone()
                f[k] = mean[k]
                res[key].append(head_acc(f))
        res["head_clean"], res["head_visible_dropped"] = head_acc(fva), head_acc(fvis)

    if hasattr(model, "cut"):  # BranchTowers: interventions on its paths
        res["cut"] = {}
        cuts = ["mix", "bottleneck"] + (["recv"] if hasattr(model, "recv") else [])
        for c in cuts:
            model.cut = {c}
            res["cut"][c] = {"clean": acc(None), **{f"drop_{g}": acc(drop(g)) for g in groups}}
        model.cut = set()
        res["gates"] = model.gate_values()
        model.trace = {}
        with torch.no_grad(), torch.autocast(val.x.device.type, torch.bfloat16, enabled=bf16):
            model.eval()
            model.features(pipe.normalize(val.x[:bs]))
        res["trace"], model.trace = model.trace, None
    res["attribution"] = group_attribution(model, pipe.normalize(val.x[:256]))
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = RESULTS / "dev_c"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:]:
        record = RunRecord.load(Path(path))
        if not record.get("timestamps", {}).get("finished") or record["dataset"] != "eurosat":
            continue
        cfg = cfg_from_record(record)
        model = build_model(cfg)
        ckpt = RESULTS / "checkpoints" / record["run_id"] / "final.pt"
        model.load_state_dict(checkpoint.load(ckpt, "cpu")["model"])
        model.to(device)
        pipe = Pipeline(cfg.dataset, device)
        val = load(cfg.dataset, "val", device)
        bf16, bs = cfg.train.bf16 and device.type == "cuda", cfg.train.eval_batch_size

        def acc(transform, model=model, val=val, pipe=pipe, bs=bs, bf16=bf16):
            return top1(model, val.x, val.y, pipe, bs, bf16, transform)

        drop = band_dropout(model, val, pipe, dict(cfg.eurosat["groups"]), bs, bf16)
        aux = sum(p.numel() for p in model.aux.parameters()) if hasattr(model, "aux") else 0
        budget = measure(lambda cfg=cfg: build_model(cfg), input_shape(cfg))
        res = {
            "run_id": record["run_id"],
            "arm": record["arm"],
            "seed": record["seed"],
            "overrides": record["overrides"],
            "epochs": record["train"]["epochs"],
            "split": "val",
            "clean": acc(None),
            "one_group": drop["one_group"]["mean"],
            "one_group_worst": min(drop["one_group"]["per_group"].values()),
            "two_groups": drop["two_groups"]["mean"],
            "two_groups_worst": min(drop["two_groups"]["per_pair"].values()),
            "band_dropout": drop,
            "brightness_contrast": brightness_contrast(acc, pipe),
            "budget": {
                "params_inference": budget["params"] - aux,
                "params_aux": aux,
                "flops": budget["flops"],
            },
            "train_wall_s": record["train"]["wall_s"],
            "device": record["train"]["device"],
        }
        if hasattr(model, "features"):
            train = load(cfg.dataset, "train", device)
            res["diagnostics"] = diagnostics(model, cfg, train, val, pipe, acc, bs, bf16)
        (out_dir / f"{record['run_id']}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(
            record["run_id"],
            {k: round(res[k], 2) for k in ("clean", "one_group", "one_group_worst", "two_groups")},
            round(res["brightness_contrast"]["mean"], 2),
        )


if __name__ == "__main__":
    main()
