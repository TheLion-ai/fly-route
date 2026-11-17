"""Model construction from a RunCfg. The structure RNG is seeded from the run seed."""

from torch import nn

from flyprior.data.transforms import RGB_STATS
from flyprior.models.backbone import PlainNet
from flyprior.models.principle_a import PrincipleA
from flyprior.models.principle_a2 import PrincipleA2
from flyprior.models.principle_b import MultiRes
from flyprior.models.principle_c import BandTowers, LateFusion
from flyprior.models.principle_c2 import BranchTowers
from flyprior.util.config import RunCfg
from flyprior.util.seed import structure_rng

# dataset -> (input channels, classes, input side)
DATASETS = {"cifar100": (3, 100, 32), "tiny_imagenet": (3, 200, 64), "eurosat": (13, 10, 64)}
TYPES = {
    "principle_a": PrincipleA,
    "principle_a2": PrincipleA2,
    "plain": PlainNet,
    "multires": MultiRes,
    "band_towers": BandTowers,
    "branch_towers": BranchTowers,
    "late_fusion": LateFusion,
}


def model_kwargs(cfg: RunCfg, seed: int, knobs: dict | None = None) -> tuple[str, dict]:
    """Model type and constructor arguments: the arm's `model:` block, then its matched
    per-seed knobs, then explicit `knobs` (used by the matcher while searching)."""
    kw = dict(cfg.model)
    kind = kw.pop("type")
    if cfg.matched and cfg.matched.get("per_seed") and knobs is None:
        kw.update(cfg.matched["per_seed"][seed]["knobs"])
    kw.update(knobs or {})
    if kind == "principle_a":
        kw["timesteps"] = cfg.train.timesteps
    if kw.get("front"):
        kw["front_stats"] = RGB_STATS[cfg.dataset]
    if kind in ("band_towers", "branch_towers", "late_fusion"):
        kw["bands"] = dict(cfg.eurosat["groups"])
    if kind in ("band_towers", "branch_towers"):
        kw["pure"] = list(cfg.eurosat["pure"])
    return kind, kw


def build_model(cfg: RunCfg, seed: int | None = None, knobs: dict | None = None) -> nn.Module:
    seed = cfg.seed if seed is None else seed
    in_ch, n_cls, _ = DATASETS[cfg.dataset]
    kind, kw = model_kwargs(cfg, seed, knobs)
    return TYPES[kind](in_ch=in_ch, num_classes=n_cls, gen=structure_rng(seed), **kw)


def input_shape(cfg: RunCfg) -> tuple[int, int, int, int]:
    in_ch, _, side = DATASETS[cfg.dataset]
    return (1, in_ch, side, side)
