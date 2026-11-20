"""Hydra composition, the config schema, the config hash, and run routing.

Library code receives a frozen `RunCfg`, never a DictConfig. Entrypoints either use
`@hydra.main` (scripts/train.py) or `compose()` here; both go through `to_run_cfg`.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from hydra import compose as hydra_compose
from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
RESULTS = ROOT / "results"
ARMS = {
    "A": ["A-fly", "A-null", "A-ff", "A-free"],
    "B": ["B-fly", "B-null", "B-shuffle"],
    "C": ["C-fly", "C-dense-early", "C-dense-late", "C-null"],
}
FLY_ARM = {p: arms[0] for p, arms in ARMS.items()}
# Overrides that keep a run clean; anything else makes it a dev run.
CLEAN_KEYS = {"arm", "seed", "post_freeze"}
CLEAN_PREFIXES = ("wandb.",)
HASH_EXCLUDE = ("seed", "wandb", "job", "post_freeze")


@dataclass(frozen=True)
class MatchCfg:
    target: str | None = None
    dims: list[str] = field(default_factory=list)
    tol: float = 0.03
    per_seed: bool = False
    knobs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainCfg:
    optimizer: str
    momentum: float
    nesterov: bool
    weight_decay: float
    warmup_epochs: int
    label_smoothing: float
    batch_size: int
    eval_batch_size: int
    grad_clip: float
    timesteps: int
    bf16: bool
    checkpoint_every: int
    epochs: dict[str, int]
    lr_grid: list[float]
    lr: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SegCfg:
    epochs: int
    lr_scale: float
    warmup_epochs: int


@dataclass(frozen=True)
class ConnectomeCfg:
    identity_edge_weight: float
    fold_batchnorm: bool
    calibration_target_layer: float
    theta_sensitivity: list[float]
    edge_class_margin: float
    flow_tol: float
    flow_max_steps: int
    erf_mass: float
    erf_images: int
    ward_k: int
    liketolike_shuffles: int
    liketolike_bootstrap: int


@dataclass(frozen=True)
class WandbCfg:
    mode: str = "online"
    project: str = "flyprior"
    entity: str | None = None


@dataclass(frozen=True)
class RunCfg:
    arm: str
    principle: str
    dataset: str
    model: dict[str, Any]
    match: MatchCfg
    train: TrainCfg
    seg: SegCfg
    connectome: ConnectomeCfg
    seed: int
    job: str = "train"
    post_freeze: bool = False
    wandb: WandbCfg = field(default_factory=WandbCfg)
    matched: dict[str, Any] | None = None
    eurosat: dict[str, Any] | None = None
    # Training options of exploratory dev runs (`+explore.<key>=...`); empty for every arm.
    explore: dict[str, Any] = field(default_factory=dict)


def compose(arm: str, seed: int = 0, overrides: list[str] | tuple = ()) -> DictConfig:
    overrides = [f"arm={arm}", f"seed={seed}", *overrides]
    if GlobalHydra.instance().is_initialized():  # inside @hydra.main (scripts/train.py)
        return hydra_compose("train", overrides=overrides)
    with initialize_config_dir(str(CONFIG_DIR), version_base="1.3"):
        return hydra_compose("train", overrides=overrides)


def _build(cls, data: dict):
    names = {f.name: f.type for f in fields(cls)}
    unknown = set(data) - set(names)
    if unknown:
        raise KeyError(f"{cls.__name__}: unknown config keys {sorted(unknown)}")
    return cls(
        **{
            k: _build(names[k], v) if is_dataclass(names[k]) and isinstance(v, dict) else v
            for k, v in data.items()
        }
    )


def to_run_cfg(cfg: DictConfig) -> RunCfg:
    """Check against the schema (unknown or missing keys raise) and freeze."""
    data = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    data.pop("hydra", None)
    return _build(RunCfg, data)


def config_hash(cfg: DictConfig | RunCfg) -> str:
    """sha256 of the composed, resolved config without seed, wandb, job and post_freeze."""
    data = asdict(cfg if isinstance(cfg, RunCfg) else to_run_cfg(cfg))
    for key in HASH_EXCLUDE:
        data.pop(key, None)
    if not data["explore"]:  # absent from every hash taken before the key existed
        del data["explore"]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def override_key(override: str) -> str:
    return override.split("=", 1)[0].lstrip("+~")


def is_clean(overrides: list[str]) -> bool:
    return all(
        override_key(o) in CLEAN_KEYS or override_key(o).startswith(CLEAN_PREFIXES)
        for o in overrides
    )


@dataclass(frozen=True)
class RunPaths:
    run_id: str
    kind: str  # runs | dev | sweeps | smoke
    record: Path
    checkpoints: Path


def run_paths(cfg: RunCfg, overrides: list[str]) -> RunPaths:
    """Where a run writes. Only clean training runs go to results/runs/."""
    if cfg.job in ("sweep", "smoke"):
        kind = {"sweep": "sweeps", "smoke": "smoke"}[cfg.job]
    else:
        kind = "runs" if is_clean(overrides) else "dev"
    run_id = f"{cfg.arm}-s{cfg.seed}"
    if kind != "runs":
        run_id += f"-{cfg.job}-{config_hash(cfg)[:8]}"
    sub = cfg.explore.get("out_subdir") if kind == "dev" else None
    if sub:  # follow-up option (docs/decisions.md, 20 Nov): record and checkpoints under one folder
        root = RESULTS / "dev" / sub
        return RunPaths(run_id, kind, root / f"{run_id}.json", root / "checkpoints" / run_id)
    return RunPaths(
        run_id, kind, RESULTS / kind / f"{run_id}.json", RESULTS / "checkpoints" / run_id
    )


def cfg_from_record(record: dict) -> RunCfg:
    """The config a run was trained with, recomposed from its record; raises if configs have
    changed since (the hash no longer matches)."""
    extra = [o for o in record["overrides"] if override_key(o) not in ("arm", "seed")]
    cfg = to_run_cfg(compose(record["arm"], record["seed"], extra))
    if config_hash(cfg) != record["config_hash"]:
        raise RuntimeError(f"{record['run_id']}: configs changed since this run was trained")
    return cfg
