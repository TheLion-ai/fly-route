"""Train one run.

Usage: python scripts/train.py arm=A-fly seed=0

Only `arm`, `seed`, `wandb.*` and `post_freeze` keep a run clean (results/runs/). Any other
override makes a dev run (results/dev/); `job=sweep|smoke` writes to results/sweeps|smoke/.
"""

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from flyprior.train.loop import train
from flyprior.util.config import run_paths, to_run_cfg
from flyprior.util.seed import SEEDS


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(dcfg: DictConfig) -> None:
    overrides = list(HydraConfig.get().overrides.task)
    cfg = to_run_cfg(dcfg)
    paths = run_paths(cfg, overrides)
    if paths.kind == "runs" and cfg.seed not in SEEDS:
        raise SystemExit(f"clean runs use seeds {SEEDS}; got {cfg.seed}")
    train(cfg, paths, overrides)


if __name__ == "__main__":
    main()
