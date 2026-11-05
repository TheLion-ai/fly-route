"""Opt-in design freeze (CLAUDE.md rule 2, SPEC section 15.2).

Usage: python scripts/freeze.py

Requires: a clean working tree, one learning rate per dataset in configs/harness.lr.yaml,
EuroSAT groups derived from the data (not the provisional file), and a passing budget check
for all three principles. Writes configs/frozen.lock, commits it, and tags `design-freeze`.
From then on every training run is checked against the lock.
"""

import json
import subprocess
import sys

from loguru import logger

from flyprior.util.config import ARMS, ROOT, compose, config_hash, to_run_cfg
from flyprior.util.freeze import LOCK, config_files
from flyprior.util.record import now


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    if LOCK.exists():
        sys.exit(f"{LOCK} already exists; the design is frozen")
    if git("status", "--porcelain"):
        sys.exit("commit or stash every change first; the lock records the commit")
    cfg = to_run_cfg(compose("C-fly", 0))
    missing = {"cifar100", "tiny_imagenet", "eurosat"} - set(cfg.train.lr)
    if missing:
        sys.exit(f"no swept learning rate for {sorted(missing)}; run scripts/sweep_lr.py")
    if cfg.eurosat.get("provisional"):
        sys.exit("configs/eurosat_groups.yaml is provisional; run scripts/group_eurosat_bands.py")
    for p in ARMS:
        if subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_match.py"), "--principle", p], cwd=ROOT
        ).returncode:
            sys.exit(f"budget check failed for principle {p}")
    arms = {arm: config_hash(to_run_cfg(compose(arm, 0))) for p in ARMS for arm in ARMS[p]}
    LOCK.write_text(
        json.dumps(
            {
                "utc": now(),
                "git_sha": git("rev-parse", "HEAD"),
                "arms": arms,
                "files": config_files(),
            },
            indent=1,
        )
        + "\n"
    )
    git("add", str(LOCK.relative_to(ROOT)))
    git("commit", "-m", "Design freeze: configs/frozen.lock")
    git("tag", "design-freeze")
    logger.info(f"frozen at {git('rev-parse', 'HEAD')[:12]}; tag design-freeze")


if __name__ == "__main__":
    main()
