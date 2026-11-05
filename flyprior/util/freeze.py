"""The opt-in design freeze (CLAUDE.md rule 2, SPEC section 15.2).

`configs/frozen.lock` holds the config hash of every arm and the sha256 of every file under
configs/. Without the lock everything runs and records carry `frozen: false`. With it, a run
whose composed config differs from the lock is refused unless `post_freeze=true`.
"""

import hashlib
import json
from pathlib import Path

from flyprior.util.config import CONFIG_DIR, ROOT, RunCfg, config_hash

LOCK = CONFIG_DIR / "frozen.lock"


class FrozenError(RuntimeError):
    pass


def config_files() -> dict[str, str]:
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(CONFIG_DIR.rglob("*.yaml"))
    }


def read_lock() -> dict | None:
    return json.loads(LOCK.read_text()) if LOCK.exists() else None


def freeze_status(cfg: RunCfg) -> bool:
    """True if this run matches the freeze lock, False if there is no lock. Raises if it
    differs from the lock and `post_freeze` is not set."""
    lock = read_lock()
    if lock is None:
        return False
    if lock["arms"].get(cfg.arm) == config_hash(cfg):
        return True
    if cfg.post_freeze:
        return False
    raise FrozenError(
        f"{cfg.arm}: config differs from configs/frozen.lock; pass "
        "post_freeze=true to run it anyway (excluded from tables)"
    )


def diff_against_lock(lock: dict, hashes: dict[str, str]) -> list[str]:
    """Differences between the lock and current arm hashes and config files."""
    out = [f"arm {a}: hash changed" for a, h in lock["arms"].items() if hashes.get(a) != h]
    files = config_files()
    for f in sorted(set(lock["files"]) | set(files)):
        if lock["files"].get(f) != files.get(f):
            out.append(f"file {f}: {'added' if f not in lock['files'] else 'changed or removed'}")
    return out


def lock_path() -> Path:
    return LOCK
