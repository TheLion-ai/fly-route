"""Compare the current configs with configs/frozen.lock.

Usage: python scripts/check_frozen.py

No lock: prints "unfrozen" and exits 0 (the freeze is opt-in). With a lock: lists every arm
whose composed config hash changed and every config file added, changed or removed, and
exits 1 if there is any.
"""

import sys

from flyprior.util.config import ARMS, compose, config_hash, to_run_cfg
from flyprior.util.freeze import diff_against_lock, read_lock


def main() -> None:
    lock = read_lock()
    if lock is None:
        print("unfrozen: no configs/frozen.lock")
        return
    hashes = {arm: config_hash(to_run_cfg(compose(arm, 0))) for p in ARMS for arm in ARMS[p]}
    diffs = diff_against_lock(lock, hashes)
    if diffs:
        print("differs from configs/frozen.lock:\n  " + "\n  ".join(diffs))
        sys.exit(1)
    print(f"frozen and unchanged since {lock['utc']} ({lock['git_sha'][:12]})")


if __name__ == "__main__":
    main()
