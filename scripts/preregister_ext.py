"""Lock an exploratory hypotheses file in its .lock and commit the lock.

Usage: python scripts/preregister_ext.py [hypotheses_ext.yaml | hypotheses_ext2.yaml]

Run once per file, after it is committed and before stage 1. The file has no
`amendments:`, so any later change is refused by `flyprior.util.prereg.next_entry`.
"""

import json
import subprocess
import sys
from pathlib import Path

from loguru import logger

from flyprior.util.prereg import PreregError, next_entry

ROOT = Path(__file__).resolve().parents[1]
HYP = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "hypotheses_ext.yaml")
LOCK = HYP.with_suffix(".lock")


def git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def main() -> None:
    if git("status", "--porcelain", "--", HYP.name, LOCK.name):
        sys.exit(f"commit {HYP.name} before locking")
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else []
    try:
        entry = next_entry(HYP, lock, git("rev-parse", "HEAD"))
    except PreregError as e:
        sys.exit(str(e))
    if entry is None:
        logger.info(f"{HYP.name} is already locked as it stands")
        return
    lock.append(entry)
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    git("add", LOCK.name)
    git(
        "commit",
        "-m",
        f"Lock: {HYP.name} sha256 {entry['sha256'][:12]}\n\n"
        "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>",
    )
    logger.info(f"locked at {entry['utc']}, git sha {entry['git_sha'][:12]}")


if __name__ == "__main__":
    main()
