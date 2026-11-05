"""Write or extend hypotheses.lock and commit it.

Run once to register, and again only after adding an entry under `amendments:` in
hypotheses.yaml. hypotheses.yaml must be committed first, so the recorded git sha is the
commit that contains the locked text.
"""

import json
import subprocess
import sys
from pathlib import Path

from loguru import logger

from flyprior.util.prereg import PreregError, next_entry

ROOT = Path(__file__).resolve().parents[1]
HYP = ROOT / "hypotheses.yaml"
LOCK = ROOT / "hypotheses.lock"


def git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def main() -> None:
    if git("status", "--porcelain", "--", HYP.name, LOCK.name):
        sys.exit("commit hypotheses.yaml (and nothing else in the lock) before locking")
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else []
    try:
        entry = next_entry(HYP, lock, git("rev-parse", "HEAD"))
    except PreregError as e:
        sys.exit(str(e))
    if entry is None:
        logger.info("hypotheses.yaml is already locked as it stands")
        return
    lock.append(entry)
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    git("add", LOCK.name)
    kind = "Lock" if len(lock) == 1 else f"Re-lock after amendment {len(lock) - 1}"
    git("commit", "-m", f"{kind}: hypotheses.yaml sha256 {entry['sha256'][:12]}")
    logger.info(f"{kind.lower()} at {entry['utc']}, git sha {entry['git_sha'][:12]}")


if __name__ == "__main__":
    main()
