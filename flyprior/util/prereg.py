"""Pre-registration lock for hypotheses.yaml.

The lock is a JSON list of entries. The first entry is the original registration. A later
entry is a re-lock after an amendment: everything outside `amendments:` must be unchanged from
the first entry, earlier amendments must be unchanged, and at least one amendment must be new.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml


class PreregError(RuntimeError):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def fingerprint(path: Path) -> dict:
    raw = path.read_bytes()
    doc = yaml.safe_load(raw)
    amendments = doc.pop("amendments", None) or []
    for a in amendments:
        if not (isinstance(a, dict) and a.get("date") and a.get("reason")):
            raise PreregError(f"every amendment needs a date and a reason: {a!r}")
    return {
        "sha256": _sha(raw),
        "core_sha256": _sha(_canon(doc)),
        "amendments_sha256": [_sha(_canon(a)) for a in amendments],
    }


def next_entry(path: Path, lock: list[dict], git_sha: str) -> dict | None:
    """Return the lock entry to append, or None if the file is locked as it stands."""
    fp = fingerprint(path)
    if lock:
        last = lock[-1]
        if fp["sha256"] == last["sha256"]:
            return None
        if fp["core_sha256"] != lock[0]["core_sha256"]:
            raise PreregError("hypotheses changed outside amendments:; add an amendment instead")
        prev, cur = last["amendments_sha256"], fp["amendments_sha256"]
        if cur[: len(prev)] != prev:
            raise PreregError("an existing amendment was edited or removed")
        if len(cur) == len(prev):
            raise PreregError("file changed but no amendment was added")
    return {**fp, "git_sha": git_sha, "utc": datetime.now(UTC).isoformat(timespec="seconds")}


def verify(path: Path, lock_path: Path) -> None:
    lock = json.loads(lock_path.read_text())
    if fingerprint(path)["sha256"] != lock[-1]["sha256"]:
        raise PreregError(f"{path.name} does not match the latest entry in {lock_path.name}")
