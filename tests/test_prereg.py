from pathlib import Path

import pytest

from flyprior.util.prereg import PreregError, next_entry, verify

ROOT = Path(__file__).resolve().parents[1]

BASE = """\
version: 2
hypotheses:
  - id: A1
    threshold: 0.5
amendments: []
"""


def test_lock_matches_hypotheses():
    verify(ROOT / "hypotheses.yaml", ROOT / "hypotheses.lock")


def _lock(path: Path, text: str, lock: list) -> list:
    path.write_text(text)
    entry = next_entry(path, lock, "sha")
    return lock + [entry] if entry else lock


def test_relock_requires_amendment(tmp_path):
    p = tmp_path / "h.yaml"
    lock = _lock(p, BASE, [])
    assert next_entry(p, lock, "sha") is None

    with pytest.raises(PreregError, match="outside amendments"):
        _lock(p, BASE.replace("0.5", "0.4"), lock)

    with pytest.raises(PreregError, match="no amendment"):
        _lock(p, BASE + "# comment\n", lock)

    with pytest.raises(PreregError, match="date and a reason"):
        _lock(p, BASE.replace("amendments: []", "amendments:\n  - reason: x"), lock)

    amended = BASE.replace(
        "amendments: []", "amendments:\n  - {date: 2026-11-09, reason: x, change: y}"
    )
    lock = _lock(p, amended, lock)
    assert len(lock) == 2

    with pytest.raises(PreregError, match="edited or removed"):
        _lock(p, amended.replace("change: y", "change: z"), lock)
