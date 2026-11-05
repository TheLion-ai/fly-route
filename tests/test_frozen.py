import json

import pytest

from flyprior.util import freeze
from flyprior.util.config import ARMS, compose, config_hash, to_run_cfg


def test_unfrozen_without_a_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze, "LOCK", tmp_path / "frozen.lock")
    assert freeze.freeze_status(to_run_cfg(compose("A-fly", 0))) is False


def test_lock_is_enforced_once_written(tmp_path, monkeypatch):
    lock = tmp_path / "frozen.lock"
    monkeypatch.setattr(freeze, "LOCK", lock)
    arms = {a: config_hash(to_run_cfg(compose(a, 0))) for p in ARMS for a in ARMS[p]}
    lock.write_text(
        json.dumps({"utc": "x", "git_sha": "x", "arms": arms, "files": freeze.config_files()})
    )
    assert freeze.freeze_status(to_run_cfg(compose("A-fly", 3))) is True
    assert freeze.diff_against_lock(json.loads(lock.read_text()), arms) == []
    changed = to_run_cfg(compose("A-fly", 0, ["train.batch_size=64"]))
    with pytest.raises(freeze.FrozenError, match="post_freeze"):
        freeze.freeze_status(changed)
    allowed = to_run_cfg(compose("A-fly", 0, ["train.batch_size=64", "post_freeze=true"]))
    assert freeze.freeze_status(allowed) is False
