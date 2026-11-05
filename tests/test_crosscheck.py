"""The Hoeller cross-check passes (SPEC.md section 11.6). Needs scripts/fetch_hoeller.py."""

import os
from pathlib import Path

import pytest

from flyprior.connectome import crosscheck as cc

HDIR = Path(os.environ.get("FLYPRIOR_DATA", "/nonexistent")) / "hoeller"


@pytest.mark.slow
def test_hoeller_crosscheck_passes():
    if not (HDIR / "manifest.json").exists():
        pytest.skip(f"no Hoeller data under {HDIR}; run scripts/fetch_hoeller.py")
    result = cc.run(cc.load_connectome(HDIR), cc.load_published(HDIR))
    v = cc.verdict(result)
    assert result["n_types_compared"] == result["n_types_published"] == 697
    assert v["passed"], (result["spearman"], result["shares"], v["checks"])
