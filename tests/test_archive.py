"""The anonymized archive: identifying strings are scrubbed from text files, and any that
would remain (a fragment of a name, a binary file, a file under a hash lock) stop the build
with the file and line."""

import importlib.util
import subprocess
import zipfile

import pytest

from flyprior.util.config import ROOT

spec = importlib.util.spec_from_file_location("archive", ROOT / "scripts" / "archive.py")
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)

# Built by concatenation so this file holds no email, home path or wandb link itself
# (the archive would scrub its own copy of this test otherwise).
NAME = "Jane Q. Researcher"
ORG = "janes-lab"
EMAIL = "jane.r" + "@" + "uni.example.edu"
HOME = "/" + "home/jresearcher/data"
WANDB = "https://" + "wandb.ai/janes-lab/flyprior/runs/abc"


def tree(tmp_path, extra=None):
    root = tmp_path / "repo"
    files = {
        "pyproject.toml": "[project]\nname = 'flyprior'\n",
        "uv.lock": "version = 1\n",
        "hypotheses.yaml": "version: 2\n",
        "hypotheses.lock": "[]\n",
        "configs/train.yaml": "wandb:\n  entity: null\n",
        "flyprior/__init__.py": f'"""Written by {NAME} <{EMAIL}>."""\n',
        "flyprior/__pycache__/x.cpython-311.pyc": "cache",
        "scripts/run.py": f"DATA = '{HOME}'\nLINK = '{WANDB}'\nREPO = 'github.com/{ORG}/x'\n",
        "tests/test_x.py": "def test_x():\n    assert True\n",
        "results/summary/grid_A.json": "{}\n",
        "SPEC.md": f"by {NAME}\n",  # not part of the archive
        **(extra or {}),
    }
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return root


def test_identifying_strings_are_scrubbed(tmp_path):
    root, out = tree(tmp_path), tmp_path / "anon.zip"
    members = archive.build(root, out, [NAME, ORG])
    assert "flyprior/__init__.py" in members and "results/summary/grid_A.json" in members
    assert not any("__pycache__" in m or m == "SPEC.md" for m in members)
    with zipfile.ZipFile(out) as z:
        assert all(n.startswith("anon/") for n in z.namelist())
        blob = b"".join(z.read(n) for n in z.namelist()).decode()
        init = z.read("anon/flyprior/__init__.py").decode()
        run = z.read("anon/scripts/run.py").decode()
    for s in (NAME, ORG, EMAIL, HOME, "wandb.ai", "jresearcher"):
        assert s.lower() not in blob.lower()
    assert "ANONYMIZED" in init and "~/data" in run


def test_a_name_fragment_stops_the_build(tmp_path):
    root = tree(tmp_path, {"scripts/thanks.py": "X = 1\n# thanks to Researcher\n"})
    out = tmp_path / "anon.zip"
    with pytest.raises(archive.AnonymizationError, match=r"scripts/thanks\.py:2: 'Researcher'"):
        archive.build(root, out, [NAME])
    assert not out.exists()


def test_a_binary_file_with_an_identifier_stops_the_build(tmp_path):
    root = tree(tmp_path, {"results/summary/blob.bin": b"\x00\x01" + NAME.encode()})
    with pytest.raises(archive.AnonymizationError, match="blob.bin: binary file"):
        archive.build(root, tmp_path / "anon.zip", [NAME])


def test_a_locked_file_is_never_rewritten(tmp_path):
    root = tree(tmp_path, {"hypotheses.yaml": f"version: 2\nsource: {NAME}\n"})
    with pytest.raises(archive.AnonymizationError, match="hypotheses.yaml: .* hash lock"):
        archive.build(root, tmp_path / "anon.zip", [NAME])


def test_identifying_strings_come_from_git_and_config(tmp_path, monkeypatch):
    root = tree(tmp_path, {"configs/train.yaml": "wandb:\n  entity: jane-wandb\n"})
    for args in (
        ["init", "-q"],
        ["config", "user.name", NAME],
        ["config", "user.email", EMAIL],
        ["remote", "add", "origin", "git" + "@" + f"github.com:{ORG}/fly-route.git"],
    ):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    found = archive.identifying_strings(root, ["A. Coauthor"])
    assert set(found) == {NAME, EMAIL, ORG, "jane-wandb", "A. Coauthor"}


def test_the_real_archive_holds_the_listed_paths_only():
    files = archive.collect(ROOT)
    tops = {f.split("/")[0] for f in files}
    assert {"flyprior", "scripts", "tests", "configs", "hypotheses.lock", "uv.lock"} <= tops
    assert not tops & {"SPEC.md", "CLAUDE.md", "docs", ".git", ".claude"}
    assert not any("__pycache__" in f for f in files)
