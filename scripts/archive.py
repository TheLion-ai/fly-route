"""Build the anonymized code archive for OpenReview (SPEC section 15.4).

Usage: python scripts/archive.py [--out results/archive/flyprior-anonymized.zip]
                                 [--identify STRING ...]

Contents: README.md, .python-version, pyproject.toml, uv.lock, hypotheses.yaml,
hypotheses.lock, configs/, flyprior/, scripts/, tests/, results/summary/ and
results/crosscheck/. No git history, no caches, fixed file dates.

Identifying strings are read at run time: the git author name and email (`git config`),
the owner of the `origin` remote, the wandb entity (configs/train.yaml or $WANDB_ENTITY),
and every --identify argument (co-authors, institutions, anything else). Text files are
scrubbed of those strings, of every email address, of wandb links and of absolute home
directories. Then every file, text or binary, and every path in the archive is searched
for the identifying strings and for each of their words of four or more letters; any hit
stops the build with the file and line, and nothing is written. Files under a hash lock
(hypotheses.yaml, hypotheses.lock, configs/) are never rewritten: if one would need
scrubbing the build stops, because rewriting it would break its lock.
"""

import argparse
import os
import re
import subprocess
import zipfile
from pathlib import Path

import yaml
from loguru import logger

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "pyproject.toml",
    "uv.lock",
    "hypotheses.yaml",
    "hypotheses.lock",
    "configs",
    "flyprior",
    "scripts",
    "tests",
]
OPTIONAL = ["README.md", ".python-version", "results/summary", "results/crosscheck"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints"}
SKIP_SUFFIXES = {".pyc", ".tmp"}
LOCKED = ("hypotheses.yaml", "hypotheses.lock", "configs/")
PLACEHOLDER = "ANONYMIZED"

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b")
WANDB = re.compile(r"https?://(?:www\.)?wandb\.(?:ai|me)/[^\s'\")\]]*", re.I)
HOME = re.compile(r"(?:/home|/Users)/[^/\s'\"`:]+|[A-Za-z]:\\{1,2}Users\\{1,2}[^\\\s'\"`]+")


class AnonymizationError(RuntimeError):
    pass


def _git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def identifying_strings(root: Path, extra: list[str] = ()) -> list[str]:
    """The strings to strip, longest first."""
    found = [_git(root, "config", "user.name"), _git(root, "config", "user.email")]
    owner = re.search(
        r"[:/]([^/:]+)/[^/]+?(?:\.git)?/?$", _git(root, "remote", "get-url", "origin")
    )
    if owner:
        found.append(owner.group(1))
    train = root / "configs" / "train.yaml"
    if train.exists():
        found.append((yaml.safe_load(train.read_text()).get("wandb") or {}).get("entity"))
    found += [os.environ.get("WANDB_ENTITY"), *extra]
    return sorted({s.strip() for s in found if s and s.strip()}, key=lambda s: (-len(s), s))


def collect(root: Path) -> list[str]:
    """Paths relative to root of every file the archive holds."""
    missing = [p for p in REQUIRED if not (root / p).exists()]
    if missing:
        raise FileNotFoundError(f"missing from {root}: {missing}")
    out = []
    for entry in REQUIRED + [p for p in OPTIONAL if (root / p).exists()]:
        base = root / entry
        for path in [base] if base.is_file() else sorted(base.rglob("*")):
            rel = path.relative_to(root)
            if (
                path.is_file()
                and not SKIP_DIRS & set(rel.parts)
                and path.suffix not in SKIP_SUFFIXES
                and path.name != ".DS_Store"
            ):
                out.append(rel.as_posix())
    return sorted(set(out))


def _whole(s: str) -> re.Pattern:
    """`s` anywhere it is not part of a longer word, ignoring case."""
    return re.compile(rf"(?<!\w){re.escape(s)}(?!\w)", re.I)


def scrub(text: str, identifiers: list[str]) -> str:
    for s in identifiers:
        text = _whole(s).sub(PLACEHOLDER, text)
    text = EMAIL.sub("anonymous@example.org", text)
    text = WANDB.sub("<wandb link removed>", text)
    return HOME.sub("~", text)


def leak_patterns(identifiers: list[str]) -> list[re.Pattern]:
    """Each identifying string, each of its words of four or more letters (the local part
    only, for an email), wandb links and home directories."""
    words = set()
    for s in identifiers:
        words |= set(re.findall(r"[^\W\d_]{4,}", s.split("@")[0]))
    return [_whole(s) for s in [*identifiers, *sorted(words)]] + [WANDB, HOME]


def leaks(rel: str, text: str, patterns: list[re.Pattern], binary: bool) -> list[str]:
    out = [f"{rel}: path contains {m.group(0)!r}" for p in patterns if (m := p.search(rel))]
    for n, line in enumerate(text.splitlines(), 1):
        for p in patterns:
            if m := p.search(line):
                where = f"{rel}: binary file" if binary else f"{rel}:{n}"
                out.append(f"{where}: {m.group(0)!r}")
    return out


def build(root: Path, out: Path, identifiers: list[str]) -> list[str]:
    """Write the archive at `out` and return its members; raise AnonymizationError, and
    write nothing, if an identifying string would remain or a locked file would change."""
    patterns = leak_patterns(identifiers)
    files, problems, scrubbed = {}, [], []
    for rel in collect(root):
        raw = (root / rel).read_bytes()
        try:
            text = raw.decode("utf-8")
            binary = "\x00" in text
        except UnicodeDecodeError:
            text, binary = raw.decode("latin-1"), True
        if not binary:
            clean = scrub(text, identifiers)
            if clean != text:
                if rel.startswith(LOCKED):
                    problems.append(f"{rel}: holds identifying text but is under a hash lock")
                    continue
                scrubbed.append(rel)
                text, raw = clean, clean.encode("utf-8")
        problems += leaks(rel, text, patterns, binary)
        files[rel] = raw
    if problems:
        raise AnonymizationError("identifying strings remain:\n  " + "\n  ".join(problems))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, data in files.items():
            info = zipfile.ZipInfo(f"{out.stem}/{rel}", date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = (0o755 if os.access(root / rel, os.X_OK) else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    os.replace(tmp, out)
    for rel in scrubbed:
        logger.info(f"scrubbed {rel}")
    return list(files)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/archive/flyprior-anonymized.zip")
    ap.add_argument("--identify", action="append", default=[], metavar="STRING")
    args = ap.parse_args()
    identifiers = identifying_strings(ROOT, args.identify)
    if not identifiers:
        logger.warning("no identifying strings known (no git identity); pass --identify")
    logger.info(f"checking for {len(identifiers)} identifying strings")
    try:
        members = build(ROOT, args.out, identifiers)
    except AnonymizationError as e:
        raise SystemExit(str(e)) from None
    logger.info(f"wrote {args.out}: {len(members)} files")


if __name__ == "__main__":
    main()
