"""Hoeller cross-check: our flow pipeline against their published layers and 45/43/12.

Usage: python scripts/crosscheck.py [--root $FLYPRIOR_DATA] [--out results/crosscheck]

Needs the files of scripts/fetch_hoeller.py. Writes <out>/PASS or <out>/FAIL (JSON with
the numbers, theta, the data commits, the repo git sha and the UTC time), removes the
other one, and writes <out>/layers.csv (our and the published layer per cell type).
Exits non-zero on FAIL. The thresholds live in flyprior.connectome.crosscheck and are
fixed (CLAUDE.md rule 7): if this fails, fix the pipeline.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from flyprior.connectome import crosscheck as cc

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=os.environ.get("FLYPRIOR_DATA"))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "crosscheck")
    args = ap.parse_args()
    if args.root is None:
        ap.error("pass --root or set FLYPRIOR_DATA")
    hdir = Path(args.root) / "hoeller"
    manifest = json.loads((hdir / "manifest.json").read_text())

    con = cc.load_connectome(hdir)
    published = cc.load_published(hdir)
    result = cc.run(con, published)
    table = result.pop("table")
    v = cc.verdict(result)
    # SPEC 11.2: layer-dependent numbers also at theta/2 and 2*theta. Reported, not gated.
    sensitivity = {}
    for factor in (0.5, 2.0):
        r = cc.run(con, published, theta=result["theta"] * factor)
        sensitivity[f"theta_x{factor:g}"] = {
            k: r[k] for k in ("theta", "spearman", "shares", "sign_fractions")
        }
    record = {
        **result,
        **v,
        "sensitivity": sensitivity,
        "data": {
            "visualpathways_commit": manifest["visualpathways"]["commit"],
            "malecns": manifest["malecns"],
            "sha256": {k: manifest["files"][k]["sha256"] for k in cc.INPUTS + (cc.PUBLISHED,)},
        },
        "repo_git_sha": git("rev-parse", "HEAD"),
        # Uncommitted changes anywhere but this script's own outputs.
        "repo_dirty": bool(git("status", "--porcelain", "--", ".", ":!results/crosscheck")),
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "layers.csv", index=False, float_format="%.6f")
    name, other = ("PASS", "FAIL") if v["passed"] else ("FAIL", "PASS")
    (args.out / other).unlink(missing_ok=True)
    (args.out / name).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    s = result["shares"]
    logger.info(
        f"{name}: spearman {result['spearman']:.4f} (min {cc.SPEARMAN_MIN}); "
        f"ff/lat/fb {s['ff']:.3f}/{s['lat']:.3f}/{s['fb']:.3f} "
        f"(target 0.45/0.43/0.12 +- {cc.SHARE_TOL}); theta {result['theta']}"
    )
    return 0 if v["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
