"""Freeze FlyPrior v3 hypotheses before launching confirmation seeds 0..7 (SPEC_v3.md Section 4.3).

Usage:
    python scripts/freeze_v3.py [--family C] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import yaml

from flyprior.budget.v3_match import match_all_v3
from flyprior.util.config import ROOT


def _render_family_yaml(hypotheses_path: Path, family: str) -> bytes:
    doc = yaml.safe_load(hypotheses_path.read_text())
    filtered = dict(doc)
    filtered["hypotheses"] = [h for h in doc.get("hypotheses", []) if h.get("family") == family]
    if not filtered["hypotheses"]:
        sys.exit(f"No hypotheses found for family {family!r} in {hypotheses_path}")
    header = (
        f"# Frozen FlyPrior v3 pre-registration for Family {family} "
        f"(derived from {hypotheses_path.name}).\n"
    )
    body = yaml.safe_dump(filtered, sort_keys=False)
    return (header + body).encode("utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hypotheses", type=Path, default=ROOT / "configs" / "hypotheses_v3_draft.yaml")
    p.add_argument("--family", choices=["A", "B", "C"], default=None)
    p.add_argument(
        "--tag", default="", help="Optional suffix tag, e.g. 'rev' -> hypotheses_v3_C_rev"
    )
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    budget = match_all_v3()
    failed = [arm for arm, r in budget.items() if not r["ok"]]
    if failed:
        sys.exit(f"Budget match failed for arms: {failed}")

    suffix = f"_{args.family}" if args.family else ""
    if args.tag:
        suffix = f"{suffix}_{args.tag.lstrip('_')}"
    yaml_target = args.root / f"hypotheses_v3{suffix}.yaml"
    lock_target = args.root / f"hypotheses_v3{suffix}.lock"
    raw = (
        _render_family_yaml(args.hypotheses, args.family)
        if args.family
        else args.hypotheses.read_bytes()
    )
    digest = hashlib.sha256(raw).hexdigest()

    if args.dry_run:
        scope = f"family={args.family}" if args.family else "all families"
        print(
            f"DRY RUN ({scope}): all {len(budget)} arms pass budget check; "
            f"sha256({yaml_target.name})={digest}"
        )
        return

    if lock_target.exists():
        sys.exit(f"{lock_target} already exists; cannot overwrite frozen v3 lock")

    if args.family:
        yaml_target.write_bytes(raw)
    else:
        shutil.copy2(args.hypotheses, yaml_target)
    lock_target.write_text(f"{digest}  {yaml_target.name}\n")
    print(f"Frozen {yaml_target} -> {lock_target} (sha256={digest})")


if __name__ == "__main__":
    main()
