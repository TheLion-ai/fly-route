"""Write the paper's five figures as vector PDF (SPEC section 17).

Usage: python scripts/make_figures.py [--out results/figures] [--paper-dir PATH]

Reads only results/runs/*.json (post-freeze and dev runs excluded) and the fly reference
values. A figure whose data is not there yet is skipped with a log line. --paper-dir also
copies every written PDF there.
"""

import argparse
import shutil
from pathlib import Path

import yaml
from loguru import logger

from flyprior.figures import fig1_map, fig2_a, fig3_b, fig4_c, fig5_recovery, style
from flyprior.figures.panels import MissingData
from flyprior.report.records import load_runs
from flyprior.util.config import RESULTS, ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS / "figures")
    ap.add_argument("--paper-dir", type=Path, default=None)
    args = ap.parse_args()
    runs = load_runs()
    tolerances = yaml.safe_load((ROOT / "hypotheses.yaml").read_text())["recovery"]
    builders = {
        "fig1": fig1_map.figure,
        "fig2": lambda: fig2_a.figure(runs),
        "fig3": lambda: fig3_b.figure(runs),
        "fig4": lambda: fig4_c.figure(runs),
        "fig5": lambda: fig5_recovery.figure(runs, tolerances),
    }
    for name, build in builders.items():
        try:
            fig = build()
        except MissingData as e:
            logger.info(f"skipping {name}: {e}")
            continue
        path = style.save(fig, args.out / f"{name}.pdf")
        logger.info(f"wrote {path}")
        if args.paper_dir:
            args.paper_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, args.paper_dir / path.name)


if __name__ == "__main__":
    main()
