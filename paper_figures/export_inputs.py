"""Collect the per-seed numbers behind Figures 4 and 5 from the run outputs into two small JSON files.

    python paper_figures/export_inputs.py

Run outputs (`results/v3_c_rev/<grid>/<arm>/seed_<n>/`) are not kept in git, so the figure scripts do not read
them. This script copies what the figures need, without rounding, into files that are kept in git:

- `data/fig4_spectral.json`: test metrics of every Principle C confirmation run (`summary` of `manifest.json`).
- `data/fig5_probes_c.json`: probe outputs of the same runs (`xai_probes.npz`): Integrated Gradients attribution
  per band group, the 5 x 5 matrix of pairwise band-group interaction, the response to an all-zero input, and the
  maximum flow of the switchboard.

The confirmation runs stored the interaction without its R(0) term, R(i+j) - R(i) - R(j). For such a run (no
`zero_response` in the file) R(0) is measured here on `best.pt` and added; R(0) does not depend on the data, so the
result equals a new run of the probe.

Run it again only after the confirmation runs change. FLYPRIOR_RESULTS selects another results folder.
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from flyprior.models.v3.registry import BIGEARTHNET_BANDS, EUROSAT_BANDS, build_v3_model

from paths import DATA, REPO

RESULTS = Path(os.environ.get("FLYPRIOR_RESULTS", REPO / "results"))
BASE = "v3_c_rev"
GRIDS = ["confirm_c1_500", "confirm_c1_2k", "confirm_c1_2k_bd", "confirm_c2"]
ARMS = ["C-fly", "C-dense-early", "C-dense-late", "C-null"]
SEEDS = list(range(8))
PROBES = ["group_ig", "synergy_5x5", "zero_response", "max_flow"]


def run_dir(grid, arm, seed):
    return RESULTS / BASE / grid / arm / f"seed_{seed}"


def test_metrics(grid, arm):
    """{metric: [value per seed]} for every test metric of the run summaries."""
    summaries = [json.loads((run_dir(grid, arm, s) / "manifest.json").read_text())["summary"] for s in SEEDS]
    keys = sorted(k for k in summaries[0] if k.startswith("test/"))
    return {k: [float(summary[k]) for summary in summaries] for k in keys}


@torch.no_grad()
def zero_response(grid, arm, seed):
    """Mean absolute logit of the trained network when every band is zero (its mean after normalization)."""
    in_ch, num_classes, bands = (12, 43, BIGEARTHNET_BANDS) if grid == "confirm_c2" else (13, 10, EUROSAT_BANDS)
    model = build_v3_model(arm, in_ch=in_ch, num_classes=num_classes, seed=seed, bands=bands).eval()
    model.load_state_dict(torch.load(run_dir(grid, arm, seed) / "best.pt", map_location="cpu")["model"])
    return float(model(torch.zeros(1, in_ch, 64, 64)).abs().mean())


def probe_outputs(grid, arm):
    """{probe: [array per seed]} as nested lists."""
    out = {key: [] for key in PROBES}
    for s in SEEDS:
        with np.load(run_dir(grid, arm, s) / "xai_probes.npz") as z:
            probe = {key: z[key].astype(float) for key in PROBES if key in z.files}
        if "zero_response" not in probe:
            probe["zero_response"] = np.array([zero_response(grid, arm, s)])
            probe["synergy_5x5"] += probe["zero_response"] * (1 - np.eye(5))
        for key in PROBES:
            out[key].append(probe[key].tolist())
    return out


def write(name, grids, what):
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    doc = {
        "what": what,
        "source": f"results/{BASE}/<grid>/<arm>/seed_<n>/",
        "exported_at_commit": commit.stdout.strip() or None,
        "seeds": SEEDS,
        "grids": grids,
    }
    (DATA / name).write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", DATA / name)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    write(
        "fig4_spectral.json",
        {g: {a: test_metrics(g, a) for a in ARMS} for g in GRIDS},
        "Principle C confirmation runs, test split: every test metric of the run summary, one value per seed",
    )
    write(
        "fig5_probes_c.json",
        {g: {a: probe_outputs(g, a) for a in ARMS} for g in GRIDS},
        "Principle C confirmation runs, probes on validation patches: one array per seed",
    )
