# Paper figures

The scripts in this folder draw the figures of the manuscript. Each script writes its figure next to itself
as PNG and SVG (Figures 1, 2, 3 and 5 also as PDF). The rendered files are not kept in git: run the script to
get them.

```
uv run python paper_figures/fig1_approaches.py
uv run python paper_figures/fig2_temporal.py
uv run python paper_figures/fig3_spatial_compact.py
uv run python paper_figures/fig3_spatial.py
uv run python paper_figures/fig4_spectral.py
uv run python paper_figures/fig5_probes_c.py
```

## What each figure shows and what it reads

**Figure 1, `fig1_approaches.py`.** A schematic of the three connectome rules (time, space, spectrum). Each
panel shows the rule seen in the fly connectome and the network that carries it, drawn as the data path of
one example input with the tensor sizes of the code. The models drawn are Gain-shift recurrence on dynamic
clutter with its global state (`A-flex-T4-gcarry`), Gated multi-scale (`B-flex-spatial`) and Spectral
switchboard (`C-fly`).
The script reads three example inputs from `data/fig1_approaches/`: one Tiny-ImageNet training image as a
dynamic-clutter sequence, one ADE20K training scene, and one Sentinel-2 EuroSAT training patch with the
per-band training statistics. `data/fig1_approaches/fetch_examples.py` copied them from the local dataset
cache. The Tiny-ImageNet and ADE20K examples (`a_frames.npy`, `b_scene.npy`) are not kept in git, because the
terms of these datasets do not clearly allow sharing: run the script once before drawing the figure in a new
clone, and again only to change an example.

**Figure 2, `fig2_temporal.py`.** Results for temporal recurrence (Principle A in the code) on the test split,
8 seeds:
accuracy on static CIFAR-100, the paired differences on CIFAR-100-C, the share of inhibitory feedback, and
accuracy on sequential Tiny-ImageNet. The script reads `results/summary/v3/confirm_stats_A_flex_n8.json`.

**Figure 3, `fig3_spatial_compact.py`.** The version used in the manuscript since 16 December 2026: results for
spatial resolution for the five models of Table 1, 8 seeds. It shows the paired differences of Gated multi-scale
against Sequential pyramid and Ungated multi-scale, and Boundary IoU and five-scale accuracy with the number of
parameters of each model. It reads the same two files as the full version below.

**Figure 3, full version, `fig3_spatial.py`.** Not in the manuscript; it adds Scalar-gated multi-scale and
the original-scale accuracy. Results for spatial resolution (Principle B in the code) on the held-out
splits, 8 seeds: ADE20K segmentation scores, Tiny-ImageNet accuracy at the original scale and averaged over
five test scales, and the paired differences between models. The script reads
`results/summary/v3/confirm_b_flex_b1_n8.json` and `results/summary/v3/confirm_b_flex_b2_n8.json`.

**Figure 4, `fig4_spectral.py`.** Results for spectral routing (Principle C in the code) on the test split,
8 seeds:
EuroSAT and BigEarthNet clean, under photometric shift and under band dropout, the paired differences
against each control, and the effect of training samples and of band-dropout training. The script reads
`data/fig4_spectral.json`.

**Figure 5, `fig5_probes_c.py`.** Probes of the trained spectral-routing networks, 8 seeds: Integrated Gradients
attribution per band group, pairwise interaction of band groups (mean and standard deviation over seeds, 0 is no
interaction), and the maximum flow through the switchboard. The script reads `data/fig5_probes_c.json`. The means
it computes belong in Table 10 of the manuscript. The interaction was corrected on 16 December 2026
(`docs/decisions.md`), so an older Table 10 holds wrong values in its interaction column.

## Inputs of Figures 4 and 5

Figures 4 and 5 need per-seed numbers from the run outputs (`results/v3_c_rev/<grid>/<arm>/seed_<n>/`),
and run outputs are not kept in git. `export_inputs.py` copies these numbers, without rounding, into
`data/fig4_spectral.json` and `data/fig5_probes_c.json`, which are kept in git. The one value it computes is the
missing R(0) term of the interaction, from each run's `best.pt`. Run it again only after
the confirmation runs of Principle C change:

```
uv run python paper_figures/export_inputs.py
```

## Names and colours

The figures use the model names of Table 2 of the manuscript (for example Gain-shift recurrence, Gated
multi-scale, Spectral switchboard). Each script maps them to the code names of the arms in one table near
its top (`ARM` or `ARMS`); when a name changes in the manuscript, change it there and run the script again. A colour has one meaning in all result figures: teal
is the model that carries the connectome rule, rose and gold are control models, violet is the fixed-sign
or permuted control. In Figure 1 the sign of a connection has one dark-rose colour and two forms: filled
for inhibition, outlined for excitation.

## Style

`figstyle.py` holds the figure style (colours, fonts, helpers for bars, intervals and schematics) and
`fonts/` holds Lato under the SIL Open Font License (`fonts/OFL.txt`), so a figure looks the same on any
machine. `paths.py` finds the checkout and the `data/` folder. `ruff.toml` sets a line length of 120 for
this folder.
