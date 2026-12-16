# flyprior

flyprior tests three organizing principles of the fly visual connectome (Hoeller et al., Cell 2026) as inductive biases in small vision networks of 1.0 to 1.5 M parameters. Each principle is built into one network and compared with controls that keep its parameter and FLOP budget but remove or shuffle the structure. The same metrics the connectome analysis used (input-normalized weight graph, flow-model layers, feedforward/lateral/feedback share, input-channel barcodes, like-to-like, effective receptive field) are then run on every trained network, after the pipeline has reproduced the published fly values.

The repository holds two studies:

- **v2, November 2026** (`SPEC.md`): the pre-registered workshop study, described in the next three sections. Its grids are finished; it stays here because v3 builds on its code and its results are reported whatever their direction.
- **v3, December 2026** (`docs/SPEC_v3.md`): redesigned models, datasets and controls. The figures in `paper_figures/` show v3 runs. See [v3](#v3) below.

## v2 design

| Principle | Dataset | Fly-derived arm | Controls |
|---|---|---|---|
| A. Recurrence budget with sign structure | CIFAR-100 (robustness: CIFAR-100-C) | A-fly: 45/43/12 feedforward/lateral/feedback split, 69% inhibitory feedback gate | A-null (split permuted, random signs), A-ff (all feedforward, FLOPs only); A-free for the A3 measurement |
| B. Abundance sets resolution | Tiny-ImageNet, Oxford-IIIT Pet segmentation | B-fly: four resolution groups per stage, channels doubling as resolution halves | B-null (pyramid), B-shuffle (channels permuted across resolutions); both FLOPs only |
| C. Channel reliance narrows with depth | EuroSAT, 13 bands in five groups | C-fly: channel-pure towers, sparse two-group gate, four-channel bottleneck | C-dense-early, C-dense-late, C-null (same sparsity, random assignment) |

## How v2 is kept honest

- The hypotheses are pre-registered in `hypotheses.yaml`; `hypotheses.lock` holds its hash and timestamp. Changes go through dated amendments only.
- Inside a principle every control matches the fly arm within 3% in parameters and unrolled FLOPs (FLOPs only for A-ff, B-null and B-shuffle); `scripts/check_match.py` fails a launch otherwise, and both numbers appear in every table and figure.
- One learning-rate sweep per dataset on the fly arm, on validation; every other setting is shared by all arms of a principle (`configs/harness.yaml`).
- Seeds 0 to 7 for every arm. The seed also fixes the random structure of the null arms, from a separate random stream.
- Test sets are touched once per trained model, only by `scripts/evaluate_final.py`; a run record's `test` field is write-once.
- Every hypothesis gets a verdict (support, inconclusive or null) from bootstrap intervals over seeds, whatever its direction.
- The connectome metrics run on networks only after `scripts/crosscheck.py` has reproduced the published layer assignments and the 45/43/12 split.
- The design freeze is opt-in: `scripts/freeze.py` writes `configs/frozen.lock`, after which a changed config only runs as `post_freeze=true` and never reaches a table.

`results/runs/<arm>-s<seed>.json` (one record per run) is the only source of tables and figures.

## Quickstart (v2)

Python 3.11 and [uv](https://docs.astral.sh/uv/). Every command below runs as `uv run python ...`.

```
uv sync
export FLYPRIOR_DATA=/path/to/data                 # datasets and the Hoeller files live here

# data and the connectome cross-check
python scripts/download_data.py --root $FLYPRIOR_DATA
python scripts/group_eurosat_bands.py
python scripts/fetch_hoeller.py
python scripts/crosscheck.py                       # writes results/crosscheck/PASS or FAIL

# budgets, learning rates, smoke runs
python scripts/check_match.py --principle A        # also B, C; --rematch rewrites configs/matched/
python scripts/sweep_lr.py --dataset cifar100      # also tiny_imagenet, eurosat
python scripts/smoke.py --principle A --epochs 1
python scripts/smoke.py --principle A --gate_share 0.50,0.69,0.85
python scripts/freeze.py                           # optional; then check_frozen.py before runs

# training: the grid, or one run
python scripts/run_grid.py --principle A --gpus 0,1
python scripts/train.py arm=A-fly seed=0
python scripts/seg_finetune.py --run results/runs/B-fly-s0.json   # run_grid does this for B

# evaluation, analysis and the paper assets
python scripts/evaluate_final.py --run results/runs/A-fly-s0.json # once per run
python scripts/analyze.py --run results/runs/A-fly-s0.json
python scripts/make_tables.py                      # --gate for the long-or-short criteria
python scripts/make_figures.py                     # results/figures/; --paper-dir to copy out
python scripts/energy.py --principle A C           # supplement; after every final model exists
python scripts/archive.py --identify "Co-author"   # anonymized code archive
```

A training run is identified by its arm and seed. Overrides other than `arm`, `seed`, `wandb.*` and `post_freeze` make a development run, written to `results/dev/` and never read by tables. Set `wandb.mode=disabled` (or `WANDB_MODE=disabled`) to run without the metrics mirror.

## v3

Code lives next to v2 under `v3` names: `flyprior/models/v3/`, `flyprior/data/v3_*.py`, `flyprior/train/v3_trainer.py`, `flyprior/eval/v3_*.py`, `flyprior/stats/v3_stats.py`, `flyprior/probes/`. Each family was run twice; the second round is the one in the paper figures.

| Family | First round (hypotheses, summary) | Second round (hypotheses, runner, summary) |
|---|---|---|
| A, time | `hypotheses_v3_A.yaml`, `confirm_stats_A_n4` | `hypotheses_v3_A_flex.yaml`, `scripts/run_a_flex_confirm.py`, `confirm_stats_A_flex_n8` |
| B, scale | `hypotheses_v3_B.yaml`, `confirm_stats_B_n4` | `hypotheses_v3_B_flex.yaml`, `scripts/run_b_flex.py`, `confirm_b_flex_b1_n8`, `confirm_b_flex_b2_n8` |
| C, spectrum | `hypotheses_v3_C.yaml`, `confirm_stats_C_n8` | `hypotheses_v3_C_rev.yaml`, `scripts/runpod/run_c_rev.sh`, `confirm_stats_C_rev_n8` |

Summaries are in `results/summary/v3/`. The first round of A and B has four seeds (0 to 3) instead of the registered eight. With four seeds the smallest possible two-sided sign-flip p is 2/16 = 0.125, so no contrast there can be significant; read the intervals and the minimum detectable difference, not the `Reject` column. The second round of C changed the model after the test results of the first round had been computed; see `docs/decisions.md`, 16 December 2026, before using its numbers. Each `hypotheses_v3_*.lock` holds the hash of its YAML file; neither is edited.

```
python scripts/download_data_v3.py --datasets cifar100 cifar100c tiny_imagenet ade20k m_eurosat m_bigearthnet
python -m flyprior.budget.v3_match                 # parameter and FLOP budgets of the v3 arms
python scripts/run_a_flex_confirm.py               # A, resumable
python scripts/run_b_flex.py full --data-dir $FLYPRIOR_DATA --out results/v3_b_flex
bash scripts/runpod/run_c_rev.sh confirm           # C, on a RunPod GPU
python paper_figures/fig1_approaches.py            # and fig2 to fig5; see paper_figures/README.md
```

## Layout

- `configs/`: Hydra configuration; `harness.yaml` (shared training), `connectome.yaml` (analysis settings), `arm/<arm>.yaml`, `matched/<arm>.yaml` (matcher output).
- `flyprior/`: data, models, budget counting and matching, training, evaluation, connectome metrics, statistics, energy, figures and report.
- `scripts/`: every entrypoint above. `tests/`: `task test` (CPU, under two minutes) and `task test-slow` (cross-check and smoke runs); `task lint` runs ruff.
- `paper_figures/`: the scripts, inputs and style of the manuscript figures.
- `results/`: run records, checkpoints, tables and figures; only `results/summary/` and `results/crosscheck/` are versioned.
