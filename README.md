# flyprior

flyprior tests three organizing principles of the fly visual connectome (Hoeller et al., Cell 2026) as inductive biases in small vision networks of 1.0 to 1.5 M parameters. Each principle is built into one network and compared with controls that keep its parameter and FLOP budget but remove or shuffle the structure. The same metrics the connectome analysis used (input-normalized weight graph, flow-model layers, feedforward/lateral/feedback share, input-channel barcodes, like-to-like, effective receptive field) are then run on every trained network, after the pipeline has reproduced the published fly values.

| Principle | Dataset | Fly-derived arm | Controls |
|---|---|---|---|
| A. Recurrence budget with sign structure | CIFAR-100 (robustness: CIFAR-100-C) | A-fly: 45/43/12 feedforward/lateral/feedback split, 69% inhibitory feedback gate | A-null (split permuted, random signs), A-ff (all feedforward, FLOPs only); A-free for the A3 measurement |
| B. Abundance sets resolution | Tiny-ImageNet, Oxford-IIIT Pet segmentation | B-fly: four resolution groups per stage, channels doubling as resolution halves | B-null (pyramid), B-shuffle (channels permuted across resolutions); both FLOPs only |
| C. Channel reliance narrows with depth | EuroSAT, 13 bands in five groups | C-fly: channel-pure towers, sparse two-group gate, four-channel bottleneck | C-dense-early, C-dense-late, C-null (same sparsity, random assignment) |

## How the study is kept honest

- The hypotheses are pre-registered in `hypotheses.yaml`; `hypotheses.lock` holds its hash and timestamp. Changes go through dated amendments only.
- Inside a principle every control matches the fly arm within 3% in parameters and unrolled FLOPs (FLOPs only for A-ff, B-null and B-shuffle); `scripts/check_match.py` fails a launch otherwise, and both numbers appear in every table and figure.
- One learning-rate sweep per dataset on the fly arm, on validation; every other setting is shared by all arms of a principle (`configs/harness.yaml`).
- Seeds 0 to 7 for every arm. The seed also fixes the random structure of the null arms, from a separate random stream.
- Test sets are touched once per trained model, only by `scripts/evaluate_final.py`; a run record's `test` field is write-once.
- Every hypothesis gets a verdict (support, inconclusive or null) from bootstrap intervals over seeds, whatever its direction.
- The connectome metrics run on networks only after `scripts/crosscheck.py` has reproduced the published layer assignments and the 45/43/12 split.
- The design freeze is opt-in: `scripts/freeze.py` writes `configs/frozen.lock`, after which a changed config only runs as `post_freeze=true` and never reaches a table.

`results/runs/<arm>-s<seed>.json` (one record per run) is the only source of tables and figures.

## Quickstart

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

## Layout

- `configs/`: Hydra configuration; `harness.yaml` (shared training), `connectome.yaml` (analysis settings), `arm/<arm>.yaml`, `matched/<arm>.yaml` (matcher output).
- `flyprior/`: data, models, budget counting and matching, training, evaluation, connectome metrics, statistics, energy, figures and report.
- `scripts/`: every entrypoint above. `tests/`: `task test` (CPU, under two minutes) and `task test-slow` (cross-check and smoke runs); `task lint` runs ruff.
- `results/`: run records, checkpoints, tables and figures; only `results/summary/` and `results/crosscheck/` are versioned.
