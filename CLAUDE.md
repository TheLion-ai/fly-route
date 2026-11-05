# CLAUDE.md

## What this repo is

flyprior tests three organizing principles of the fly visual connectome (Hoeller et al., Cell 2026) as inductive biases in small vision networks, each against a budget-matched synthetic null, and runs the connectome's own metrics on the trained networks. Target venue is the AAAI 2027 "Neuro for AI & AI for Neuro" workshop, deadline 20 November 2026. The study runs 2 to 19 November.

SPEC.md is the implementation spec. Read the relevant section before touching a module. This file is how to work in the repo, not what to build.

## Rules that override everything else

1. Pre-registration. `hypotheses.yaml` is the hypothesis table and `hypotheses.lock` is its hash. Never edit `hypotheses.yaml` after the lock exists. If a hypothesis must change, add an entry under `amendments:` with a date and reason, re-run `scripts/preregister.py`, and the paper reports both versions.
2. Design freeze on 8 November. After the git tag `design-freeze`, no architecture, control, matched config, or shared hyperparameter changes. `scripts/check_frozen.py` must pass before any run. A change after the tag is launched with `--post-freeze`, carries `post_freeze: true` in its record, and is excluded from paper tables.
3. Budget matching. Inside a principle, every arm matches its controls within ±3% in parameters and unrolled FLOPs (A-ff on FLOPs only; see SPEC.md section 20 item 4). `scripts/check_match.py` runs before every launch and fails the run otherwise. Both numbers appear in every results table.
4. Test sets are touched once. Test loaders only build with the freeze lock present and `final=True`, and only `scripts/evaluate_final.py` passes that flag. A run record's `test` field is write-once. Everything else uses the validation split.
5. No per-arm tuning. One shared learning-rate sweep per dataset on validation, run on the fly arm, then frozen in `configs/harness.lr.yaml`. Optimizer, schedule, augmentation, epochs, batch size, and clipping are identical across arms of a principle and live only in `configs/harness.yaml`.
6. Nulls are reported. Every row in `hypotheses.yaml` gets a verdict (`support`, `inconclusive`, `null`) from `flyprior.stats.verdict`. Never drop, re-run, re-seed, or re-match a result because of its direction. "Fixing" a null by changing the control is the one thing this project must not do.
7. Metric fidelity before metrics. The connectome pipeline must reproduce Hoeller's published layer assignments (Spearman ≥ 0.95) and the 45/43/12 split (±2 points) on their public matrix. `scripts/analyze.py` refuses to run without `results/crosscheck/PASS`. If the cross-check fails, fix the pipeline, not the threshold.
8. Seeds are 0 to 7 for every arm. The seed fixes initialization, data order, augmentation, and the random structure of null arms (via a separate RNG stream). Never add seeds to one arm only.

## Repo map

```
hypotheses.yaml / hypotheses.lock   pre-registered hypotheses (SPEC appendix A)
configs/                            harness.yaml, harness.lr.yaml, frozen.lock, A/ B/ C/, matched/
flyprior/data/                      loaders, fixed splits, heldout guard, EuroSAT band groups
flyprior/models/                    blocks, gates, principle_a/b/c, heads, registry
flyprior/budget/                    param + unrolled-FLOP counting, the ±3% matcher
flyprior/train/                     loop, LR sweep, segmentation fine-tune, checkpoints
flyprior/eval/                      clean, CIFAR-100-C, band dropout, 2x downsample, mIoU
flyprior/connectome/                weight graph, flow layers, barcodes, like-to-like, ERF, cross-check
flyprior/stats/                     bootstrap CIs, MDD, verdicts
flyprior/energy/                    NVML protocol (secondary, supplement)
flyprior/figures/ flyprior/report/  five figures, per-principle tables, recovery table
scripts/                            every entrypoint; see Commands
results/runs/                       one JSON per (arm, seed); the only source for tables and figures
docs/decisions.md                   dated log of every choice made under SPEC.md section 20
```

Arm names are exact strings: `A-fly A-null A-ff A-free B-fly B-null B-shuffle C-fly C-dense-early C-dense-late C-null`.

## Commands

```
uv sync                                              environment
ruff check . && ruff format --check .                lint, must pass before commit
pytest -m "not slow"                                 fast tests, < 2 min on CPU
pytest -m slow                                       Hoeller cross-check + 1-epoch smoke runs

python scripts/download_data.py --root $FLYPRIOR_DATA
python scripts/group_eurosat_bands.py
python scripts/fetch_hoeller.py
python scripts/preregister.py                        writes hypotheses.lock (once, 2 Nov)
python scripts/crosscheck.py                         must write results/crosscheck/PASS (3 Nov)
python scripts/check_match.py --principle A|B|C      matcher report; non-zero exit on failure
python scripts/sweep_lr.py --dataset cifar100        writes configs/harness.lr.yaml
python scripts/smoke.py --principle A --gate_share 0.50,0.69,0.85
python scripts/freeze.py                             8 Nov: frozen.lock + tag design-freeze
python scripts/check_frozen.py
python scripts/run_grid.py --principle A --gpus 0,1  resumable grid; writes results/summary/grid_A.json
python scripts/train.py --config configs/A/fly.yaml --seed 0
python scripts/evaluate_final.py --run results/runs/A-fly-s0.json
python scripts/analyze.py --run results/runs/A-fly-s0.json
python scripts/energy.py --arm A-fly
python scripts/make_tables.py [--gate] [--no-fly-comparison]
python scripts/make_figures.py
python scripts/archive.py                            anonymized code archive for OpenReview
```

## Conventions

- Python 3.11, PyTorch ≥ 2.3, `uv` for the environment. No Hydra, no experiment tracker as a dependency.
- A run is fully described by (config path, seed). No hyperparameters in code. Per-arm configs may only set `model:` and `match:`; `train:` is always inherited from `configs/harness.yaml`.
- `results/runs/*.json` are written by code and never edited by hand. Tables and figures are regenerated from them; if a number in the paper is wrong, fix the code and regenerate.
- Fly reference values live in `flyprior/connectome/fly_reference.py` and nowhere else.
- One block primitive (`ConvBlock`), one classifier head, one segmentation head. New block types need a reason recorded in `docs/decisions.md`.
- Accuracy and mIoU in percentage points. FLOPs as reported by `torch.utils.flop_counter` (2 per multiply-accumulate; say so in the paper). Params as trainable count.
- Structure RNG for null arms: `torch.Generator().manual_seed(seed * 1000 + 7)`. Weight init uses the plain seed. Record the realization in the run record.
- Checkpoint every 10 epochs; every entrypoint resumes if a checkpoint exists.
- Prose in docstrings and docs: plain, sentence-case headings, no emoji.

## Dates and gates

| Date | What |
|---|---|
| 2 Nov | repo, env, data, `hypotheses.lock`, EuroSAT groups |
| 3 Nov | cross-check passes (`results/crosscheck/PASS`) |
| 4 Nov | A arms runnable and matched on CIFAR-100 |
| 5 Nov | B arms on Tiny-ImageNet, C arms on EuroSAT, matched |
| 6 to 7 Nov | LR sweep, smoke runs, gate-share sweep, FLOP traces |
| 8 Nov | design freeze; launch A (32 runs) |
| 9 to 10 Nov | launch C (32) then B (24); B last, it is slowest |
| 11 Nov | A results, CIFAR-100-C, A3 |
| 12 Nov | C results, band dropout, C2, C3, energy |
| 13 Nov | B results, segmentation, ERF, B2 |
| 14 Nov | long-or-short gate (`make_tables.py --gate`); figure 5 |
| 19 Nov | submit (deadline 20 Nov) |

Compute: ~110 GPU-hours on two 4090-class GPUs or one A100, grids running 8 to 13 November. One consumer GPU fits if `configs/B/*.yaml` epochs are cut to 60 before the freeze.

## When the spec is silent

SPEC.md section 20 lists every open decision with a default. Use the default, write the choice and the date in `docs/decisions.md`, and keep going. Ask only when the default breaks something (a matcher that cannot converge, a gate that NaNs at every share, a dataset file that does not exist). After 8 November the defaults are frozen with everything else.

## What not to do

- Do not add datasets, arms, metrics, or hypotheses that are not in SPEC.md.
- Do not touch `results/runs/*.json`, `hypotheses.yaml` (after lock), or anything under `configs/` (after freeze) by hand.
- Do not change a control to make a comparison come out a certain way.
- Do not print a p-value without its interval.
- Do not evaluate on a test set outside `scripts/evaluate_final.py`.
- Do not run the energy protocol before the final models exist; it is secondary and goes in the supplement.
- Do not reach for `torch.compile`, custom CUDA, or multi-GPU training for one run. The networks are 1 to 1.5 M parameters; one run per GPU is the design.
