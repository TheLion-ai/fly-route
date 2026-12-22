@AGENTS.md

# CLAUDE.md

## What this repo is

flyprior tests three organizing principles of the fly visual connectome (Hoeller et al., Cell 2026) as inductive biases in small vision networks, each against a budget-matched synthetic null, and runs the connectome's own metrics on the trained networks. Target venue is the AAAI 2027 "Neuro for AI & AI for Neuro" workshop, deadline 20 November 2026. The study runs 2 to 19 November.

SPEC.md is the implementation spec. Read the relevant section before touching a module. This file is how to work in the repo, not what to build.

## Rules that override everything else

1. Pre-registration. `hypotheses.yaml` is the hypothesis table and `hypotheses.lock` is its hash. Never edit `hypotheses.yaml` after the lock exists. If a hypothesis must change, add an entry under `amendments:` with a date and reason, re-run `scripts/preregister.py`, and the paper reports both versions.
2. Design freeze is opt-in (decided 4 Nov). Until `scripts/freeze.py` writes `configs/frozen.lock` and tags `design-freeze`, nothing is blocked and run records carry `frozen: false`. Once the lock exists it is enforced: no architecture, control, matched config, shared hyperparameter, or analysis-setting changes. `scripts/check_frozen.py` runs at the start of every training entrypoint and refuses a run whose composed config hash differs from the lock, unless `post_freeze=true` is passed; that run carries `post_freeze: true` and is excluded from paper tables. The paper claims a freeze only for runs made under one.
3. Budget matching. Inside a principle, every arm matches its controls within ±3% in parameters and unrolled FLOPs, except A-ff and B-shuffle, which match FLOPs only (SPEC.md section 20 item 4; `docs/decisions.md`, 4 Nov). `scripts/check_match.py` runs before every launch and fails the run otherwise. Both numbers appear in every results table.
4. Test sets are touched once. Test loaders only build with `final=True`, and only `scripts/evaluate_final.py` (through `flyprior.eval.final`) passes that flag. A run record's `test` field is write-once. Everything else uses the validation split.
5. No per-arm tuning. One shared learning-rate sweep per dataset on validation, run on the fly arm, then frozen in `configs/harness.lr.yaml`. Optimizer, schedule, augmentation, epochs, batch size, and clipping are identical across arms of a principle and live only in `configs/harness.yaml`.
6. Nulls are reported. Every row in `hypotheses.yaml` gets a verdict (`support`, `inconclusive`, `null`) from `flyprior.stats.verdict`. Never drop, re-run, re-seed, or re-match a result because of its direction. "Fixing" a null by changing the control is the one thing this project must not do.
7. Metric fidelity before metrics. The connectome pipeline must reproduce Hoeller's published layer assignments (Spearman ≥ 0.95) and the 45/43/12 split (±2 points) on their public matrix. `scripts/analyze.py` refuses to run without `results/crosscheck/PASS`. If the cross-check fails, fix the pipeline, not the threshold. The design freeze does not wait for the cross-check (decided 4 Nov, `docs/decisions.md`): the analysis settings are frozen in `configs/connectome.yaml`, and later cross-check fixes may change code under `flyprior/connectome/` but not those settings.
8. Seeds are 0 to 7 for every arm. The seed fixes initialization, data order, augmentation, and the random structure of null arms (via a separate RNG stream). Never add seeds to one arm only.

## Repo map

```
hypotheses.yaml / hypotheses.lock   pre-registered hypotheses (SPEC appendix A)
configs/                            Hydra tree: train.yaml, harness.yaml, harness.lr.yaml, connectome.yaml,
                                    arm/<arm>.yaml, matched/<arm>.yaml, frozen.lock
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
task lint                                            ruff check + format check, must pass before commit
task test                                            pytest -m "not slow", < 2 min on CPU
task test-slow                                       Hoeller cross-check + 1-epoch smoke runs

python scripts/download_data.py --root $FLYPRIOR_DATA
python scripts/group_eurosat_bands.py
python scripts/fetch_hoeller.py
python scripts/preregister.py                        writes hypotheses.lock (locked 5 Nov UTC; re-run only after an amendment)
python scripts/crosscheck.py                         must write results/crosscheck/PASS (3 Nov)
python scripts/check_match.py --principle A|B|C      budget table; non-zero exit on failure
    [--rematch] [--traces]                           rewrite configs/matched/; per-module FLOP traces
python scripts/sweep_lr.py --dataset cifar100        writes configs/harness.lr.yaml
python scripts/smoke.py --principle A --gate_share 0.50,0.69,0.85
python scripts/freeze.py                             8 Nov: frozen.lock + tag design-freeze
python scripts/check_frozen.py
python scripts/run_grid.py --principle A --gpus 0,1  resumable grid; writes results/summary/grid_A.json
python scripts/train.py arm=A-fly seed=0
python scripts/seg_finetune.py --run results/runs/B-fly-s0.json   Pet fine-tune (run_grid does it for B)
python scripts/evaluate_final.py --run results/runs/A-fly-s0.json
python scripts/analyze.py --run results/runs/A-fly-s0.json
python scripts/energy.py --arm A-fly
python scripts/make_tables.py [--gate] [--no-fly-comparison]
python scripts/make_figures.py
python scripts/archive.py                            anonymized code archive for OpenReview
python scripts/make_site.py                          site/data.js for the progress site (site/index.html)

On Athena (SLURM, A100; settings in scripts/slurm/env.sh), from ~/fly-route:
bash scripts/slurm/setup.sh                          login node, once: uv, venv, data, Hoeller, band stats
source scripts/slurm/env.sh                          once per shell, then single-GPU jobs:
sbatch scripts/slurm/test_slow.sh                    Hoeller cross-check test, one epoch of every arm
sbatch scripts/slurm/smoke.sh                        smoke runs of every arm, gate-share sweep
sbatch -J flyprior-sweep-cifar100 --export=ALL,DS=cifar100 scripts/slurm/sweep.sh   one task per grid LR
sbatch -J flyprior-grid-A --export=ALL,P=A scripts/slurm/grid.sh   a principle's grid, 4 GPUs, resumable
sbatch -J flyprior-eval-A --export=ALL,RUNS='A-*' scripts/slurm/evaluate.sh   test set once, then analysis
```

## Conventions

- Python 3.11, PyTorch ≥ 2.3.
- `uv` manages packages and the environment. Add or remove dependencies only with `uv add` / `uv remove` (`--dev` for dev tools) and install with `uv sync`; never edit the dependency tables in `pyproject.toml` by hand. Tool settings (ruff, pytest, build backend) are edited in `pyproject.toml` directly.
- Logging through loguru (`from loguru import logger`), not `print` or stdlib `logging`.
- `Taskfile.yml` wraps the compound commands (`task lint`, `task test`, `task test-slow`). The scripts stay the real entrypoints.
- Configuration through Hydra (hydra-core 1.3). `configs/train.yaml` composes `harness`, `harness.lr`, `connectome` and one `arm/<arm>.yaml` (file names are the exact arm strings), which pulls in its matcher output from `matched/<arm>.yaml`. Structured-config dataclasses define the schema; entrypoints convert the composed config to frozen dataclasses, so library code never imports Hydra or sees a DictConfig. `hydra.job.chdir=false`; Hydra's output goes to `results/hydra/<run_id>/`. The config hash is taken over the composed, resolved config without `seed`, `wandb` and `hydra`.
- A run is fully described by (arm, seed). Command-line overrides are routed, not refused: a run whose only overrides are `arm`, `seed`, `wandb.*` and `post_freeze` is clean and writes to `results/runs/`; any other override makes a dev run that writes to `results/dev/`, is tagged `dev` in wandb, lists its overrides in its record, and never reaches tables. Sweeps and smoke runs (`job=sweep|smoke`) write to `results/sweeps/` and `results/smoke/`. No hyperparameters in code. Per-arm configs may only set `arm`, `principle`, `dataset`, `model` and `match`; `train` always comes from `configs/harness.yaml`.
- wandb mirrors metrics for viewing: private project `flyprior`, run name = run id, group = arm, `job_type` one of train, sweep, smoke, eval, analyze. Nothing reads from wandb; tables and figures come only from `results/runs/*.json`. Tests run with `WANDB_MODE=disabled`. Keep wandb links out of the paper and out of `scripts/archive.py`'s output (double-blind).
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
| 8 Nov | design freeze (opt-in); launch A (32 runs) |
| 9 to 10 Nov | launch C (32) then B (24); B last, it is slowest |
| 11 Nov | A results, CIFAR-100-C, A3 |
| 12 Nov | C results, band dropout, C2, C3, energy |
| 13 Nov | B results, segmentation, ERF, B2 |
| 14 Nov | long-or-short gate (`make_tables.py --gate`); figure 5 |
| 19 Nov | submit (deadline 20 Nov) |

Since 4 Nov the code is built as fast as possible rather than day by day; the dates above are targets for the runs and the paper.

Compute: ~110 GPU-hours on two 4090-class GPUs or one A100, grids running 8 to 13 November. One consumer GPU fits if `train.epochs.tiny_imagenet` in `configs/harness.yaml` is cut to 60 before the freeze.

## Working style

### Think before coding

Don't assume. Don't hide confusion. Surface tradeoffs. Before implementing:

- State your assumptions explicitly. If uncertain, ask. The one exception is an open item in SPEC.md section 20, which uses its default (see "When the spec is silent").
- If multiple interpretations exist, present them; don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### Simplicity first

Minimum code that solves the problem. Nothing speculative.

- No features beyond what was asked.
- No abstractions for single-use code.
- No flexibility or configurability that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself whether a senior engineer would call it overcomplicated. If yes, simplify.

### Surgical changes

Touch only what you must. Clean up only your own mess. When editing existing code:

- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it; don't delete it.
- Remove imports, variables, and functions that your changes made unused. Don't remove pre-existing dead code unless asked.

The test: every changed line traces directly to the request.

### Goal-driven execution

Define success criteria and loop until verified. Turn tasks into verifiable goals:

- "Add validation" becomes "write tests for invalid inputs, then make them pass".
- "Fix the bug" becomes "write a test that reproduces it, then make it pass".
- "Refactor X" becomes "tests pass before and after".

For multi-step tasks, state a brief plan with a check per step (`1. step -> verify: check`). The "Done when" column of SPEC.md section 19 is the check for each milestone.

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
