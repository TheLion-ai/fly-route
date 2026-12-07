# Principle C, final model: group-dropout study

All four Principle C designs trained with group dropout on EuroSAT: the fly design (C-fly) and its
three controls (C-null, C-dense-early, C-dense-late), seeds 0 to 7, 32 runs. This folder collects the
whole run in one place: training, validation, test, and the figures made from the test results.

Registered C verdicts are unchanged. This is the pre-specified extension recorded in
`hypotheses/hypotheses_ext3.yaml` (locked before training; the lock is `hypotheses_ext3.lock`).

## What group dropout is

During training, one band group is blanked with probability 0.25 and filled with its training mean.
The five groups are visible, red-edge, near-infrared, short-wave infrared and coastal/atmospheric.
Every arm uses the same setting (`explore.group_drop: 0.25` in `configs/`); nothing else differs from
the registered arms. 100 epochs, final-epoch checkpoint, one workstation.

## Layout

| Folder | Contents |
|---|---|
| `configs/` | The four arm files: `C-fly-gd`, `C-null-gd`, `C-dense-early-gd`, `C-dense-late-gd` |
| `hypotheses/` | `hypotheses_ext3.yaml` and its lock |
| `scripts/` | `ext3_queue.ps1` (training, each run validated right after), `ext3_val.py` (validation), `ext3_test.py` (test, once per run), `summarize_ext3.py`, `test_ext3.py` |
| `results/train/` | The 32 run records (training curves, budget, config hash) and the queue logs |
| `results/val/` | 32 validation records and `summary_val.md` |
| `results/test/` | 32 test records and `summary_test.md` |
| `figures/` | The result figures (PNG) and the scripts that make them |

## These are copies

The files here are copies, kept together so the study can be read in one place. The runnable
originals stay where the repository expects them: `configs/arm/`, `scripts/`, `tests/`,
`hypotheses_ext3.*` and `results/ext3/`. The scripts load the repo's own code (`flyprior/`) and the
lock is tied to its original path, so run them from the repo root, not from here. Nothing registered
was edited.

## How the run was done

1. Train: `powershell -File scripts/ext3_queue.ps1` trains the 32 runs one at a time and writes each
   run's validation record (`scripts/ext3_val.py`).
2. Summarize validation: `python scripts/summarize_ext3.py --split val` writes `summary_val.md`,
   which is committed before any test run.
3. Test, once: `python scripts/ext3_test.py` refuses to start unless the validation summary is
   committed and unchanged, then calls the registered `scripts/evaluate_final.py` once per run.
   The test guard was not touched.
4. Summarize test: `python scripts/summarize_ext3.py --split test` writes `summary_test.md`.

Noise, haze and effective-channel results exist on the validation split only; the registered test
path does not compute them.

## Test results (mean over 8 seeds, 95% bootstrap interval, unit = seed)

| condition | C-fly | C-null | C-dense-early | C-dense-late |
|---|---|---|---|---|
| clean top-1 | 99.21 [99.17, 99.26] | 99.13 [99.09, 99.17] | 99.00 [98.94, 99.04] | 99.20 [99.14, 99.26] |
| one group missing, mean | 98.83 [98.80, 98.87] | 98.72 [98.66, 98.78] | 98.69 [98.64, 98.74] | 98.93 [98.89, 98.96] |
| two groups missing, mean | 90.53 [89.92, 91.13] | 90.14 [88.48, 91.80] | 88.63 [88.00, 89.19] | 98.07 [98.02, 98.11] |
| one group missing, worst group | 98.60 [98.50, 98.67] | 98.03 [97.83, 98.27] | 98.46 [98.39, 98.52] | 98.42 [98.33, 98.50] |

Primary comparison (Z1, one group missing, equivalence band of 1 point): every control is within
1 point of C-fly, so the verdict on the test split is **support**. With two groups missing the
designs separate: C-dense-late is 7.54 points above C-fly [6.95, 8.12], C-dense-early is 1.90 below
[-2.72, -1.05], and C-null is not distinguishable from C-fly [-1.85, 1.03]. That comparison has no
threshold and no verdict. Per-seed numbers are in `results/test/summary_test.md`.

## Not included

Model checkpoints (about 460 MB), the slide deck, and anything outside Principle C.
