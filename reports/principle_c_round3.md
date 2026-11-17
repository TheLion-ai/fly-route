# Principle C, third round: selective mixing, reception, auxiliary heads, group dropout

17 November 2026. Exploratory, after the freeze: every run carries `post_freeze=true`, writes to `results/dev/`, and is outside the paper's tables. All numbers are validation top-1 on EuroSAT in percentage points. No test set was read. The plan, the selection rule and the full log are in `docs/decisions.md` (17 Nov).

## Conclusion

No architecture variant of C2 gives a convincing gain. The one large effect is a training method, band-group dropout, and it helps every model equally on one dropped group. Under the same training C2 is level with C-fly and C-dense-late on one dropped group, 6.3 points below C-dense-late on two, and 4.2 to 6.5 points below both on brightness and contrast. Selective mixing did not beat pure separation in any comparison.

Recommendation: do not adopt a C2 variant. If the paper wants a robustness result for C, report that the single-group weakness is a training effect (group dropout removes it at no cost in clean accuracy) and that C-dense-late remains the reference to beat on two dropped groups.

## Setup

- Reference: C2 with the visible group branched (`BranchTowers`, six towers, 4-channel bottleneck). Controls: C2 with the coastal group branched, C-fly, C-null, C-dense-early, C-dense-late.
- Same split, seeds, optimizer, schedule and augmentation for every model. Parameters within -1.9% to +0.8% of C-fly and FLOPs within -1.1% to +1.0% (tolerance 3%).
- Stages: 30-epoch screen of 28 configurations on seeds 0 and 1; full 100-epoch schedule on seeds 0 and 1 for the six that passed; combination on seeds 0 and 1; confirmation on seeds 0 to 7.
- Metrics: clean accuracy; accuracy with each band group zeroed, their mean and worst; mean over all ten pairs; brightness and contrast (gains 0.6, 0.8, 1.25, 1.6 and contrasts 0.4, 0.7, 1.4 applied to the normalized input, mean of the seven).
- 102 training runs in total (56 + 18 + 28), none failed. Earlier attempts to run eight and six in parallel ran out of GPU memory and were restarted three at a time; two pod restarts interrupted runs, which resumed from checkpoints.

## Confirmation, seeds 0 to 7 (100 epochs)

| Model | clean | one group dropped (mean) | worst group | two groups dropped | brightness and contrast |
|---|---|---|---|---|---|
| C-dense-early | 99.10 ± 0.11 | 56.00 ± 1.03 | 44.66 ± 3.75 | 37.49 ± 1.36 | 77.38 ± 1.96 |
| C-null | 99.10 ± 0.09 | 77.21 ± 3.72 | 47.58 ± 5.60 | 53.57 ± 4.08 | 81.80 ± 2.11 |
| C2 | 99.11 ± 0.09 | 69.43 ± 2.39 | 41.94 ± 6.08 | 45.28 ± 2.10 | 79.67 ± 1.19 |
| C-fly | 99.12 ± 0.09 | 78.27 ± 3.42 | 59.88 ± 5.25 | 52.72 ± 3.05 | 86.97 ± 0.47 |
| C-dense-late | 99.02 ± 0.13 | 85.94 ± 0.99 | 55.10 ± 5.11 | 64.13 ± 1.21 | 84.81 ± 1.30 |
| C2 + group dropout | 99.10 ± 0.08 | 98.78 ± 0.05 | 98.22 ± 0.17 | 91.71 ± 0.50 | 81.02 ± 0.78 |
| C-fly + group dropout | 99.10 ± 0.04 | 98.73 ± 0.08 | 98.50 ± 0.12 | 90.78 ± 1.30 | 87.52 ± 0.36 |
| C-dense-late + group dropout | 99.07 ± 0.09 | 98.78 ± 0.08 | 98.37 ± 0.13 | 98.03 ± 0.07 | 85.20 ± 1.67 |

Mean ± sample sd over seeds. Paired differences with 95% bootstrap intervals over the eight seeds:

| Comparison | clean | one group | two groups | brightness and contrast |
|---|---|---|---|---|
| C2 + group dropout minus C2 | -0.00 [-0.11, +0.08] | +29.34 [+27.58, +30.58] | +46.43 [+45.01, +47.70] | +1.36 [+0.36, +2.39] |
| same, seeds 2 to 7 only | +0.01 [-0.13, +0.10] | +29.35 [+27.03, +30.95] | +46.58 [+44.66, +48.13] | +1.15 [-0.08, +2.45] |
| C-fly minus C2, both with group dropout | +0.00 [-0.06, +0.06] | -0.05 [-0.10, +0.01] | -0.93 [-1.66, -0.18] | +6.50 [+5.96, +7.09] |
| C-dense-late minus C2, both with group dropout | -0.03 [-0.07, +0.01] | +0.01 [-0.06, +0.06] | +6.32 [+6.06, +6.65] | +4.18 [+3.06, +5.18] |
| C-fly minus C-dense-late, both with group dropout | +0.03 [-0.04, +0.11] | -0.06 [-0.13, +0.02] | -7.25 [-8.04, -6.37] | +2.32 [+1.26, +3.43] |
| C-dense-late minus C2, standard training | -0.08 [-0.17, +0.03] | +16.50 [+14.81, +17.75] | +18.85 [+17.27, +20.32] | +5.14 [+3.98, +6.29] |

Seeds 0 and 1 chose the variant, so the second row is the cleaner estimate. The C2 base of seeds 0 and 1 was trained on an A100, seeds 2 to 7 on RTX 4090 pods.

## Each variant

Differences to the C2 base at the same schedule, mean of seeds 0 and 1: clean / one group / worst group / brightness and contrast.

| Variant | Hypothesis | Screen (30 epochs) | Full schedule (100 epochs) | Outcome |
|---|---|---|---|---|
| A. Masks on the shared-branch connections (seven masks) | Mixing visible into fewer towers reduces dependence on visible | `[]` +0.15 / +7.80 / +18.07 / +5.66; `[2]` +0.07 / +4.65 / +17.30 / +1.53; `[1,2]` +0.06 / +3.00 / +10.65 / +2.00; `[0,2]` +0.06 / +2.73 / +7.35 / +1.42; `[1]`, `[0,1]`, `[0]` below +1.5 on one group | `[]` +0.09 / +8.91 / +19.59 / +8.27; `[2]` +0.04 / +4.47 / +3.65 / +0.42; `[1,2]` +0.07 / +3.00 / +11.48 / -0.16; `[0,2]` -0.04 / +1.06 / +2.06 / +0.67 | The more mixing removed, the better. The mask with none equals C-fly (78.36 against 78.27) and stays 7.6 below C-dense-late. |
| A. Learned connection strengths | Trained strengths find a better mask | +0.02 / +1.93 / +5.11 / +0.43 | not run | Dropped at the screen. |
| B. Branch operators (lowpass, contrast, identity) | Functionally different branches help brightness and contrast | +0.09 / +2.47 / +0.35 / +2.16; contrast twice +0.07 / +1.98 / -6.00 / +2.66; same-cost control (lowpass twice) +0.06 / -0.74 / -1.72 / +1.34 | not run | Passed the threshold but ranked below the six taken on; the control gains about as much on brightness and contrast. |
| C. Receive gates | Towers learn to ignore an unreliable message | -0.11 / +1.05 / -2.69 / +0.63 | not run | Dropped. |
| C. Message normalization | A stable message scale helps | +0.02 / +0.03 / +6.54 / +1.13 | not run | Dropped. |
| C. Message decay (two blocks in stage 3, own base) | Keeping less of the previous message helps | fixed 0.5: +0.04 / -0.90 / -3.96 / +0.40; learned: +0.07 / +3.18 / +7.52 / +0.50 | learned: +0.03 / +1.08 / +4.61 / +0.76 | No effect beyond seed noise; the learned keep value ended at 0.87 from 0.88. |
| D. Auxiliary head per tower (training only) | Each tower is pushed to be useful alone | weight 0.1: -0.04 / +1.16 / +2.67 / +1.41; 0.3: -0.02 / +2.60 / +4.48 / +0.60; 1.0: -0.02 / +2.31 / +1.19 / -0.53 | not run | Small; ranked below the six taken on. Inference cost unchanged, heads add 4,380 training-only parameters. |
| E. Group dropout in training (p = 0.25, one group zeroed) | The largest effect, and at least as large for C-dense-late | +0.07 / +27.56 / +57.20 / +2.18 | -0.04 / +29.32 / +57.07 / +1.98 | Confirmed on eight seeds, for all three models alike. |
| E with mask `[]` or `[2]` | The architecture adds to the training effect | not run | one group 98.73 and 98.81 against 98.77 for group dropout alone; two groups 91.13 and 93.14 against 91.59 | No added gain on one group; mask `[]` brings brightness and contrast to C-fly's level (87.34). |

The control for branch location (coastal group branched) scores +9.83 on one group against C2 at 100 epochs on seeds 0 and 1, because visible then has a tower of its own.

## Uncertainty

Two trainings of one configuration and seed on different machines differed by 10 points on visible dropout, and the two seeds of one configuration by up to 35 points. The screen and the two-seed full schedule therefore rank candidates and confirm nothing; only the eight-seed table carries intervals. Under group dropout the seed sd of the single-group mean falls from 2.4 to 0.05 points.

## Cost of robustness in clean accuracy

None measurable. Group dropout changes clean accuracy by -0.00 [-0.11, +0.08] on C2, and the three models end at 99.07 to 99.10.

## Architecture or training

Training. The gain of group dropout is the same for C2, C-fly and C-dense-late within 0.1 points on one dropped group. What the architecture still decides under that training is the harder cases: two dropped groups favour independent towers (C-dense-late 98.03, C2 91.71, C-fly 90.78), and brightness and contrast favour models whose visible tower is not mixed into others (C-fly 87.52, C-dense-late 85.20, C2 81.02; C2 with mask `[]` 87.34 on two seeds).

## Mechanism

- Linear probes on frozen towers barely move with group dropout (C2 towers: 62.0, 85.7, 87.8, 97.8, 97.9, 98.4 without; 63.0, 86.0, 88.8, 97.9, 97.7, 98.3 with). The towers carry the same information; what changes is how the rest of the model depends on them.
- Intervention on a trained C2: zeroing the shared-branch input of the mixed towers leaves 56.1% clean accuracy, zeroing the bottleneck message 94.4%. After group dropout: 93.2% and 94.1%.
- With visible dropped, mean-ablating one further tower of C2 leaves 26 to 50% without group dropout and 87 to 98% with it.
- Gradient attribution puts 3.4 to 3.8 effective groups on C2's mixed towers and 2.4 to 2.8 with mask `[]`; this is a dependence measure, not an importance claim.
- The learned decay moved from 0.88 to 0.87. A gate value is not read as importance here; the interventions above are.

## Reproduction

```
# training lists (one run per line; scripts/pod_c.sh runs a list, then evaluates)
PAR=3 bash scripts/pod_c.sh results/pilot/sC3.txt     # screen, 56 runs
PAR=3 bash scripts/pod_c.sh results/pilot/fC3a.txt    # full schedule, masks
PAR=3 bash scripts/pod_c.sh results/pilot/fC3b.txt    # full schedule, group dropout and decay
PAR=3 bash scripts/pod_c.sh results/pilot/kC3a.txt    # confirmation seeds 2-4, combination with []
PAR=3 bash scripts/pod_c.sh results/pilot/kC3b.txt    # confirmation seeds 5-7, combination with [2]

# one run and its validation measurements
uv run python scripts/train.py arm=C-fly seed=0 ++model.type=branch_towers ++model.branch=visible \
    ++model.width_ratio=1.9 +explore.group_drop=0.25 post_freeze=true
uv run python scripts/dev_c.py results/dev/<run_id>.json

# tables
uv run python scripts/dev_c_table.py --epochs 30 --base C2
uv run python scripts/dev_c_table.py --epochs 100 --base C2
uv run python scripts/dev_c_table.py --epochs 100 --base "C2 group_drop=0.25" [--seeds 2,3,4,5,6,7]
```

Code: options in `flyprior/models/principle_c2.py` (all off by default), `explore.group_drop` in `flyprior/train/loop.py`, tests in `tests/test_principle_c3.py`. Measurements: `results/dev_c/` (138 records). Run records of the pods: `results/dev_pods/`; logs: `results/logs/pods/`; final checkpoints: `results/pod_backup/c-checkpoints/`.
