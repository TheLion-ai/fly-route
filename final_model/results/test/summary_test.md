# Group-dropout study: all four designs trained with group dropout (test split)

**Pre-specified extension, test set used once. Registered C verdicts unchanged.**
A missing group is filled with its training mean, and group-dropout training uses the same fill. Noise and haze are conditions the models did not train on.
The noise and haze conditions and the effective channels are in summary_val.md only: the registered test path (scripts/evaluate_final.py) does not compute them and was not modified.

Seeds 0 to 7, 100 epochs, final-epoch checkpoint, group dropout 0.25 for every arm, one workstation (plan: hypotheses_ext3.yaml, locked before training).

## Arm by condition: mean over seeds [95% bootstrap interval, unit = seed]

| condition | C-fly | C-null | C-dense-early | C-dense-late |
|---|---|---|---|---|
| clean top-1 (Z3) | 99.21 [99.17, 99.26] | 99.13 [99.09, 99.17] | 99.00 [98.94, 99.04] | 99.20 [99.14, 99.26] |
| one group missing, mean (Z1) | 98.83 [98.80, 98.87] | 98.72 [98.66, 98.78] | 98.69 [98.64, 98.74] | 98.93 [98.89, 98.96] |
| two groups missing, mean (Z2) | 90.53 [89.92, 91.13] | 90.14 [88.48, 91.80] | 88.63 [88.00, 89.19] | 98.07 [98.02, 98.11] |
| one group missing, worst group (Z3) | 98.60 [98.50, 98.67] | 98.03 [97.83, 98.27] | 98.46 [98.39, 98.52] | 98.42 [98.33, 98.50] |

## Paired difference against C-fly (arm minus C-fly, points)

| condition | C-null | C-dense-early | C-dense-late |
|---|---|---|---|
| clean top-1 (Z3) | -0.08 [-0.17, -0.01] | -0.22 [-0.28, -0.16] | -0.01 [-0.12, 0.08] |
| one group missing, mean (Z1) | -0.11 [-0.18, -0.05] | -0.14 [-0.22, -0.07] | 0.09 [0.04, 0.14] |
| two groups missing, mean (Z2) | -0.39 [-1.85, 1.03] | -1.90 [-2.72, -1.05] | 7.54 [6.95, 8.12] |
| one group missing, worst group (Z3) | -0.56 [-0.77, -0.33] | -0.14 [-0.25, 0.00] | -0.18 [-0.32, -0.02] |

## Z1 (primary) on the test split: one-group mean, equivalence band +-1.0

- C-null - C-fly: -0.11 [-0.18, -0.05]; the interval inside +-1.0
- C-dense-early - C-fly: -0.14 [-0.22, -0.07]; the interval inside +-1.0
- C-dense-late - C-fly: 0.09 [0.04, 0.14]; the interval inside +-1.0

**Verdict Z1 (test split): support**

## Z2: two-group mean, paired differences against C-fly (no threshold, no verdict)

- C-null - C-fly: -0.39 [-1.85, 1.03]
- C-dense-early - C-fly: -1.90 [-2.72, -1.05]
- C-dense-late - C-fly: 7.54 [6.95, 8.12]

## Per seed

| condition | arm | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|---|---|
| clean top-1 (Z3) | C-fly | 99.22 | 99.19 | 99.15 | 99.26 | 99.22 | 99.15 | 99.15 | 99.37 |
| clean top-1 (Z3) | C-null | 99.07 | 99.22 | 99.15 | 99.07 | 99.19 | 99.15 | 99.15 | 99.04 |
| clean top-1 (Z3) | C-dense-early | 99.07 | 99.04 | 99.04 | 98.96 | 99.04 | 99.00 | 98.81 | 99.00 |
| clean top-1 (Z3) | C-dense-late | 99.15 | 99.30 | 99.15 | 99.11 | 99.26 | 99.33 | 99.22 | 99.07 |
| one group missing, mean (Z1) | C-fly | 98.85 | 98.90 | 98.82 | 98.73 | 98.87 | 98.79 | 98.82 | 98.88 |
| one group missing, mean (Z1) | C-null | 98.81 | 98.87 | 98.60 | 98.70 | 98.70 | 98.77 | 98.69 | 98.61 |
| one group missing, mean (Z1) | C-dense-early | 98.57 | 98.67 | 98.70 | 98.76 | 98.77 | 98.72 | 98.77 | 98.59 |
| one group missing, mean (Z1) | C-dense-late | 98.89 | 99.00 | 98.88 | 98.92 | 98.94 | 98.94 | 98.98 | 98.85 |
| two groups missing, mean (Z2) | C-fly | 91.64 | 89.78 | 89.39 | 90.36 | 90.84 | 89.36 | 91.37 | 91.47 |
| two groups missing, mean (Z2) | C-null | 91.92 | 88.50 | 91.91 | 86.27 | 89.05 | 88.07 | 91.37 | 94.04 |
| two groups missing, mean (Z2) | C-dense-early | 89.27 | 87.02 | 88.94 | 88.59 | 88.73 | 89.46 | 89.62 | 87.37 |
| two groups missing, mean (Z2) | C-dense-late | 98.05 | 98.14 | 97.97 | 98.10 | 98.11 | 97.97 | 98.14 | 98.07 |
| one group missing, worst group (Z3) | C-fly | 98.67 | 98.67 | 98.56 | 98.30 | 98.74 | 98.67 | 98.63 | 98.56 |
| one group missing, worst group (Z3) | C-null | 98.67 | 98.07 | 97.93 | 97.78 | 97.81 | 97.74 | 97.85 | 98.41 |
| one group missing, worst group (Z3) | C-dense-early | 98.33 | 98.33 | 98.52 | 98.56 | 98.52 | 98.56 | 98.48 | 98.37 |
| one group missing, worst group (Z3) | C-dense-late | 98.48 | 98.44 | 98.26 | 98.56 | 98.22 | 98.37 | 98.59 | 98.44 |

## Parameters and FLOPs (FLOPs as reported by torch.utils.flop_counter)

| arm | params | vs C-fly | FLOPs (G) | vs C-fly |
|---|---|---|---|---|
| C-fly | 1,236,710 | +0.00% | 1.1321 | +0.00% |
| C-null | 1,236,710 | +0.00% | 1.1321 | +0.00% |
| C-dense-early | 1,246,567 | +0.80% | 1.1343 | +0.19% |
| C-dense-late | 1,239,241 | +0.20% | 1.1193 | -1.13% |
