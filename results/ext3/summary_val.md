# Group-dropout study: all four designs trained with group dropout (validation split)

Seeds 0 to 7, 100 epochs, final-epoch checkpoint, group dropout 0.25 for every arm, one workstation (plan: hypotheses_ext3.yaml, locked before training).

## Arm by condition: mean over seeds [95% bootstrap interval, unit = seed]

| condition | C-fly | C-null | C-dense-early | C-dense-late |
|---|---|---|---|---|
| clean top-1 (Z3) | 99.11 [99.05, 99.17] | 99.07 [98.96, 99.16] | 99.08 [99.05, 99.11] | 99.06 [99.02, 99.10] |
| one group missing, mean (Z1) | 98.76 [98.72, 98.80] | 98.70 [98.62, 98.79] | 98.69 [98.67, 98.71] | 98.81 [98.77, 98.84] |
| two groups missing, mean (Z2) | 90.57 [89.98, 91.16] | 90.13 [88.49, 91.80] | 88.80 [88.18, 89.36] | 97.99 [97.94, 98.03] |
| one group missing, worst group (Z3) | 98.54 [98.49, 98.58] | 98.07 [97.89, 98.25] | 98.39 [98.29, 98.48] | 98.40 [98.34, 98.45] |
| one group replaced by noise (Z3, validation only) | 66.97 [63.83, 70.03] | 66.35 [61.64, 71.10] | 35.87 [34.34, 37.39] | 93.39 [91.43, 95.42] |
| haze with one group missing (Z3, validation only) | 86.78 [85.25, 88.03] | 86.34 [83.46, 89.15] | 85.22 [84.11, 86.37] | 92.24 [91.71, 92.71] |

## Paired difference against C-fly (arm minus C-fly, points)

| condition | C-null | C-dense-early | C-dense-late |
|---|---|---|---|
| clean top-1 (Z3) | -0.04 [-0.14, 0.05] | -0.03 [-0.09, 0.02] | -0.05 [-0.13, 0.03] |
| one group missing, mean (Z1) | -0.06 [-0.13, 0.02] | -0.07 [-0.12, -0.02] | 0.04 [-0.01, 0.10] |
| two groups missing, mean (Z2) | -0.45 [-1.88, 0.99] | -1.78 [-2.65, -0.89] | 7.42 [6.81, 8.01] |
| one group missing, worst group (Z3) | -0.46 [-0.64, -0.29] | -0.14 [-0.27, -0.02] | -0.14 [-0.22, -0.06] |
| one group replaced by noise (Z3, validation only) | -0.62 [-7.08, 5.05] | -31.10 [-34.00, -28.05] | 26.41 [21.94, 31.13] |
| haze with one group missing (Z3, validation only) | -0.45 [-3.84, 2.89] | -1.56 [-2.88, -0.15] | 5.46 [4.30, 6.91] |

## Z1 (primary) on the val split: one-group mean, equivalence band +-1.0

- C-null - C-fly: -0.06 [-0.13, 0.02]; the interval inside +-1.0
- C-dense-early - C-fly: -0.07 [-0.12, -0.02]; the interval inside +-1.0
- C-dense-late - C-fly: 0.04 [-0.01, 0.10]; the interval inside +-1.0

**Verdict Z1 (val split): support**

## Z2: two-group mean, paired differences against C-fly (no threshold, no verdict)

- C-null - C-fly: -0.45 [-1.88, 0.99]
- C-dense-early - C-fly: -1.78 [-2.65, -0.89]
- C-dense-late - C-fly: 7.42 [6.81, 8.01]

## Per seed

| condition | arm | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 |
|---|---|---|---|---|---|---|---|---|---|
| clean top-1 (Z3) | C-fly | 99.04 | 99.26 | 99.04 | 99.22 | 99.11 | 99.11 | 99.00 | 99.07 |
| clean top-1 (Z3) | C-null | 98.74 | 99.04 | 99.04 | 99.19 | 99.15 | 99.26 | 99.00 | 99.15 |
| clean top-1 (Z3) | C-dense-early | 99.04 | 99.04 | 99.07 | 99.11 | 99.07 | 99.15 | 99.04 | 99.11 |
| clean top-1 (Z3) | C-dense-late | 99.00 | 98.96 | 99.07 | 99.07 | 99.04 | 99.07 | 99.11 | 99.15 |
| one group missing, mean (Z1) | C-fly | 98.72 | 98.82 | 98.81 | 98.76 | 98.79 | 98.79 | 98.64 | 98.77 |
| one group missing, mean (Z1) | C-null | 98.53 | 98.61 | 98.70 | 98.88 | 98.69 | 98.87 | 98.60 | 98.74 |
| one group missing, mean (Z1) | C-dense-early | 98.71 | 98.74 | 98.62 | 98.67 | 98.70 | 98.68 | 98.71 | 98.70 |
| one group missing, mean (Z1) | C-dense-late | 98.76 | 98.79 | 98.76 | 98.87 | 98.87 | 98.73 | 98.80 | 98.87 |
| two groups missing, mean (Z2) | C-fly | 91.69 | 89.92 | 89.39 | 90.41 | 90.83 | 89.47 | 91.36 | 91.53 |
| two groups missing, mean (Z2) | C-null | 91.84 | 88.43 | 91.89 | 86.46 | 88.90 | 88.07 | 91.25 | 94.18 |
| two groups missing, mean (Z2) | C-dense-early | 89.20 | 87.35 | 89.14 | 88.98 | 88.83 | 89.67 | 89.80 | 87.41 |
| two groups missing, mean (Z2) | C-dense-late | 97.88 | 98.02 | 97.88 | 98.09 | 98.04 | 98.02 | 98.01 | 97.99 |
| one group missing, worst group (Z3) | C-fly | 98.63 | 98.48 | 98.56 | 98.48 | 98.48 | 98.63 | 98.44 | 98.59 |
| one group missing, worst group (Z3) | C-null | 98.26 | 97.63 | 97.93 | 98.26 | 98.33 | 97.93 | 97.81 | 98.44 |
| one group missing, worst group (Z3) | C-dense-early | 98.33 | 98.56 | 98.07 | 98.41 | 98.56 | 98.37 | 98.44 | 98.41 |
| one group missing, worst group (Z3) | C-dense-late | 98.33 | 98.52 | 98.41 | 98.52 | 98.33 | 98.33 | 98.30 | 98.44 |
| one group replaced by noise (Z3, validation only) | C-fly | 70.14 | 59.83 | 63.80 | 73.76 | 62.55 | 65.97 | 68.10 | 71.63 |
| one group replaced by noise (Z3, validation only) | C-null | 73.60 | 62.29 | 78.07 | 54.94 | 64.60 | 60.88 | 66.88 | 69.58 |
| one group replaced by noise (Z3, validation only) | C-dense-early | 39.22 | 34.04 | 35.57 | 36.97 | 37.87 | 33.70 | 32.22 | 37.38 |
| one group replaced by noise (Z3, validation only) | C-dense-late | 91.01 | 94.41 | 96.80 | 94.33 | 98.11 | 92.24 | 91.29 | 88.90 |
| haze with one group missing (Z3, validation only) | C-fly | 83.10 | 83.66 | 87.47 | 88.68 | 87.80 | 88.14 | 87.36 | 88.06 |
| haze with one group missing (Z3, validation only) | C-null | 89.90 | 87.33 | 78.59 | 92.30 | 84.03 | 90.30 | 84.41 | 83.83 |
| haze with one group missing (Z3, validation only) | C-dense-early | 85.18 | 82.69 | 83.69 | 85.81 | 85.54 | 87.59 | 87.48 | 83.81 |
| haze with one group missing (Z3, validation only) | C-dense-late | 92.80 | 90.70 | 93.24 | 92.77 | 92.47 | 91.76 | 92.18 | 92.03 |

## Parameters and FLOPs (FLOPs as reported by torch.utils.flop_counter)

| arm | params | vs C-fly | FLOPs (G) | vs C-fly |
|---|---|---|---|---|
| C-fly | 1,236,710 | +0.00% | 1.1321 | +0.00% |
| C-null | 1,236,710 | +0.00% | 1.1321 | +0.00% |
| C-dense-early | 1,246,567 | +0.80% | 1.1343 | +0.19% |
| C-dense-late | 1,239,241 | +0.20% | 1.1193 | -1.13% |

## Effective input band groups per tower (validation, first 256 images; descriptive)

| arm | mean over towers and seeds | per tower (mean over seeds) |
|---|---|---|
| C-fly | 1.92 | 1.00, 1.00, 2.41, 2.69, 2.50 |
| C-null | 1.88 | 1.00, 1.00, 2.40, 2.38, 2.62 |
| C-dense-early | not defined for this design | |
| C-dense-late | 1.00 | 1.00, 1.00, 1.00, 1.00, 1.00 |
