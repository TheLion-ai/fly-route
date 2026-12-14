# Principle A Flex (v4) — Confirmatory Statistics (`n=8` seeds `[0..7]`, 128 runs)

- **Pre-registration:** `hypotheses_v3_A_flex.yaml` (`hypotheses_v3_A_flex.lock`)
- **Frozen config:** `base_width=24` (`[24, 48, 96, 96]`, ~417k params), `wiring=mid`, `ei_mode=shunting_film`, `rec_drop_p=0.10`, `locked_drop_p=0.0`, `zoneout_p=0.05`, `tar_weight=0.02`, `rec_weight_decay=5e-4`, `step_loss_mode=ramped`
- **Runner:** `scripts/run_a_flex_confirm.py` (`128/128` completed, `0` failures, 406 min on GPU 0)

![Principle A Flex Confirmation Summary](confirm_summary_A_flex_n8.png)

## 1. Static CIFAR-100 (`confirm_a1`, 100 ep, `n=8`, mean ± std)

| Arm | Params | FLOPs | Clean Test (%) | CIFAR-100-C `abs_mca` (%) | Noise | Blur | Weather | Digital | Occluded (%) | ERF `t1 → tN` | `L1/L2 FB inh` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `A-flex-T2` | 416.8k | 105.2M | 68.09 ± 0.46 | 42.98 ± 0.48 | 23.89 | 43.48 | 52.05 | 47.74 | 38.20 ± 0.79 | 13.67 → 13.90 | 0.508 / 0.473 |
| `A-flex-T4` | 416.8k | 193.1M | 68.26 ± 0.41 | 43.43 ± 0.45 | 24.67 | 43.86 | 52.45 | 48.06 | 38.68 ± 0.73 | 13.71 → 13.91 | 0.496 / 0.453 |
| `A-flex-ff-params` | 419.7k | 71.7M | 67.52 ± 0.40 | 41.52 ± 0.43 | 22.52 | 41.66 | 50.87 | 46.28 | 38.12 ± 0.67 | 13.71 → 13.71 | — |
| `A-flex-ff-wide` | 556.5k | 95.2M | 68.21 ± 0.33 | 41.62 ± 0.39 | 22.55 | 41.41 | 51.23 | 46.52 | 38.76 ± 0.96 | 13.62 → 13.62 | — |
| `A-flex-ff-deep` | 566.4k | 103.7M | 68.28 ± 0.25 | 44.36 ± 0.23 | 26.51 | 44.84 | 52.93 | 48.68 | 36.79 ± 0.91 | 13.76 → 13.76 | — |
| `A-flex-stateless` | 392.7k | 100.7M | 68.23 ± 0.37 | 43.23 ± 0.37 | 24.33 | 43.65 | 52.22 | 48.00 | 37.93 ± 1.07 | 13.90 → 13.93 | 0.512 / 0.423 |
| `A-flex-additive` | 406.7k | 103.1M | 68.17 ± 0.51 | 42.96 ± 0.58 | 24.23 | 43.29 | 51.97 | 47.66 | 38.36 ± 0.38 | 13.99 → 14.07 | 0.560 / 0.479 |
| `A-flex-fly-fixed` | 407.0k | 103.1M | 67.46 ± 0.47 | 42.35 ± 0.45 | 23.17 | 43.03 | 51.52 | 46.87 | 38.04 ± 0.85 | 13.94 → 13.97 | 0.633 / 0.573 |

## 2. Sequential Tiny-ImageNet (`confirm_a2`, 25 ep, `n=8`, mean ± std)

| Grid | Arm | Params | FLOPs | `t1 → t2 → t3 → t4` (%) | `T=4` Test (%) | `Δt = t4 − t1` | `T=6` Extrap. (%) | ERF `t1 → t4` (`inh_abl`) | `L1/L2 FB inh` |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | :---: | :---: |
| `confirm_a2_saccade` | `A-flex-T4-gcarry` | 445.0k | 193.3M | `30.99 → 37.48 → 40.03 → 41.53` | 41.53 ± 0.20 | +10.54 ± 0.44 | 42.13 ± 0.26 | 10.81 → 11.19 (10.90) | 0.541 / 0.749 |
| `confirm_a2_saccade` | `A-flex-T4` | 426.5k | 193.1M | `30.40 → 36.79 → 39.13 → 40.70` | 40.70 ± 0.25 | +10.30 ± 0.18 | 41.45 ± 0.30 | 10.22 → 10.64 (10.50) | 0.548 / 0.733 |
| `confirm_a2_saccade` | `A-flex-ff-wide` | 368.2k | 61.2M | `31.77 → 37.79 → 40.27 → 41.77` | 41.77 ± 0.30 | +10.00 ± 0.34 | 43.15 ± 0.24 | 11.14 → 11.14 (11.14) | — |
| `confirm_a2_saccade` | `A-flex-stateless` | 402.4k | 100.8M | `31.74 → 34.41 → 34.13 → 34.58` | 34.58 ± 0.34 | +2.84 ± 0.47 | 34.14 ± 0.22 | 10.33 → 10.10 (10.29) | 0.548 / 0.590 |
| `confirm_a2_clutter` | `A-flex-T4` | 426.5k | 434.4M | `32.62 → 37.03 → 37.73 → 37.78` | 37.78 ± 0.46 | +5.16 ± 0.49 | 37.59 ± 0.42 | 12.83 → 13.33 (13.12) | 0.635 / 0.652 |
| `confirm_a2_clutter` | `A-flex-T4-gcarry` | 445.0k | 434.5M | `32.60 → 37.13 → 37.82 → 37.80` | 37.80 ± 0.28 | +5.20 ± 0.27 | 37.71 ± 0.48 | 13.04 → 13.34 (13.05) | 0.637 / 0.669 |
| `confirm_a2_clutter` | `A-flex-ff-wide` | 368.2k | 137.7M | `33.79 → 36.02 → 37.10 → 38.00` | 38.00 ± 0.25 | +4.21 ± 0.27 | 38.11 ± 0.26 | 12.91 → 12.91 (12.91) | — |
| `confirm_a2_clutter` | `A-flex-stateless` | 402.4k | 226.6M | `34.66 → 37.53 → 37.10 → 37.60` | 37.60 ± 0.39 | +2.94 ± 0.44 | 38.09 ± 0.50 | 12.84 → 12.68 (12.86) | 0.580 / 0.612 |

## 3. Pre-Registered Paired Comparisons (`n=8`, Bootstrap 95% CI, Holm-Bonferroni over 24 tests)

| Grid | Metric | Contrast | Mean A vs B | Diff [95% CI] | Cohen's `d` | `p_t (1-sided)` | `p_t (2-sided)` | `p_holm (1-sided)` | Sig (`α=0.05`) |
| :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `confirm_a1` | `test/primary` | `A-flex-T2 - A-flex-ff-params` | 68.09 vs 67.52 | +0.57 [+0.30, +0.87] | +1.30 | 3.922e-03 | 7.844e-03 | 6.667e-02 | NO |
| `confirm_a1` | `test/primary` | `A-flex-T2 - A-flex-ff-wide` | 68.09 vs 68.21 | -0.12 [-0.36, +0.12] | -0.31 | 7.980e-01 | 4.040e-01 | 1.000e+00 | NO |
| `confirm_a1` | `test/primary` | `A-flex-T2 - A-flex-ff-deep` | 68.09 vs 68.28 | -0.19 [-0.49, +0.14] | -0.37 | 8.365e-01 | 3.269e-01 | 1.000e+00 | NO |
| `confirm_a1` | `test/primary` | `A-flex-T4 - A-flex-ff-wide` | 68.26 vs 68.21 | +0.05 [-0.26, +0.32] | +0.11 | 3.800e-01 | 7.601e-01 | 1.000e+00 | NO |
| `confirm_a1` | `test/cifar100c_abs_mca` | `A-flex-T2 - A-flex-ff-params` | 42.98 vs 41.52 | +1.46 [+0.99, +1.86] | +2.16 | 2.449e-04 | 4.898e-04 | 4.898e-03 | **YES** |
| `confirm_a1` | `test/cifar100c_abs_mca` | `A-flex-T2 - A-flex-ff-wide` | 42.98 vs 41.62 | +1.36 [+0.94, +1.78] | +2.07 | 3.100e-04 | 6.199e-04 | 5.889e-03 | **YES** |
| `confirm_a1` | `test/cifar100c_abs_mca` | `A-flex-T2 - A-flex-ff-deep` | 42.98 vs 44.36 | -1.37 [-1.67, -1.06] | -2.93 | 1.000e+00 | 7.303e-05 | 1.000e+00 | NO |
| `confirm_a1` | `test/cifar100c_abs_mca` | `A-flex-T2 - A-flex-stateless` | 42.98 vs 43.23 | -0.25 [-0.61, +0.14] | -0.43 | 8.694e-01 | 2.612e-01 | 1.000e+00 | NO |
| `confirm_a1` | `test/cifar100c_abs_mca` | `A-flex-T2 - A-flex-additive` | 42.98 vs 42.96 | +0.02 [-0.34, +0.40] | +0.04 | 4.581e-01 | 9.163e-01 | 1.000e+00 | NO |
| `confirm_a1` | `test/cifar100c_abs_mca` | `A-flex-T2 - A-flex-fly-fixed` | 42.98 vs 42.35 | +0.64 [+0.23, +0.97] | +1.10 | 8.456e-03 | 1.691e-02 | 1.353e-01 | NO |
| `confirm_a1` | `test/cifar100c_abs_mca` | `A-flex-T4 - A-flex-ff-wide` | 43.43 vs 41.62 | +1.82 [+1.41, +2.17] | +3.09 | 2.589e-05 | 5.178e-05 | 5.696e-04 | **YES** |
| `confirm_a1` | `test/cifar100c_abs_mca` | `A-flex-T4 - A-flex-fly-fixed` | 43.43 vs 42.35 | +1.09 [+0.70, +1.48] | +1.78 | 7.584e-04 | 1.517e-03 | 1.365e-02 | **YES** |
| `confirm_a1` | `test/occluded` | `A-flex-T2 - A-flex-ff-params` | 38.20 vs 38.12 | +0.09 [-0.22, +0.35] | +0.19 | 2.993e-01 | 5.985e-01 | 1.000e+00 | NO |
| `confirm_a1` | `test/occluded` | `A-flex-T2 - A-flex-ff-wide` | 38.20 vs 38.76 | -0.56 [-1.19, +0.05] | -0.57 | 9.259e-01 | 1.481e-01 | 1.000e+00 | NO |
| `confirm_a1` | `test/occluded` | `A-flex-T4 - A-flex-ff-wide` | 38.68 vs 38.76 | -0.07 [-0.82, +0.72] | -0.06 | 5.678e-01 | 8.644e-01 | 1.000e+00 | NO |
| `confirm_a2_saccade` | `test/primary` | `A-flex-T4-gcarry - A-flex-ff-wide` | 41.53 vs 41.77 | -0.24 [-0.48, -0.04] | -0.68 | 9.530e-01 | 9.409e-02 | 1.000e+00 | NO |
| `confirm_a2_saccade` | `test/primary` | `A-flex-T4-gcarry - A-flex-stateless` | 41.53 vs 34.58 | +6.95 [+6.71, +7.17] | +19.78 | 7.656e-11 | 1.531e-10 | 1.761e-09 | **YES** |
| `confirm_a2_saccade` | `test/primary` | `A-flex-T4-gcarry - A-flex-T4` | 41.53 vs 40.70 | +0.82 [+0.63, +1.01] | +2.81 | 4.777e-05 | 9.555e-05 | 1.003e-03 | **YES** |
| `confirm_a2_saccade` | `test/acc_t6_gen` | `A-flex-T4-gcarry - A-flex-ff-wide` | 42.13 vs 43.15 | -1.02 [-1.15, -0.89] | -4.88 | 1.000e+00 | 2.485e-06 | 1.000e+00 | NO |
| `confirm_a2_saccade` | `test/acc_t6_gen` | `A-flex-T4-gcarry - A-flex-stateless` | 42.13 vs 34.14 | +7.99 [+7.75, +8.20] | +22.70 | 2.925e-11 | 5.850e-11 | 7.020e-10 | **YES** |
| `confirm_a2_clutter` | `test/primary` | `A-flex-T4 - A-flex-ff-wide` | 37.78 vs 38.00 | -0.22 [-0.53, +0.06] | -0.48 | 8.922e-01 | 2.156e-01 | 1.000e+00 | NO |
| `confirm_a2_clutter` | `test/primary` | `A-flex-T4 - A-flex-stateless` | 37.78 vs 37.60 | +0.17 [-0.23, +0.56] | +0.28 | 2.289e-01 | 4.577e-01 | 1.000e+00 | NO |
| `confirm_a2_clutter` | `test/acc_t6_gen` | `A-flex-T4 - A-flex-ff-wide` | 37.59 vs 38.11 | -0.52 [-0.87, -0.16] | -0.94 | 9.837e-01 | 3.261e-02 | 1.000e+00 | NO |
| `confirm_a2_clutter` | `test/acc_t6_gen` | `A-flex-T4 - A-flex-stateless` | 37.59 vs 38.09 | -0.49 [-0.89, -0.09] | -0.81 | 9.724e-01 | 5.526e-02 | 1.000e+00 | NO |

## 4. Additional Diagnostic Contrasts & Causal ERF Ablation (`n=8`, exploratory)

### Extra Paired Contrasts
| Contrast | Diff [95% CI] | Cohen's `d` | `p_t (2-sided)` |
| :--- | :---: | ---: | ---: |
| A1 Occluded: T4 vs ff-deep | +1.89 [+0.96, +2.70] | +1.42 | 5.061e-03 |
| A1 Occluded: T2 vs ff-deep | +1.41 [+0.65, +2.37] | +1.07 | 1.922e-02 |
| A1 Clean: T4 vs fly-fixed | +0.80 [+0.44, +1.22] | +1.32 | 7.207e-03 |
| A1 Clean: T2 vs fly-fixed | +0.63 [+0.19, +1.12] | +0.88 | 4.250e-02 |
| A1 C100-C: T4 vs T2 | +0.45 [-0.01, +0.93] | +0.61 | 1.278e-01 |
| A2 Clutter delta_t: T4 vs stateless | +2.22 [+1.79, +2.62] | +3.41 | 2.695e-05 |
| A2 Clutter delta_t: T4-gcarry vs ff-wide | +0.99 [+0.74, +1.21] | +2.74 | 1.127e-04 |
| A2 Saccade delta_t: T4-gcarry vs stateless | +7.70 [+7.27, +8.17] | +11.01 | 9.108e-09 |

### Causal ERF Expansion & Inhibitory Feedback Ablation (`ablate_fb="inh"`)
| Grid | Arm | ERF `t1` (px) | ERF `tN` (px) | Growth `tN − t1` (`p_two`) | ERF `inh_abl` (px) | Ablation `Δ` (`p_two`) |
| :--- | :--- | ---: | ---: | :---: | ---: | :---: |
| `confirm_a1` | `A-flex-T2` | 13.67 | 13.90 | +0.231 (9.061e-04) | 13.77 | -0.130 (8.943e-03) |
| `confirm_a1` | `A-flex-T4` | 13.71 | 13.91 | +0.197 (1.551e-02) | 13.82 | -0.095 (4.545e-02) |
| `confirm_a2_saccade` | `A-flex-T4-gcarry` | 10.81 | 11.19 | +0.380 (3.669e-03) | 10.90 | -0.299 (7.796e-03) |
| `confirm_a2_saccade` | `A-flex-T4` | 10.22 | 10.64 | +0.419 (7.342e-02) | 10.50 | -0.142 (6.355e-02) |
| `confirm_a2_clutter` | `A-flex-T4` | 12.83 | 13.33 | +0.499 (4.984e-04) | 13.12 | -0.214 (2.271e-02) |
| `confirm_a2_clutter` | `A-flex-T4-gcarry` | 13.04 | 13.34 | +0.298 (1.149e-01) | 13.05 | -0.292 (2.476e-02) |
