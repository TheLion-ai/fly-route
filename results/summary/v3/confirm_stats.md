# FlyPrior v3 Confirmatory Statistics (Consolidated)

> **Note:** Family C evaluated at full `n=8` seeds `[0..7]`; Families A and B evaluated at `n=4` seeds `[0..3]`. At `n=4`, the exact two-sided paired permutation minimum `p_raw` is `2 / 2^4 = 0.1250`, so `p_holm` cannot fall below `0.05`; interpret `95% CI` and `MDD(80%)` alongside effect sizes.

## Family A (`n=4` seeds `[0, 1, 2, 3]`)
| ID | Grid | Contrast | Metric | Mean A vs B | Diff [95% CI] | MDD(80%) | p_raw | p_holm | Reject |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| `H-A1a_params` | `confirm_a1` | `A-fly - A-ff-params` | `test/top1` | 73.71 vs 72.33 | +1.38 [+1.09, +1.67] | 0.56 | 0.1250 | 1.0000 | **NO** |
| `H-A1a_flops_parity` | `confirm_a1` | `A-fly - A-ff-flops` | `test/top1` | 73.71 vs 74.91 | -1.20 [-1.31, -1.11] (equiv<=0.75:NO) | 0.37 | 0.1250 | 1.0000 | **NO** |
| `H-A1b_mca_ff` | `confirm_a1` | `A-fly - A-ff-flops` | `test/cifar100c_abs_mca` | 46.19 vs 44.86 | +1.33 [+1.18, +1.51] | 0.38 | 0.1250 | 1.0000 | **NO** |
| `H-A1b_mca_stateless` | `confirm_a1` | `A-fly - A-stateless-mod` | `test/cifar100c_abs_mca` | 46.19 vs 45.31 | +0.88 [+0.82, +0.95] | 0.53 | 0.1250 | 1.0000 | **NO** |
| `H-A1b_mca_null` | `confirm_a1` | `A-fly - A-null-sign` | `test/cifar100c_abs_mca` | 46.19 vs 46.34 | -0.15 [-0.43, +0.05] | 0.43 | 0.5000 | 1.0000 | **NO** |
| `H-A1b_occ_ff` | `confirm_a1` | `A-fly - A-ff-flops` | `test/occluded` | 42.29 vs 44.52 | -2.23 [-2.82, -1.64] | 1.18 | 0.1250 | 1.0000 | **NO** |
| `H-A1b_occ_stateless` | `confirm_a1` | `A-fly - A-stateless-mod` | `test/occluded` | 42.29 vs 42.53 | -0.24 [-0.80, +0.31] | 0.96 | 0.6250 | 1.0000 | **NO** |
| `H-A1b_occ_null` | `confirm_a1` | `A-fly - A-null-sign` | `test/occluded` | 42.29 vs 43.22 | -0.93 [-1.67, +0.03] | 1.03 | 0.2500 | 1.0000 | **NO** |
| `H-A1c_sacc_t4_ff` | `confirm_a2_saccade` | `A-fly - A-ff-flops` | `test/acc_t4` | 44.75 vs 49.34 | -4.59 [-5.00, -3.97] | 0.77 | 0.1250 | 1.0000 | **NO** |
| `H-A1c_sacc_t4_stateless` | `confirm_a2_saccade` | `A-fly - A-stateless-mod` | `test/acc_t4` | 44.75 vs 40.72 | +4.03 [+3.84, +4.18] | 0.80 | 0.1250 | 1.0000 | **NO** |
| `H-A1c_sacc_dt_ff` | `confirm_a2_saccade` | `A-fly - A-ff-flops` | `test/delta_t` | 17.68 vs 11.87 | +5.81 [+5.42, +6.21] | 1.17 | 0.1250 | 1.0000 | **NO** |
| `H-A1c_sacc_dt_stateless` | `confirm_a2_saccade` | `A-fly - A-stateless-mod` | `test/delta_t` | 17.68 vs 5.17 | +12.51 [+11.64, +13.37] | 1.24 | 0.1250 | 1.0000 | **NO** |
| `H-A1c_clut_t4_ff` | `confirm_a2_clutter` | `A-fly - A-ff-flops` | `test/acc_t4` | 44.01 vs 39.85 | +4.16 [+3.69, +4.48] | 0.85 | 0.1250 | 1.0000 | **NO** |
| `H-A1c_clut_t4_stateless` | `confirm_a2_clutter` | `A-fly - A-stateless-mod` | `test/acc_t4` | 44.01 vs 41.80 | +2.21 [+1.52, +2.90] | 0.93 | 0.1250 | 1.0000 | **NO** |
| `H-A1c_clut_dt_ff` | `confirm_a2_clutter` | `A-fly - A-ff-flops` | `test/delta_t` | 8.92 vs 5.07 | +3.85 [+3.42, +4.20] | 1.31 | 0.1250 | 1.0000 | **NO** |
| `H-A1c_clut_dt_stateless` | `confirm_a2_clutter` | `A-fly - A-stateless-mod` | `test/delta_t` | 8.92 vs 4.29 | +4.63 [+3.79, +5.47] | 1.04 | 0.1250 | 1.0000 | **NO** |

## Family B (`n=4` seeds `[0, 1, 2, 3]`)
| ID | Grid | Contrast | Metric | Mean A vs B | Diff [95% CI] | MDD(80%) | p_raw | p_holm | Reject |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| `H-B1_bnd_pyr` | `confirm_b2` | `B-fly - B-pyramid` | `test/boundary_iou` | 4.79 vs 4.50 | +0.30 [+0.17, +0.40] | 0.14 | 0.1250 | 0.8750 | **NO** |
| `H-B1_thin_pyr` | `confirm_b2` | `B-fly - B-pyramid` | `test/miou_thin` | 13.03 vs 12.62 | +0.41 [+0.13, +0.84] | 0.94 | 0.1250 | 0.8750 | **NO** |
| `H-B1_miou_pyr` | `confirm_b2` | `B-fly - B-pyramid` | `test/miou` | 16.39 vs 16.09 | +0.31 [+0.06, +0.58] | 0.33 | 0.2500 | 0.8750 | **NO** |
| `H-B1_large_anti` | `confirm_b2` | `B-fly - B-anti-fly` | `test/miou_large` | 59.41 vs 51.95 | +7.46 [+7.22, +7.73] | 0.51 | 0.1250 | 0.8750 | **NO** |
| `H-B1_large_uni` | `confirm_b2` | `B-fly - B-uniform` | `test/miou_large` | 59.41 vs 55.62 | +3.79 [+3.52, +4.06] | 0.59 | 0.1250 | 0.8750 | **NO** |
| `H-B1_scale_anti` | `confirm_b1` | `B-fly - B-anti-fly` | `test/scale_mean` | 36.62 vs 19.27 | +17.35 [+16.89, +18.02] | 1.41 | 0.1250 | 0.8750 | **NO** |
| `H-B1_scale_uni` | `confirm_b1` | `B-fly - B-uniform` | `test/scale_mean` | 36.62 vs 28.99 | +7.63 [+7.26, +8.18] | 1.31 | 0.1250 | 0.8750 | **NO** |

## Family C (`n=8` seeds `[0, 1, 2, 3, 4, 5, 6, 7]`)
| ID | Grid | Contrast | Metric | Mean A vs B | Diff [95% CI] | MDD(80%) | p_raw | p_holm | Reject |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| `H-C1_c2_map_late` | `confirm_c2` | `C-fly - C-dense-late` | `test/map_macro` | 66.88 vs 63.14 | +3.74 [+3.56, +3.94] | 0.41 | 0.0078 | 0.0781 | **NO** |
| `H-C1_c2_photo_early` | `confirm_c2` | `C-fly - C-dense-early` | `test/photo_shift` | 45.78 vs 43.87 | +1.91 [+1.30, +2.47] | 0.91 | 0.0078 | 0.0781 | **NO** |
| `H-C1_c2_photo_null` | `confirm_c2` | `C-fly - C-null` | `test/photo_shift` | 45.78 vs 46.34 | -0.56 [-1.33, +0.12] | 1.20 | 0.2266 | 0.4531 | **NO** |
| `H-C1_c2_bd_early` | `confirm_c2` | `C-fly - C-dense-early` | `test/band_drop` | 34.01 vs 16.32 | +17.68 [+16.93, +18.33] | 1.44 | 0.0078 | 0.0781 | **NO** |
| `H-C1_c1_2k_clean_late` | `confirm_c1_2k` | `C-fly - C-dense-late` | `test/clean` | 95.21 vs 95.57 | -0.36 [-0.64, -0.10] | 0.51 | 0.0469 | 0.1406 | **NO** |
| `H-C1_c1_2k_photo_early` | `confirm_c1_2k` | `C-fly - C-dense-early` | `test/photo_shift` | 68.85 vs 68.57 | +0.28 [-1.25, +1.76] | 2.04 | 0.7422 | 0.7422 | **NO** |
| `H-C1_c1_2k_photo_null` | `confirm_c1_2k` | `C-fly - C-null` | `test/photo_shift` | 68.85 vs 71.24 | -2.39 [-3.85, -1.01] | 2.58 | 0.0312 | 0.1250 | **NO** |
| `H-C1_c1_2k_bd_early` | `confirm_c1_2k` | `C-fly - C-dense-early` | `test/band_drop` | 64.30 vs 50.99 | +13.31 [+12.16, +14.59] | 2.36 | 0.0078 | 0.0781 | **NO** |
| `H-C1_c1_2k_bdp02_early` | `confirm_c1_2k_bd` | `C-fly - C-dense-early` | `test/band_drop` | 89.64 vs 85.39 | +4.25 [+3.57, +4.94] | 1.08 | 0.0078 | 0.0781 | **NO** |
| `H-C1_c1_500_clean_late` | `confirm_c1_500` | `C-fly - C-dense-late` | `test/clean` | 89.55 vs 88.59 | +0.96 [+0.47, +1.36] | 0.67 | 0.0156 | 0.0781 | **NO** |
