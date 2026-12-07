# FlyPrior v3 Confirmatory Statistics (`n=4` seeds `[0, 1, 2, 3]`)

## Family A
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

