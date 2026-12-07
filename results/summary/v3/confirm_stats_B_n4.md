# FlyPrior v3 Confirmatory Statistics (`n=4` seeds `[0, 1, 2, 3]`)

## Family B
| ID | Grid | Contrast | Metric | Mean A vs B | Diff [95% CI] | MDD(80%) | p_raw | p_holm | Reject |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| `H-B1_bnd_pyr` | `confirm_b2` | `B-fly - B-pyramid` | `test/boundary_iou` | 4.79 vs 4.50 | +0.30 [+0.17, +0.40] | 0.14 | 0.1250 | 0.8750 | **NO** |
| `H-B1_thin_pyr` | `confirm_b2` | `B-fly - B-pyramid` | `test/miou_thin` | 13.03 vs 12.62 | +0.41 [+0.13, +0.84] | 0.94 | 0.1250 | 0.8750 | **NO** |
| `H-B1_miou_pyr` | `confirm_b2` | `B-fly - B-pyramid` | `test/miou` | 16.39 vs 16.09 | +0.31 [+0.06, +0.58] | 0.33 | 0.2500 | 0.8750 | **NO** |
| `H-B1_large_anti` | `confirm_b2` | `B-fly - B-anti-fly` | `test/miou_large` | 59.41 vs 51.95 | +7.46 [+7.22, +7.73] | 0.51 | 0.1250 | 0.8750 | **NO** |
| `H-B1_large_uni` | `confirm_b2` | `B-fly - B-uniform` | `test/miou_large` | 59.41 vs 55.62 | +3.79 [+3.52, +4.06] | 0.59 | 0.1250 | 0.8750 | **NO** |
| `H-B1_scale_anti` | `confirm_b1` | `B-fly - B-anti-fly` | `test/scale_mean` | 36.62 vs 19.27 | +17.35 [+16.89, +18.02] | 1.41 | 0.1250 | 0.8750 | **NO** |
| `H-B1_scale_uni` | `confirm_b1` | `B-fly - B-uniform` | `test/scale_mean` | 36.62 vs 28.99 | +7.63 [+7.26, +8.18] | 1.31 | 0.1250 | 0.8750 | **NO** |

