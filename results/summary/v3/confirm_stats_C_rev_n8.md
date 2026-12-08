# FlyPrior v3 Confirmatory Statistics (`n=8` seeds `[0, 1, 2, 3, 4, 5, 6, 7]`)

## Family C
| ID | Grid | Contrast | Metric | Mean A vs B | Diff [95% CI] | MDD(80%) | p_raw | p_holm | Reject |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: |
| `H-C1_c2_map_late` | `confirm_c2` | `C-fly - C-dense-late` | `test/map_macro` | 66.86 vs 63.06 | +3.80 [+3.54, +4.06] | 0.59 | 0.0039 | 0.0391 | **YES** |
| `H-C1_c2_photo_early` | `confirm_c2` | `C-fly - C-dense-early` | `test/photo_shift` | 45.43 vs 43.70 | +1.72 [+0.91, +2.50] | 1.12 | 0.0078 | 0.0391 | **YES** |
| `H-C1_c2_photo_null` | `confirm_c2` | `C-fly - C-null` | `test/photo_shift` | 45.43 vs 45.56 | -0.14 [-0.51, +0.25] | 1.05 | 0.7500 | 0.7500 | **NO** |
| `H-C1_c2_bd_early` | `confirm_c2` | `C-fly - C-dense-early` | `test/band_drop` | 35.55 vs 16.04 | +19.51 [+18.69, +20.20] | 1.44 | 0.0039 | 0.0391 | **YES** |
| `H-C1_c1_2k_clean_late` | `confirm_c1_2k` | `C-fly - C-dense-late` | `test/clean` | 96.06 vs 95.57 | +0.49 [+0.16, +0.85] | 0.55 | 0.0312 | 0.0938 | **NO** |
| `H-C1_c1_2k_photo_early` | `confirm_c1_2k` | `C-fly - C-dense-early` | `test/photo_shift` | 72.43 vs 68.57 | +3.86 [+2.38, +5.22] | 2.08 | 0.0039 | 0.0391 | **YES** |
| `H-C1_c1_2k_photo_null` | `confirm_c1_2k` | `C-fly - C-null` | `test/photo_shift` | 72.43 vs 72.22 | +0.21 [-0.76, +1.21] | 2.57 | 0.3594 | 0.7188 | **NO** |
| `H-C1_c1_2k_bd_early` | `confirm_c1_2k` | `C-fly - C-dense-early` | `test/band_drop` | 65.39 vs 50.99 | +14.41 [+12.93, +15.77] | 2.25 | 0.0039 | 0.0391 | **YES** |
| `H-C1_c1_2k_bdp02_early` | `confirm_c1_2k_bd` | `C-fly - C-dense-early` | `test/band_drop` | 90.68 vs 85.39 | +5.29 [+4.81, +5.77] | 1.13 | 0.0039 | 0.0391 | **YES** |
| `H-C1_c1_500_clean_late` | `confirm_c1_500` | `C-fly - C-dense-late` | `test/clean` | 90.45 vs 88.59 | +1.86 [+1.44, +2.31] | 0.77 | 0.0039 | 0.0391 | **YES** |

