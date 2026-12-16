# FlyPrior v3 Confirmatory Statistics (`n=8` seeds `[0, 1, 2, 3, 4, 5, 6, 7]`)

## Family C

Holm-Bonferroni over 12 contrasts. `Reject` uses the two-sided sign-flip test; the smallest p it can give is 0.0078 raw and 0.0938 after Holm, above 0.05, so no row can be rejected. The one-sided test (A > B) is shown for comparison only.

| ID | Grid | Contrast | Metric | Mean A vs B | Diff [95% CI] | MDD(80%) | p_raw | p_holm | Reject | one-sided p_raw | p_holm | Reject |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `H-C1_c2_map_late` | `confirm_c2` | `C-fly - C-dense-late` | `test/map_macro` | 66.88 vs 63.14 | +3.74 [+3.56, +3.94] | 0.41 | 0.0078 | 0.0938 | **NO** | 0.0039 | 0.0469 | YES |
| `H-C1_c2_photo_early` | `confirm_c2` | `C-fly - C-dense-early` | `test/photo_shift` | 45.78 vs 43.87 | +1.91 [+1.30, +2.47] | 0.91 | 0.0078 | 0.0938 | **NO** | 0.0039 | 0.0469 | YES |
| `H-C1_c2_photo_null` | `confirm_c2` | `C-fly - C-null` | `test/photo_shift` | 45.78 vs 46.34 | -0.56 [-1.33, +0.12] | 1.20 | 0.2266 | 0.9062 | **NO** | 0.8906 | 1.0000 | NO |
| `H-C1_c2_bd_early` | `confirm_c2` | `C-fly - C-dense-early` | `test/band_drop` | 34.01 vs 16.32 | +17.68 [+16.93, +18.33] | 1.44 | 0.0078 | 0.0938 | **NO** | 0.0039 | 0.0469 | YES |
| `H-C1_c2_bd_null` | `confirm_c2` | `C-fly - C-null` | `test/band_drop` | 34.01 vs 33.89 | +0.11 [-1.04, +1.35] | 1.85 | 0.9141 | 1.0000 | **NO** | 0.4570 | 1.0000 | NO |
| `H-C1_c1_2k_clean_late` | `confirm_c1_2k` | `C-fly - C-dense-late` | `test/clean` | 95.21 vs 95.57 | -0.36 [-0.64, -0.10] | 0.51 | 0.0469 | 0.2344 | **NO** | 0.9844 | 1.0000 | NO |
| `H-C1_c1_2k_photo_early` | `confirm_c1_2k` | `C-fly - C-dense-early` | `test/photo_shift` | 68.85 vs 68.57 | +0.28 [-1.25, +1.76] | 2.04 | 0.7422 | 1.0000 | **NO** | 0.3711 | 1.0000 | NO |
| `H-C1_c1_2k_photo_null` | `confirm_c1_2k` | `C-fly - C-null` | `test/photo_shift` | 68.85 vs 71.24 | -2.39 [-3.85, -1.01] | 2.58 | 0.0312 | 0.1875 | **NO** | 0.9883 | 1.0000 | NO |
| `H-C1_c1_2k_bd_early` | `confirm_c1_2k` | `C-fly - C-dense-early` | `test/band_drop` | 64.30 vs 50.99 | +13.31 [+12.16, +14.59] | 2.36 | 0.0078 | 0.0938 | **NO** | 0.0039 | 0.0469 | YES |
| `H-C1_c1_2k_bd_null` | `confirm_c1_2k` | `C-fly - C-null` | `test/band_drop` | 64.30 vs 64.16 | +0.14 [-3.01, +3.52] | 4.03 | 0.9766 | 1.0000 | **NO** | 0.4883 | 1.0000 | NO |
| `H-C1_c1_2k_bdp02_early` | `confirm_c1_2k_bd` | `C-fly - C-dense-early` | `test/band_drop` | 89.64 vs 85.39 | +4.25 [+3.57, +4.94] | 1.08 | 0.0078 | 0.0938 | **NO** | 0.0039 | 0.0469 | YES |
| `H-C1_c1_500_clean_late` | `confirm_c1_500` | `C-fly - C-dense-late` | `test/clean` | 89.55 vs 88.59 | +0.96 [+0.47, +1.36] | 0.67 | 0.0156 | 0.1094 | **NO** | 0.0078 | 0.0547 | NO |

