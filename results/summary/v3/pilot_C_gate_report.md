# FlyPrior v3 — Stage 1 Pilot Gate Report

## 1. Automated Gate Checks
| Check | Value | Status | Note |
| :--- | ---: | :---: | :--- |
| `C2_fly_vs_dense_late_map_macro` | `4.433` | **PASS** | C-fly - C-dense-late mAP_macro |
| `C2_fly_vs_dense_late_band_drop` | `-4.924` | **CHECK** | C-fly - C-dense-late band_drop |
| `C1_bdp0.2_fly_vs_dense_late_band_drop` | `-1.475` | **CHECK** | C-fly vs C-dense-late band_drop when trained with band_drop_p=0.2 |
| `B2_vram_under_24gb` | `0` | **CHECK** | MB peak VRAM at bs=32 (<21.5 GB safe) |

## 2. Principle A: A1 (`pilot_a1_gate`, 60 ep) & A2 (`saccade` / `clutter`)
| Arm | Best LR | Top-1 | Occl | acc_t1 -> acc_t4 (delta_t) | lat_gain | fb_inh | fb_exc | erf_t1 -> erf_t4 (ratio) | ERF trained vs inh-abl |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: |

### A2 Saccadic & Dynamic-Clutter (`tiny_imagenet`)
| Grid | Arm | acc_t1 | acc_t4 | delta_t | s/ep |
| :--- | :--- | ---: | ---: | ---: | ---: |

## 3. Principle C: C2 (`m_bigearthnet`) & C1 (`m_eurosat 2k`, `p=0.0` vs `p=0.2`)
| Grid | Arm | Best LR | Clean / mAP_macro | mAP_micro | Photo | BandDrop (1 / 2 / mean) | opp_gamma | z/h rms |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| C2 bigearthnet | `C-fly` | `0.002` | 64.37 | 72.22 | 46.30 | 43.76 / 28.50 / **36.13** | 0.135 | 1.89 |
| C2 bigearthnet | `C-dense-early` | `0.002` | 63.42 | 71.87 | 42.95 | 20.69 / 14.52 / **17.60** | — | — |
| C2 bigearthnet | `C-dense-late` | `0.002` | 59.94 | 68.52 | 42.26 | 46.66 / 35.45 / **41.05** | — | — |
| C2 bigearthnet | `C-null` | `0.002` | 64.56 | 72.82 | 45.77 | 42.97 / 26.29 / **34.63** | 0.162 | 2.04 |
| C1 2k (p=0.0) | `C-fly` | `0.1` | 96.55 | — | 67.00 | 75.65 / 45.50 / **60.58** | 0.100 | 0.29 |
| C1 2k (p=0.0) | `C-dense-early` | `0.2` | 96.00 | — | 65.37 | 58.30 / 38.60 / **48.45** | — | — |
| C1 2k (p=0.0) | `C-dense-late` | `0.1` | 96.00 | — | 65.60 | 78.35 / 50.00 / **64.17** | — | — |
| C1 2k (p=0.0) | `C-null` | `0.1` | 95.95 | — | 66.48 | 73.60 / 45.25 / **59.42** | 0.104 | 0.29 |
| C1 2k (p=0.2) | `C-fly` | `0.1` | 96.40 | — | 68.48 | 94.15 / 82.80 / **88.47** | 0.099 | 0.28 |
| C1 2k (p=0.2) | `C-dense-early` | `0.2` | 94.85 | — | 63.15 | 88.85 / 70.50 / **79.67** | — | — |
| C1 2k (p=0.2) | `C-dense-late` | `0.1` | 95.75 | — | 65.88 | 93.65 / 86.25 / **89.95** | — | — |
| C1 2k (p=0.2) | `C-null` | `0.1` | 96.00 | — | 68.88 | 93.00 / 83.55 / **88.28** | 0.101 | 0.29 |

## 4. Principle B: B2 (`ade20k` `bs=32` Sanity) & B1 (`tiny_imagenet`)
| Grid | Arm | Best LR | mIoU / Top-1 | Bnd IoU / Scale mean | Thin | Large | Peak VRAM (MB) | s/ep |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

## 5. Projected Stage 2 Cost (8 seeds `0..7`, @ $0.59/h)
| Block | Est. GPU-h | Est. USD |
| :--- | ---: | ---: |
| `confirm_c1_2k (4x8x60)` | 1.01 h | $0.60 |
| `confirm_c1_2k_bd (4x8x60)` | 1.01 h | $0.60 |
| `confirm_c1_500 (4x8x60)` | 0.35 h | $0.21 |
| `confirm_c2 (4x8x25)` | 3.42 h | $2.02 |
| `confirm_a1 (6x8x100 + cifar100c)` | 13.98 h | $8.25 |
| `confirm_a2_saccade (4x8x25)` | 9.33 h | $5.51 |
| `confirm_a2_clutter (3x8x25)` | 8.75 h | $5.16 |
| `confirm_b1 (4x8x45)` | 5.40 h | $3.19 |
| `confirm_b2 (4x8x30)` | 18.86 h | $11.13 |
| **TOTAL STAGE 2** | **62.13 h** | **$36.66** |
