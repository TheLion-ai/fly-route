# FlyPrior v3 — Stage 1 Pilot Gate Report

## 1. Automated Gate Checks
| Check | Value | Status | Note |
| :--- | ---: | :---: | :--- |
| `C2_fly_vs_dense_late_map_macro` | `4.067` | **PASS** | C-fly - C-dense-late mAP_macro |
| `C2_fly_vs_dense_late_band_drop` | `-3.766` | **CHECK** | C-fly - C-dense-late band_drop |
| `C1_bdp0.2_fly_vs_dense_late_band_drop` | `-1.725` | **CHECK** | C-fly vs C-dense-late band_drop when trained with band_drop_p=0.2 |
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
| C2 bigearthnet | `C-fly` | `0.002` | 64.00 | 72.29 | 45.62 | 44.61 / 29.96 / **37.29** | 0.150 | 1.87 |
| C2 bigearthnet | `C-dense-early` | `0.002` | 63.42 | 71.87 | 42.95 | 20.69 / 14.52 / **17.60** | — | — |
| C2 bigearthnet | `C-dense-late` | `0.002` | 59.94 | 68.52 | 42.26 | 46.66 / 35.45 / **41.05** | — | — |
| C2 bigearthnet | `C-null` | `0.002` | 63.46 | 71.68 | 45.22 | 44.16 / 29.54 / **36.85** | 0.145 | 1.88 |
| C1 2k (p=0.0) | `C-fly` | `0.2` | 95.85 | — | 69.52 | 75.75 / 46.55 / **61.15** | 0.106 | 0.33 |
| C1 2k (p=0.0) | `C-dense-early` | `0.2` | 96.00 | — | 65.37 | 58.30 / 38.60 / **48.45** | — | — |
| C1 2k (p=0.0) | `C-dense-late` | `0.1` | 96.00 | — | 65.60 | 78.35 / 50.00 / **64.17** | — | — |
| C1 2k (p=0.0) | `C-null` | `0.2` | 96.15 | — | 68.92 | 76.70 / 46.55 / **61.62** | 0.113 | 0.30 |
| C1 2k (p=0.2) | `C-fly` | `0.2` | 95.75 | — | 70.18 | 93.35 / 83.10 / **88.22** | 0.110 | 0.34 |
| C1 2k (p=0.2) | `C-dense-early` | `0.2` | 94.85 | — | 63.15 | 88.85 / 70.50 / **79.67** | — | — |
| C1 2k (p=0.2) | `C-dense-late` | `0.1` | 95.75 | — | 65.88 | 93.65 / 86.25 / **89.95** | — | — |
| C1 2k (p=0.2) | `C-null` | `0.2` | 96.45 | — | 71.75 | 94.10 / 83.65 / **88.88** | 0.124 | 0.31 |

## 4. Principle B: B2 (`ade20k` `bs=32` Sanity) & B1 (`tiny_imagenet`)
| Grid | Arm | Best LR | mIoU / Top-1 | Bnd IoU / Scale mean | Thin | Large | Peak VRAM (MB) | s/ep |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

## 5. Projected Stage 2 Cost (8 seeds `0..7`, @ $0.59/h)
| Block | Est. GPU-h | Est. USD |
| :--- | ---: | ---: |
| `confirm_c1_2k (4x8x60)` | 0.99 h | $0.59 |
| `confirm_c1_2k_bd (4x8x60)` | 0.99 h | $0.59 |
| `confirm_c1_500 (4x8x60)` | 0.35 h | $0.21 |
| `confirm_c2 (4x8x25)` | 3.32 h | $1.96 |
| `confirm_a1 (6x8x100 + cifar100c)` | 13.98 h | $8.25 |
| `confirm_a2_saccade (4x8x25)` | 9.33 h | $5.51 |
| `confirm_a2_clutter (3x8x25)` | 8.75 h | $5.16 |
| `confirm_b1 (4x8x45)` | 5.40 h | $3.19 |
| `confirm_b2 (4x8x30)` | 18.86 h | $11.13 |
| **TOTAL STAGE 2** | **61.98 h** | **$36.57** |
