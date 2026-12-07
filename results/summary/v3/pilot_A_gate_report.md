# FlyPrior v3 — Stage 1 Pilot Gate Report

## 1. Automated Gate Checks
| Check | Value | Status | Note |
| :--- | ---: | :---: | :--- |
| `A1_lat_gate_open` | `0.1315` | **PASS** | target >= 1e-3 (micro-pilot was 2e-4) |
| `A1_fb_inh_gate_open` | `0.1368` | **PASS** | target >= 5e-4 (micro-pilot was 4.5e-5) |
| `A1_fb_exc_gain` | `0.2317` | **PASS** | reference exc gain |
| `A1_delta_t_positive` | `4.16` | **PASS** | acc_t4 - acc_t1 > 0 |
| `A1_erf_narrows` | `2.84` | **CHECK** | erf_t4 / erf_t1 < 1.0 |
| `A1_inh_ablation_widens_erf` | `0` | **CHECK** | erf_inh_ablated - erf_trained at t=4 (>0 confirms Hoeller sharpening) |
| `A2_saccade_fly_vs_stateless` | `1.43` | **PASS** | val/acc_t4 A-fly - A-stateless-mod |
| `A2_clutter_fly_vs_stateless` | `1.38` | **PASS** | val/acc_t4 A-fly - A-stateless-mod |
| `B2_vram_under_24gb` | `0` | **CHECK** | MB peak VRAM at bs=32 (<21.5 GB safe) |

## 2. Principle A: A1 (`pilot_a1_gate`, 60 ep) & A2 (`saccade` / `clutter`)
| Arm | Best LR | Top-1 | Occl | acc_t1 -> acc_t4 (delta_t) | lat_gain | fb_inh | fb_exc | erf_t1 -> erf_t4 (ratio) | ERF trained vs inh-abl |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: |
| `A-fly` | `0.2` | 73.94 | 41.88 | 69.78 -> 73.94 (+4.16) | 1.32e-01 | 1.37e-01 | 2.32e-01 | 4.85 -> 13.79 (2.840) | 13.79 vs 13.79 |
| `A-ff-flops` | `0.3` | 74.70 | 45.12 | 74.70 -> — (—) | — | — | — | 4.82 -> 4.82 (1.000) | 4.82 vs 4.82 |
| `A-ff-params` | `0.3` | 72.72 | 42.38 | 72.72 -> — (—) | — | — | — | 4.85 -> 4.85 (1.000) | 4.85 vs 4.85 |
| `A-stateless-mod` | `0.3` | 73.16 | 41.30 | 67.54 -> 73.16 (+5.62) | 1.90e-01 | 1.22e-01 | 2.20e-01 | 4.62 -> 11.98 (2.594) | 11.98 vs 12.32 |
| `A-null-sign` | `0.3` | 73.76 | 43.32 | 69.10 -> 73.76 (+4.66) | 1.76e-01 | 1.98e-01 | 2.67e-01 | 4.92 -> 13.42 (2.729) | 13.42 vs 13.47 |
| `A-free` | `0.2` | 74.18 | 42.84 | 68.98 -> 74.18 (+5.20) | 1.65e-01 | 1.77e-01 | 1.99e-01 | 4.72 -> 13.59 (2.878) | 13.59 vs 13.58 |

### A2 Saccadic & Dynamic-Clutter (`tiny_imagenet`)
| Grid | Arm | acc_t1 | acc_t4 | delta_t | s/ep |
| :--- | :--- | ---: | ---: | ---: | ---: |
| A2 saccade | `A-fly` | 13.67 | 18.12 | +4.45 | 16.8 |
| A2 saccade | `A-ff-flops` | 15.46 | 19.08 | +3.62 | 7.4 |
| A2 saccade | `A-stateless-mod` | 15.21 | 16.69 | +1.48 | 16.7 |
| A2 saccade | `A-null-sign` | 13.64 | 18.06 | +4.42 | 16.6 |
| A2 clutter | `A-fly` | 13.45 | 16.04 | +2.59 | 31.6 |
| A2 clutter | `A-ff-flops` | 12.74 | 15.18 | +2.44 | 15.7 |
| A2 clutter | `A-stateless-mod` | 14.30 | 14.66 | +0.36 | 30.5 |

## 3. Principle C: C2 (`m_bigearthnet`) & C1 (`m_eurosat 2k`, `p=0.0` vs `p=0.2`)
| Grid | Arm | Best LR | Clean / mAP_macro | mAP_micro | Photo | BandDrop (1 / 2 / mean) | opp_gamma | z/h rms |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |

## 4. Principle B: B2 (`ade20k` `bs=32` Sanity) & B1 (`tiny_imagenet`)
| Grid | Arm | Best LR | mIoU / Top-1 | Bnd IoU / Scale mean | Thin | Large | Peak VRAM (MB) | s/ep |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

## 5. Projected Stage 2 Cost (8 seeds `0..7`, @ $0.59/h)
| Block | Est. GPU-h | Est. USD |
| :--- | ---: | ---: |
| `confirm_c1_2k (4x8x60)` | 1.07 h | $0.63 |
| `confirm_c1_2k_bd (4x8x60)` | 1.07 h | $0.63 |
| `confirm_c1_500 (4x8x60)` | 0.37 h | $0.22 |
| `confirm_c2 (4x8x25)` | 3.33 h | $1.97 |
| `confirm_a1 (6x8x100 + cifar100c)` | 22.58 h | $13.32 |
| `confirm_a2_saccade (4x8x25)` | 9.60 h | $5.66 |
| `confirm_a2_clutter (3x8x25)` | 9.00 h | $5.31 |
| `confirm_b1 (4x8x45)` | 5.40 h | $3.19 |
| `confirm_b2 (4x8x30)` | 18.86 h | $11.13 |
| **TOTAL STAGE 2** | **71.28 h** | **$42.05** |
