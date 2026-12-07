# FlyPrior v3 — Stage 1 Pilot Gate Report

## 1. Automated Gate Checks
| Check | Value | Status | Note |
| :--- | ---: | :---: | :--- |
| `B2_vram_under_24gb` | `4862` | **PASS** | MB peak VRAM at bs=32 (<21.5 GB safe) |

## 2. Principle A: A1 (`pilot_a1_gate`, 60 ep) & A2 (`saccade` / `clutter`)
| Arm | Best LR | Top-1 | Occl | acc_t1 -> acc_t4 (delta_t) | lat_gain | fb_inh | fb_exc | erf_t1 -> erf_t4 (ratio) | ERF trained vs inh-abl |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: |

### A2 Saccadic & Dynamic-Clutter (`tiny_imagenet`)
| Grid | Arm | acc_t1 | acc_t4 | delta_t | s/ep |
| :--- | :--- | ---: | ---: | ---: | ---: |

## 3. Principle C: C2 (`m_bigearthnet`) & C1 (`m_eurosat 2k`, `p=0.0` vs `p=0.2`)
| Grid | Arm | Best LR | Clean / mAP_macro | mAP_micro | Photo | BandDrop (1 / 2 / mean) | opp_gamma | z/h rms |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |

## 4. Principle B: B2 (`ade20k` `bs=32` Sanity) & B1 (`tiny_imagenet`)
| Grid | Arm | Best LR | mIoU / Top-1 | Bnd IoU / Scale mean | Thin | Large | Peak VRAM (MB) | s/ep |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B2 ade20k (4k) | `B-fly` | `0.004` | 5.93 | 1.50 | 5.83 | 38.79 | 4361 | 58.2 |
| B2 ade20k (4k) | `B-pyramid` | `0.004` | 5.84 | 1.52 | 5.88 | 37.73 | 3728 | 32.5 |
| B2 ade20k (4k) | `B-uniform` | `0.004` | 4.64 | 1.12 | 4.31 | 35.76 | 4670 | 66.8 |
| B2 ade20k (4k) | `B-anti-fly` | `0.004` | 3.56 | 0.82 | 2.81 | 32.98 | 4862 | 62.9 |
| B1 tiny (30k) | `B-fly` | `0.2` | 20.66 | 13.35 | — | — | 841 | 31.4 |
| B1 tiny (30k) | `B-pyramid` | `0.2` | 20.61 | 12.92 | — | — | 541 | 11.3 |
| B1 tiny (30k) | `B-uniform` | `0.2` | 18.59 | 11.32 | — | — | 1067 | 39.2 |
| B1 tiny (30k) | `B-anti-fly` | `0.2` | 15.21 | 8.76 | — | — | 1161 | 33.9 |

## 5. Projected Stage 2 Cost (8 seeds `0..7`, @ $0.59/h)
| Block | Est. GPU-h | Est. USD |
| :--- | ---: | ---: |
| `confirm_c1_2k (4x8x60)` | 1.07 h | $0.63 |
| `confirm_c1_2k_bd (4x8x60)` | 1.07 h | $0.63 |
| `confirm_c1_500 (4x8x60)` | 0.37 h | $0.22 |
| `confirm_c2 (4x8x25)` | 3.33 h | $1.97 |
| `confirm_a1 (6x8x100 + cifar100c)` | 13.98 h | $8.25 |
| `confirm_a2_saccade (4x8x25)` | 9.33 h | $5.51 |
| `confirm_a2_clutter (3x8x25)` | 8.75 h | $5.16 |
| `confirm_b1 (4x8x45)` | 34.71 h | $20.48 |
| `confirm_b2 (4x8x30)` | 74.26 h | $43.82 |
| **TOTAL STAGE 2** | **146.88 h** | **$86.66** |
