# When multi-resolution feature allocation and sparse per-channel routing pay off in small vision networks (as of November 2026)

Reading notes on sources. Numbers were read from the arXiv full text (ar5iv / arXiv HTML) through an automated page reader unless marked otherwise. "Figure only" means the paper gives the value only in a plot and I could not read it. Items marked UNVERIFIED come from search snippets or secondary summaries, not from the paper itself.

## 1. Multi-resolution designs (HRNet, OctConv, Big-Little Net, MSDNet, FPN, scale-equivariant nets): where do they win at matched FLOPs, is classification a tie, and how should channels be allocated across resolutions?

### Takeaway
At matched parameters and FLOPs, parallel high-resolution designs are roughly a tie on ImageNet classification (0.1 to 0.3 points for bottleneck HRNet vs ResNet) and win clearly on tasks that need spatial precision: keypoints (+3 to 4 AP), small-object detection (+1.4 to 1.5 AP_small, FPN +4.6 AP_small and +12.9 small-object recall), segmentation, and early-exit/anytime prediction. Evidence on channel allocation points the same way from several directions: the best allocation is task-dependent, classification tolerates (even prefers) pushing most channels and blocks to low resolution, and nobody has published a justification for the C/2C/4C/8C rule.

### Cited Findings

HRNet (Wang et al., TPAMI 2020), ImageNet classification, appendix Table XV:
- Basic-block family: HRNet-W18-C 21.3M params / 3.99 GFLOPs / 23.1% top-1 error vs ResNet-38 28.3M / 3.80 / 24.6%; HRNet-W30-C 37.7M / 7.55 / 21.9% vs ResNet-72 48.4M / 7.46 / 23.3%; HRNet-W40-C 57.6M / 11.8 / 21.1% vs ResNet-106 64.9M / 11.1 / 22.7% — [HRNet, arXiv 1908.07919](https://ar5iv.labs.arxiv.org/html/1908.07919)
- Bottleneck family (the fairer comparison, against standard ResNets): HRNet-W44-C 21.9M / 3.90 / 23.0% vs ResNet-50 25.6M / 3.82 / 23.3%; HRNet-W76-C 40.8M / 7.30 / 21.5% vs ResNet-101 44.6M / 7.30 / 21.6%; HRNet-W96-C 57.5M / 10.2 / 21.0% vs ResNet-152 60.2M / 10.7 / 21.2%. That is a 0.1 to 0.3 point gap at matched cost — [HRNet, arXiv 1908.07919](https://ar5iv.labs.arxiv.org/html/1908.07919)

HRNet on dense and localization tasks:
- COCO pose (256x192): HRNet-W32 28.5M / 7.10 GFLOPs / 74.4 AP vs SimpleBaseline ResNet-50 34.0M / 8.90 / 70.4 AP and ResNet-152 68.6M / 15.7 / 72.0 AP — [HRNet, arXiv 1908.07919](https://ar5iv.labs.arxiv.org/html/1908.07919)
- Cityscapes val, single scale: HRNetV2-W40 45.2M / 493 GFLOPs / 80.2 mIoU and HRNetV2-W48 65.9M / 696 / 81.1 vs DeepLabv3+ (Xception-71) 43.5M / 1445 / 79.6 and PSPNet (D-ResNet-101) 65.9M / 2018 / 79.7 — [HRNet, arXiv 1908.07919](https://ar5iv.labs.arxiv.org/html/1908.07919)
- COCO detection, Faster R-CNN: HRNetV2p-W32 45.0M / 245 GFLOPs: 39.6 AP, 23.7 AP_S (1x) and 40.9 AP, 24.4 AP_S (2x) vs R-101-FPN 57.8M / 239 GFLOPs: 39.2 / 22.3 (1x) and 39.8 / 22.9 (2x). The small model does not win: HRNetV2p-W18 (26.2M, 159 GFLOPs) 36.2 AP / 20.7 AP_S vs R-50-FPN (39.8M, 172 GFLOPs) 36.7 / 20.9 at 1x — [HRNet, arXiv 1908.07919](https://ar5iv.labs.arxiv.org/html/1908.07919)
- Ablations: repeated fusion matters (final fusion only 70.8 pose AP / 74.8 mIoU; plus across-stage fusion 71.9 / 75.4; plus within-stage fusion 73.4 / 76.4). Starting all four streams at the input instead of adding them gradually is worse (72.5 vs 73.4 AP; 75.7 vs 76.4 mIoU). Keypoint AP read from the lowest-resolution stream alone is below 10 AP — [HRNet, arXiv 1908.07919](https://ar5iv.labs.arxiv.org/html/1908.07919)
- The paper states the C, 2C, 4C, 8C widths and gives no justification or ablation for them — [HRNet, arXiv 1908.07919](https://ar5iv.labs.arxiv.org/html/1908.07919)

HRNet at about 1M parameters (Lite-HRNet, CVPR 2021):
- COCO pose val 256x192: Lite-HRNet-18 1.1M / 0.20 GFLOPs / 64.8 AP; Lite-HRNet-30 1.8M / 0.31 / 67.2 AP; MobileNetV2 1x 9.6M / 1.48 / 64.6 AP; ShuffleNetV2 1x 7.6M / 1.28 / 59.9 AP; Small HRNet-W16 1.3M / 0.54 / 55.2 AP — [Lite-HRNet, arXiv 2104.06403](https://ar5iv.labs.arxiv.org/html/2104.06403)
- Cityscapes val 512x1024: Lite-HRNet-18 1.1M / 1.95 GFLOPs / 73.8 mIoU; Lite-HRNet-30 1.8M / 3.02 / 76.0; MobileNetV3-Small 0.5M / 2.7 / 68.4; MobileNetV2-0.5 0.3M / 3.73 / 68.6; HRNet-W16 2.0M / 7.8 / 68.6 — [Lite-HRNet, arXiv 2104.06403](https://ar5iv.labs.arxiv.org/html/2104.06403)
- These comparisons are not cost-matched pairs; the single-resolution baselines differ in both params and FLOPs — [Lite-HRNet, arXiv 2104.06403](https://ar5iv.labs.arxiv.org/html/2104.06403)
- U-HRNet reports that the high-resolution branches in the last two HRNet stages "are not very necessary" for Cityscapes segmentation when trained from scratch (75.1 mIoU, about 5 points above HRNetV2-W18-small-v2) — UNVERIFIED, search snippet of [U-HRNet, arXiv 2210.07140](https://arxiv.org/pdf/2210.07140)
- ICNet branch ablation on Cityscapes: low-resolution branch only 59.6 mIoU, two branches 66.5, three branches 67.7; the low-resolution branch alone misses small regions such as poles and traffic signs — UNVERIFIED, search snippet of [ICNet, arXiv 1704.08545](https://arxiv.org/pdf/1704.08545)

FPN (Lin et al., CVPR 2017), COCO minival, ResNet-50:
- RPN: AR@1k 48.3 (single-scale C4) to 56.3 (FPN); small-object AR@1k 32.0 to 44.9 (+12.9). Without the top-down path 49.5 / 30.5; without lateral connections 46.1 / 26.5 — [FPN, arXiv 1612.03144](https://ar5iv.labs.arxiv.org/html/1612.03144)
- Faster R-CNN: AP 31.6 to 33.9 (+2.3), AP_small 13.2 to 17.8 (+4.6) — [FPN, arXiv 1612.03144](https://ar5iv.labs.arxiv.org/html/1612.03144)

Octave Convolution (Chen et al., ICCV 2019), ImageNet classification:
- ResNet-50: baseline 77.0% at 4.105 GFLOPs; alpha=0.125 78.2% at 3.587; alpha=0.25 78.0% at 3.123; alpha=0.5 77.4% at 2.383; alpha=0.75 76.7% at 1.891 (alpha = share of channels held at half resolution). Accuracy vs alpha is concave with the peak at alpha=0.125 — [OctConv, arXiv 1904.05049](https://ar5iv.labs.arxiv.org/html/1904.05049)
- ResNet-26: 73.2% at 2.353 GFLOPs to 76.1% at 1.871 (alpha=0.25, +2.9); gains shrink with depth (ResNet-101 +0.7, ResNet-200 +0.4) — [OctConv, arXiv 1904.05049](https://ar5iv.labs.arxiv.org/html/1904.05049)
- Small models: Oct-MobileNetV2 (alpha=0.375) 72.0% at 256M FLOPs vs MobileNetV2 72.0% at 300M; Oct-MobileNetV1-0.75 70.5% at 213M vs 70.3% at 325M — [OctConv, arXiv 1904.05049](https://ar5iv.labs.arxiv.org/html/1904.05049)
- Test-resolution shift: Oct-ResNet-50 (alpha=0.5) trained at 256; gain over ResNet-50 grows with test size, +0.7 at 256, +0.9 at 384, +1.1 at 640, +1.2 at 740 — [OctConv, arXiv 1904.05049](https://ar5iv.labs.arxiv.org/html/1904.05049)
- Wall-clock roughly tracks FLOPs on CPU with TVM: 119 ms baseline, 99 ms at alpha=0.25, 74 ms at alpha=0.5 — [OctConv, arXiv 1904.05049](https://ar5iv.labs.arxiv.org/html/1904.05049)

Big-Little Net (Chen et al., ICLR 2019), ImageNet:
- bL-ResNet-50 (alpha=2, beta=4) 22.69% top-1 error at 2.85 GFLOPs vs ResNet-50 23.66% at 4.09; bL-ResNet-101 21.80% at 3.89 vs 21.95% at 7.80; bL-ResNet-152 21.16% at 5.04 vs 21.51% at 11.51 — [Big-Little Net, arXiv 1807.03848](https://ar5iv.labs.arxiv.org/html/1807.03848)
- Allocation: the "Big" branch (most layers and channels) runs at LOW resolution; the high-resolution "Little" branch is cut by alpha in width and beta in depth. ResNet-50: alpha=2 gives 22.69 to 22.72% at about 2.9 GFLOPs, alpha=4 gives 23.15 to 23.20% at about 2.5 GFLOPs. Low resolution alone is much worse (ResNet-50-lowres 26.10% at 1.29 GFLOPs), so the thin high-resolution branch buys about 3.4 points — [Big-Little Net, arXiv 1807.03848](https://ar5iv.labs.arxiv.org/html/1807.03848)
- Merging by addition beats concatenation (22.69% vs 24.04%, different FLOPs) — [Big-Little Net, arXiv 1807.03848](https://ar5iv.labs.arxiv.org/html/1807.03848)

MSDNet (Huang et al., ICLR 2018):
- ImageNet anytime prediction: about 4 to 8 points above ResNet/DenseNet ensembles in the 1e10 to 3e10 FLOP range; budgeted batch at about 1.7e9 average FLOPs: about 75% top-1, about 6 points above a ResNet of the same FLOPs. CIFAR-100: matches a 110-layer ResNet with about one-tenth of the computation. Exact per-budget values are figure only — [MSDNet, arXiv 1703.09844](https://ar5iv.labs.arxiv.org/html/1703.09844)
- Ablation (CIFAR-100, about 3e8 FLOPs): removing multi-scale features "hurts the accuracy only in the lower budget regions"; at the full budget a canonical CNN performs "similarly" — [MSDNet, arXiv 1703.09844](https://ar5iv.labs.arxiv.org/html/1703.09844)

Computation reallocation across resolutions (CR-NAS, ICLR 2020):
- Searched block counts per stage at fixed FLOPs for detection move blocks from high-resolution to low-resolution stages: ResNet-18 [2,2,2,2] to [1,1,2,4]; ResNet-50 [3,4,6,3] to [1,3,5,7]; ResNet-101 [3,4,23,3] to [2,3,17,11] — [CR-NAS, arXiv 1912.11234](https://ar5iv.labs.arxiv.org/html/1912.11234)
- COCO Faster R-CNN FPN 1x at equal FLOPs: ResNet-18 32.1 to 33.8 AP (AP_s 17.4 to 18.2, AP_l 41.9 to 45.8); ResNet-50 36.4 to 38.3 (AP_s 21.8 to 21.8, AP_l 47.2 to 50.7); ResNet-101 38.6 to 40.2 (AP_s 22.8 to 22.7, AP_l 49.6 to 54.2). The gain is on large objects; small objects are flat. Stage-only reallocation gives about +1.0 AP — [CR-NAS, arXiv 1912.11234](https://ar5iv.labs.arxiv.org/html/1912.11234)
- The paper states that ImageNet top-1 and COCO AP across same-FLOP allocations are positively correlated but not aligned; it gives no ImageNet numbers for the reallocated nets — [CR-NAS, arXiv 1912.11234](https://ar5iv.labs.arxiv.org/html/1912.11234)

Scale-equivariant networks and scale shift:
- SESN (Sosnovik et al., ICLR 2020), MNIST-scale, about 495K params, error %: CNN 2.56 (28x28), 1.96 (with scale aug), 2.02 (56x56), 1.60 (56x56 + aug); SESN-vector 2.08 / 1.76 / 1.68 / 1.42. STL-10 (labeled only, 11M WRN): baseline 11.48%, SESN-B 8.51%, but the variant with inter-scale interaction (SESN-C) is worse at 14.08% — [SESN, arXiv 1910.11093](https://ar5iv.labs.arxiv.org/html/1910.11093)
- STIR benchmark (Altstidl et al., 2022; 64x64 images, objects at 48 scales from 17 to 64 px; emoji, MNIST, traffic signs, DOTA aerial objects; 25 to 50 seeds): in-distribution (all scales seen) all models are close; on unseen scales "none of the evaluated models maintain their performance for large differences in scale" and "there is not one model that outperforms all others". The most stable are a shared-weight image-pyramid ensemble and the authors' scale-pooling models, then the steerable models; degradation is stronger towards small scales. The scale-pooling models cost about 75x the baseline per epoch (about 1.2 s vs about 91 to 95 s). Accuracy values are figure only — [STIR, arXiv 2211.10288](https://ar5iv.labs.arxiv.org/html/2211.10288)

### Inferences
- The (B) result in this study (57.1% vs 57.1% Tiny-ImageNet top-1 at matched params and FLOPs) is what the literature predicts: the bottleneck-family HRNet/ResNet gap on ImageNet is 0.1 to 0.3 points, and the MSDNet ablation says multi-scale features matter only for early exits, not for the final classifier.
- The published wins of parallel-resolution designs are on outputs that need localization at or near input resolution (keypoints, small-object recall, boundaries) and on images where objects are small relative to the frame. Oxford-IIIT Pet trimaps at 64x64 are close to a foreground/background task with one large object, so the small mIoU gap (59.5 vs 59.2) is unsurprising. The literature suggests the gap opens with small or thin structures (HRNet AP_S, FPN AR_small, ICNet poles and signs) and with higher output resolution.
- The B-shuffle outcome (lower classification, higher mIoU) is consistent with the allocation evidence: classification and large-object detection favour capacity at low resolution (Big-Little Net, CR-NAS), while dense prediction of fine structure favours capacity at high resolution. No source found tests a permuted-width HRNet directly, so this is an analogy, not a replication.
- Untested in (B) but supported by the literature as places where a multi-resolution prior could separate from a pyramid: test-time resolution shift (OctConv gain grows from +0.7 to +1.2 with test size), unseen object scale (STIR), and early-exit accuracy (MSDNet).
- The 20x wall-clock penalty has precedent only in scale-pooling models (STIR, about 75x); OctConv and Big-Little Net show that two-resolution designs can track FLOPs in wall-clock, so the penalty is an implementation property of dense exchange, not of multi-resolution processing.

### Gaps
- No paper found that ablates how widths should be split across parallel resolutions at fixed FLOPs for HRNet-style nets (C/2C/4C/8C vs alternatives). HR-NAS (arXiv 2106.06560) searches per-branch channels, but I did not retrieve a per-resolution width table from it.
- No matched-cost comparison of HRNet-style vs pyramid at about 1M parameters on small images (32 to 64 px) for classification or segmentation was found; the Lite-HRNet numbers are at 256x192 and above and are not cost-matched pairs.
- HRNet's resolution-of-readout ablation (1x, 2x, 4x) is figure only.
- U-HRNet and ICNet numbers above are from search snippets and were not checked in the papers.

## 2. Foveation, non-uniform sampling and receptive-field mixtures inspired by retina or insect eyes: what benefits are shown?

### Takeaway
The measured benefits are modest robustness gains to small adversarial perturbations and occlusion, at equal or slightly lower clean accuracy; there is no evidence of an accuracy or efficiency win on standard classification, and the multi-scale "cortical" variant costs clean accuracy. I found no quantitative benchmark evidence for insect-eye-inspired sampling.

### Cited Findings
- Vuyyuru et al. (NeurIPS 2020), ResNet-20 on CIFAR-10 and ResNet-18 on ImageNet subsets. Clean top-1: standard 88.13 / 76.80 / 59.46 (CIFAR-10 / ImageNet100 / ImageNet); retinal non-uniform sampling 88.88 / 78.22 / 62.90; cortical multi-scale fixations 85.16 / 73.62 / 56.32 (about 5 points below the coarse-fixation baseline on ImageNet) — [Vuyyuru et al., arXiv 2006.16427](https://ar5iv.labs.arxiv.org/html/2006.16427)
- Same paper, robustness: improvement of "about 0% to 30%" accuracy for L-inf epsilon <= 0.02, nothing at larger perturbations, and below adversarial training on CIFAR-10. Retinal model under PGD: 0.840 at eps 0.005, 0.600 at 0.01, 0.236 at 0.02. CW-L2 on ImageNet10: vanilla 0.692, retinal 0.81, cortical 0.758. Uniform resampling did not help, so the non-uniformity is the active ingredient; ensembling branches did not help. Gradient-obfuscation checks (PGD stronger than FGSM, 0% under unbounded attack) were passed — [Vuyyuru et al., arXiv 2006.16427](https://ar5iv.labs.arxiv.org/html/2006.16427)
- Deza and Konkle (2020), 20-way scene classification at 256x256, AlexNet and ResNet-18, 10 runs each: a texture-based foveated front end generalizes i.i.d. about as well as the undistorted reference and better than SSIM-matched uniform or foveated blur, is more robust to occlusion than the blur models, keeps high-spatial-frequency sensitivity, and both foveated systems show a stronger center bias. Accuracy values are figure only — [Deza and Konkle, arXiv 2006.07991](https://ar5iv.labs.arxiv.org/html/2006.07991)
- R-Blur (Shah et al., NeurIPS 2023), eccentricity-dependent blur and desaturation: 12 to 25 points higher accuracy on perturbed images than the base ResNet while keeping most clean accuracy; up to 33 points above the R-Warp foveation baseline and up to 15 above VOneBlock; certifiable by randomized smoothing — UNVERIFIED at the table level, from the search summary of [R-Blur, arXiv 2308.00854](https://arxiv.org/pdf/2308.00854)

### Inferences
- The retinal result is partly a resolution-allocation effect in the input (many small receptive fields at the fixation point, few large ones in the periphery), which is the closest published analogue to "abundance sets resolution". Its measured payoff is robustness, not clean accuracy, and only for object-centered images.
- For a 64x64 Tiny-ImageNet model the practical robustness axes supported by this literature are occlusion and small-epsilon adversarial noise; neither was a pre-registered metric here, so these are context, not a claim about the study.

### Gaps
- No quantitative classification, robustness or efficiency benchmark for compound-eye or insect-inspired sampling was found; the search returned only architecture proposals without numbers (CompEyeNet 2025, a 2026 neuromorphic insect-vision preprint).
- No matched-FLOP efficiency comparison of foveated vs uniform sampling was found.
- R-Blur per-epsilon tables were not read at the source.

## 3. Multispectral and multimodal fusion: early vs mid vs late at matched budget, and robustness to missing channels, bands or modalities with and without train-time channel dropout

### Takeaway
With all channels present, fusion structure usually moves accuracy by 0 to 3 points and the ordering is task-dependent (mid/hybrid fusion is most often best, pure late fusion is often worst in remote sensing). With channels missing at test time the structure matters by tens of points: an early-fusion model without channel dropout collapses to near chance when one channel is removed, per-channel tokenization partly protects, and train-time channel dropout is the dominant fix (it recovers 40+ points), with separated per-channel pathways adding roughly another 10 points on top. Separated pathways with per-source heads or ensembles are the most robust under missing sources but cost full-input accuracy.

### Cited Findings

ChannelViT (Bao et al., ICLR 2024), ViT-S (22M), per-channel patch tokens plus hierarchical channel sampling (HCS = train-time channel dropout):
- JUMP-CP, 160-way, 8 channels, trained on all 8, patch 16. Accuracy by number of test channels (mean over subsets):

| Test channels | ViT, no HCS | ChannelViT, no HCS | ViT + HCS | ChannelViT + HCS |
|---|---|---|---|---|
| 8 | 52.06 | 66.22 | 56.87 | 68.09 |
| 7 | 5.91 | 41.03 | 49.35 | 61.02 |
| 6 | 1.81 | 24.57 | 42.38 | 53.45 |
| 5 | 2.46 | 14.20 | 35.78 | 45.50 |
| 4 | 2.38 | 8.56 | 29.84 | 37.37 |

  — [ChannelViT, arXiv 2309.16108](https://ar5iv.labs.arxiv.org/html/2309.16108)
- So one missing channel costs the early-fusion ViT 46 points without HCS and 7.5 points with HCS; the channel-separated model loses 25 points without HCS and 7 points with it. HCS also raises full-channel accuracy (52.06 to 56.87 for ViT, 66.22 to 68.09 for ChannelViT) — [ChannelViT, arXiv 2309.16108](https://ar5iv.labs.arxiv.org/html/2309.16108)
- ImageNet, ViT-S/16: without HCS 71.49 on RGB and 29.39 / 33.79 / 21.18 on R / G / B only; with HCS 73.01 and 68.86 / 69.78 / 67.59; ChannelViT + HCS 74.64 and 69.90 / 70.30 / 68.48; single-channel expert models reach 70.04 / 70.61 / 69.47 — [ChannelViT, arXiv 2309.16108](https://ar5iv.labs.arxiv.org/html/2309.16108)
- So2Sat (18 channels, patch 8, both models with HCS): random split, all channels 97.82 (ViT) vs 99.10 (ChannelViT); Sentinel-1 only 50.62 vs 59.75. City split, all channels 62.48 vs 63.01; Sentinel-1 only 41.07 vs 47.39. No So2Sat run without HCS is reported — [ChannelViT, arXiv 2309.16108](https://ar5iv.labs.arxiv.org/html/2309.16108)
- Mixed channel availability at training (JUMP-CP, share of 5-channel vs 8-channel data): at 50/50, ViT gets 52.47±1.82 on 8 channels and ChannelViT 61.88±0.91; at 0/100, 56.87 vs 68.09 — [ChannelViT, arXiv 2309.16108](https://ar5iv.labs.arxiv.org/html/2309.16108)

DiChaViT (Pham and Plummer, NeurIPS 2024), ViT-S (21M), "Full" = all channels at test, "Partial" = subset:

| Model | CHAMMI avg | JUMP-CP full | JUMP-CP partial | So2Sat full | So2Sat partial |
|---|---|---|---|---|---|
| HyperNetViT | 54.54 | 47.07 | 42.43 | 60.73 | 41.88 |
| DepthwiseViT | 60.94 | 49.86 | 44.98 | 60.41 | 43.41 |
| TemplateMixingViT | 57.02 | 52.48 | 43.85 | 55.86 | 37.28 |
| ChAda-ViT | 63.88 | 65.03 | 42.15 | 56.98 | 12.38 |
| ChannelViT | 64.90 | 67.51 | 56.49 | 61.03 | 46.16 |
| DiChaViT | 69.68 | 69.19 | 57.98 | 63.36 | 47.76 |

  — [DiChaViT, arXiv 2405.16419](https://ar5iv.labs.arxiv.org/html/2405.16419)
- Leave-one-channel-out on JUMP-CP (7 of 8 channels) is highly uneven: removing any of three channels costs nothing (ChannelViT 67.2 to 67.4 vs 67.51 full), others cost 6 to 9 points, and one channel costs 30 points (37.70±0.60 ChannelViT, 38.83±0.46 DiChaViT) — [DiChaViT, arXiv 2405.16419](https://ar5iv.labs.arxiv.org/html/2405.16419)
- ChA-MAEViT (2025), same benchmarks and 21M budget: CHAMMI 74.63, JUMP-CP 90.73 full / 68.05 partial, So2Sat 67.44 full / 52.11 partial. A channel-agnostic MAE with supervised loss but without channel-robust training gets 69.54 full / 20.93 partial on JUMP-CP and 64.21 / 15.75 on So2Sat. The paper argues that channels in multi-channel imaging are not redundant, and that patch attention concentrates on a patch's own channel unless channel-and-patch masking forces cross-channel use — [ChA-MAEViT, arXiv 2503.19331](https://arxiv.org/html/2503.19331v3)

CHAMMI (Chen et al., NeurIPS 2023 D&B), ConvNeXt-tiny (about 28M), channel-adaptive first layers, score = weighted F1 over six out-of-distribution tasks:
- Trained from scratch: ChannelReplication 0.344, SliceParam 0.457, TemplateMixing 0.466, TargetParam 0.496, FixedChannels (three separate networks, 83.5M) 0.500, Depthwise 0.517, HyperNet 0.537. After ImageNet fine-tuning the spread collapses to 0.592 to 0.622, and to a 0.001 tie at the top with further training tricks — [CHAMMI, arXiv 2310.19224](https://ar5iv.labs.arxiv.org/html/2310.19224)

Bottleneck fusion (Nagrani et al., NeurIPS 2021, MBT, audio + video transformers):
- Late fusion vs MBT: mini-AudioSet 41.80 vs 43.92 mAP; Epic-Kitchens 37.90 vs 43.40 top-1; VGGSound 63.3 vs 64.1; Moments in Time 36.48 vs 37.26; Kinetics 77.0 vs 80.8 — [MBT, arXiv 2107.00135](https://ar5iv.labs.arxiv.org/html/2107.00135)
- Mid fusion beats both early (fusion layer 0) and late (layer 12); best fusion layer is 8 for bottlenecks and 10 for full cross-attention; at early fusion, bottlenecks beat full cross-attention by "over 2 mAP" at less than half the compute. The number of bottleneck tokens (4, 36, 64, 256, 1024) changes results by less than 0.5 mAP; B=4 is used. Per-layer values are figure only, and variants are not parameter-matched — [MBT, arXiv 2107.00135](https://ar5iv.labs.arxiv.org/html/2107.00135)

SatMAE (Cong et al., NeurIPS 2022), spectral band groups as separate token sets:
- fMoW-Sentinel top-1, ViT-L: stacked channels 57.37, three band groups (RGB+NIR; red edge; SWIR) with independent masking 59.30 (+1.9). Physical grouping 59.30 vs random grouping 58.76 vs two halves 57.78. Supervised ResNet-152 from scratch 49.12 — [SatMAE, arXiv 2207.08051](https://ar5iv.labs.arxiv.org/html/2207.08051)
- EuroSAT: SatMAE stacked 98.94 vs grouped 98.98 (a ceiling tie) — [SatMAE, arXiv 2207.08051](https://ar5iv.labs.arxiv.org/html/2207.08051)

Remote-sensing fusion comparisons, all inputs present:
- So2Sat LCZ42, small CNNs (32/64 filters), 17 classes, overall accuracy without / with band grouping (Sentinel-2 into RGB, red edge, NIR, SWIR; SAR into VH, VV, covariance): hybrid pixel+feature fusion 0.662 / 0.681; feature-level only 0.642 / 0.672; pixel-level (early) only 0.608 / 0.591; decision-level (late) 0.581 / 0.624; hybrid with attention 0.660 / 0.637. Band grouping helps separated-pathway models (+1.9 to +4.3 points) and hurts early fusion and the attention variant (about -2). Seed count and parameter counts are not reported — [Fusion and grouping strategies for LCZ classification, arXiv 2603.04562](https://arxiv.org/html/2603.04562)
- DFC2020 Sentinel-1/2 land cover, self-supervised features, 1,000 labels, linear protocol (average accuracy / mIoU): early fusion 72.8 / 0.490, intermediate 72.7 / 0.498, late 69.9 / 0.476 — [Chen and Bruzzone, arXiv 2103.05543](https://ar5iv.labs.arxiv.org/html/2103.05543)
- SEN12MS land cover: early fusion 88% accuracy (F1 87%) vs late fusion 84% (F1 82%) — UNVERIFIED, search snippet of [Remote Sensing 17(7):1298](https://mdpi.com/2072-4292/17/7/1298)
- BigEarthNet-MM: transformer early fusion F2 (macro) 72.53 vs Sentinel-2-only 71.25, trained with RandomSensorDrop — UNVERIFIED, search snippet of [arXiv 2306.01523](https://arxiv.org/pdf/2306.01523)

Missing sensors in Earth observation (Mena et al.):
- Crop classification (CropHarvest multi-class, 4 sources, weighted F1, 5 runs), all sources vs optical missing: input-level fusion with sensor dropout 71.3 to 46.1; feature-level cross-attention with sensor dropout 69.5 to 60.8; feature-level concatenation trained on all missing-source cases (OOD-f) 73.2 to 65.2; feature-level with auxiliary per-source losses (TIMML) 72.8 to 63.3; per-source heads (ESensI) 71.2 to 59.5. Binary cropland: input-level 80.0 to 72.6; OOD-f 84.7 to 82.5; TIMML 83.1 to 80.1 — [Mena et al., arXiv 2503.19719](https://arxiv.org/html/2503.19719v1)
- No design wins everywhere: OOD-f falls from 68.0 to 27.1 on TreeSatAI-TS when the aerial image is missing, while TIMML goes 65.6 to 59.3. Removing a redundant source often costs under 1 point or helps. The authors conclude robustness depends on the task, the complementarity of sources and the model design — [Mena et al., arXiv 2503.19719](https://arxiv.org/html/2503.19719v1)
- Cost of sensor dropout at full input (input-level fusion): CropHarvest F1 0.648 without dropout vs 0.598 with; LFMC R2 0.714 vs 0.655; PM2.5 R2 0.917 vs 0.525. Ensembles and per-source-head models are reported as the most robust as missingness grows, but are weakest with all sensors (for example LFMC R2 0.313 to 0.326) — [Mena et al., arXiv 2407.15512](https://arxiv.org/html/2407.15512)
- Across four datasets, an ensemble strategy reaches "prediction robustness up to 100%", regression is more affected than classification, and the optical view is the most critical single source — [Mena et al., IGARSS 2024, arXiv 2403.14297](https://arxiv.org/abs/2403.14297)
- Godfrey et al. (2023) compare early fusion (bands stacked) with late fusion (RGB and non-RGB branches merged before the head) for RGB+NIR classification and segmentation, measuring band reliance and robustness to corruptions of individual channels; the abstract gives no numbers — [Godfrey et al., arXiv 2309.12463](https://arxiv.org/abs/2309.12463)

### Inferences
- The (C) ceiling at 99.1% on EuroSAT matches SatMAE's own grouped-vs-stacked tie on EuroSAT (98.98 vs 98.94): with all bands present on an easy task, routing structure cannot show up. The same grouping gave +1.9 points on fMoW-Sentinel and +2 to +4 points for separated-pathway models on So2Sat, so the literature locates the effect on harder tasks and on missing-channel evaluation.
- For the pending band-dropout evaluation the literature gives a clear expectation in direction but conditional on training: without train-time band dropout, early fusion should lose much more than a tower-per-group model when a group is zeroed (ChannelViT table: -46 vs -25 points for one of eight channels; ChA-MAE-style joint models 69.5 to 20.9), but the separated model also degrades substantially unless dropout was used. Since the study's arms are trained without band dropout, the published analogue is the "no HCS" column. Zeroing a channel in a CNN with normalization is not identical to dropping tokens in a ViT, so magnitudes may differ.
- The effect of removing a channel is very uneven across channels (JUMP-CP leave-one-out: 0 to 30 points; Mena: optical vs topography), so a per-group report is more informative than an average. On EuroSAT the original paper found RGB bands individually strongest, so the visible group is the likely critical one.
- A random sparse gate matching the fly gate (99.10 vs 99.12) is consistent with SatMAE's random-grouping ablation (58.76 vs 59.30): most of the benefit, where there is one, comes from having separated groups at all; the physically meaningful assignment adds about half a point at best.
- The MBT finding that 4 bottleneck tokens perform within 0.5 mAP of 1024 supports a narrow fusion bottleneck being essentially free in accuracy; it is not evidence that it helps.
- Most-robust design in the literature: separated encoders with per-source predictions or auxiliary per-source losses, plus train-time source dropout. Most accurate with all inputs: mid/hybrid fusion. These are different models, and the robustness comes at a measurable full-input cost in several studies.

### Gaps
- No matched-parameter and matched-FLOP comparison of early vs sparse/bottlenecked mid fusion for multispectral CNNs under about 5M parameters was found. ChannelViT-style models are parameter-matched (about 21 to 22M) but not FLOP-matched: per-channel tokens multiply sequence length by the channel count.
- No study found that reports EuroSAT accuracy with a physical band group zeroed for early-fusion vs tower-per-group CNNs. A 2026 preprint reports a nested test-time band-dropout protocol on EuroSAT (Patch-MLP baseline 37.78%), and the Any-Optical-Model paper reports about 95.5% linear-probe accuracy with three bands; both are from search snippets and were not verified ([arXiv 2609.21693](https://arxiv.org/pdf/2609.21693), [arXiv 2512.17224](https://arxiv.org/pdf/2512.17224)).
- DiChaViT and ChA-MAEViT report So2Sat "full" accuracies of 61 to 67%, far below ChannelViT's 99.10% random-split figure; they match ChannelViT's city-split number (63.01), so I assume they use the city split, but I did not confirm this in the text.
- Mena et al. 2407.15512 give missing-sensor robustness only in figures; the size of the gain from sensor dropout under missingness could not be read.
- MBT early/mid/late values per fusion layer are figure only.

## 4. Benchmarks that are not at ceiling and stress channel routing; typical small-model accuracies

### Takeaway
EuroSAT with all bands is a known ceiling (GEO-Bench's authors subsample it to 2,000 training images for that reason). The clearest non-saturated, small-image, routing-sensitive options that fit a 1M-parameter budget are So2Sat LCZ42 with the geographic (city / culture-10) split (32x32, 18 channels, 60 to 68% accuracy, published fusion effects of 2 to 10 points), GEO-Bench's small versions (m-so2sat, m-bigearthnet, m-eurosat at reduced train ratios), and BigEarthNet-S2/MM (multi-label, 120x120). JUMP-CP and CHAMMI show the largest routing effects but use larger images and ViT-S-scale models.

### Cited Findings
- So2Sat LCZ42: 400,673 co-registered Sentinel-1/2 patch pairs, 32x32 px at 10 m, 8 SAR channels + 10 optical bands, 17 local climate zone classes; 352,366 train, 24,119 validation, 24,188 test, with validation and test from 10 held-out cities; human label confidence 85%. Original Sentinel-2 baselines on the held-out cities: random forest 0.51 OA, SVM 0.54, ResNeXt-29 + CBAM 0.61 (average accuracy 0.51, kappa 0.58) — [So2Sat LCZ42, arXiv 1912.12171](https://ar5iv.labs.arxiv.org/html/1912.12171)
- So2Sat with small CNNs in 2026: 17-class overall accuracy ranges from 0.581 (late fusion) to 0.681 (hybrid fusion with band grouping); prior published results cited there are 0.710 (MSCA-Net) and 0.736 (MSCA-MSLCZNet) — [arXiv 2603.04562](https://arxiv.org/html/2603.04562)
- So2Sat random split is near ceiling (97.82 to 99.10% with ViT-S/8) whereas the city split is not (62.48 to 63.01%); Sentinel-1-only inference gives 41 to 60% — [ChannelViT, arXiv 2309.16108](https://ar5iv.labs.arxiv.org/html/2309.16108)
- GEO-Bench classification sets (all subsampled, with official train ratios 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1): m-bigearthnet 120x120, 43 classes, 20,000 train, 12 bands; m-so2sat 32x32, 17 classes, 19,992 train / 986 val / 986 test, 18 bands; m-eurosat 64x64, 10 classes, 2,000 train / 1,000 / 1,000, 13 bands — [GEO-Bench, arXiv 2306.03831](https://arxiv.org/pdf/2306.03831v2)
- GEO-Bench on EuroSAT: "m-eurosat also offers limited discriminativity as most models obtain very high accuracy"; it was subsampled to 2,000 training samples to make it harder, and discriminativity increases as the training set shrinks. A randomly initialized ResNet-18 is far below pretrained models on every dataset; ConvNeXt-B with 2% of the data matches ResNet18-Rnd with 100% in aggregate. Results are normalized scores in figures, not tables — [GEO-Bench, arXiv 2306.03831](https://arxiv.org/pdf/2306.03831v2)
- EuroSAT is saturated from several directions: fine-tuned ResNet-50 98.57% on RGB alone, 98.30% on color-infrared, 97.05% on SWIR bands; SatMAE 98.94 to 98.98% — [EuroSAT, arXiv 1709.00029](https://ar5iv.labs.arxiv.org/html/1709.00029); [SatMAE, arXiv 2207.08051](https://ar5iv.labs.arxiv.org/html/2207.08051)
- EuroSAT becomes hard with few labels (RGB version, ResNet-50 fine-tuned): 75.06% with a 10/90 train/test split, 88.53% at 20/80, 96.43% at 80/20. SatMAE's table lists ResNet-18 from scratch at 63.21% on EuroSAT (their protocol), far below the ceiling — [EuroSAT, arXiv 1709.00029](https://ar5iv.labs.arxiv.org/html/1709.00029); [SatMAE, arXiv 2207.08051](https://ar5iv.labs.arxiv.org/html/2207.08051)
- BigEarthNet-MM: 590,326 Sentinel-1/2 pairs, 19-class multi-label, 120x120 px at 10 m, 269,695 / 123,723 / 125,866 split. Early-fusion ResNet-50 from scratch: F2 78.73% sample-averaged, class-average F2 67.23%; VGG16 76.18%; ResNet-152 77.46% — [BigEarthNet-MM, arXiv 2105.07921](https://ar5iv.labs.arxiv.org/html/2105.07921)
- BigEarthNet-S2 with 10% of training data (mAP): ResNet-50 from scratch 69.49, ImageNet-init 80.04, SeCo 82.62; ViT-L from scratch 80.07, SatMAE 82.13 — [SatMAE, arXiv 2207.08051](https://ar5iv.labs.arxiv.org/html/2207.08051)
- fMoW-Sentinel (62 classes, 13 bands, 96x96 input in SatMAE): supervised ResNet-152 from scratch 49.12% top-1, ImageNet-init 54.46%, SatMAE grouped 59.30 to 63.84% — [SatMAE, arXiv 2207.08051](https://ar5iv.labs.arxiv.org/html/2207.08051)
- JUMP-CP (160-way perturbation classification, 8 channels) and CHAMMI (three microscopy sets with 3, 4 and 5 channels; 65,103 + 66,936 + 88,245 single-cell images): routing-sensitive ranges are 47 to 91% (JUMP-CP full), 42 to 68% (JUMP-CP partial), 0.34 to 0.54 CHAMMI score from scratch — [DiChaViT, arXiv 2405.16419](https://ar5iv.labs.arxiv.org/html/2405.16419); [ChA-MAEViT, arXiv 2503.19331](https://arxiv.org/html/2503.19331v3); [CHAMMI, arXiv 2310.19224](https://ar5iv.labs.arxiv.org/html/2310.19224)
- ben-ge extends BigEarthNet with elevation and environmental data (590,326 samples), with an 8k subset used for per-modality downstream evaluation; MAPEX splits it into six modality groups (RGB, red edge, SWIR, NIR, SAR, elevation) — UNVERIFIED, search summary of [MAPEX, arXiv 2507.07527](https://arxiv.org/pdf/2507.07527)
- Sen1Floods11: remote-sensing foundation models all land at 78 to 80% on the Sentinel-1 task (OlmoEarth supplement), and a plain U-Net (91.42 mIoU) beats foundation models (TerraMind 90.78) on the Sentinel-2 task — UNVERIFIED, search summaries of [OlmoEarth supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Herzog_OlmoEarth_Stable_Latent_CVPR_2026_supplemental.pdf) and [arXiv 2511.01990](https://arxiv.org/pdf/2511.01990v2)

### Inferences
- So2Sat LCZ42 on the held-out-city split is the best-supported "harder EuroSAT": same sensor family, 32x32 patches (cheaper than EuroSAT's 64x64), 18 channels in natural physical groups across two sensors, headroom of 30+ points, and a published small-CNN result where grouping and fusion level moved accuracy by 2 to 10 points. Its 352k training patches are the cost; m-so2sat (20k train) from GEO-Bench is the few-GPU-hours version.
- EuroSAT itself can be made discriminative without changing data source in two documented ways: reduce labels (GEO-Bench's 2,000-sample m-eurosat and its train ratios down to 1%), or evaluate under missing bands. Both are closer to what the fusion literature shows to be routing-sensitive than the full-data, all-band accuracy.
- BigEarthNet and fMoW-Sentinel are not at ceiling but use 96 to 120 px inputs and hundreds of thousands of images, so they fit a few GPU-hours only through subsets (m-bigearthnet 20k, or 10% BigEarthNet).
- Note the project constraint: CLAUDE.md forbids adding datasets not in SPEC.md, so these are context for the discussion and future work, not a suggestion to extend the study.

### Gaps
- No published accuracy for a model of about 1M parameters trained from scratch on So2Sat city split, m-so2sat, m-bigearthnet or BigEarthNet was found. GEO-Bench reports ResNet18-Rnd only as normalized scores in figures.
- So2Sat original paper: Sentinel-1-only and fused baselines were not in the retrieved text.
- BEN-GE, Sen1Floods11 and fMoW-Sentinel modality-ablation tables were not read at the source; no routing-structure comparison on them was found.
- No public leaderboard with small-model entries was found for any of these.

## 5. Low-data regime: do modality-separated towers or multi-resolution priors help more with 1 to 10% of labels?

### Takeaway
I found no controlled evidence that separated towers or multi-resolution priors help more at 1 to 10% labels than at full data. What exists says that benchmarks become more discriminative with fewer labels, that pretraining dominates architecture in that regime, and that in one few-label SAR-optical study early and intermediate fusion tie while late fusion is worst.

### Cited Findings
- GEO-Bench: dataset discriminativity increases as the training set decreases, "specifically for m-eurosat"; ConvNeXt overtakes SwinV2 as data shrinks (convolutional bias helps at low data); pretrained ConvNeXt-B at 2% of data matches a randomly initialized ResNet-18 at 100% — [GEO-Bench, arXiv 2306.03831](https://arxiv.org/pdf/2306.03831v2)
- DFC2020 with 1,000 labeled images: early 72.8 AA / 0.490 mIoU, intermediate 72.7 / 0.498, late 69.9 / 0.476. With 10 to 200 labels the supervised image-level baseline beats all self-supervised fusion variants and the fusion ordering is not reported (figure only) — [Chen and Bruzzone, arXiv 2103.05543](https://ar5iv.labs.arxiv.org/html/2103.05543)
- CHAMMI: channel-handling strategy matters most when training from scratch (0.344 to 0.537) and almost not at all after ImageNet fine-tuning (0.592 to 0.622) — [CHAMMI, arXiv 2310.19224](https://ar5iv.labs.arxiv.org/html/2310.19224)
- ChannelViT keeps its advantage when only part of the training data has all channels: with 25% eight-channel data, 57.97±1.36 vs 50.29±1.93 for ViT on 8-channel test; with 100%, 68.09 vs 56.87. The gap is about 8 to 11 points across the range, not larger at low data. On So2Sat with 10 to 100% of 8-channel data the paper says ChannelViT is consistently better (figure only) — [ChannelViT, arXiv 2309.16108](https://ar5iv.labs.arxiv.org/html/2309.16108)
- Scale-equivariant priors give larger relative gains on small labeled sets: STL-10 (5,000 labeled images) 11.48% to 8.51% error at 11M params, vs 2.02% to 1.68% on MNIST-scale — [SESN, arXiv 1910.11093](https://ar5iv.labs.arxiv.org/html/1910.11093)
- EuroSAT RGB with a 10/90 split drops to 75 to 77% for fine-tuned ResNet-50 / GoogLeNet — [EuroSAT, arXiv 1709.00029](https://ar5iv.labs.arxiv.org/html/1709.00029)

### Inferences
- The indirect evidence (CHAMMI from scratch vs fine-tuned, GEO-Bench discriminativity, SESN on STL-10) supports the general claim that structural priors matter more when the model cannot learn the structure from data, which is the regime of a 1M-parameter net trained from scratch on a few thousand labels. It does not show that tower separation specifically helps more at low data.
- A low-label EuroSAT evaluation (for example GEO-Bench's 2,000-sample split or its 1 to 10% ratios) is the cheapest published protocol under which the (C) arms could separate, but the direction is not predicted by any source I found.

### Gaps
- No study found that crosses fusion structure (early vs separated towers vs sparse fusion) with label fraction at matched budget on multispectral data.
- No study found that crosses multi-resolution vs pyramid backbones with label fraction.
- GEO-Bench train-ratio curves are figures only; no per-ratio numbers could be extracted.

## 6. Theory and evidence for modality laziness / greedy learning in early or joint fusion, and whether separated unimodal pathways fix it

### Takeaway
There is solid theory and evidence that jointly trained multi-input networks under-train the encoders of slower-to-learn inputs (encoders from joint training lose 2 to 27 points of linear-probe accuracy relative to unimodal training), and that enforcing unimodal learning fixes it. But the evidence is for joint training with separate encoders (late or intermediate fusion); architectural separation alone does not prevent it. The fixes are training-side: unimodal ensembles, unimodal distillation, gradient modulation, balanced update schedules.

### Cited Findings
- Du et al. (ICML 2023), "modality laziness": linear-probe accuracy of encoders taken from joint late-fusion training vs unimodal training. VGGSound RGB 15.56 vs 23.17, audio 43.44 vs 45.15; UCF101 RGB 75.66 vs 77.08, optical flow 48.08 vs 74.99. Attention fusion leaves the UCF101 flow encoder at 7.72 — [Du et al., arXiv 2305.01233](https://ar5iv.labs.arxiv.org/html/2305.01233)
- Same paper, fixes: Uni-Modal Teacher (distill unimodal features during joint training) 53.5 vs 49.5 linear-head baseline on VGGSound, 76.8 vs 74.3 on Kinetics-400; Uni-Modal Ensemble (average separately trained models) 86.8 vs 82.3 on UCF101 and 91.92±0.14 vs 90.09±0.58 on ModelNet40. The theory (Theorem 3.4, simplified binary model) says joint training learns fewer features overall, each encoder is worse than its unimodal counterpart, and unimodal ensembling beats joint training when unimodal features dominate. Whether cross-modal interaction is worth having is task-dependent (VGGSound: fused classifier 51.0 vs averaged predictions 46.1; UCF101: 84.4 vs 86.8) — [Du et al., arXiv 2305.01233](https://ar5iv.labs.arxiv.org/html/2305.01233)
- Wu et al. (ICML 2022), greedy learner hypothesis, intermediate fusion with MMTM between two unimodal branches: on NVGesture u(depth|RGB)=0.63 vs u(RGB|depth)=0.01. Balanced ("guided") training: Colored-and-gray MNIST 45.26±0.46 to 91.01±1.20 (best unimodal 99.14); ModelNet40 90.09±0.58 to 91.37±0.28; NVGesture from scratch 79.81±1.14 to 80.22±0.73. With two identical modalities the imbalance is about zero — [Wu et al., arXiv 2202.05306](https://ar5iv.labs.arxiv.org/html/2202.05306)
- Peng et al. (CVPR 2022), OGM-GE gradient modulation: CREMA-D concatenation fusion 51.7 to 61.9, summation 51.5 to 62.2, FiLM 50.6 to 55.6; VGGSound 49.1 to 50.6 (concatenation); Kinetics-Sounds 59.8 to 62.3. Audio-only CREMA-D is 52.5, so the unmodulated fused model (51.7) is below its best single modality. In-model unimodal accuracy vs standalone is figure only — [OGM-GE, arXiv 2203.15332](https://ar5iv.labs.arxiv.org/html/2203.15332)
- Huang et al. (ICML 2022), "modality competition", provable in a sparse-coding data model with one-hidden-layer per-modality encoders summed into a fixed head: under joint training, with positive probability an encoder stays near initialization for a class (the other modality "wins" at random init), giving test error at least 1/K for that encoder, and joint test error is lower-bounded by terms that can exceed the best unimodal error — [Huang et al., arXiv 2203.12221](https://ar5iv.labs.arxiv.org/html/2203.12221)
- Consistent observations from the fusion literature: attention over all channels concentrates on a patch's own channel unless masking forces cross-channel use (ChA-MAEViT); removing a redundant source at test time can improve accuracy (Mena et al.: 80.4 without weather vs 80.0 with all sources) — [ChA-MAEViT, arXiv 2503.19331](https://arxiv.org/html/2503.19331v3); [Mena et al., arXiv 2503.19719](https://arxiv.org/html/2503.19719v1)

### Inferences
- These results predict that a tower-per-band-group model trained jointly with one loss will still rely mostly on the easiest groups, so two "pure" groups reaching the head does not guarantee that they are used. The diagnostic these papers use is exactly the pending evaluation: accuracy with one input removed (Wu's conditional utilization rate) or a linear probe on each tower.
- The same literature implies that early fusion is not uniquely "lazy"; the difference is that separated towers make the remedy available (auxiliary per-tower losses, per-tower distillation, gradient modulation), whereas early fusion offers no handle. Since the study forbids per-arm tuning and has frozen training settings, this is an interpretation aid for the band-dropout result, not a change to make.
- If band dropout shows the fly gate and the random sparse gate degrading equally, the modality-competition theory offers a ready explanation (which input wins is decided by learnability and initialization, not by the routing graph).

### Gaps
- All the evidence is for heterogeneous modalities (audio/video, RGB/depth, RGB/flow, views). I found no study of greedy learning across spectral band groups of a single sensor, where inputs are highly correlated and Wu et al.'s identical-modality control suggests the imbalance may be small.
- No direct comparison of early fusion vs separated towers in these papers; all of them start from separate encoders, so "separated pathways fix laziness" is not shown as an architectural effect anywhere I looked.
- Du et al. 2023 does not cover AVE; the Kinetics-400 unimodal numbers could not be fully reproduced by the authors (their appendix A.11).
