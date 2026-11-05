# Fly visual organization as inductive bias — revised proposal for AAAI 2027 NeuroAI workshop

Nov 1, 2026 · @Aleksander Obuchowski

## Executive summary

Recommendation: re-aim the study at the AAAI 2027 *Neuro for AI & AI for Neuro* workshop (deadline 20 November 2026), replace the six-block routing prior with three quantified organizing principles from Hoeller et al. (2026), test each against a budget-matched synthetic null, and add an AI-for-Neuro analysis that runs the connectome's own propagation metrics on the trained networks. The result is a paper whose positive and null outcomes are both publishable at this venue.

**What changed from v1 and why**

- **The prior.** v1 compressed nine pathway classes into a 6×6 barcode-affinity graph. That graph carries almost no information, its degree-matched rewirings are a handful of graphs, and it tests the one claim the Cell paper makes least precisely (inter-class routing). v2 uses the three findings that have no counterpart in deep learning: a three-stage hierarchy with a 45/43/12 feedforward/lateral/feedback synapse budget and mostly inhibitory feedback; receptive-field size set by cell-type abundance rather than depth; and input-channel reliance that narrows with depth.
- **The primary outcome.** v1 led with measured joules. At 0.5–2 M parameters, GPU energy differences between matched topologies are measurement noise, and NeuroAI reviewers weigh mechanism and controls over hardware energy. v2 leads with accuracy at matched FLOPs, corruption robustness, and alignment of trained-network statistics with the fly's numbers; energy stays as a secondary, device-level measurement.
- **The venue.** The controlled-study framing (report the null) is a liability at a CVPR efficiency workshop and an asset at a NeuroAI workshop that lists brain-inspired architectures, excitatory–inhibitory balance and sparse, modular representations among its topics.
- **The timeline.** v1 planned a 14-day pilot plus an 11-week study. v2 is a 17-day study (2–19 November) that ends in a complete 8-page long paper, with a 4-page short paper as the pre-declared fallback.
- **A new contribution.** No deep-learning paper reports the feedforward/lateral/feedback share, fractional layer depth, or per-unit input-channel entropy of a trained network. Computing these with the Hoeller pipeline on our models is cheap, novel, and squarely "AI for Neuro".

**Pitch, as the abstract would open.** A 2026 whole-brain map of fly visual pathways reports three quantitative organizing principles absent from deep learning: a shallow three-stage hierarchy carrying 45/43/12% feedforward/lateral/feedback synapses with 69%-inhibitory feedback; receptive-field size set by cell-type abundance rather than depth; and input-channel reliance that narrows with depth. We instantiate each as an inductive bias in a compact vision network, compare it with budget-matched synthetic nulls across seeds, and apply the connectome's own propagation metrics to the trained networks to ask whether gradient descent recovers the fly's numbers.

## Target venue, format and calendar

Target the long-paper track (8 pages, archival) and decide on 14 November whether to drop to the short track (4 pages, non-archival); both go to the same OpenReview portal by 20 November 2026. Details from the [workshop site](https://neuroai-multimodal-workshop.github.io) as read on 1 November 2026:

| Item | Value |
| --- | --- |
| Workshop | Neuro for AI & AI for Neuro: Towards Multi-Modal Natural Intelligence, 2nd edition, with AAAI 2027 |
| Place and days | Montreal, Canada, 22–23 February 2027 |
| Submission deadline | 20 November 2026 (OpenReview; AAAI-27 author kit) |
| Notification | 5 December 2026 |
| Early registration | 15 December 2026 |
| Long paper | Up to 8 pages plus unlimited references and supplement; archival |
| Short paper | Up to 4 pages plus references; non-archival |
| Review | Double-blind under the AAAI-27 policy |
| Listed topics that fit | Brain-inspired architectures; biologically grounded evaluation of AI; multimodal representation learning; neuromorphic computing |
| Organizers | Asim Iqbal (Tibbling Technologies), Shinya Ito (Allen Institute) |

**Long vs short.** The long track is archival, so a long paper here cannot be resubmitted to a CVPR 2027 workshop as an archival paper; a short paper keeps the CVPR option (workshops 20–21 June 2027, Seattle; paper deadlines expected early March, see the [CVPR 2027 call](https://cvpr.thecvf.com/Conferences/2027/CallForWorkshops)). Go long if the 14 November gate passes; otherwise submit short, and carry the completed study to CVPR with energy added.

**Fit with the call.** The call names cortical microcircuit organization, excitatory–inhibitory balance and sparse, modular representations as inspiration for efficient and adaptive AI. Principle A (recurrence budget with sign structure) and Principle C (channel-narrowing routing) map onto those words directly; the AI-for-Neuro analysis maps onto "biologically grounded evaluation of AI systems". Camera-ready date and presentation format are not stated on the site; check the OpenReview venue page before 5 December.

## Scientific motivation: three connectome-derived principles

Hoeller et al. ([Cell, 3 Sept 2026](https://www.sciencedirect.com/science/article/pii/S0092867426009414)) propagated eight visual-input channels through the male fly CNS connectome with a one-parameter flow model and validated the result against physiology (ON/OFF polarity 45/54 cell types; receptive-field size r = 0.96 in the optic lobe). Three of their quantitative findings have no counterpart in the deep-learning literature; each becomes one principle below.

| Principle | Fly finding (Hoeller et al. 2026) | Closest deep-learning ideas | What deep learning lacks |
| --- | --- | --- | --- |
| **A. Recurrence budget with sign structure** | Optic-lobe synapses are 45% feedforward, 43% lateral, 12% feedback; feedforward is 81% excitatory, feedback 69% inhibitory; feedforward and feedback run through largely disjoint neuron populations; all optic-lobe neurons sit within 3 processing layers despite >20 anatomical strata | Lateral-recurrent CNNs that beat parameter-matched feedforward controls ([Spoerer et al. 2020](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008215)); CORnet-S ([Kubilius et al. 2019](https://arxiv.org/pdf/1909.06161v2.pdf)); divisive normalization ([Miller et al. 2022](https://iclr.cc/virtual/2022/poster/6633)); predictive coding's subtractive feedback ([Rao & Ballard 1999](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1038/4580&format=json&resultType=core)); Dale's-law networks ([Cornford et al. 2021](https://www.biorxiv.org/content/10.1101/2020.11.02.364968.full.pdf)) | No measured or prescribed feedforward/lateral/feedback share; no architecture with mostly inhibitory feedback as a prior; no test of disjoint feedforward and feedback units |
| **B. Abundance sets resolution** | Receptive-field size correlates with hierarchical layer (r = 0.30) but better with neuron count per cell type (r = −0.36); every pathway class spans >10× in receptive-field size; hundreds of high-resolution neurons persist at every depth | HRNet's C/2C/4C/8C streams ([Wang et al. 2020](https://ar5iv.arxiv.org/html/1908.07919)); Octave Convolution ([Chen et al. 2019](https://arxiv.org/abs/1904.05049v3)); Big-Little Net; learned per-layer scale ([Pintea et al. 2021](https://arxiv.org/abs/2106.03412v3)) | Resolution is tied to stage index by convention; no design that sets resolution per feature group by unit count and keeps a >10× spread at every depth |
| **C. Channel reliance narrows with depth** | Central-brain visual neurons draw on fewer effective input channels than optic-lobe projection neurons (median 3.2 vs 4.1 of 8); single-channel pathways (polarization, luminance, OFF) survive many synapses; the optic-lobe→central-brain class mapping is sparse and block-structured | Mid-fusion with 4 bottleneck tokens beating early and late fusion ([Nagrani et al. 2021](https://papers.nips.cc/paper_files/paper/2021/file/76ba9f564ebbc35b1014ac498fafadd0-Paper.pdf)); modality-specific experts ([Shukor et al. 2025](https://arxiv.org/pdf/2504.07951v4)); a single token carrying 40–50% of cross-modal attention ([Serra et al. 2026](https://arxiv.org/html/2412.06646v4)); "modality laziness" treated as a defect ([Du et al. 2023](https://arxiv.org/html/2305.01233v3)) | No per-layer curve of effective input-channel count; no architecture that reserves channel-pure routes and a sparse block-structured fusion as a deliberate bias |

**Why these three and not inter-class routing.** The nine pathway classes are a clustering of projection-neuron types by input mixture, not a wiring diagram between modules; the class-to-class mapping is reported only as a sparse confusion-like matrix. A, B and C are reported as numbers, each with a natural synthetic null that keeps the budget and shuffles the structure.

**What the Cell paper does not say.** It makes no claim about energy, trains nothing, uses unsigned propagation on a feedforward-trimmed graph, and defines "visual" as receiving propagated visual input. The paper's own authors flag that adding synaptic sign did not improve their ON/OFF predictions. We treat the three principles as hypotheses about useful inductive biases, not as facts about efficiency.

## Hypotheses and pre-registered predictions

Each principle gets one accuracy hypothesis, one robustness or generalization hypothesis, and one AI-for-Neuro hypothesis; every hypothesis names the control it is tested against and the outcome that counts as a null. All predictions are written down before any training run on 2 November.

| ID | Hypothesis | Tested against | Counts as support | Counts as null |
| --- | --- | --- | --- | --- |
| A1 | At matched parameters and FLOPs, a three-stage network whose lateral and feedback connections follow the 45/43/12 budget with 69% inhibitory feedback reaches higher CIFAR-100 accuracy than the same budget with shuffled placement and signs | A-null (same connection counts, random placement, random signs) and A-ff (all connections feedforward, matched FLOPs) | ≥ 0.5 pt mean gain over A-null, 95% CI excluding 0, across 5 seeds | CI includes 0 |
| A2 | The A-budget network loses less accuracy on CIFAR-100-C (severity 3) than A-null and A-ff | same | ≥ 1.0 pt smaller drop, CI excluding 0 | CI includes 0 |
| A3 | When lateral and feedback weights are left free, gradient descent drives the trained network's measured feedforward/lateral/feedback share and feedback sign ratio toward the fly's values | A-free (unconstrained recurrent net of the same size) | Trained share within ±10 points of 45/43/12 and feedback more inhibitory than lateral | Share stays near initialization or drifts away |
| B1 | Allocating spatial resolution per feature group by unit count (many narrow-RF units, few wide-RF units, >10× spread per stage) beats stage-tied resolution at matched FLOPs on a dense task (Tiny-ImageNet classification plus a segmentation head on Oxford-IIIT Pet) | B-null (same FLOPs, resolution tied to stage) and B-shuffle (same groups, resolution assigned at random) | ≥ 0.5 pt accuracy or ≥ 1.0 mIoU gain, CI excluding 0 | CI includes 0 |
| B2 | Effective receptive-field size per trained group correlates more strongly with group unit count than with stage index | none; a measurement | ∣r∣ with unit count exceeds ∣r∣ with stage index, as in the fly (−0.36 vs 0.30) | Stage index dominates |
| C1 | On 13-band EuroSAT, a network with channel-pure routes and a sparse block-structured fusion gate beats dense early fusion and dense late fusion at matched FLOPs, and degrades less when bands are dropped at test time | C-dense-early, C-dense-late, C-null (same sparsity, random block structure) | ≥ 0.5 pt clean gain or ≥ 2.0 pt gain under band dropout, CI excluding 0 | CI includes 0 |
| C2 | In a dense early-fusion network, the per-unit effective number of input channels (exp of barcode entropy) decreases with depth, as in the fly (4.1 → 3.2) | none; a measurement | Monotone decrease after the stem across seeds | Flat or increasing |
| C3 | Units with similar input-channel barcodes are more strongly connected than units with dissimilar ones (like-to-like) | weight-shuffled control | Positive correlation, CI excluding 0 | No correlation |

**Reporting rule.** Every row is reported whatever the outcome. A paper in which A1, B1 and C1 are null but A3, B2, C2 and C3 replicate the fly's statistics is a positive AI-for-Neuro result and is submitted as such. A paper in which the measurements also fail to match is submitted as a short paper reporting that a budget-matched synthetic control explains the fly's organization at this scale.

## Method: shared harness and three principle-derived architectures

One harness, three principles, each with a budget-matched synthetic null, so that every comparison isolates structure from capacity.

**Shared harness.** A compact three-stage convolutional backbone of 1.0–1.5 M parameters (the fly's optic lobe resolves to three processing layers). Every variant of a principle is matched to its controls within ±3% in parameters and FLOPs, and FLOPs are counted on the unrolled graph. Identical data pipeline, SGD with momentum 0.9, cosine schedule, label smoothing 0.1, 200 epochs on CIFAR-100 and 100 epochs elsewhere; one shared sweep over three learning rates on a validation split, then frozen; no per-variant tuning. Recurrent variants run a fixed three timesteps; feedforward controls are widened to the same FLOPs. Test sets are touched once, at the end.

&#91;embedded content: three fly-derived designs beside their controls\]

The left column is the fly-derived design; the middle column keeps its connection or FLOP budget and shuffles the structure; the right column removes the structure or moves the allocation at matched cost.

**Principle A — recurrence budget with sign structure.**

- *A-fly.* Three stages. Connections are convolutional blocks of three kinds: feedforward (stage s to s+1), lateral (stage s to s, one timestep later) and feedback (stage s+1 to s, one timestep later). Parameters are split 45/43/12 across the three kinds. Feedback output enters its target through a gate in which 69% of channels are subtractive or divisive and 31% additive; lateral output is half facilitative, half subtractive; feedforward weights are unconstrained. Feedback is computed from a dedicated slice of each stage's channels that sends no feedforward output, matching the fly's disjoint feedforward and feedback populations.
- *A-null.* Same block count and parameter count; each block's kind (feedforward, lateral, feedback) and each gate's sign assigned at random, five realizations.
- *A-ff.* All parameters in feedforward blocks, widened to the same FLOPs; the deep-feedforward control.
- *A-free.* An unconstrained three-stage convolutional recurrent network of the same size with free signs; used only for the A3 measurement of what gradient descent chooses.

**Principle B — abundance sets resolution.**

- *B-fly.* Every stage holds four resolution groups at 1, 1/2, 1/4 and 1/8 of input resolution with cross-group exchange after every block, so each stage spans a >10× range of receptive-field area, and the full-resolution group runs to the head. Channels per group follow the abundance rule: each halving of resolution doubles channels, so the full-resolution group holds the most units with the smallest fields.
- *B-null.* The conventional pyramid: one resolution per stage (1, 1/2, 1/4), same FLOPs and parameters.
- *B-shuffle.* Four groups per stage, but the channel allocation is shuffled across resolutions at matched FLOPs; tests whether the abundance rule matters beyond merely having several resolutions.

**Principle C — channel-narrowing routing.**

- *Inputs.* EuroSAT's 13 Sentinel-2 bands grouped into five physical channels (visible, red edge, near infrared, short-wave infrared, coastal and atmospheric), the analogue of the fly's eight peripheral channels.
- *C-fly.* Each channel group has its own route through stage 1 (channel-pure). Between stages 1 and 2 a fixed sparse block-structured gate lets each stage-2 block read from at most two groups. Two routes stay channel-pure to the head. Stage 3 mixes through a four-channel bottleneck, after Nagrani et al.
- *C-dense-early.* All 13 bands concatenated at the input; the standard design.
- *C-dense-late.* One tower per channel group, concatenated at the head.
- *C-null.* The same sparsity as C-fly with the group-to-block assignment drawn at random, five realizations.

**Barcode and layer metrics on networks** (the AI-for-Neuro section gives the full procedure). A unit's input-channel barcode is the Hoeller effective weight: each unit's incoming absolute weights normalized to sum to one, summed over all feedforward paths from each input group. Its fractional layer is the hitting time of the same one-parameter flow model used on the connectome, seeded at the input groups.

## AI-for-Neuro analysis: the connectome's metrics applied to trained networks

The same four statistics Hoeller et al. computed on the fly are computed on every trained network with the same code path, so the paper can say in one table whether gradient descent recovers the fly's numbers. No deep-learning paper reports the first three on a trained model.

**1. Input-normalized weight graph.** Each unit is a node. For a convolution, the edge weight between input channel i and output channel o is the sum of absolute kernel values; for a linear layer, the absolute weight. Each node's incoming edges are normalized to sum to one, exactly the connectome's `inprop` matrix ([reiserlab/visualpathways](https://github.com/reiserlab/visualpathways)). Signs are dropped, as in the Cell analysis; a signed variant is run once as a check.

**2. Fractional layer and the feedforward/lateral/feedback share.** Activation starts at the input-channel groups with probability one. Each edge's traversal probability rises linearly with its normalized weight up to a saturation threshold, then stays at one; a node's activation is the probability that at least one input is active; its layer is its mean activation step. The threshold is the single free parameter: the fly calibrated it on T4 (saturation at 10% of input), we calibrate it so that the stem's first block lands at layer 1 and report sensitivity at half and double the value. Edges are then labelled feedforward (>0.5 layers deeper), lateral (within ±0.5) or feedback (<−0.5), and the share of total normalized weight in each class is reported beside the fly's 45/43/12. For A-free this answers A3; for every other network it is a sanity check that the imposed budget survived training.

**3. Barcode and effective number of input channels.** The effective weight from input group g to unit u is the sum over all forward paths of the product of normalized weights, computed as powers of the trimmed adjacency matrix up to the network depth. The barcode is the vector over g normalized to one; its effective channel count is the exponential of its Shannon entropy, the fly's statistic (4.1 in the optic lobe, 3.2 in the central brain). Reported per block as a curve over depth (C2), and used to cluster units into pathway classes with Ward linkage, as in the Cell paper.

**4. Like-to-like.** For every pair of connected units, the normalized weight is regressed on the cosine similarity of their barcodes, against a control in which weights are shuffled within a layer (C3). The fly reports enrichment within pathway classes; the MICrONS result ([Ding et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11981947/)) found the same in a trained RNN.

**5. Effective receptive field per group.** Gradient-based effective receptive field ([Luo et al. 2016](https://arxiv.org/pdf/1701.04128v2)) measured per resolution group of B-fly and B-shuffle; its area regressed on unit count and on stage index (B2), reported beside the fly's −0.36 and 0.30.

**Cross-check on the connectome.** Before running on networks, the pipeline is run on the public optic-lobe type-to-type matrix from the Hoeller repository and must reproduce their layer assignments (Spearman ≥ 0.95) and the 45/43/12 split within two points. This takes one day and is the paper's proof that the metric transfers unchanged.

**Why this is the paper's safest contribution.** It costs one GPU-hour per network, it is novel on its own (the metrics have never been reported for trained networks), and it reads as "biologically grounded evaluation of AI systems", a listed topic of the workshop. It also protects against a null on A1, B1 and C1: a table showing which fly statistics gradient descent recovers, and which only an imposed prior produces, is a result either way.

## Experimental design

Three small, fast datasets chosen so that every arm runs with 8 seeds inside about 110 GPU-hours, with power stated before the first run.

| Principle | Dataset and task | Primary metric | Robustness metric | AI-for-Neuro metric | Arms × seeds | Approx. GPU-hours |
| --- | --- | --- | --- | --- | --- | --- |
| A | CIFAR-100, 32×32 classification, 200 epochs | Top-1 accuracy at matched FLOPs | Accuracy drop on CIFAR-100-C, severity 3, 15 corruptions | Trained FF/lateral/FB share and feedback sign ratio (A-free); budget retention (A-fly) | A-fly 8, A-null 8 (one random realization per seed), A-ff 8, A-free 8 | 45 |
| B | Tiny-ImageNet, 64×64 classification, 100 epochs; Oxford-IIIT Pet segmentation head fine-tuned 20 epochs | Top-1 accuracy; mIoU | Accuracy on 2× downsampled test images | Effective receptive-field area vs unit count and vs stage index | B-fly 8, B-null 8, B-shuffle 8 | 40 |
| C | EuroSAT multispectral, 13 bands grouped into 5 channels, 64×64, 10 classes, 100 epochs | Top-1 accuracy | Accuracy with one channel group zeroed at test time, averaged over the 5 groups | Effective input-channel count by depth; like-to-like correlation; pathway-class clustering | C-fly 8, C-dense-early 8, C-dense-late 8, C-null 8 | 15 |
| Cross-check | Hoeller optic-lobe type-to-type matrix | Spearman of layer assignments vs the published ones; FF/lateral/FB split |  |  | 1 | 1 |

**Seeds and power.** Small networks on CIFAR-100 vary by about 0.4 points across seeds. With 8 seeds per arm and a two-sided test at α = 0.05, the minimum detectable difference at 80% power is about 0.56 points; with 5 seeds it would be 0.7. The 0.5-point support threshold in the hypothesis table is therefore borderline at 8 seeds, and this is stated in the paper: a gain between 0.3 and 0.56 points is reported as inconclusive, not as support. Robustness differences (CIFAR-100-C, band dropout) are typically several times larger than clean differences, so the 1–2-point thresholds there are well powered. Confidence intervals are bootstrap over seeds; no p-value is reported without its interval.

**Matching.** Parameters and FLOPs within ±3% inside each principle, verified by a script that fails the run otherwise; both numbers appear in every results table. Training compute is matched by epoch count, not by wall-clock.

**Energy, secondary.** For the final model of each arm: joules per image on one GPU via NVIDIA NVML at batch 64 and at batch 1, after warm-up, over a 60-second run, idle-corrected, five repeats in randomized order, fixed clocks where the driver allows. Reported in the supplement with latency percentiles. If a Jetson-class device is available by 12 November, the same protocol runs there and goes in the main text; otherwise the paper makes no deployment-energy claim.

**Held-out rule.** Validation splits are carved from training data for the shared learning-rate sweep; each test set is evaluated once per trained model, after all design choices are frozen on 8 November.

## Seventeen-day execution plan, 2–19 November 2026

The study runs as five overlapping lanes with three gates: design freeze on 8 November, long-or-short decision on 14 November, submission on 19 November, one day before the deadline.

&#91;embedded content: five lanes and three gates, 2–20 November 2026\]

The harness lane must finish before the design freeze; the three principle lanes overlap, with B last because it is the slowest; writing starts while the grids run and ends one day before the deadline.

**Gates and their criteria**

1. **Design freeze, 8 November.** All architectures, controls and the shared learning rate are fixed; the hypothesis table is committed to the repository with a timestamp; the cross-check on the Hoeller matrix has reproduced the published layers (Spearman ≥ 0.95). Nothing after this day changes an architecture.
2. **Long-or-short, 14 November.** Go long if all three principles have complete 8-seed results and at least one of A1/A2, B1/B2, C1/C2 shows a confidence interval excluding zero, or if the AI-for-Neuro table is complete and interpretable either way. Go short if any principle is incomplete or the harness failed matching; the short paper then carries the two complete principles and the metric cross-check.
3. **Submission, 19 November.** Manuscript, supplement, anonymized code archive and the pre-registered hypothesis file uploaded to OpenReview with one day of slack for the AAAI author-kit checks.

**Daily deliverables**

1. 2 Nov — repository, environment, data download for all three datasets; hypothesis table committed; band-grouping script for EuroSAT.
2. 3 Nov — metric pipeline (normalized graph, flow layers, effective weights, barcodes) coded against the Hoeller matrix; cross-check passes.
3. 4 Nov — shared backbone and FLOP/parameter matcher; A-fly, A-null, A-ff, A-free runnable on CIFAR-100.
4. 5 Nov — B-fly, B-null, B-shuffle runnable on Tiny-ImageNet; C variants runnable on EuroSAT.
5. 6–7 Nov — shared learning-rate sweep on validation splits; smoke runs of every arm at one seed; profiler traces showing the unrolled FLOPs match.
6. 8 Nov — design freeze; launch the full A grid (32 runs).
7. 9–10 Nov — launch B (24 runs) and C (32 runs); write the Methods section while they run.
8. 11 Nov — A results and CIFAR-100-C evaluation; A3 measurement on A-free.
9. 12 Nov — C results, band-dropout evaluation, C2 and C3 analyses; energy protocol on the final A and C models.
10. 13 Nov — B results, segmentation fine-tune, effective receptive fields and B2 regression.
11. 14 Nov — long-or-short gate; figure 3 (connectome metrics vs fly values) drafted.
12. 15–16 Nov — full draft: introduction, results, figures 1–5, limitations.
13. 17 Nov — internal review by one colleague outside the project; fix the two largest objections.
14. 18 Nov — final figures, supplement, code archive, author-kit formatting.
15. 19 Nov — submit.

**Capacity.** Two GPUs of RTX 4090 class or one A100 cover the \~110 GPU-hours with the grids running 8–13 November; a single consumer GPU still fits if B's Tiny-ImageNet epochs are cut to 60.

## Paper outline for the 8-page submission

Working title: *Three organizing principles of the fly visual connectome as inductive biases: a controlled study and a metric transfer*. Eight pages in the AAAI-27 format, references and supplement unlimited.

| Section | Pages | Content |
| --- | --- | --- |
| 1 Introduction | 1.0 | The Cell result in four sentences; the three principles; the two questions (do they help as priors; does training recover them); contributions as three bullets |
| 2 Related work | 0.75 | Connectome-constrained fly models (Lappalainen 2024; Shiu 2024; Liew 2025; FlyVision 2026); null-model critiques (Dhiman 2026; FlyNet NeurIPS 2026); the nearest deep-learning idea for each principle (one sentence each) |
| 3 From connectome statistics to architectures | 1.25 | Figure 1; the three designs and their controls; the matching rule |
| 4 Connectome metrics on networks | 0.75 | The pipeline, the T4-style calibration, the cross-check on the Hoeller matrix |
| 5 Results | 2.5 | Figures 2–4; one table per principle with accuracy, robustness and the metric beside the fly value |
| 6 What training recovers and what only a prior produces | 0.75 | Figure 5; the comparison table across all arms |
| 7 Limitations and outlook | 0.5 | Scale, two-dimensional inputs, static metric, no energy claim in the main text |
| References, supplement | — | Full hypothesis file with timestamp; all seeds; energy protocol and numbers |

**The five figures**

1. **Source-to-architecture map.** Left, the fly statistic with its number; right, the architectural element it fixes; below, the control that keeps the budget and removes the structure. One row per principle.
2. **Principle A.** Accuracy and CIFAR-100-C drop for A-fly, A-null, A-ff at matched FLOPs, 8 seeds, intervals; inset: the trained feedforward/lateral/feedback share of A-free next to 45/43/12.
3. **Principle B.** Accuracy and mIoU for B-fly, B-null, B-shuffle; scatter of effective receptive-field area against unit count with the stage-index regression as the counter-example.
4. **Principle C.** Clean and band-dropout accuracy for the four C arms; the effective-input-channel curve over depth for C-dense-early and C-fly, with the fly's 4.1 → 3.2 marked.
5. **Recovery table as a figure.** Rows: the fly's five statistics; columns: every trained arm; cell: the measured value with a mark for within tolerance. This is the AI-for-Neuro result and the figure reviewers will remember.

**Contribution bullets, conditional wording.** (i) A reproducible transformation of three quantified connectome findings into architectures with budget-matched synthetic nulls. (ii) The first application of the connectome's flow-layer, feedforward/lateral/feedback and barcode-entropy metrics to trained networks, validated by reproducing the published fly values. (iii) A controlled answer, positive or null, to whether each principle improves accuracy or robustness at matched cost, and which of the fly's statistics gradient descent recovers on its own.

## Risks, fallbacks and the short-paper contingency

The schedule, not the science, is the largest risk; every fallback below is a smaller paper that is still true.

| Risk | Likelihood | Mitigation | Fallback if it hits |
| --- | --- | --- | --- |
| Effects of A1/B1/C1 fall inside the 0.56-point detection limit | High | Robustness metrics with larger expected effects; 8 seeds; intervals reported | Report as null; lead with the recovery table (Figure 5) and the robustness results |
| Feedback gate with 69% subtractive channels destabilizes training | Medium | Divisive form with a learnable floor; gradient clipping; the gate's share swept once at 50/69/85% in the smoke runs | Use the best-trained sign ratio and report the sweep; A3 still measures what A-free chooses |
| Cross-check on the Hoeller matrix fails to reproduce the published layers | Low | The type-to-type matrix and code are public; threshold calibration is the only free choice | Drop the quantitative comparison to the fly's numbers; keep the metrics as descriptive statistics of trained networks |
| Tiny-ImageNet plus segmentation does not fit the compute window | Medium | Cut epochs to 60; run B last; 4090-class GPUs | Submit B as classification only, segmentation in the supplement or omitted |
| EuroSAT band dropout is too easy (bands are redundant) | Medium | Drop whole physical groups, not single bands; also test with two groups dropped | Replace with the harder BigEarthNet-S2 subset if time allows; otherwise report the two-group condition |
| Reviewers see the three principles as cherry-picked from a richer paper | Medium | Section 3 states why these three (reported as numbers, each with a budget-preserving null) and lists the findings not tested | None needed; this is a framing point, answered in the text |
| A long paper here blocks a CVPR archival resubmission | Certain if long | The 14 November gate weighs this | Submit short (non-archival) and go to CVPR 2027 with energy results added |
| Prior-art collision: a connectome-to-vision paper appears before 20 November | Low | FlyVision (October 2026) is already cited; weekly arXiv check | Cite and position; the metric transfer and the synthetic nulls remain unique |

**Short-paper contingency.** The 4-page version keeps Figure 1, Figure 5 and one principle's results table in full, with the other two principles summarized in one paragraph each and all seeds in a linked repository. It is written from the same manuscript file by deleting sections, so the decision on 14 November costs no extra writing day.

## What was dropped from v1 and why

Four elements of the 1 November proposal are removed or demoted; each is listed with the reason so the decision can be revisited.

| v1 element | Status in v2 | Reason |
| --- | --- | --- |
| Six-block routing graph from a barcode-affinity matrix | Dropped | A 6×6 sparse graph has a handful of degree-matched rewirings and carries less information than seed noise; it tests the Cell paper's least precise claim (inter-class routing) |
| Measured GPU joules as the primary outcome, H2 and H3 | Demoted to supplement | At 0.5–2 M parameters, matched topologies execute the same operations; joule differences are noise, and the adaptive-recurrence saving is generic early exit |
| Conditional one-versus-two-step recurrence | Dropped | Not a finding of the Cell paper and already established (DynamicViT, Edge-RecViT); it would dilute the fly-derived claim |
| CVPR 2027 efficiency-workshop target with an 11-week study | Replaced | The honest, null-tolerant framing fits a NeuroAI venue; the 20 November deadline forces a complete study rather than a pilot plus a promise |
| MobileNetV4 as external baseline | Dropped | A CIFAR-scale study cannot make a deployment claim; within-principle controls answer the scientific question |
| Directed type-to-type effective-influence graph (v1 Stage A) | Kept, repurposed | Used for the cross-check of the metric pipeline, not as a routing prior |

Kept unchanged from v1: the matched-budget control philosophy, the pre-registration of hypotheses, the rule that a null is reported rather than suppressed, the provenance note distinguishing functional affinity from synaptic connectivity, and the commitment to release code and priors.

## References

Source paper and code

- Hoeller J, Zhao A, Nern A, Rogers EM, Romani S, Reiser MB. The organization of visual pathways in the Drosophila brain. *Cell* 189(18):5552–5570, 3 Sept 2026. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0092867426009414); preprint [bioRxiv 10.64898/2025.12.22.696097](https://www.biorxiv.org/content/10.64898/2025.12.22.696097v2.full.pdf); code [reiserlab/visualpathways](https://github.com/reiserlab/visualpathways); toolkit [connectome\_interpreter](https://github.com/YijieYin/connectome_interpreter)

Fly connectome models and critiques

- Lappalainen JK et al. Connectome-constrained networks predict neural activity across the fly visual system. *Nature* 634:1132–1140, 2024. [bioRxiv full text](https://www.biorxiv.org/content/10.1101/2023.03.11.532232.full.pdf)
- Shiu PK et al. A Drosophila computational brain model reveals sensorimotor processing. *Nature* 634:210–219, 2024. [bioRxiv](https://www.biorxiv.org/content/10.1101/2023.05.02.539144.full.pdf)
- Beiran M, Litwin-Kumar A. Prediction of neural activity in connectome-constrained recurrent networks. *Nat Neurosci* 2025. [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.22.581667v1.full)
- Liew et al. Connectome-based modelling reveals orientation maps in the Drosophila optic lobe. NeurIPS 2025. [OpenReview](https://openreview.net/forum?id=vzgkhVS5EC)
- Li Z, Yamauchi A, Liu H, Rao V, Guo J. From the Drosophila visual connectome to general-purpose computer vision. arXiv 2610.08418, Oct 2026. [arXiv](https://arxiv.org/abs/2610.08418)
- Cho, Kang, Kim. A Drosophila whole-connectome network can learn human-designed cognitive tasks. arXiv 2610.10014, Oct 2026. [arXiv](https://arxiv.org/abs/2610.10014)
- Dhiman N. Topological sensitivity in connectome-constrained neural networks. arXiv 2604.04033, 2026. [arXiv](https://arxiv.org/html/2604.04033)
- Dhiman N, Panwar S. Energy-efficient information processing and eligibility-trace plasticity in the Drosophila optic lobe connectome. *Sci Rep* 16:22754, 2026. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13385933/)
- Garcia-Duran et al. Measuring robustness and efficiency in a connectome-constrained fly visual system model on a collision-detection task. NeurIPS 2026. [NeurIPS](https://neurips.cc/virtual/2026/poster/149010)

Principle A — recurrence and sign structure

- Spoerer CJ et al. Recurrent neural networks can explain flexible trading of speed and accuracy in biological vision. *PLoS Comput Biol* 2020. [PLOS](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008215)
- Kubilius J et al. Brain-like object recognition with high-performing shallow recurrent ANNs. NeurIPS 2019. [arXiv](https://arxiv.org/pdf/1909.06161v2.pdf)
- Nayebi A et al. Recurrent connections in the primate ventral visual stream mediate a trade-off between task performance and network size. *Neural Comput* 2022. [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.02.17.431717.full.pdf)
- Miller, Chung, Miller. Divisive feature normalization improves image recognition performance in AlexNet. ICLR 2022. [ICLR](https://iclr.cc/virtual/2022/poster/6633)
- Rao RPN, Ballard DH. Predictive coding in the visual cortex. *Nat Neurosci* 1999. [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1038/4580&format=json&resultType=core)
- Cornford J et al. Learning to live with Dale's principle. ICLR 2021. [bioRxiv](https://www.biorxiv.org/content/10.1101/2020.11.02.364968.full.pdf)
- D'Souza RD et al. Hierarchical and nonhierarchical features of the mouse visual cortical network. *Nat Commun* 13:503, 2022. [Nature](https://www.nature.com/articles/s41467-022-28035-y)

Principle B — resolution and receptive fields

- Luo W et al. Understanding the effective receptive field in deep convolutional neural networks. NeurIPS 2016. [arXiv](https://arxiv.org/pdf/1701.04128v2)
- Wang J et al. Deep high-resolution representation learning for visual recognition. *IEEE TPAMI* 2020. [ar5iv](https://ar5iv.arxiv.org/html/1908.07919)
- Chen Y et al. Drop an octave: reducing spatial redundancy in CNNs with octave convolution. ICCV 2019. [arXiv](https://arxiv.org/abs/1904.05049v3)
- Pintea SL et al. Resolution learning in deep convolutional networks using scale-space theory. *IEEE TIP* 2021. [arXiv](https://arxiv.org/abs/2106.03412v3)

Principle C — channel routing and fusion

- Nagrani A et al. Attention bottlenecks for multimodal fusion. NeurIPS 2021. [NeurIPS](https://papers.nips.cc/paper_files/paper/2021/file/76ba9f564ebbc35b1014ac498fafadd0-Paper.pdf)
- Shukor M et al. Scaling laws for native multimodal models. ICCV 2025. [arXiv](https://arxiv.org/pdf/2504.07951v4)
- Serra et al. The narrow gate: localized image-text communication in native multimodal models. arXiv 2412.06646, 2026. [arXiv](https://arxiv.org/html/2412.06646v4)
- Du C et al. On uni-modal feature learning in supervised multi-modal learning. ICML 2023. [arXiv](https://arxiv.org/html/2305.01233v3)
- Bao Y et al. Channel vision transformers. ICLR 2024. [arXiv](https://arxiv.org/pdf/2309.16108v4)

Analysis metrics

- Elhage N et al. A mathematical framework for transformer circuits. 2021. [transformer-circuits.pub](https://transformer-circuits.pub/2021/framework/index.html)
- Ameisen, Lindsey et al. Circuit tracing: revealing computational graphs in language models. 2025. [methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- Ding Z et al. Functional connectomics reveals general wiring rule in mouse visual cortex. *Nature* 640:459–469, 2025. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11981947/)
- Schlegel P et al. Information flow, cell types and stereotypy in a full olfactory connectome. *eLife* 10:e66018, 2021. [eLife](https://elifesciences.org/articles/66018)
- MacKay RS, Johnson S, Sansom B. How directed is a directed network? 2020. [arXiv](https://arxiv.org/abs/2001.05173)

Venue

- Neuro for AI & AI for Neuro workshop, AAAI 2027. [site](https://neuroai-multimodal-workshop.github.io)
- CVPR 2027 call for workshops. [cvpr.thecvf.com](https://cvpr.thecvf.com/Conferences/2027/CallForWorkshops)
