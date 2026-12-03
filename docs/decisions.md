# Decisions

Dated log of choices made under SPEC.md section 20, and of changes to the spec itself. Dates are local (UTC-5) unless marked UTC. Newest at the bottom.

## 2026-11-04

### Schedule slip

Work on the repo started on 4 Nov. The 2 and 3 Nov deliverables (environment, data, lock, EuroSAT groups, cross-check) were not done on their days. The plan compresses them into 4 to 7 Nov and keeps the 8 Nov launch of grid A.

### Hydra for configuration (supersedes SPEC section 4 "No Hydra")

User's choice. Hydra composes the config; structured-config dataclasses define the schema; entrypoints convert to frozen dataclasses so library code stays Hydra-free. A run is identified by (arm, seed). The config hash covers the composed, resolved config without `seed`, `wandb` and `hydra`, so the freeze lock catches any change to what a run trains, however it was composed. How command-line overrides beyond `arm` and `seed` are handled is not yet decided.

### wandb for viewing (supersedes SPEC section 3 "no experiment tracker")

User's choice. wandb mirrors metrics only. `results/runs/*.json` remain the only source for tables and figures, and nothing reads from wandb. Private project; no wandb link in the paper or the code archive (double-blind).

### Tooling and working rules

Dependencies through `uv add` / `uv sync` only. Logging through loguru. A small `Taskfile.yml` wraps lint and test commands. The user's general working rules (think before coding, simplicity, surgical changes, goal-driven execution) were added to CLAUDE.md. Where "if uncertain, ask" meets "spec silent, use the section 20 default", the section 20 default wins for section 20 items and asking wins for everything else.

### Cross-check no longer blocks the design freeze (changes SPEC section 15.2)

`scripts/freeze.py` no longer requires `results/crosscheck/PASS`. Reason: no training choice depends on the cross-check, since the architectures come from Hoeller's published numbers, and the cross-check is the riskiest item on a schedule that started three days late. What the coupling protected (no metric tuning after seeing trained networks) is kept by two other means: the analysis settings (section 20 items 12, 13, 14, 20) are frozen on 8 Nov in `configs/connectome.yaml`, and `scripts/analyze.py` still refuses to run without PASS, so the cross-check passes before any trained network is analyzed. Fixes made later to pass the cross-check may change code under `flyprior/connectome/` but not the frozen settings. The paper states the date the cross-check passed relative to the freeze. This departs from the proposal's gate 1, which listed the cross-check as a freeze criterion. Decided before the cross-check was attempted, not as a response to a failure.

### Pre-registration date

`hypotheses.yaml` is Appendix A of SPEC.md verbatim except the header comment, which now gives the actual lock date, 2026-11-05 (UTC), instead of the planned 2026-11-02. The header was corrected before the lock existed. One more pre-lock fix: the `null:` key of every row is quoted (`"null":`), because YAML reads a bare `null` key as a null value, which made the "counts as null" field unreachable by name and broke the lock's canonical hash. Appendix A in SPEC.md got the same fix, and its text and `hypotheses.yaml` match apart from the header. No training run of any kind had happened when the lock was written. The locked commit is pushed to the private GitHub repository so the timestamp is witnessed outside this machine.

### Section 20 item 3: A-null placement

Default kept: a non-identity permutation of the (45, 43, 12) shares across the three kinds, drawn per seed from the structure RNG, with gate signs Bernoulli(0.5). The Dirichlet alternative is not used.

### Data sources

- CIFAR-100 and Oxford-IIIT Pet through torchvision (its own md5 checks).
- CIFAR-100-C from Zenodo record 3555552, md5 `11f0ed0f1191edbf9fa23466ae6021d3` taken from the record's API.
- Tiny-ImageNet from `cs231n.stanford.edu`.
- EuroSAT MS from TorchGeo's Hugging Face mirror pinned at commit `1ce6f1bf`; the original `madm.dfki.de` host did not respond on 4 Nov.
- `download_data.py` records each archive's sha256 in `$FLYPRIOR_DATA/manifest.json`.

### EuroSAT band order (SPEC section 5.1 check), open

SPEC section 5.1 places B8A after B08; TorchGeo's loader lists B8A last. These give different tensor indices for nir, swir and coastal_atmos. `scripts/group_eurosat_bands.py` decides from the data: the 60 m bands (B01, B09, B10) are the three smoothest, and their positions differ between the two orders. It stops if neither order fits.

Result (4 Nov), from 30 images fetched by HTTP range from the pinned zip: median roughness puts file indices 0, 8, 9 at 0.08 to 0.11 (60 m), 4 to 6 and 10 to 12 at 0.16 to 0.18 (20 m), and 1 to 3 and 7 at 0.33 to 0.37 (10 m). All 13 positions match TorchGeo's order (B8A last) and contradict SPEC 5.1's. Group indices are therefore visible 1, 2, 3; red_edge 4, 5, 6; nir 7, 12; swir 10, 11; coastal_atmos 0, 8, 9. The provisional `configs/eurosat_groups.yaml` now uses them; the script re-checks on the full train split and writes the pure pair. The zip's directory also confirmed the layout `download_data.py` expects: 27,000 TIFFs in 10 class folders.

### Environment

torch 2.15.0 from PyPI is built against CUDA 13.2, which needs an NVIDIA driver of 580 or newer on the GPU machine. If the remote machine's driver is older, switch to the matching PyTorch wheel index before the freeze.

### Command-line overrides are routed (completes the Hydra decision)

Option C of the three discussed. A run whose only overrides are `arm`, `seed`, `wandb.*` and `post_freeze` is clean and writes `results/runs/<arm>-s<seed>.json`. Any other override makes a dev run: `results/dev/`, tagged `dev` in wandb, overrides listed in the record, never read by tables. Sweeps and smoke runs set `job=sweep|smoke` and write to `results/sweeps/` and `results/smoke/`. Rejected: refusing all other overrides (blocks quick debugging), and allowing them anywhere (a pre-freeze dev run could overwrite a real record).

### Design freeze is opt-in (changes CLAUDE.md rule 2 and 4, SPEC sections 1, 5.2, 15.2)

User's choice. Nothing is blocked until `scripts/freeze.py` writes `configs/frozen.lock`; from then on the lock is enforced as before (`post_freeze=true` to override, excluded from tables). Run records carry `frozen: true|false`, and the paper claims a freeze only for frozen runs. The test guard no longer requires the lock; it still requires `final=True` and an empty `test` field.

### Arm config files are named by arm string

`configs/arm/A-fly.yaml` instead of `configs/arm/A/fly.yaml`, so the override is the exact arm name (`arm=A-fly`) and matcher output is `configs/matched/A-fly.yaml`.

### Build order

User's choice: build all code as soon as possible instead of following the daily milestones.

### Budget matching: width-ratio knob for A and C, FLOPs only for B (changes rule 3)

The matcher could not meet +-3% on both params and FLOPs with the spec's width knobs. Measured best misses with width alone: A-free 10%, A-null 3.3 to 15% depending on the permutation (no seed within 3%), C-dense-early 17%, C-dense-late 16%. Width scales params and FLOPs together, so it cannot change an architecture's FLOPs per parameter. User's choices:

- A-null, A-free, C-dense-early, C-dense-late get a second knob, the stage width ratio r (stage widths C, rC, r^2 C; searched 1.3 to 3.0 in steps of 0.05). Fly arms keep r = 2. With it every arm matches both within about 2.2%, all 8 A-null seeds included. Cost: controls also differ from the fly arm in how width grows across stages.
- B-null and B-shuffle are matched on FLOPs only and report params, like A-ff. No knob can match both: B-fly keeps most channels at the lowest resolution, which is the cheapest place in FLOPs per parameter, so every alternative costs more. Best misses were B-null 56 to 66% (with or without r) and 20 to 600% for all 23 B-shuffle permutations, so the spec's next-permutation fallback cannot help. Pre-registered B1 says "at matched FLOPs" and the proposal leads with accuracy at matched FLOPs. Caveat for the paper: FLOPs-matched B-shuffle permutations that move 8C to full resolution have far fewer params (down to about 1/7 of B-fly's).

The matcher now binary-searches base_width for each combination of the other knobs instead of enumerating the full grid; because params and FLOPs both grow with width, this finds the same optimum. ConvBlock gained an optional inner width (`hidden`) so Principle A can set each connection kind's share; it is still the only block primitive.

### Section 20 item 15: Hoeller data, and how their flow model differs from SPEC 11.2

reiserlab/visualpathways ships no connectivity matrix; their pipeline builds one from neuPrint (token required). `scripts/fetch_hoeller.py` rebuilds it from Janelia's public male-cns v1.0 flat connectome (`gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/`, four feather files pinned by GCS generation and md5) plus, from visualpathways at `23f6ac1`, `TableS1_VPN_in_out_summary.csv` (published per-type layers) and the R7/R8 fill-in edge lists. The rebuilt matrix: 163,992 neurons, 25.1M edges; seed counts match Table S1. One residual type (Lai_R, 46 vs 34 neurons) differs by data source, not pipeline.

The public implementation is followed where it differs from SPEC 11.2's paraphrase (details in `flyprior/connectome/flow.py`): cumulative activation with repeated firing; hitting time not normalized by reached mass; fixed 20-step horizon; non-seed nodes with hitting time below 0.1 count as unreached; per-neuron layers with per-type medians; the 45/43/12 share counts raw synapses over edges leaving optic-lobe neurons; theta fixed at 0.1 (no bisection in their code; `calibrate_theta` is ours, for networks). Barcodes: their trimming keeps edges with 0 < layer difference < 20 and sums 10 path lengths.

Cross-check: PASS. Spearman 0.9986 over 697 right optic-lobe types; shares 45.1 / 42.4 / 12.4 (all within 0.6 points); feedforward 81.4% excitatory and feedback 69.2% inhibitory also reproduce. Verified by re-running independently on 4 Nov. Thresholds unchanged. At theta/2 and 2 theta Spearman is 0.990 and 0.970 (informational). Open for the network side: the share on networks uses the normalized graph, since networks have no synapse counts; to be stated in the paper.

### Section 20 item 10 and C-null

C-null draws its two pure groups at random (rejecting C-fly's pair) and pairs the other three in all three ways, the same construction as C-fly. So C-null has exactly C-fly's budget at every seed.

### Principle A details

One BatchNorm per stage per timestep (time-specific statistics), outside the 45/43/12 split. The kind with the largest share keeps inner width equal to its output width; the other kinds' inner widths are solved to hit the split within one point. Divisive-gate floors count toward the feedback share.

### Config keys

`match.on` is called `match.dims` because YAML reads a bare `on` as `true`.

### Verdicts for rows with several controls or metrics (interpretation of the locked table)

`hypotheses.yaml` lists several controls per comparison row (A1 and A2: A-null and A-ff; B1: B-null and B-shuffle; C1: three controls) and two metrics joined by "or" for B1 and C1, without saying how they combine. Rule written before any result exists: per control, the best verdict over the row's metrics ("or"); per row, the weakest verdict over its controls, so a row is support only if the fly arm beats every registered control. Per-control and per-metric verdicts are always reported beside the row verdict. Flagged for the user to confirm; changing it after results exist would be a forking path.

### Measurement-row rules (A3, B2, C2, C3)

Named functions in `flyprior/stats/verdict.py`, written before any result exists:
- A3 (A-free): support if the seed-mean FF/lateral/FB share is within 10 points of 45/43/12 on every component and the feedback-minus-lateral inhibitory fraction has a bootstrap CI above zero; inconclusive if one of the two holds; null if neither.
- B2 (B-fly and B-shuffle seeds pooled): support if mean(|r unit count| - |r stage|) has a CI above zero; null if the mean is not positive; inconclusive otherwise.
- C2 (C-dense-early): support if every seed's effective-channel curve never rises after the stem and ends lower than it starts; inconclusive if only the seed-mean curve does; null otherwise.
- C3 (C-dense-early): a seed passes when r > 0 and its CI lies above zero and above the shuffled control's 97.5th percentile; support if all seeds pass, inconclusive if at least half do, null otherwise.
The MDD in comparison rows uses the observed pooled seed SD of the two arms; the MDD at the assumed 0.4-point SD is reported beside it.

### Training and data details not fixed by the spec

- LR sweep scored by final-epoch validation top-1. Smoke runs before the sweep use LR 0.1, the middle of the grid. The gate-share smoke runs 20 epochs.
- Whole splits live on the GPU; batching and augmentation are on device, drawn from a generator seeded by (seed, epoch), so a resumed run reproduces an uninterrupted one (tested). The last incomplete training batch is dropped.
- Normalization: standard published per-channel statistics for CIFAR-100 and Tiny-ImageNet; Pet uses Tiny-ImageNet's (the backbone was trained on it); EuroSAT per band from the train split. The EuroSAT cache stores raw values as float16.
- A training step whose gradient norm is not finite is skipped and counted in `nan_events`.
- Pet fine-tune: plain cross-entropy (no label smoothing), one warm-up epoch, its own data-order seed stream.
- Weight decay skips every one-dimensional parameter (BatchNorm, biases, divisive-gate floors).

### A-null permutations actually drawn

With one draw per seed, the eight seeds use three of the five non-identity permutations: seeds 0, 5, 7 give shares (45, 12, 43); seeds 1, 3, 4, 6 give (43, 45, 12); seed 2 gives (12, 45, 43) (order FF, lateral, feedback). The other two permutations never occur. This follows the spec (random draw per seed) and is reported, not rebalanced.

### The share is measured on a block-level graph (A3, recovery rows 1 and 2)

Found when the network graph was built: on SPEC's per-channel graph the flow model labels edges by their position inside a block, not by the block's kind. State-to-block edges come out feedforward, within-block edges lateral, and only the identity pass-throughs feedback, so untrained A-fly measured 56/42/1.5 and A-free 51/47/2 whatever their allocation. User's choice: compute the FF/lateral/feedback share and per-class inhibitory fractions on a block-level graph. Its nodes are the channels between blocks (input bands, stems, block outputs; for A the states h_s), and each block becomes one edge set weighted by the sum of path products through it (residual identity and gate pass-through included; signed variant takes the sign of the summed signed paths). The same flow model, with its own theta calibration (first post-stem block output at layer 1), then labels the edges. Untrained shares (FF/lat/FB %): A-fly 52.8/37.0/10.2; A-null 59.0/23.5/17.6 (seeds 0, 5, 7), 53.9/36.3/9.9 (seeds 1, 3, 4, 6), 42.0/40.6/17.3 (seed 2); A-ff 100/0/0; A-free 48.1/32.7/19.2. Shares are not proportional to parameters even at init, because h_3 receives no feedback and lateral input is a within-stage self-loop. Barcodes, effective channels, pathway classes and like-to-like stay on the per-channel graph; the per-channel share is kept as `share_unit_graph` (supplementary).

### Principle B matching, revisited

User's choices after the FLOPs-only B-null turned out to have 30% of B-fly's params:
- B-null is a four-stage pyramid, one resolution per stage over B-fly's own range (64, 32, 16, 8), matched on both params and FLOPs with the width-ratio knob: +1.3% params, +0.5% FLOPs. This replaces SPEC's three-stage B-null, which could not be matched on both (best miss 56%).
- B-shuffle stays matched on FLOPs only, as the proposal words it ("shuffled across resolutions at matched FLOPs"). It cannot be matched on both: at equal width it already has about B-fly's params, and the permutation only adds FLOPs (+20% to +600%). FLOPs-matched it has 12 to 68% of B-fly's params depending on the seed's permutation; the paper discusses this as a limitation of B1. Seeds 1 to 4 needed the next-permutation fallback because integer widths are too coarse at these sizes; the draws are recorded in `configs/matched/B-shuffle.yaml`.

### Verdict rule confirmed

The user confirmed the rule for rows with several controls and metrics (best over "or" metrics per control, weakest over controls per row) on 4 Nov, before any result exists.

### Network weight-graph conventions (SPEC section 20 item 12 and around it)

Details in `flyprior/connectome/graph.py` and `analysis.py`. Nodes are input bands plus every conv or linear output channel; a conv whose output only feeds a sum writes straight into the sum's nodes, so a residual identity is an edge from block-input channel c to block-output channel c. Identity edges (weight `identity_edge_weight`) only where an existing node enters a sum: residual shortcuts, an Exchange's own-group path, A's gate pass-throughs, C's bottleneck accumulation. Slicing, concatenation, pooling and bilinear resampling add no node. A-free's plain sums are treated as additive gates, so all four A arms share one topology. A's per-timestep state BatchNorms fold as the mean of |gamma_t|/sigma_t. Signed graph: sign(gamma) times sign(sum k); gate pass-throughs take the gate's sign. Flow seeds are the input nodes plus the stem (stems of every tower; MultiRes's opening stride-2 convs). Networks use `flow_max_steps` = 64 and per-node layers. Shares leave out edges leaving the input bands, mirroring the fly matrix. Barcodes: input bands sit at layer -1 for trimming; effective weight sums all forward paths; one effective-channel point per block depth (stem first, head left out). Like-to-like shuffles within (source module, target module) using the run seed; bootstrap 1000 resamples (`liketolike_bootstrap`, new frozen setting), 95% level. ERF: each stage's output after its last Exchange, centre unit at (H // 2, W // 2), gradients summed over images then absolute value then summed over channels, first `erf_images` validation images. Fly values added: `rf_spread_per_class` (more than 10x) and `processing_layers` (3).

### Figures, energy, archive (SPEC sections 14, 15.4, 17)

Colour follows role: fly arm blue, the arm a measurement is about orange, other controls gray, fly values black; each arm keeps one marker. Figure 2's A-free share is its own panel. Panels show per-seed dots, seed mean with CI, and the paired difference to the fly arm with CI (positive always favours the fly arm); arms are labelled with params and FLOPs, `*` marking a FLOPs-only match. Figure 3 pools ERF cells of B-fly and B-shuffle with a pooled fit; figure 5 draws `recovery_table`. Energy: the median-accuracy seed is the lower median of test top-1 over eight seeds; inputs are validation images; latency is per batch; idle power measured before every run; clocks locked to the default applications clock; results go to `results/summary/energy.json`, not into run records. Archive: adds README.md and .python-version; leaves out SPEC.md, CLAUDE.md and docs/ (they name the author or the private repo); scrubs identifiers, emails, wandb links and home paths, then re-checks every file; never rewrites hash-locked files. The proposal author's name must be passed with `--identify`.

## 2026-11-05

### EuroSAT band groups from the train split (SPEC section 5.1, section 20 item 10)

`scripts/group_eurosat_bands.py` ran on the full train split (21,600 images; split drawn by `download_data.py` with split seed 0, so the remote machine draws the same one). Its first run stopped at the band-order check: the roughness sample was the first 2,000 train images, and the train list is in class order, so all 2,000 were AnnualCrop. On AnnualCrop alone B11 is smoother than the cirrus band B10, which broke the "three smoothest are the 60 m bands" test. On a random 2,000 across the split, 9 of 10 classes agree with the test on their own and the pooled median picks indices 0, 8, 9. Fix: the sample is every k-th train image (2,160 images, classes in proportion). The test itself is unchanged.

Result: TorchGeo's order (B8A last), smoothest indices 0, 8, 9, corr(B08, B8A) = 0.98. Group indices are the provisional ones. Mean absolute correlation with bands outside the group: coastal_atmos 0.421, visible 0.448, nir 0.475, red_edge 0.573, swir 0.611. The pure pair is coastal_atmos and visible, replacing the placeholder visible and swir. Budgets are unchanged (`check_match.py --principle C` passes at every seed; the gate keeps one pattern whichever groups are pure); C-fly's gate matrix and C-null's per-seed pure pairs change accordingly. The remote machine still runs the script once, because training reads `$FLYPRIOR_DATA/eurosat/band_stats.json`; its `configs/eurosat_groups.yaml` should come out identical to the committed one.

### Compute: Athena, A100 (SPEC section 16)

User's choice: the experiments run on Athena (Cyfronet PLGrid, A100-SXM4-40GB nodes, driver 595.91, internet on compute nodes), billed to the `plgneuroai-gpu-a100` grant, with the same account, partition and storage split as the group's other project there. `scripts/slurm/` holds the settings (`env.sh`), the login-node setup and one job script per step. torch 2.15 + CUDA 13.2 runs as locked, and bf16 is native on A100, so nothing in the harness changes. Each SLURM job holds several GPUs and runs one training run per GPU through the existing queue. With a shared 48-node partition the GPU count is not the limit, so `train.epochs.tiny_imagenet` stays at 100. The code reaches the cluster as a git bundle over SSH (no GitHub credential on the cluster); results come back by rsync.

## 2026-11-09

### Per-timestep BatchNorm statistics inside Principle A's blocks

Found from the CIFAR-100 LR sweep of 8 Nov: A-fly's validation top-1 peaked near 50% and fell to 27 to 35% by epoch 200 while the training loss kept falling. Cause: the FF, lateral and feedback ConvBlocks are reused at every timestep, and their BatchNorms kept one set of running statistics, although their inputs differ by timestep (at `lat.2` the batch variance was 8 times the running variance at the second timestep and 0.2 times at the third). Training normalizes each call with its own batch, so eval mode could not reproduce it. On the LR 0.2 checkpoint: 35.5% in eval mode, 68.8% with batch statistics, 37.9% after re-estimating the shared statistics, and 75.0% with the same weights and per-timestep statistics for the block BatchNorms (72.0 and 74.0 at LR 0.05 and 0.1; the 20-epoch smoke checkpoint 52.6 to 70.0). Not overfitting (44% on its own training images in eval mode) and not bf16 (fp32 agrees within 0.1 point).

User's choice: every BatchNorm inside those blocks keeps running statistics per timestep and one shared weight and bias (`StepBatchNorm` in `flyprior/models/principle_a.py`). Lateral and feedback blocks hold T - 1 sets, since they first run at the second timestep. Trainable parameters, FLOPs, the kind split and the matched configs are unchanged (`check_match.py --principle A` passes as before). It applies to A-fly, A-null and A-free alike; A-ff and the B and C arms have no reused blocks. In the weight graph these BatchNorms fold as the mean over timesteps of |gamma|/sigma_t, the convention of the state BatchNorms. The alternative, separate BatchNorms per timestep, would triple the block BatchNorm parameters and force a rematch.

The 8 Nov CIFAR-100 sweep, its LR (0.2) and the A-arm smoke and gate-share runs were scored with the broken eval mode. Their records and checkpoints are moved to `results/pre_bnfix/` on Athena and the runs are repeated. The Tiny-ImageNet and EuroSAT sweeps are unaffected.

## 2026-11-10

### Learning rates, design freeze, launch of grid A

The CIFAR-100 sweep repeated after the BatchNorm fix: final validation top-1 71.9 / 73.9 / 74.78 at LR 0.05 / 0.1 / 0.2, no NaN events, final within 0.6 points of the peak at every LR. Tiny-ImageNet (B-fly): 55.07 / 55.85 / 56.16. EuroSAT (C-fly): 99.19 / 99.07 / 99.11. Chosen: 0.2, 0.2, 0.05. For CIFAR-100 and Tiny-ImageNet the best LR is the top of the grid; the grid was not extended (the last doubling gained 0.9 and 0.3 points, and the rate is shared by all arms). Because the A100 partition started no jobs on 9 to 10 Nov, the sweep and smoke runs went through the `plgrid-now` partition as 1 h jobs resuming from checkpoints.

User's choice: freeze on 10 Nov, two days after the planned 8 Nov, with the control arms having run one epoch each (only the fly arms ran the full schedule, in the sweeps). `scripts/freeze.py` wrote `configs/frozen.lock` at d73eb30 and tagged `design-freeze`.

`scripts/slurm/grid.sh` runs a principle's grid as one job with 4 GPUs on one node, 24 h, one run per GPU through the run queue; re-submitting resumes it.

## 2026-11-12

### A restart before the first checkpoint duplicated epochs in the record

Grids A and C ran as chains of 1 h jobs on `plgrid-now` (the A100 partition started nothing). One run, `C-dense-late-s5`, was stopped six epochs in, before its first checkpoint; the restart trained it from epoch 0 again but kept the six per-epoch entries already in its record, which ended with 106 epochs. Training and the final accuracy were unaffected (the repeated epochs reproduced the same values). Fix: `flyprior/train/loop.py` trims the per-epoch lists to the resume epoch whether or not a checkpoint exists. User's choice: apply it during grid B and repeat `C-dense-late-s5`; its first record and checkpoint are kept in `results/superseded/` on Athena. Runs made after the fix record a later commit; the frozen configs are unchanged.

Tests on synthetic data no longer read the real `configs/frozen.lock` (their shortened configs differ from it by design).

## 2026-11-16

### Exploratory follow-up after the grids: mechanisms instead of budgets

All 88 runs are finished and the A and C test evaluations have run. On clean accuracy no fly arm beats all of its controls (A-fly 74.0 against A-ff 76.3 at matched FLOPs; B-fly ties B-null on validation; the C arms sit at 99.1). These results stand as they are and are reported under the locked table; nothing below changes an arm, a control or a verdict.

User's request: look for an implementation of the fly's organization that does give a benefit, verify it in pilots, then run it in full. This is exploratory work after the freeze and after the test results of A and C were seen, and the paper must label it that way. Rules for it:

- Pilot runs are dev runs with `post_freeze=true` (`results/dev/`, never in tables), launched from lists in `results/pilot/` by `scripts/slurm/pilot.sh`. Designs are chosen on the validation split only, with `scripts/dev_robustness.py` (five synthetic corruptions of the validation images written after the CIFAR-100-C recipes). No pilot touches a test set or CIFAR-100-C.
- Every pilot variant that is run is listed here with its result, including the ones that are dropped.
- A design that survives the pilots is run as new arms with seeds 0 to 7 and its own controls, with its prediction and thresholds written in this file before the first full run starts. Its test evaluation goes once through `scripts/evaluate_final.py`. These arms carry `post_freeze: true` and are reported in a separate section, not in the pre-registered tables.

First design, pilot 1 (`results/pilot/p1.txt`): a fixed, parameter-free front end on the A-ff backbone that copies the fly's peripheral processing as operations (`flyprior/models/frontend.py`): local luminance adaptation, divisive contrast normalization, an ON/OFF split, and a separate low-pass luminance channel. Reason: v1 imposed summary statistics of the wiring as budgets, and its nulls keep the same mechanisms, so they tie; the fly arms of A are also 2.5 to 4.4 points worse than A-ff on the fog, brightness and contrast corruptions, the ones gain control should fix. Variants on seeds 0 and 1: `fly`, `fly-nolum` (no luminance channel), `fly` with semi-saturation 0.1 instead of 0.03, and `random` (the null: as many fixed channels from random 5x5 filters and a ReLU). The front end adds 0.1% parameters and 0.8% FLOPs to A-ff, so A-ff itself is the matched no-front-end control.

### Follow-up scope narrowed to principles A, B and C (user's direction, 16 Nov)

The user's direction: keep the three principles, relax fidelity to the connectome's numbers, and change their implementation so that they help training. The front-end pilots (`results/pilot/p1.txt`, `p2.txt`) are outside this scope; pilot 1 was stopped near epoch 23 of 200 with no result read (its dev records and checkpoints stay on Athena and can resume), pilot 2 never started. The modules written for them (`flyprior/models/frontend.py`, and `OnOff` and `MushroomHead` in `flymods.py`) are unused by any arm.

### Principle A, second implementation (`flyprior/models/principle_a2.py`)

Costs found in the first implementation: the stage-1 feedforward block is recomputed at every step on an identical input (about 16% of the unrolled FLOPs, estimated from the block's size); lateral and feedback paths are full ConvBlocks holding 55% of the parameters, so at A-ff's FLOPs the net has base width 48 against 72; the divisive gate sits before a BatchNorm that rescales it; the loss is on the last step only; a quarter of the channels of stages 2 and 3 do not feed forward. Also known from the literature search (`reports/Fly visual priors that pay off.md`): at matched FLOPs recurrent and feedforward nets tie or the feedforward net is slightly ahead, so a tie on clean accuracy is the realistic ceiling, and the gains are at matched parameters and in per-step (anytime) prediction.

A2 keeps the three connection kinds and inhibitory feedback and drops the 45/43/12 parameter budget and the sign masks: stage-1 feedforward computed once; lateral as depthwise 3x3 plus 1x1; feedback as a 1x1 convolution from the stage above that divides the state below after BatchNorm (gain in (0, 1]); lateral and feedback start with no effect; loss averaged over steps (the training loop accepts logits of shape (steps, batch, classes)); no disjoint populations. FLOPs-matched to A-ff within 2%: base width 68 at 3 steps (1.56 M parameters), 82 at 2 steps (2.26 M).

Pilot A (`results/pilot/pA.txt`, seeds 0 and 1, validation only): A2 at 3 steps and at 2 steps; A2 without lateral and feedback (weight-tied recurrence only, width 72); A2 with the loss on the last step only (seed 0); A-ff at base width 46 (the feedforward net at A-fly's parameter count, a comparison v1 did not have); A-ff with `GlobalInhibition` in every block and with `LateralNorm` after every stage (inhibition without unrolling in time).

### Principle C, second implementation (`flyprior/models/principle_c2.py`)

User's idea and choice (16 Nov): C-fly separates channels only at the sensor, while the fly also has channels that branch off one sensor's signal after the first synapse. Hoeller's eight input channels (`SEED_INSTANCES` in `flyprior/connectome/crosscheck.py`) are five sensors (R7, R8, R7d, R8d, HB eyelet) and three such branches (L1, L2, L3, which share the R1 to R6 photoreceptors as their source; that source is general fly anatomy, not a number from the paper). Of the three routes the paper reports as largely unmixed, one is a sensor (R7d, polarization) and two are branches (L3 luminance, L2 contrast). The user chose the version that follows the paper, one split after the first stage, over a version that splits off channels at every depth, which the paper did not measure.

C2 keeps C-fly's stage 1 (one channel-pure tower per band group), its pair mixing of red_edge, nir and swir, and its stage-3 bottleneck. Of C-fly's two pure groups, coastal_atmos stays a whole pure tower (the sensor route). The visible group's stage-1 output is split by channel into three branches: two run alone to the head (the L2 and L3 routes) and the third enters each of the three mixed towers (the L1 route). Six towers instead of five. Mapping visible to luminance is our choice; the paper does not pick it. Matched to C-fly with base width 20 and width ratio 1.9 (C-fly has 2.0): parameters -1.3%, FLOPs +0.3%.

Pilot C (`results/pilot/pC.txt`, seeds 0 and 1, validation only): C2 with visible branching; C2 with the roles swapped (coastal_atmos branches, visible stays whole), the control for which group branches. Both are compared with the finished C-fly, C-null, C-dense-early and C-dense-late runs of seeds 0 and 1 on band dropout computed on the validation images (`scripts/dev_robustness.py`, extended to EuroSAT). Clean accuracy cannot separate the designs (every C arm is at 99.1 to 99.2). Expectation written before any run: no gain over C-fly is predicted. C2 lets a third of the visible tower into the mixed towers, and dropping visible is already C-fly's worst case (54% on seed 0), so C2 may lose there; the swap moves that leak to coastal_atmos, the group whose loss costs nothing, so it may do better than C2 itself.

### Pilot A result: A2 is worse than the first implementation

Validation top-1 after 200 epochs, seeds 0 and 1: A2 at 3 steps 71.74 and 72.04; A2 at 2 steps 73.14 and 72.62; against A-fly 74.78 and 74.72 and A-ff 76.48 and 76.60. Replacing the lateral and feedback ConvBlocks by cheap paths lost about 2.9 points, so A2 is dropped (the ablations of that pilot were still running on Athena when this was written). Kept from it: computing the stage-1 feedforward block once gives bit-identical outputs (checked in train and eval mode) and frees enough FLOPs for base width 52 instead of 48.

### Small screens before any multi-seed run; RunPod (user's direction, 16 Nov)

User's direction: before a multi-seed validation, run small tests of whether the configurations of A, B and C are good, for A in particular other wirings at the same 45/43/12 split. Screens are single-seed (seed 0), short-schedule dev runs (CIFAR-100: 60 epochs), one change at a time against A-fly, with A-fly and A-ff at the same schedule as references; FLOPs stay within 2% of A-ff by rematching the base width. They rank variants only; nothing is claimed from them.

- Wave 1 (`results/pilot/sA.txt`): stage-1 feedforward computed once (`cache_ff1`, width 52); no sign gates; no disjoint populations (`rho=0`); loss at every step (`step_loss`); 2 and 4 steps.
- Wave 2 (`results/pilot/sA2.txt`): `lateral_now` (the lateral block reads the stage's feedforward drive of the same step, so lateral processing adds depth inside a step and also runs at the first step); `fb_after_bn` (the feedback gate acts after BatchNorm); their combination; `lateral_now` without gates, at 2 steps, and without disjoint populations.

All four options are off by default in `PrincipleA`; the default model's outputs are unchanged against the committed code (checked with shared weights), and the frozen hashes are unchanged.

Compute: the user's RunPod account, three RTX 4090 pods in the secure cloud at 0.89 USD per hour each (no community-cloud 4090 and no fourth card were available), spending cap 60 USD. Same driver (595.91) and torch build as Athena. The decoded dataset caches and split files are copied from Athena, so the splits are identical. wandb is offline on the pods. Records carry the device name; wall-clock numbers from the pods are not comparable with Athena's.

### Screen results for A, B and C (16 Nov, validation only, single seed unless stated)

A, seed 0, 60 epochs, all at the 45/43/12 split and within 2% of A-ff's FLOPs: A-ff 75.14; A-fly unchanged 72.74; `step_loss` 73.40; `cache_ff1` (width 52) 73.54, with `fb_after_bn` 73.34; no gates 73.82; `rho=0` (width 47) 74.22; `cache_ff1` at 4 steps (width 44) 74.42 and at 2 steps (width 66) 74.54; `cache_ff1` + `lateral_now` (width 48) 74.58, with `fb_after_bn` 74.60, with `rho=0` 74.54, without gates 74.82, at 4 steps (width 42) 74.02; `cache_ff1` + `lateral_now` at 2 steps (width 58, 2.11 M parameters) 75.08, with `step_loss` 74.84, without gates 75.38, with `rho=0` (width 56) 76.14. `fb_after_bn` and `step_loss` are dropped.

Full schedule (200 epochs) of `cache_ff1` + `lateral_now` at 2 steps, width 58: seed 0 75.80, against A-fly 74.78 and A-ff 76.48 on the same seed. Wave 4 (`results/pilot/sA4.txt`): the same with `rho=0`, width 56, at 200 epochs on seeds 0 and 1.

Remaining ablations of pilot A (200 epochs, seeds 0 and 1): A2 without lateral and feedback 71.74 and 72.22; A2 with last-step loss 72.90 (seed 0); A-ff at width 46 (A-fly's parameter count) 73.98 and 73.26; A-ff with `GlobalInhibition` 75.16 and 75.50; A-ff with `LateralNorm` 75.32 and 75.30. Both inhibition modules lower A-ff and are dropped.

B (`results/pilot/sB.txt`), seed 0, 15 epochs on Tiny-ImageNet, FLOPs within 2% of B-fly: B-null 52.77; B-fly 51.88; exchange between neighbouring groups only (`neighbours`, width 13) 52.42; more blocks in the coarse groups (`group_blocks=[1,1,2,3]`, width 10, 1.62 M parameters) 52.55; both with `[1,2,3,4]` (width 9) 48.98. No variant separates from B-null at this schedule.

C2 on the pod (100 epochs, seeds 0 and 1, band dropout on validation images): visible branching: clean 99.11 and 99.19, one group dropped 72.94 and 68.67, two groups 48.17 and 44.44; coastal_atmos branching: clean 99.00 and 99.30, one group 78.08 and 75.24, two groups 51.66 and 47.91. As expected, branching the visible group costs robustness; validation baselines of the four C arms are not computed yet.

### Principle A: gate strength, state carry, no-feedback control (user's direction, 16 Nov)

User's direction: find out which mechanism of the 2-step A variant helps at A-ff's FLOPs, one change at a time, on validation only. Written before any of these runs started. The rules of the follow-up above hold (dev runs with `post_freeze=true`, every run listed here, shared training settings, FLOPs within 2% of A-ff with parameters reported next to them and not claimed as matched).

Reference configuration ("base"): `cache_ff1`, `lateral_now`, 2 steps, `rho=0`, fly gates, base width 56 (wave 4). Its 200-epoch runs on seeds 0 and 1 were still training when this was written; the 60-epoch lead over A-ff (76.14 against 75.14, seed 0) is one seed at a short schedule and is not taken as confirmed.

New options in `PrincipleA`, all off by default. With them off the model's outputs are bit-identical to the code before the change (checked with shared weights in train and eval mode for A-fly, the base, A-null and A-free), and the state dict has no new keys.

1. Learned gate strength (`fb_alpha`, `lat_alpha`; `flyprior/models/gates.py`). One non-negative scalar per gate, shared by its channels, alpha = softplus(a): additive u + alpha * softplus(f), subtractive u - alpha * softplus(f), divisive u / (1 + alpha * (softplus(f) + beta)). Masks, inhibitory shares, full ConvBlocks and the gate's place before BatchNorm are unchanged. At alpha = 1 it is the old gate, at alpha = 0 the gate passes u through. The scalar is 1-d, so it gets no weight decay (like the divisive floor) and is not pulled either way by the optimizer's decay. Initial value, chosen once before the screens and not swept: 0.1. The base has 2 feedback gates and 3 lateral gates, so the two variants add 2 and 5 parameters and no FLOPs. The run record keeps the strengths at initialization and after every epoch (`train.gate_alpha`).

2. State carry (`carry`). The base recomputes every state at step 2 and the step-1 state of a stage reaches step 2 only as feedback into the stage below. With `carry`, for stage s:

```
d_s(t)  = FF_s(h_{s-1}(t))                       h_0 = stem(x); d_1 is computed once
v_s(t)  = LatGate_s(d_s(t), Lat_s(ReLU(d_s(t))))
u_s(1)  = v_s(1)
u_s(t)  = FbGate_s(v_s(t), up(FB_s(h_{s+1}(t-1))))        t >= 2, s < 3; u_3(t) = v_3(t)
h_s(1)  = ReLU(BN_{s,1}(u_s(1)))
h_s(t)  = ReLU(h_s(t-1) + BN_{s,t}(u_s(t)))               t >= 2
```

The base representation is h_s(t-1), passed by an identity; the correction is BN_{s,t}(u_s(t)), the same computation the base uses for the whole state, so FLOPs, parameters and width are those of the base and the carry is the only change. FF, lateral and feedback weights are shared across steps; the state BatchNorms are separate per step and the BatchNorms inside the blocks keep per-step statistics, as before. The weight of BN_{s,t} for t >= 2 starts at zero, so the model starts as its own first step and h_s(t) = h_s(t-1) exactly while the correction is zero (h is non-negative, so the ReLU does not change it). The feedback gate keeps its masks. No ConvBlock shortcut adds h_s(t-1) a second time: the feedforward block reads the stage below, the lateral block reads the current drive (`carry` requires `lateral_now`; a lateral block reading h_s(t-1) would add it again through its identity shortcut), and the feedback block reads the stage above. Consequence seen in the tests: with every correction at zero only stage 3's correction has a gradient, so the corrections open from the top stage down.

3. No-feedback control (`feedback=false`): no feedback blocks or gates, the split renormalized over feedforward and lateral (45:43), everything else the same, base width rematched to A-ff's FLOPs. For the carry variant the control keeps 2 steps (width 58, 1.99 M parameters, FLOPs +0.8%). For the base and the gate-strength variants a 2-step model without feedback computes stages 2 and 3 of step 1 for nothing (nothing but feedback reads them), so their control is the 1-step model at width 77 (FLOPs -0.8%): the same blocks and lateral gates as a feedforward net. Separately, `scripts/dev_gates.py` skips the feedback term in a trained model (`fb_off`) and reports validation top-1; that shows whether the trained weights use the path and is not a control for the architecture.

Order: (1) read the 200-epoch base runs and fix the base; (2) 60-epoch screens on seed 0 (`results/pilot/sA5.txt`): strength on feedback only, strength on feedback and lateral, carry, and the two no-feedback controls, against the existing 60-epoch A-ff (75.14) and base (76.14) of the same seed and schedule; (3) the best variants and their no-feedback control at 200 epochs on seeds 0 and 1; strength and carry are combined only if each helps alone. Seeds 0 and 1 are selection seeds.

Noted while writing the equations, not changed: in the base, the stage-1 lateral block at step 2 reads the same cached drive as at step 1, so in training mode it recomputes the same output.

### Principle B, second implementation: options of `MultiRes` and screen B2 (user's direction, 16 Nov)

Written before any of these runs started. The pre-registered B result stands unchanged (validation top-1 57.09 ± 0.59 for B-fly against 57.09 ± 0.23 for B-null, Pet validation mIoU 59.53 against 59.23, 8 seeds). The rules of the follow-up above hold: dev runs with `post_freeze=true`, validation only, every run listed here.

Goal: an implementation of the same principle (unit count falls with resolution; high resolution is present at every depth) that uses its budget better. What the analysis of the current B-fly showed (`results/summary/traces/B-fly.json`, base width 12): the exchange between groups takes 33% of the FLOPs and 37% of the parameters, about 31 points of the FLOPs in the paths to lower resolutions (chains of stride-2 3x3 convolutions); the segmentation head reads only the full-resolution group (12 channels) while the classifier reads all four; all four groups exist from the input, which is the worse variant in HRNet's ablation; an epoch takes 93 s against 11 s for B-null on an RTX 4090.

The first screen of B (`results/pilot/sB.txt`, results above) was too weak to decide anything: one seed and 15 epochs gave differences of 0.5 to 0.9 points where the seed-to-seed sd of the full runs is 0.59, and the `group_blocks=[1,1,2,3]` variant had 35% more parameters than B-fly.

Options, all off by default (`flyprior/models/principle_b.py`, `backbone.py`). With them off, the state-dict keys, the initial weights and the outputs of B-fly, B-null and B-shuffle (classifier and segmentation model, train and eval mode) are bit-identical to the code before the change, and the three config hashes equal those in `results/runs/`.

1. `pool_down` (`Exchange`): a path from group i to a lower-resolution group j is average pooling by 2^(j-i), a 1x1 convolution and BatchNorm, no ReLU, instead of the chain of stride-2 3x3 convolutions. Paths to a higher resolution are unchanged. Reason: a wide-field neuron sums the inputs of many columns. Used together with `neighbours`.
2. `gradual` (`MultiRes`): stage 1 holds the 64 and 32 groups, stage 2 adds 16, stage 3 adds 8; the full-resolution group is in every stage. A new group is made by the existing stride-2 convolution (`self.down`) from the lowest group after the last exchange of the stage. A stage's exchange covers the groups it holds; the final exchange and the heads see all four. `unit_counts()` returns only the (stage, group) pairs that exist. Reason: the fly's lamina is purely columnar, wide-field types come in with depth, and receptive-field size correlates with layer at r = 0.30, not zero.
3. `width_ratio` (`MultiRes`): channels C, rC, r^2 C, r^3 C from full to lowest resolution, rounded as in the plain backbone (`stage_widths`); r = 2 is the default and gives the identical model. For r = 1.5, 2.5 and 3 the unit count still falls with resolution (it does for any r < 4). Not used in B-shuffle.
4. `seg_all`: the segmentation head reads all scales. In `MultiRes` the four groups, in the plain backbone (B-null) the outputs of its four stages, in both upsampled bilinearly to full resolution and concatenated (`cat_at_first` in `heads.py`); `SegHead` is unchanged. Both sides get the same readout rule, otherwise the control would change in one arm's favour. Noted before any run (my reading, not the user's): without the option B-null's head reads its 8x8 last stage and B-fly's the 64x64 group, so the option gives B-null a full-resolution map for the first time and may help it more than B-fly.

Validation measurements (`scripts/dev_robustness.py`, never a test set): for a Tiny-ImageNet record, top-1 on the validation images downsampled 2x and upsampled back (`downsample_2x` from `flyprior/eval/robustness.py`); for a finished Pet fine-tune, IoU of each trimap class on the Pet validation split (`class_iou` in `flyprior/eval/segmentation.py`; `miou` returns what it did), so the border class is visible.

Budget: FLOPs within 2% of B-fly's 408,230,208 and parameters within 3% of its 1,198,724, counted with `flyprior/budget/count.py`. `base_width` alone cannot do it (one integer step moves FLOPs by 6 to 13%), so `group_blocks` was searched with it (1 to 4 blocks per group, then up to 6 where nothing fit; `blocks_per_stage` 1 and 2); a block costs the same FLOPs in every group and 1:4:16:64 in parameters. Among the fits, the one with the fewest blocks was taken, then the smaller worst delta. `blocks_per_stage` is 1 everywhere.

| Variant | base_width | group_blocks | Params | Δ params | FLOPs | Δ FLOPs |
|---|---|---|---|---|---|---|
| B-fly (reference) | 12 | [1,1,1,1] | 1,198,724 | 0 | 408,230,208 | 0 |
| B-null (reference) | 26, ratio 2.15 | plain | 1,214,822 | +1.34% | 410,228,000 | +0.49% |
| `pool_down` + `neighbours` | 11 | [2,1,2,2] | 1,210,409 | +0.97% | 402,461,136 | -1.41% |
| `gradual` | 12 | [1,1,2,4] | 1,209,284 | +0.88% | 406,608,192 | -0.40% |
| `pool_down` + `neighbours` + `gradual` | 12 | [1,2,2,5] | 1,188,980 | -0.81% | 411,474,240 | +0.79% |
| the same, `width_ratio` 1.5 | 17 | [1,1,5,6] | 759,605 | -36.63% | 412,647,216 | +1.08% |
| the same, `width_ratio` 2.5 | 12 | [1,1,1,1] | 1,192,796 | -0.49% | 407,725,600 | -0.12% |
| the same, `width_ratio` 3 | 7 | [2,2,2,1] | 1,218,491 | +1.65% | 400,638,960 | -1.86% |

Ratio 1.5 is not parameter-matched and cannot be with these knobs: narrow coarse groups hold few parameters, and the best fit found is 36.6% below B-fly even with 11 blocks in the two coarsest groups. The tolerance is not widened; the variant is run as FLOPs-matched only and labelled so. A limit of the matching that applies to every row: the variants differ in `group_blocks` as well as in the option under test, and extra blocks in the coarse groups were themselves a variant of the first screen (+0.67 over B-fly, one seed), so a difference between rows is not attributable to the option alone.

Screen B2 (`results/pilot/sB2.txt`, seeds 0 and 1, 30 epochs on Tiny-ImageNet): B-fly and B-null at the same schedule as references; `pool_down` + `neighbours`; `gradual`; `pool_down` + `neighbours` + `gradual`. Screen B3 (`results/pilot/sB3.txt`, same seeds and schedule, started only after the results of B2): `width_ratio` 1.5, 2.5 and 3 on the last of these. `seg_all` needs no new classification run (`results/pilot/sB2_seg.txt`): Pet fine-tunes from the finished B-fly and B-null classifiers of seeds 0 and 1 with the option on, against the `segmentation.val_miou` already in those run records. For that, `scripts/seg_finetune.py` takes overrides after `--run`: it then reads the run's classifier, writes a new record `results/dev/<arm>-s<seed>-seg-<hash>.json` and its own checkpoint directory, and writes nothing into `results/runs/` or the run's checkpoint directory (tested).

Expectation, written before any run: on classification the literature predicts a tie with B-null or a small gain; a larger effect, if there is one, is expected in Pet mIoU and in the 2x-downsample test. Two seeds at 30 epochs still cannot resolve differences below about one point.

### Principle A: stage-1 lateral block computed once (user's direction, 16 Nov)

User's direction: test the observation above. Option `cache_lat1` (off by default, needs `cache_ff1` and `lateral_now`): the stage-1 lateral block and its gate run once and the result is reused at step 2. Outputs are bit-identical to the base with the same weights in train and eval mode (test), since the block's per-step statistics see the same batches. It saves 8.2% of the base's FLOPs, which the base width takes up: 59 instead of 56 (2.34 M parameters, FLOPs +0.5% against A-ff; the base sits at -1.4%, so the two differ by 1.9% in FLOPs inside the 2% band). Written before the runs: the gain in width is 5%, so the expected gain is a few tenths of a point at most, the size of the seed-to-seed spread; three more channels may well not show. Runs (`results/pilot/sA7.txt`): 60 epochs on seed 0 against the base's 76.14, and 200 epochs on seeds 0 and 1 against the base's 76.42 and 76.38 and A-ff's 76.48 and 76.60.

## 2026-11-17

### Principle C, third round: options of `BranchTowers` (user's direction, 17 Nov)

Written before any of these runs started. The pre-registered C result and the C2 pilot stand unchanged. The rules of the follow-up of 16 Nov hold: dev runs with `post_freeze=true`, validation split only, every run listed here, including the ones that are dropped. No test set is read; the `test` fields of the C run records are not used in any comparison below, because test and validation numbers are not comparable.

Goal: better robustness at comparable clean accuracy (or the reverse) while keeping one channel-pure tower per group, one branching after stage 1 and selective mixing. Base of every change: C2 with the visible group branching. Controls: C2 with coastal_atmos branching (which group branches), C-fly, C-null, C-dense-early and above all C-dense-late (separation alone, no mixing).

Reference numbers on one protocol. `scripts/dev_c.py` evaluates every finished C record on the validation images (2,700): the eight seeds of the four arms and the four C2 runs get clean top-1, each of the five single-group dropouts, their mean and worst case, the ten pairs, and the brightness and contrast protocol below.

Options (`flyprior/models/principle_c2.py`), all off by default. With them off, the state-dict keys, the initial weights and the outputs of C-fly, C-null, C-dense-late and both C2 variants are bit-identical to the code before the change (train and eval mode, seeds 0 and 3), and every config hash in `results/runs/` and `results/dev/C-*` is reproduced.

- A, selective shared branch. `mix_into` lists the mixed towers that read the shared visible branch (0: red_edge+nir, 1: red_edge+swir, 2: nir+swir; default all three). The set compared is every single tower, every pair and the empty set (seven masks); the empty set is the limit in which visible only has private routes. `mix_gain` is the separate ablation: one learned strength softplus(a) per allowed connection, starting at 1. Noted before the run: a scalar on a conv input is a reparametrization of that conv's weights, so its value says little by itself; the intervention is `cut = {"mix"}` (the shared branch zeroed at test time). Hypothesis: fewer towers depending on visible, smaller loss when visible is dropped.
- B, functional branches. `branch_ops` puts one fixed, parameter-free operator at the entry of each branch: `lowpass` (5x5 local mean, keeps level and low frequencies), `contrast` (deviation from the 5x5 local mean divided by the local mean absolute deviation plus 0.1; removes local level and local gain), `identity` for the shared branch. What forces the specialization is the operator alone: the low-pass branch cannot carry fine detail past its entry, the contrast branch cannot carry level or gain. The control with the same budget and number of branches and no differentiation is the base itself (identity on every branch; the operators have no parameters and no counted FLOPs); two more controls give both private branches the same operator (`contrast, contrast` and `lowpass, lowpass`). These are computational analogies on a static image, not models of L1, L2 and L3. Hypothesis: better accuracy under gain and contrast changes; visible dropout is a separate question.
- C, reception of the bottleneck message, one change at a time at the unchanged width of 4: `recv_gate` (per mixed tower and block, sigmoid of a linear map of the tower's own pooled state, one gate per message channel, starting at 0.88 for every input); `msg_norm` (BatchNorm on the summed message); `msg_decay` (the old message is multiplied by a fixed 0.5, or by a learned sigmoid starting at 0.88, before the new one is added). Found while writing: every C arm has one block per stage, so the message is formed once and "accumulation" does not exist in the matched models. Decay is therefore tested on its own base with two stage-3 blocks (`stage3_blocks=2`, base width 21, width ratio 1.65), which is a different architecture and gets its own no-decay run.
- D, training-only tower classifiers. `aux_weight` w adds a linear classifier on each tower's pooled features; the loss is CE(main) + w * mean over towers of CE(tower), w from {0.1, 0.3, 1.0}; the heads are dropped at inference (4,380 parameters for C2, reported apart from the inference budget). Available for C-fly, C-null and C-dense-late too, so that a gain from the training method can be told from a gain of the architecture. Nothing equalizes the towers' accuracies or sizes.
- E, band-group dropout in training, a separate experiment (`+explore.group_drop=0.25`: each training image loses one uniformly drawn group with probability 0.25, the condition of the evaluation). It is a training change that any arm can use, so C-fly and C-dense-late get it in the same screen. `explore` is a new config key for training options of dev runs; it is left out of the config hash while empty.

Budgets (C-fly: 1,236,710 parameters, 1,132,142,400 FLOPs; `flyprior/budget/count.py`): C2 base -1.29% / +0.35%; one tower reading the shared branch -1.72% / -0.62%; two towers -1.50% / -0.14%; none -1.94% / -1.10%; `mix_gain`, `branch_ops`, `msg_norm` as the base; `recv_gate` -1.22% / +0.35%; two stage-3 blocks +0.08% / +1.02%. All within the 3% tolerance on both.

Brightness and contrast protocol (fixed now, the same for every model, `scripts/dev_c.py`): on band intensities with the normalization undone, all 13 bands at once, gain g in {0.6, 0.8, 1.25, 1.6} and contrast c in {0.4, 0.7, 1.4} about each image's per-band spatial mean; reported per condition, as the mean of the seven and as the worst.

Diagnostics (same script): linear probe on each tower's frozen pooled features (trained on the train split, read on validation); accuracy when one tower's features are replaced by their training mean, on clean images and with visible dropped; accuracy with the shared branch zeroed, with the message zeroed and with the reception gates forced open; learned strengths; RMS of the message against the towers' states; and each tower's effective number of input groups, exp of the entropy of the input-gradient mass per group. The last is the function-level counterpart of the barcode entropy of SPEC 11.3; the weight-graph pipeline does not know the new modules and is not extended. A gate value is not read as importance without its intervention.

Stages and selection rule:

1. Screen (`results/pilot/sC3.txt`): 28 configurations, 30 of 100 epochs, the four arms and the base at the same schedule. Seeds 0 and 1 instead of one seed, because the C2 pilot showed that visible dropout differs by 18 points between two seeds of one model (54.2 and 36.6); one seed cannot rank anything here.
2. A variant goes to the full schedule if, as the mean of the two seeds against the base at the same schedule, clean top-1 is no more than 0.3 points lower and one of these holds: single-group mean +2 points, worst single group +3 points, or (B only) brightness and contrast mean +1 point. At most six go on, ordered by single-group mean. Training methods (D, E) that go on take their controls with them.
3. Full schedule, seeds 0 and 1, same criteria against the existing 100-epoch C2 runs. Mechanisms that pass alone are then combined, with the ablation of each part.
4. Confirmation: the best variant on seeds 0 to 7 against C2 (seeds 2 to 7 are trained for it), C-fly, C-null, C-dense-early and C-dense-late (existing runs, re-evaluated on validation), with paired differences per seed and bootstrap intervals; seeds 0 and 1 are selection seeds and the result is also given for seeds 2 to 7 alone. Success means better robustness at clean accuracy within 0.3 points, or better clean accuracy without a loss of robustness, against C2, C-fly and C-dense-late. No claim from the screen or from two seeds.

Expectation written before any run: E is the likeliest to move band dropout, and it should move C-dense-late at least as much, since each of its towers can stand alone; A's empty mask should help visible dropout and cost on other groups; B is unlikely to matter for dropout.

Compute: one more RTX 4090 pod (`flyprior-c`, 0.89 USD per hour) created on the user's instruction of 17 Nov; account balance 48.33 USD shared with four pods of the other follow-ups (3.59 USD per hour before this pod). A C run takes about 12 minutes alone on a 4090; several share the GPU. Own cap for this round: 12 USD, about 13 pod-hours. EuroSAT cache, split and band statistics are copied from pod 1, the C checkpoints from Athena.

Run log of the screen (17 Nov UTC): eight and then six runs in parallel ran out of GPU memory (each process holds about 5.5 GB with the dataset on the GPU), so the screen runs three at a time. `flyprior-c` restarted at about 00:10 UTC with 16 of 56 runs finished and stood idle for about an hour; interrupted runs resumed from their last checkpoint. At 01:30 UTC, on the user's instruction, the unfinished part was split: lines 1 to 34 stay on `flyprior-c` (`results/pilot/sC3a.txt`), lines 35 to 56 run on `flyprior-1` (`results/pilot/sC3b.txt`), which was idle. Both are RTX 4090; the split puts the C2 base and options A and B on one pod and options C and D, the two-block base and the group-dropout runs on the other, so differences between those sets carry machine-to-machine variation as well as seed variation.

### Principle A: feedforward reference at the base's parameter count (user's question, 16 Nov)

The base is compared with A-ff at equal FLOPs, where A-ff has 3.54 M parameters against 2.11 M. For the other side of the trade, A-ff at base width 56 (2.15 M parameters, +1.9% against the base; 0.645 G FLOPs, 61% of A-ff's) is trained for 200 epochs on seeds 0 and 1 (`results/pilot/sA8.txt`). It is a dev run of the plain net at another width, not a new arm and not a change of the A-ff control. Both comparisons are reported side by side; neither matches both budgets.

### Results of waves 4 to 8 for Principle A (16 to 17 Nov, validation only, dev runs)

All runs are on RunPod RTX 4090 pods, CIFAR-100, shared training settings, `post_freeze=true`. FLOPs are relative to A-ff (1.066 G); parameters are reported and not matched. Seeds 0 and 1 are selection seeds. No test set and no CIFAR-100-C was read.

200 epochs, seeds 0 / 1 (mean):

| Variant | Params | FLOPs | Validation top-1 |
|---|---|---|---|
| A-ff (grid runs) | 3.54 M | 0 | 76.48 / 76.60 (76.54) |
| base: `cache_ff1`, `lateral_now`, 2 steps, `rho=0`, width 56 | 2.11 M | -1.4% | 76.42 / 76.38 (76.40) |
| no-feedback control, 1 step, width 77 | 3.49 M | -0.8% | 76.48 / 76.68 (76.58) |
| base + learned feedback strength | 2.11 M | -1.4% | 75.72 / 76.46 (76.09) |
| base + `cache_lat1`, width 59 | 2.34 M | +0.5% | 76.20 / 75.96 (76.08) |
| A-ff at width 56 (the base's parameter count) | 2.15 M | -39.4% | 75.04 / 74.66 (74.85) |
| earlier: `cache_ff1`, `lateral_now`, 2 steps, `rho=0.25`, width 58 | 2.11 M | +0.5% | 75.80 / 76.06 (75.93) |

60 epochs, seed 0: A-ff 75.14; base 76.14; learned feedback strength 75.58; learned feedback and lateral strength 75.32; carry 74.28; carry without feedback (width 58, 1.99 M, +0.8%) 74.38; no-feedback 1-step control (width 77) 75.46; `cache_lat1` (width 59) 75.92.

Paired differences at 200 epochs (seed 0 / seed 1): base minus A-ff -0.06 / -0.22; no-feedback control minus A-ff 0.00 / +0.08; base minus no-feedback control -0.06 / -0.30; learned feedback strength minus base -0.70 / +0.08; `cache_lat1` minus base -0.22 / -0.42; base minus A-ff at width 56 +1.38 / +1.72.

Observations:
- The base's 60-epoch lead over A-ff (+1.00) is gone at 200 epochs. The 60-epoch schedule favours the recurrent model against A-ff, so screens rank variants against the base only.
- At A-ff's FLOPs the same blocks without feedback and without a second step do as well as A-ff and slightly better than the base. The base's tie with A-ff is not owed to feedback.
- Gate strengths grow from 0.1 and stay below 1: feedback into stage 1 ends at 0.14 and 0.13, into stage 2 at 0.77 and 0.65 (200 epochs, seeds 0 and 1); with lateral strengths too (60 epochs) lateral 0.80, 0.63, 0.62 and feedback 0.37, 0.77. The paths are used and not switched off, and accuracy does not gain.
- Skipping the feedback term in a trained model (`scripts/dev_gates.py`) drops validation top-1 to about 1% for the base and to 20 to 25% with learned strength: the trained weights depend on feedback although the architecture gains nothing from it at matched FLOPs. With carry the drop is to 56%.
- State carry is 1.9 points below the base at 60 epochs and level with its own no-feedback control. Dropped; strength and carry were not combined.
- `cache_lat1` did not help: three more channels of width at the same FLOPs gave -0.22 and -0.42 against the base.
- At equal parameters the base is 1.4 to 1.7 points above A-ff (width 56), for 1.63 times its FLOPs.

Dropped: learned gate strength (both forms), state carry, `cache_lat1`. No variant is taken to seeds 0 to 7. The numbers from `dev_gates.py` differ from the records' last-epoch values by up to 0.1 point (bf16 evaluation re-run on the final checkpoint).

### Workstation screens: anytime prediction, gain corruption, bottleneck width (user's direction, 17 Nov)

Written before any of these runs started. The rules of the follow-up of 16 Nov hold: dev runs with `post_freeze=true`, validation split only, no test set and no CIFAR-100-C, every run listed here with its result, including the dropped ones. Nothing here changes an arm, a control or a verdict.

Not repeated, because the pod sessions already ran them (entries of 16 and 17 Nov): connection mixes of A, a Dale-law sign variant, the learning-rate and weight-decay sweep of A, band-group dropout in training for the C arms (`+explore.group_drop`), training-only tower classifiers (`aux_weight`) and the C branching variants.

Machine and data. A single RTX PRO 4000 Blackwell (24 GB), torch 2.15.0+cu132 installed into the venv from the CUDA index (the lock file resolves to a CPU build on Windows; `pyproject.toml` and `uv.lock` are unchanged). The CIFAR-100 and EuroSAT caches and splits were regenerated with `scripts/download_data.py`'s own functions and split seed 0: 45,000 / 5,000 / 10,000 and 21,600 / 2,700 / 2,700 images, no overlap, and `scripts/group_eurosat_bands.py` reproduces the committed `configs/eurosat_groups.yaml` byte for byte (content; the Windows run wrote CRLF line endings, so the file was restored from git) and the log's out-of-group correlations. A comparison of file hashes with the pod's copies is pending and is the check that decides whether the pod's checkpoints are used. This clone sets `core.autocrlf=false` because the global setting made `hypotheses.yaml` differ from `hypotheses.lock` in raw bytes; the base test suite is 173 passed.

Runs, in this order:

a. `scripts/dev_anytime.py` (new): validation top-1 after each time step and the feedback gain, for the base (`cache_ff1`, `lateral_now`, 2 steps, `rho=0`, width 56), the no-feedback control (1 step, width 77) and A-ff at width 56, seeds 0 and 1, from the 200-epoch checkpoints trained on the pods and copied here; they are retrained only if unavailable. The per-step accuracy is the head applied after step k with the weights and per-step BatchNorm statistics of the trained model. The feedback gain is an empirical perturbation gain, because with two steps the feedback path is not closed inside the horizon and a loop eigenvalue is not defined: the outputs of the feedback blocks are multiplied by 1 + 0.05, and the gain is the mean over validation images of the norm of the change in the logits over 0.05 times the norm of the logits. It is zero by construction for models without feedback.

b. Gain corruptions: `scripts/dev_robustness.py` on the same models (fog, brightness and contrast are the ones of interest; noise and blur are reported too). Question: does feedback help under gain changes?

c. C2(b), bottleneck width of C-fly's stage-3 message: new option `bottleneck` of `BandTowers` (default 4, the constant `BOTTLENECK`; with the default the state dict, initial weights and outputs are unchanged and the config hash does not see it), widths 2, 4, 6 and 8, each with and without `+explore.group_drop=0.25`, 30-epoch schedules (`train.epochs.eurosat=30`), seeds 0 and 1: 16 runs. Width 4 is C-fly itself and is the reference of each condition. Parameters and FLOPs are reported next to each run and must stay within 3% of C-fly.

d. B (`gradual`, `gradual` with `width_ratio` 2.5, against B-null at 100 epochs, seeds 0 and 1): not launched before the user has seen the compute estimate and which pods already run it.

Sign note on the A3 sign measurement (no Dale variant is built). The inhibitory fraction of trained A-fly feedback is measured in two ways on a short-trained A-fly model: the structural gate signs (fixed buffers, so training cannot change them) and the sign measured by the weight-graph analysis (BatchNorm gamma times the kernel sum), plus the direction in which feedback changes the stage's pre-BatchNorm drive on validation images. Purpose: to show whether the 51% (against 69% built in) belongs to the analysis rather than to the gate. It changes no verdict.

Compute cap: 6 GPU-hours for everything above; the user is asked before it is exceeded.

Predictions, written before any run:

- (a) Step-1 accuracy of the base is 3 or more points below its final step.
- (b) On gain corruptions (fog, brightness, contrast) the base and the no-feedback control are within 1 point of each other.
- (c) A wider bottleneck raises the mean single-group-dropout accuracy by 2 to 5 points without group dropout in training and by about 0 with it.
- (d) The lead of `gradual` over B-null shrinks to 0.5 to 1.5 points at 100 epochs.

Comparisons. The pod checkpoints were trained on RTX 4090 pods and are evaluated here with this machine's code and numerics, so models inside one evaluation batch are comparable with each other; none of these numbers is compared with the A100 runs. The C runs are trained here, references and variants at the same schedule on the same machine.

Update, 17 Nov, before any run of (a) or (b): the user has no access to the pods, so the checkpoints are not available and the three A models are retrained here (the fallback of (a)), at 200 epochs with the shared training settings. The comparison of the previous paragraph then holds without exception: every A number of this entry is from this machine. The configurations were rebuilt from the log and reproduce its budgets: base 2.107 M parameters, FLOPs -1.4% against A-ff; no-feedback control (`feedback=false`, `cache_ff1`, `lateral_now`, `rho=0`, 1 step, width 77) 3.493 M, -0.8%; A-ff at width 56 2.147 M, -39.4%. Their exact override lists are in the run records. Seed 0 is trained first (cost estimated at 1.7 to 3.5 GPU-hours, with a wide band because the timings were taken while the GPU was shared); seed 1 only after the cost of seed 0 is known and the user has agreed, because both seeds together could exceed the 6 GPU-hour cap together with the bottleneck screen (about 1.8 GPU-hours). Two-epoch smoke runs of C-fly, A-fly and A-ff (`results/dev/`, to check the pipeline and time an epoch) and one-epoch smoke runs of the three A configurations (`results/smoke/`) were made on 17 Nov; they carry no result. B was not started; the user does not have access to the pods and asked that B is not attempted for now.

### Results of the workstation screens (17 Nov, validation only, dev runs, one machine)

All runs: RTX PRO 4000 Blackwell, torch 2.15.0+cu132, `post_freeze=true`, no test set and no CIFAR-100-C, shared training settings. Reports with the tables: `results/pilot/wave_A_anytime_gain_signs.md` and `results/pilot/wave_C_bottleneck.md`. GPU time: the queue ran from 08:08 to 11:54 (3.8 h), the evaluations and the 10-epoch run about 0.4 h more, so about 4.2 of the 6 GPU-hours.

Runs made (every one listed; none dropped):

- A, seed 0, 200 epochs: base `A-fly-s0-train-7fdda2a8` (val 76.80), no-feedback control `A-fly-s0-train-d49e841c` (76.96), A-ff at width 56 `A-ff-s0-train-2c26fcf8` (75.36). Seed 1 not run (see the cost note below).
- A, sign note: `A-fly-s0-train-cee7504e`, default A-fly, 10 epochs (65.56).
- C, bottleneck screen, 30 epochs, seeds 0 and 1: 16 runs, `C-fly-s{0,1}-train-<hash>`; widths 2 / 4 / 6 / 8 without group dropout are `014ca940` / `aa0b9476` / `861c7e6a` / `87311ff4`, with `+explore.group_drop=0.25` `34049afa` / `6cbbdd6f` / `35d9d58b` / `4dd98aad`.
- Smoke runs without result: C-fly 2 epochs (`C-fly-s0-train-82153d41`), A-fly 2 epochs (`A-fly-s0-train-0e72b32b`), A-ff 2 epochs (`A-ff-s0-train-6c980bce`) and three one-epoch smoke runs of the A configurations.

(a) Anytime. The base reaches 57.42 after step 1 and 76.72 after step 2 (bf16 re-evaluation; the record says 76.80): 19.3 points below, against the prediction of 3 or more. The head of this model was trained on the last step only, so the number is the cost of an unused readout, not a property of anytime prediction. The feedback gain of the base is 0.993: a 5% change of the feedback signal changes the logits by about 5% of their norm. It is 0 for the control by construction.

(b) Gain corruptions, base against the no-feedback control (seed 0): fog 61.68 against 60.96, brightness 73.80 against 73.82, contrast 57.68 against 57.46; all within 1 point, as predicted. A-ff at width 56 is 1.2 to 2.6 points below both on these (59.06, 72.72, 55.02) and 1.4 below on clean accuracy. One seed.

(c) Bottleneck width, 30 epochs, two seeds. Clean accuracy is flat (98.9 to 99.1). Without group dropout the one-group mean is 79.87 (width 2), 75.86 (4), 78.24 (6), 76.40 (8): the narrowest is best and the pattern is not monotone, so a wider bottleneck helping by 2 to 5 points is not supported (width 6 +2.4, width 8 +0.5, width 2 +4.0). With group dropout 0.25 it is 98.25, 98.26, 98.23, 98.30: about 0, as predicted. Group dropout itself raises the one-group mean from 76 to 80 to 98.2 for every width and the two-group mean from about 51 to 92 to 93. Single-group numbers differ by 10 to 20 points between seeds (visible dropped, width 4: 52.0 and 71.6), so the width ranking without group dropout is within what two seeds produce.

(d) B: not run.

Sign note. The feedback gate kinds are fixed buffers: 68.75% inhibitory in the fresh and in the trained model. The weight-graph inhibitory fraction of the feedback class is 50.4% on the fresh model and 50.1% after 10 epochs, so the 51% logged for trained A-fly is already there before training: it comes from the analysis (BatchNorm weight times kernel sum, on a path that passes through a softplus), not from signs drifting. Also measured: only 49 to 58% of feedback channels lower the mean pre-BatchNorm drive, because additive channels never do (0%), subtractive always (100%) and divisive ones only where the drive is positive (42 to 69%). The built-in 69% is a label of the gate, and the functional share is about half. One model, one seed, 10 epochs, 1,000 images. No verdict changes and no Dale variant was built.

Cost note for seed 1 of the A models: at the alone-times of the last epochs (19.9, 11.3 and 3.5 s per epoch) the three runs cost about 1.95 GPU-hours, which with the 4.2 spent is 6.15. Not started; the user is asked first.

### Controls on this machine (user's direction, 17 Nov)

Written before these runs started. The user asked for runs that finish the same day and said that the fly networks of A and C should do better than their controls. That is the hypothesis, not a criterion: the controls are run with the same settings, schedule and seeds as the fly arms, are not changed, and every result is reported whichever way it falls (rules 5 and 6 of CLAUDE.md; nothing is selected, stopped or dropped by direction). Cap of 6 GPU-hours still holds; about 4.2 are spent and these runs add about 1.3.

Runs, all dev runs with `post_freeze=true`, validation only:

- A-ff at full width (the FLOPs-matched control of the log), seed 0, 200 epochs (`train.epochs.cifar100=200` is the registered value; it is passed only so that the run is a dev run in `results/dev/` and not a clean run in `results/runs/`, which tables read). It sits beside the base (76.80), the no-feedback control (76.96) and A-ff at width 56 (75.36) of the same seed and machine.
- C-null, C-dense-early and C-dense-late, seeds 0 and 1, 30 epochs, without and with `+explore.group_drop=0.25`: 12 runs, beside the 16 C-fly runs of the width screen (width 4 is C-fly).

Expectations, written from the 16 Nov test numbers and the screens already made, before any of these runs: A-ff at full width is within 0.5 points of the base (the log's two seeds at 200 epochs: 76.54 against 76.40), so the base does not beat its FLOPs-matched control; at equal parameters (width 56) it stays about 1.4 points ahead. C: without group dropout C-fly is behind C-dense-late on the one-group mean (test: 78.2 against 86.2), and with group dropout all four arms are within about 1 point of each other. If the runs say otherwise, that is what is reported.

### Results of the controls on this machine (17 Nov, validation only, dev runs, one machine)

All 13 runs of the entry above finished (13:44 to 15:07, about 1.4 GPU-hours, so about 5.6 of the 6 spent), 0 NaN events. Nothing was dropped, re-run or re-matched. Fly arms and controls share schedule, seeds and machine; seed 0 and 1 only, so these rank and claim nothing.

Runs:

- A-ff at full width (3,539,404 parameters, 1.066 G FLOPs, FLOPs delta to A-fly -0.02%), seed 0, 200 epochs: `A-ff-s0-train-0aa6e43b`, validation 76.5 (bf16 re-evaluation 76.5), 1,100 s.
- C controls, 30 epochs, seeds 0 and 1. Without group dropout: C-dense-early `ca1f4161`, C-null `09a993d6`, C-dense-late `d954c1d6`. With `+explore.group_drop=0.25`: C-dense-early `f344d800`, C-null `d4cb20e7`, C-dense-late `3d38cdcc`. Run ids are `<arm>-s{0,1}-train-<hash>`. C-fly (width 4) is the 16 runs of the bottleneck screen.

A, seed 0, 200 epochs (this machine): base 76.80 (record), no-feedback control 76.96, A-ff full width 76.5, A-ff at width 56 75.36. Gain corruptions of A-ff full width: fog 60.52, brightness 73.74, contrast 57.78, noise 13.98, blur 19.28, mean drop 31.44 (base 31.08, control 31.53). Result: the base is not ahead of its FLOPs-matched control (+0.3, inside seed noise) nor of the no-feedback control (-0.16). It is ahead of A-ff at equal parameters (width 56) by 1.4 and of A-ff full width on fog and contrast by 1.2 and -0.1 (within noise). The expectation written beforehand (A-ff within 0.5 points of the base) holds.

C, mean of seeds 0 and 1 (seed 0 / seed 1 in the raw files), points:

| Without group dropout | C-fly | C-null | C-dense-early | C-dense-late |
|---|---|---|---|---|
| Clean | 98.98 | 99.00 | 98.61 | 98.69 |
| 1 group dropped, mean | 75.86 | 75.47 | 59.04 | 84.40 |
| 1 group, worst | 55.07 | 45.57 | 46.24 | 66.76 |
| 2 groups, mean | 50.99 | 53.59 | 42.09 | 60.98 |
| Gain/contrast mean | 83.11 | 80.02 | 75.46 | 83.99 |

| With group dropout 0.25 | C-fly | C-null | C-dense-early | C-dense-late |
|---|---|---|---|---|
| Clean | 98.93 | 98.74 | 98.63 | 98.85 |
| 1 group dropped, mean | 98.26 | 98.09 | 97.50 | 98.22 |
| 1 group, worst | 97.54 | 96.89 | 96.54 | 97.61 |
| 2 groups, mean | 92.93 | 90.92 | 84.35 | 96.41 |
| Gain/contrast mean | 82.46 | 79.93 | 75.99 | 83.35 |

Paired one-group differences, C-fly minus control (seed 0 / seed 1): without group dropout vs C-null -2.26 / +3.04, vs C-dense-early +15.07 / +18.59, vs C-dense-late -8.36 / -8.72; with group dropout vs C-null +0.19 / +0.16, vs C-dense-early +0.67 / +0.85, vs C-dense-late -0.04 / +0.13.

Reading, in the direction the numbers fall. The fly arm is clearly ahead of C-dense-early on one-group dropout (15 to 19 points without group dropout, 0.7 to 0.9 with) and on gain/contrast (7 points). It is level with C-null on the one-group mean (the sign changes between seeds), 0.2 points ahead of it with group dropout, and 2.5 to 3.1 points ahead on the gain/contrast mean (ahead in both seeds and both conditions); its worst-group number is 9 to 10 points better than C-null without group dropout (seed spread 18 to 20 points, so one draw). It is behind C-dense-late: 8.5 points on the one-group mean without group dropout (both seeds), 10 points on two groups, and with group dropout 3.5 points on two groups (92.9 against 96.4, both seeds), while one-group is level (98.26 against 98.22). Clean accuracy is within 0.4 points everywhere. So "the fly networks do better than the controls" is supported against C-dense-early and, on gain/contrast, against C-null; it is not supported against C-dense-late, and in A the base is level with, not ahead of, the full-width feedforward control. The expectations written before the runs held: C-fly behind C-dense-late without group dropout; with group dropout the four arms within about 1 point on the one-group mean (C-dense-early is 0.8 below; two groups differ more, which the expectation did not cover). No control was changed and no run was selected by direction; the 17 Nov test numbers (C-dense-late ahead on band dropout) point the same way.

### Principle C at the registered 100 epochs on this machine (user's direction, 17 Nov)

Written before these runs started. The user approved going past the 6 GPU-hour cap (about 5.6 spent) and asked to focus on C, with the stated hope that the fly network does better than the controls. As before that is a hypothesis, not a criterion: arms, schedule and seeds are identical, nothing is selected, stopped or dropped by direction, and results are reported whichever way they fall.

Runs: C-fly, C-null, C-dense-early, C-dense-late, seeds 0 to 3, validation only, no group dropout in training (the registered setting; the 30-epoch screens already cover group dropout). 16 runs, ordered by seed (seeds 0 and 1 for all four arms first, then 2 and 3), so the queue can be stopped after any complete seed. All are dev runs: the registered `eurosat` epochs are already 100, so `train.epochs.eurosat=100` is passed explicitly, which leaves the composed config unchanged and only routes the run to `results/dev/` (checked with `is_clean`: False). These are not the cluster runs and are not comparable with them. Estimated cost about 17 to 23 minutes per run alone, 5 to 6 GPU-hours for all 16.

Predictions, from the 30-epoch screens and the 16 Nov test numbers:

1. C-dense-late is ahead of C-fly on the one-group dropout mean by more than 3 points (seed average); the sign may differ in single seeds.
2. C-fly is ahead of C-dense-early on the one-group mean by more than 10 points.
3. C-fly and C-null are within 5 points on the one-group mean, with the sign changing between seeds; C-fly is 1 to 4 points ahead on the gain/contrast mean.
4. Clean accuracy of all four arms is within 0.5 points of each other.
5. The one-group mean of a single arm varies by 5 to 20 points between seeds, so no ranking of C-fly against C-null rests on fewer than four seeds.

### Results of C at 100 epochs on this machine (17 Nov, validation only, dev runs, one machine)

All 16 runs of the entry above finished (18:11 to 23:15, about 5.1 GPU-hours, so about 10.7 spent in all, past the 6-hour cap with the user's approval), 0 NaN events, nothing dropped, re-run or re-matched. Records in `results/dev/`, none in `results/runs/`; evaluations in `results/dev_c/`. Run ids `<arm>-s{0,1,2,3}-train-<hash>` with hashes C-fly `7853c145`, C-null `70bcaa98`, C-dense-early `57878cc3`, C-dense-late `dd82001c`. Final-epoch validation accuracy of the records is 98.85 to 99.19 for all 16.

Mean of seeds 0 to 3 (seeds 0 / 1 / 2 / 3 in the raw file `results/pilot/wave_C_100ep_raw.txt`), points, no group dropout in training:

| | C-fly | C-null | C-dense-early | C-dense-late |
|---|---|---|---|---|
| Clean | 99.10 | 99.04 | 99.02 | 99.00 |
| 1 group dropped, mean | 77.68 | 76.35 | 57.88 | 84.48 |
| 1 group, worst | 60.56 | 43.06 | 44.38 | 51.75 |
| 2 groups, mean | 52.48 | 51.41 | 40.24 | 63.24 |
| Gain/contrast mean | 86.48 | 81.02 | 79.21 | 84.23 |

Paired differences, C-fly minus control, per seed 0 / 1 / 2 / 3: one-group mean vs C-null -2.76 / +2.50 / -0.04 / +5.62 (mean +1.33), vs C-dense-early +19.79 / +15.54 / +21.56 / +22.33 (mean +19.8), vs C-dense-late -7.38 / -13.10 / -0.89 / -5.82 (mean -6.80). Gain/contrast vs C-null +1.58 / +6.83 / +5.29 / +8.15 (mean +5.46), vs C-dense-early +5.74 / +8.87 / +7.71 / +6.78 (mean +7.28), vs C-dense-late +4.13 / -0.26 / +1.02 / +4.14 (mean +2.26).

Against the predictions written before the runs: (1) C-dense-late ahead of C-fly on the one-group mean by more than 3 points: holds on the mean (6.8) and in three seeds of four; in seed 2 the gap is 0.9. (2) C-fly ahead of C-dense-early by more than 10 points: holds in every seed (15.5 to 22.3). (3) C-fly and C-null within 5 points on the one-group mean with changing sign: holds on the mean (+1.3), signs -, +, -, +, but seed 3 is +5.6, just outside 5. The expected gain/contrast lead of 1 to 4 points over C-null was too low: it is 5.5 points and positive in all four seeds. (4) Clean accuracy within 0.5 of each other: holds (99.00 to 99.10). (5) Seed-to-seed range of one arm's one-group mean of 5 to 20 points: C-null 9.3, C-fly 6.8, C-dense-late 5.4, C-dense-early 3.5 (below the predicted range).

Reading. C-fly is ahead of C-dense-early on every metric in every seed, and ahead of C-null on gain/contrast in every seed (by 5.5 on average) and on the worst single group (60.6 against 43.1; the worst group is a single draw per seed). On the mean one-group and two-group dropout it is level with C-null (+1.3 and +1.1; the one-group sign changes between seeds). It is ahead of C-dense-late on gain/contrast (+2.3, three seeds of four) and on the worst single group (60.6 against 51.8), and behind it on the one-group mean (-6.8) and the two-group mean (-10.8), with the one-group gap between 0.9 and 13.1 points depending on seed. Four seeds, one machine, validation only: these rank, they do not support significance claims, and no verdict changes. The pattern matches the 30-epoch screens (same ordering, same C-dense-late lead on dropped bands); longer training widened the C-fly lead on gain/contrast over C-null (3 to 5.5 points).


### Dm9-like shared feedback in the C towers: stage 0 (user's direction, 20 Nov)

New local branch `explore/c-dm9`, from `explore/ac-screens` (it holds `dev_c.py`, the group-dropout option and the earlier logs this builds on). Exploratory, validation split only, dev runs (`post_freeze=true`) written under `results/dev/c_dm9/`; `hypotheses.yaml`, `hypotheses.lock`, registered configs and registered results untouched; registered C verdicts unchanged. Not pushed.

What the code is (read before planning): C-fly is `BandTowers`; `self.stage1[k]` is one pure tower per band group (stem conv-BN-ReLU, then a residual `ConvBlock`, so its output has no BatchNorm or ReLU after the sum); `features` routes them into stage-2 blocks by the fixed gate matrix `G` and concatenates; stage 2 starts with conv, BatchNorm. There is no gate module in C: "before the gate" is read as between the stage-1 towers and that routing. Band dropout (`robustness.band_dropout`, `classify.top1`) sets the group's channels to 0 after normalization, which is the training mean; `group_drop` in `loop.py` does the same during training. LR 0.05 for EuroSAT (`harness.lr.yaml`). Schedule: 5 warm-up epochs, cosine to zero, per iteration.

New, all off by default: `flyprior/models/dm9.py` (`Dm9Pool`) and the options `model.dm9` in {off, shared, self, shuffled} and `model.dm9_mode` in {subtractive, divisive} of `BandTowers`; `+explore.out_subdir=<name>` (dev runs write record and checkpoints under `results/dev/<name>/`); `scripts/dev_dm9.py` (validation evaluation); tests `tests/test_dm9.py`, `tests/test_dev_dm9.py`. Changed lines of existing code: the `BandTowers` signature and `features`, and `run_paths` (a branch taken only when the key is present).

Checks. Off is the baseline: for C-fly, C-null, C-dense-early, C-dense-late at seeds 0 and 3, config hash, run id, state dict, train-mode and eval-mode outputs are identical to the commit before the change (checked against an export of HEAD). With the coefficients at their initial 0 the outputs equal the baseline's for all three pools, in train and eval mode, and every other parameter draws the same random numbers (the pool is built last). The gradient reaches every coefficient (5 per arm, 20 channels each, one-dimensional so no weight decay). The shuffled pool equals the shared pool rolled by one image and differs from it; the self pool is per tower; the shared pool is one map for all five towers. CPU test suite and ruff pass.

BatchNorm. In training (batch statistics) a pool with coefficients 0.5 changes the logits by 0.047 on average (mean absolute, random initial weights, 6 random images), so the effect is not cancelled. Measured on that model: the pool P has mean 0.80 and a spatial standard deviation within an image of only 0.05, so most of what a tower receives is an image-level quantity (the mean of the stage-1 output over channels and positions) and only a small part is spatial structure; replacing P by one constant for the whole batch does not remove the effect either (residual shortcuts and zero-padded borders pass it on). In eval mode with freshly initialised running statistics BatchNorm is the identity, so the check is only meaningful in training mode. The divisive mode at b = 0 is a constant gain of 1 / (1 + ln 2) = 0.59, not the identity; it builds and trains, and is not used in any arm.

Budget (parameters, FLOPs as reported by `torch.utils.flop_counter`, 2 per multiply-accumulate): C-fly 1,236,710 and 1.1321 G; with the pool, 1,236,810 (+0.008%) and 1.1323 G (+0.018%) for shared and shuffled, 1.1332 G (+0.090%) for self; C-dense-late 1,239,241 (+0.205%) and 1.1193 G (-1.133%). All within 3%. R5 (C-dense-late with the pool) is not built: its towers are independent `Pyramid`s, so it needs the stage-1 outputs to be exposed; only if stage 2 is approved.

Timing, one epoch each with group dropout, GPU otherwise idle: R0 12.4 s, R1 13.3 s, R2 13.5 s, R3 13.1 s. Estimates: stage 1 (8 runs of 30 epochs) 0.9 GPU-hours, with evaluation about 1; stage 2 core (R0 to R3, 8 seeds, both regimes, 100 epochs, 64 runs) 23 GPU-hours; with R4 and R5 (16 runs each) 35. Spent so far about 10.7 including the C 100-epoch queue. The remaining budget was not given for this task, so the stage-2 figure is put to the user before anything beyond stage 0 runs.

Interpretation fixed where the brief left it open (also written into `hypotheses_ext.yaml`): "effective channels" is the effective number of input band groups per tower from `dev_c.group_attribution` (exp of the entropy of the input-gradient share per group), reported next to the learned coefficients; the clean-accuracy condition of X1 compares R1 with R0; the bootstrap unit is the seed; untrained fills and shifts are defined in the file (haze is +0.5 standard deviation of each band; noise is N(0, 1) per pixel, seed 1234).

Predictions, written before any run of the screen: (1) in regime B the one-group mean of every arm is 97.5 to 98.5 (all four C arms were within 0.8 of each other there at 30 and 100 epochs), so R1 does not exceed both R2 and R3 by 1.0 point and the stage-1 gate stops the screen; (2) the learned coefficients stay small (mean absolute value below 0.1); (3) regime A one-group means differ between arms by less than the seed-to-seed spread (10 to 20 points), so nothing is ranked on them; (4) clean accuracy of all arms stays within 0.3 points of R0; (5) X2 is the one place with headroom (untrained conditions lose 5 to 15 points), but with two seeds at stage 1 no difference between R1 and R2 is expected to be separable from noise.

### Dm9 screen: hypotheses and gate changed before the lock (user's decision, 20 Nov)

The user chose to move the primary metric and the gate off the ceiling, and asked for the change to be made in `hypotheses_ext.yaml` before it is locked. No run of this screen (no R1, R2 or R3) has been seen. The reason is the earlier data on this machine: in regime B (group dropout in training) the one-group mean of every C arm was 97.5 to 98.3 at 30 and at 100 epochs, so a 1-point difference between arms cannot show there. It is not a result of the Dm9 arms.

Changes against the draft committed in d379c32: X1 (primary) now compares R1 with R2 and with R3 on the two-group mean accuracy (mean fill), both paired-bootstrap intervals (unit = seed) must exclude 0, and R1 must not lose more than 0.2 points of clean accuracy against R0. X2 (secondary) compares R2 and R1 on the loss of accuracy under the untrained conditions raw-zero fill, noise fill and haze, each judged and reported separately, with no combined verdict and no correction. The one-group mean and the worst group are descriptive only. Stage-1 gate (a spending decision, not a claim): regime B, R0 to R3, seeds 0 and 1, 30 epochs; pass if R1 exceeds both R2 and R3 by at least 2.0 points on average over the two seeds, with R1 above each on both seeds separately, on either the two-group mean or the mean of the untrained conditions (raw-zero, noise and haze accuracy); otherwise stop and report. Stage 2: regime B only, R0 to R3, seeds 0 to 7, 100 epochs; R4, R5 and regime A are not built or run; if the budget runs short R3 is dropped first (X1 is then not tested). The user approved the other interpretation choices: bootstrap unit = seed, effective channels = effective input band groups per tower, haze = +0.5 standard deviation per band, noise N(0, 1) with seed 1234, clean check R1 against R0. Wording of the clean check: "within 0.2 points" is taken as a loss of at most 0.2 points, as in the original brief; a gain does not fail it.

Stage-2 budget set by me, as the user asked for a figure: 12.5 GPU-hours. Estimate: 32 runs of 100 epochs at about 13 s per epoch is 11.6 GPU-hours, plus about 0.3 for the evaluation. If R3 is dropped (24 runs) it is about 8.7. If the estimate or the running total exceeds 12.5, I stop and ask. Stage 1 is about 1 GPU-hour (8 runs of 30 epochs plus evaluation), outside that figure.

Prediction for the gate, written before any run: it most likely fails (about 75% fail). The pool adds 100 parameters and starts at zero; with towers already trained with group dropout I expect R1, R2 and R3 to agree on the two-group mean within about 1.5 points, and R1 − R3 near 0 since a pool from the neighbouring image carries the same image-level statistics. The untrained mean is noisy (raw-zero and noise fills move accuracy by several points between seeds), so with two seeds a pass has a real chance by luck: both comparisons, both seeds and either of two metrics make this about 20 to 25%. A pass would therefore not be evidence by itself, which is why the gate is only a spending decision. I also expect the learned coefficients to stay small (mean absolute value below 0.1), and the clean accuracy of all arms within 0.3 points of R0.

### Dm9 screen, stage 1 results and the gate (20 Nov, validation only, dev runs, one machine)

Eight runs, R0 to R3 x seeds 0 and 1, regime B (group_drop 0.25), 30 epochs, written to `results/dev/c_dm9/` (records) and `results/dev/c_dm9/eval/` (evaluation); table in `results/dev/c_dm9/summary_stage1.md` (not tracked). About 6 minutes per run, about 0.8 GPU-hours with the evaluation. Hypotheses locked first (e11e953); nothing seen before the lock.

Result: the gate FAILS, on both metrics, and the screen stops here. Stage 2 is not run.

| metric | R1 - R2 (seed 0, seed 1) | R1 - R3 (seed 0, seed 1) |
|---|---|---|
| two-group mean | -0.83 (-0.42, -1.25) | -0.33 (-0.74, +0.07) |
| untrained mean (raw-zero, noise, haze) | -3.41 (-3.75, -3.08) | -3.92 (-1.34, -6.50) |

R1 is not ahead of either control; on both metrics it is below R2 on both seeds. Means over the two seeds (R0, R1, R2, R3): clean 98.93, 98.85, 98.94, 98.93; one-group mean 98.26, 98.24, 98.26, 98.29; two-group mean 92.93, 92.87, 93.70, 93.20; raw-zero 59.7, 56.5, 70.2, 65.3 (per seed 51 to 75, so the seed spread is larger than any arm difference); noise 74.7, 75.5, 75.6, 76.6; haze 83.5, 83.8, 80.3, 85.6. Budget: all arms within 0.09% of R0 in FLOPs and 0.008% in parameters. With two seeds the intervals in the table are not informative; none of it is a verdict.

Against the predictions written before the runs: the gate failed as predicted. The three pool arms agree on the two-group mean within 0.9 points (predicted 1.5); R1 - R3 is -0.33 (predicted near 0); clean accuracy of all arms is within 0.07 of R0 (predicted 0.3). The coefficients stayed small except one: mean absolute a_k is 0.01 to 0.05 for every tower and arm, but 0.12 for the visible tower of R1 (max 0.24), above the 0.1 predicted, and with opposite mean sign on the two seeds. The untrained conditions swing by tens of points between seeds, as expected. The effective number of input band groups barely moves: the visible and red-edge towers stay at 1.0 (R1 1.13), the others at 2.4 to 2.9, the same as R0.

Per the user's rule the screen stops here and is reported; no gate change, no extra seeds, no regime A, and no stage 2 were started. GPU spent on this task: about 0.8 hours; total on the project about 11.5.

### Late mixing of the colour pairs in C-fly: stage 0 (user's direction, 20 Nov)

Exploratory, validation split only, dev runs, nothing pushed, no registered verdict changed. New local branch `explore/c-late-mix`, made from `explore/c-dm9` (not main: it has the `explore.out_subdir` routing, the evaluation fills and the lock script). Hypotheses in `hypotheses_ext2.yaml`, locked in `hypotheses_ext2.lock` before stage 1.

What the code does (read first, `principle_c.py`): C-fly has five channel-pure stage-1 towers at full resolution; stage 2 is one stride-2 block per row of the fixed 5 x 5 gate matrix (rows: the two pure groups visible and coastal/air, then the three pairs of red-edge, NIR and SWIR), each block reading the concatenation of its row's stage-1 maps; then a stride-2 `transition` block per row, three stage-3 blocks per row with the shared 4-channel bottleneck, and one linear head on the five pooled vectors. There is no separate gate module. Group dropout and band dropout both fill a missing group with 0 after normalization, the training mean. Registered `configs/matched/C-null.yaml` is base width 20 with no per-seed knobs, so `arm=C-null` accepts a width override.

New option `model.mix_stage` (default 2 = C-fly, bit-identical; 3 = the idea). Reading used for 3: stage 2 becomes five independent per-tower blocks (`stage(w1, w2, 2, ...)`, one tower in and out); the same gate matrix is then applied at the start of stage 3, i.e. each row concatenates its towers' stage-2 maps and the stride-2 `transition` block reads that concatenation (input `len(row) * w2` channels, so pure rows read `w2`). Bottleneck, stage-3 blocks, head, pure groups and the group-dropout fill are unchanged. `BandTowers.pre_mix(x)` returns the five channel-pure maps just before the pairing (stage 1 for mix_stage 2, stage 2 for 3). Not touched: `flyprior/connectome/graph.py` builds a graph from `stage2` for mix_stage 2 only and is not used for these dev runs.

Budget. The mixing stage alone moves parameters by +5.82% at equal FLOPs (+0.00%): five stage-2 blocks read one tower instead of two (cheaper) but three transitions read a pair (dearer). One width knob was added, `model.width_ratio` (2.0 = C-fly, so off is unchanged), and scanned on parameters and FLOPs only before any training: base width 19 to 21, ratio 1.9 to 2.0. Within 3% on both: base width 20 with ratio 1.975 (stage widths 20, 40, 78 against 20, 40, 80) and base width 21 with ratio 1.925; the first leaves stages 1 and 2 as in R0 and was taken. Table (seeds 0 and 5 give the same count; C-null draws a different pure pair per seed):

| arm | params | vs R0 | FLOPs (G) | vs R0 |
|---|---|---|---|---|
| R0 C-fly | 1,236,710 | +0.00% | 1.1321 | +0.00% |
| L1 C-fly mix_stage=3, ratio 1.975 | 1,258,258 | +1.74% | 1.1064 | -2.27% |
| L2 C-null mix_stage=3, ratio 1.975 | 1,258,258 | +1.74% | 1.1064 | -2.27% |
| R4 C-dense-late | 1,239,241 | +0.20% | 1.1193 | -1.13% |

Checks. (i) Off is bit-identical: for C-fly, C-null, C-dense-early and C-dense-late at seeds 0 and 3, config hash, run id, state dict, and train and eval outputs equal those of an export of the previous commit 021b9ee. (ii) No leakage: in eval mode, for C-fly and C-null with mix_stage 2 and 3, perturbing group k changes the output of tower k of `pre_mix` and no other tower (exact equality). (iii) The routing and realization equal R0's; every stage-2 block reads `w1` channels; the transitions read `len(row) * w2`; the five feature vectors have `w3` = 78 entries; the visible and coastal rows do not change when a mixed group is perturbed. (iv) Budget as above. Tests: 229 passed with the new `tests/test_late_mix.py` and `tests/test_dev_late_mix.py`; ruff clean. (v) Timing, one epoch with group dropout, GPU idle at launch: R0 12.6 s, L1 12.4 s, L2 12.4 s, R4 13.7 s. Estimates: stage 1 (8 runs of 30 epochs) 0.9 GPU-hours; stage 2 (32 runs of 100 epochs, about 21 to 23 minutes each) 11.6, plus about 0.5 for the evaluations, 12.1 in all. Stage-2 budget set by me, as the brief left the figure blank: 13 GPU-hours; if the estimate or the running total exceeds it I stop and ask. The team may be training B on this GPU: the GPU is checked before every launch, runs go one at a time, and no process I did not start is touched; a slower GPU would make the wall clock longer, not the figure.

Interpretation fixed where the brief left it open (also in the file): the gate asks that L1 minus R0 on the two-group mean is at least 2.0 points on each of the two seeds separately; "within 0.2 points" of the clean condition is taken as a loss of at most 0.2 points, a gain does not fail it (as for the Dm9 screen); the clean condition belongs to Y1 only, Y2 is the paired-interval test alone; "haze with one group dropped" is haze on all 13 bands and then the dropped group set to its training mean (haze alone is reported too); the raw-zero fill is not evaluated; bootstrap unit = seed. No 8-seed regime-B runs of R0 or R4 exist with an identical config hash (the earlier dev runs stop at seed 3 and carry other overrides, and `explore.out_subdir` is part of the hash), so nothing is reused and R0 and R4 are trained again. The stage-1 R0 runs at seeds 0 and 1 repeat the Dm9 screen's R0 runs at the same epochs, so they also check that training is repeatable on this machine (the expected result, with deterministic algorithms, is identical numbers).

Prediction for the gate, written before any run: it most likely fails (about 70% fail). The earlier controls had C-dense-late about 3.5 points ahead of C-fly on the two-group mean with group dropout, and C-fly at 92.9 in the Dm9 screen. L1 moves the pairing only one stage later and keeps the shared bottleneck and the head, so I expect L1 minus R0 of about +1.0 on the two-group mean with seed-to-seed differences of 0.5 to 1 point, and both seeds reaching 2.0 in perhaps 25 to 30% of cases. L2 should land within about 1 point of L1 (C-null was level with C-fly before), R4 should stay ahead of L1, and clean accuracy of all arms should stay within 0.3 points of R0. The one-group mean stays at the ceiling (98 to 98.4) for every arm.

### Late-mixing screen, stage 1 results and the gate (20 Nov, validation only, dev runs, one machine)

Eight runs, R0, L1, L2, R4 x seeds 0 and 1, group dropout 0.25, 30 epochs, one at a time on an idle GPU (no wait was needed; about 6.7 minutes each, 0.9 GPU-hours with the evaluation). Hypotheses locked first (`hypotheses_ext2.lock`, 6ffe82e). Records in `results/dev/c_late_mix/`, evaluation in `eval/`, table in `summary_stage1.md` (not tracked).

Result: the gate FAILS and the screen stops. L1 minus R0 on the two-group mean is -0.32 on seed 0 and +1.57 on seed 1 (mean +0.63); 2.0 on both seeds was required. Stage 2 is not run.

Means over the two seeds (R0, L1, L2, R4): clean 98.93, 98.91, 98.85, 98.85; one-group mean 98.26, 98.32, 98.25, 98.22 (the ceiling again); one-group worst 97.54, 97.89, 97.20, 97.61; two-group mean 92.93, 93.56, 91.55, 96.41 (per seed R0 93.34, 92.53; L1 93.02, 94.10; L2 94.09, 89.01; R4 96.33, 96.49); one group with noise fill 74.7, 71.8, 69.8, 90.5; haze alone 83.5, 88.3, 91.9, 91.4; one group dropped under haze 81.5, 85.0, 88.4, 88.7. Budget: L1 and L2 +1.74% parameters and -2.27% FLOPs against R0, R4 +0.20% and -1.13%. With two seeds the intervals are not informative and nothing here is a verdict.

What stands out, all descriptive: R4 (mixing only at the head) is 2.85 points above L1 and 3.47 above R0 on the two-group mean, and 16 points above R0 on the noise fill, on both seeds with almost no seed spread, so one stage of delay recovers about a fifth of the gap, not the effect of R4. L2 depends on which pair is pure: seed 1 drew coastal/air and SWIR as pure groups and gave 89.0 on the two-group mean, seed 0 drew red-edge and visible and gave 94.1. L1 is above R0 on haze (+4.8) and on the worst single group (+0.35), but R0's haze value swings 6 points between its own seeds (86.6, 80.4), so that is not distinguishable from noise either.

The R0 runs repeat the Dm9 screen's R0 runs (same arm, seeds and epochs, other output folder) and give identical numbers on every condition checked (seed 0: clean 99.00, two-group 93.34, noise fill 73.21, haze 86.63; seed 1: 98.85, 92.53, 76.12, 80.44), so training and evaluation are repeatable on this machine.

Against the predictions written before the runs: the gate failed as predicted; L1 minus R0 averaged +0.63 (predicted about +1.0) with a seed difference of 1.9 points (predicted 0.5 to 1); R4 stayed ahead of L1; clean accuracy stayed within 0.15 of R0 on every arm mean; the one-group mean stayed at the ceiling (98.2 to 98.3). One miss: L2 was expected within about 1 point of L1, and it is 2.0 points below it on the mean, because of the 89.0 on seed 1; the spread across the drawn pairs is larger than assumed.

Spent on this task: about 0.9 GPU-hours of runs plus under 0.1 for timing; about 12.4 on the project. The screen stops as the user's rule says: no change of the gate, no extra seeds, no stage 2.

### Group-dropout study, 8 seeds, test set once: stage 0 and the plan (user's direction, 2 Dec)

New local branch `explore/c-gd-full`, from `explore/c-late-mix`; nothing pushed, the GitHub repo is not touched (the user's instruction of 2 Dec: everything stays local). Plan in `hypotheses_ext3.yaml`, locked in `hypotheses_ext3.lock` before any training.

How the repo guards the test set, and why the first design was blocked. Three layers: `TestGuard` (`flyprior/data/heldout.py`) opens test data only for `final=True`, with the run record, while the record's write-once `test` field is empty; `flyprior/eval/final.py` refuses any record whose kind is not `runs` (only `scripts/evaluate_final.py` calls it); and `is_clean` in `flyprior/util/config.py` gives kind `runs` only to a run whose overrides are `arm`, `seed`, `post_freeze` and `wandb.*`. Group dropout is `+explore.group_drop=0.25`, an override, so such a run is a dev run (`results/dev/`) and the final evaluation raises `PermissionError ... is a dev run; only clean runs touch the test set` (checked on a fake record, no test data loaded). The user was told, and said to go on locally. Route taken, the one this log already documents for follow-up designs (16 Nov: "run as new arms with seeds 0 to 7 ... test evaluation goes once through `scripts/evaluate_final.py` ... `post_freeze: true` ... reported in a separate section"): four new arm files `configs/arm/C-fly-gd.yaml`, `C-null-gd.yaml`, `C-dense-early-gd.yaml`, `C-dense-late-gd.yaml`, each the base arm's file with the name changed and `explore: {group_drop: 0.25}` added. Nothing else changes: no existing config, hypotheses file, lock, registered result or line of the guard is edited. A run is launched with `arm`, `seed`, `post_freeze=true` and `wandb.mode=disabled` only, so it is clean, goes to `results/runs/` (new file names, `post_freeze` runs are skipped by `load_runs` and the tables) and is test-eligible. `scripts/check_frozen.py` lists configs as differing from `configs/frozen.lock`; that listing already names every existing arm file on this machine (line endings of the Windows checkout, seen before this change), and `post_freeze=true` is what lets such a run start.

Checks: each new arm has the same model kwargs, train and match config, initial weights (seeds 0 and 3, 7) and parameter and FLOP counts as its base (C-fly and C-null 1,236,710 and 1.1321 G; C-dense-early 1,246,567 and 1.1343 G; C-dense-late 1,239,241 and 1.1193 G), so the matching is the registered one; `explore` is `{group_drop: 0.25}` and the hash differs (C-fly-gd 8ebcd9afdd5b, C-null-gd 483158830599, C-dense-early-gd d2e0270321d5, C-dense-late-gd 5e4a62310d0c). Checkpoint rule: `final.pt` is written once at the end of `train` and there is no best-checkpoint logic anywhere in `flyprior/train/`. Reuse: none (no run of these arms at 100 epochs with group dropout exists; the earlier group-dropout runs are 30 epochs, seeds 0 and 1, other config hashes). Tests: 234 passed with `tests/test_ext3.py` (new arms are clean runs identical to their bases except group dropout; Z1 rule; the test-set metric fields).

Timing, one epoch with group dropout, GPU otherwise idle: C-fly 14.2 s, C-null 14.9 s, C-dense-early 6.9 s, C-dense-late 14.3 s (slower than the 12.4 to 13.7 s of earlier today-logged timings; the GPU showed 3.5 GB in use by other applications). Estimate: 50.3 s per seed set of four arms per epoch, 100 epochs, 8 seeds, 11.2 GPU-hours of training, plus about 1 for the validation evaluations, start-up and the test evaluation, 12.3 in all. Limit set by me, as the brief left the figure blank: 13 GPU-hours; I stop and ask if the running total heads past it. Stage 3's cost is inside that figure.

Choices fixed where the brief left room (also in the plan): the verdict of record for Z1 is the one on the test split, the validation split gives a preview by the same rule (support if all three paired intervals lie inside +-1.0, null if at least one lies entirely outside, inconclusive otherwise); the test evaluation uses the registered path as it is (`scripts/evaluate_final.py`), which computes clean top-1, one group dropped (mean and per group) and two groups dropped, so on the test set Z3 has clean and the worst group (the minimum of the per-group values), and the noise condition, the haze-with-one-group-dropped condition and the effective channels are validation only (the registered path does not compute them and is not modified; this is the cost of using it unmodified, and the test set cannot be revisited); "haze with one group dropped" is haze on all bands and then the group set to its training mean, as in the late-mixing screen; effective channels are the input-gradient measure of `scripts/dev_c.py` on 256 validation images, defined for the three tower designs and not for C-dense-early.

Predictions, written before any run: with group dropout the one-group means sit at 97.5 to 98.4 for every design (the 30-epoch screen: C-fly 98.26, C-null 98.10, C-dense-late 98.22, C-dense-early 97.50), so the differences against C-fly are small: C-null and C-dense-late within +-0.4, C-dense-early about -0.7 and the one that may cross the band; Z1 is therefore likely to come out support or inconclusive, with C-dense-early deciding it, and null only if C-dense-early is more than a point behind at 100 epochs. On two groups the 30-epoch screen had C-fly 92.9, C-null 90.9, C-dense-early 84.4, C-dense-late 96.4, so I expect C-dense-late clearly ahead (about +3), C-dense-early clearly behind (about -8) and C-null a little behind; the designs are not equalized on the harder condition. Clean accuracy within 0.3 of C-fly for all. The test numbers should sit near the validation ones, as clean accuracy did for the registered arms.

### Group-dropout study: validation results (3 Dec, validation split only, 32 runs, one machine)

All 32 runs (four arms with group dropout 0.25, seeds 0 to 7, 100 epochs, final-epoch checkpoint) trained and were evaluated on the validation split: 0 failures, 0 NaN events, no run retried, no test result written (checked: no run record has a `test` field). Run time 9.7 GPU-hours of training by the run records, about 10.1 hours wall clock from 22:53 on 2 Dec to 09:01 on 3 Dec, inside the 13-hour limit; the queue waited 8 times for the GPU while other applications used it. Plan locked first (`hypotheses_ext3.lock`, c49e0e4). Tables: `results/ext3/summary_val.md` (committed; per-run files in `results/ext3/val/`). Reuse: none.

One bug, fixed and logged: the first queue script read a blank exit code from `Start-Process -PassThru` and skipped the validation step; it was stopped between runs (the running training was left to finish), `-Wait` was added, and the queue was restarted; the runs trained under it are the same runs (train.py reports "already finished" for a finished record and does nothing), and the validation of the first two runs was done by the restarted queue. No result is affected.

Validation results, mean over seeds with 95% interval, paired differences against C-fly. One group missing: C-fly 98.76, C-null 98.70, C-dense-early 98.69, C-dense-late 98.81; differences -0.06 [-0.13, 0.02], -0.07 [-0.12, -0.02], +0.04 [-0.01, 0.10]. Z1 on validation: all three intervals lie inside +-1.0, so SUPPORT (the preview; the verdict of record is the test one). Two groups missing: 90.57, 90.13, 88.80, 97.99; differences -0.45 [-1.88, 0.99], -1.78 [-2.65, -0.89], +7.42 [6.81, 8.01]. Clean 99.06 to 99.11 for all (differences within 0.05). Worst single group 98.07 to 98.54. Untrained conditions (validation only): a group replaced by noise 66.97 (C-fly), 66.35, 35.87, 93.39; haze with one group missing 86.78, 86.34, 85.22, 92.24. Effective input groups per tower: C-fly 1.92, C-null 1.88, C-dense-late 1.00 (each tower sees one group), not defined for C-dense-early.

Against the predictions written before training: one-group means were predicted at 97.5 to 98.4; they are 98.7 to 98.8, and the gap of C-dense-early to C-fly was predicted at -0.7 and is -0.07, so Z1 came out clearly inside the band, not borderline. Two groups: C-dense-late ahead was predicted at about +3 and is +7.4; C-dense-early behind was predicted at about -8 and is -1.8 (at 100 epochs with group dropout it is far closer than the 30-epoch screen showed); C-null a little behind, as predicted (-0.45, interval across zero). Clean within 0.3: yes. So the designs are equalized on the one-group condition, which is the one the training mask matches (a single group at its training mean), and are not on harder conditions: two groups (C-dense-late +7.4) and, most clearly, the untrained noise fill (C-dense-early 36 against C-dense-late 93).

Stage 3 (test set, once) follows from this commit, through `scripts/evaluate_final.py` only, on the 32 final-epoch checkpoints.

### Group-dropout study: test results, test set used once (3 Dec)

Stage 3 ran after \`results/ext3/summary_val.md\` was committed (008991d), through \`scripts/ext3_test.py\`, which calls the registered \`scripts/evaluate_final.py\` once per run on the final-epoch checkpoint. All 32 evaluations succeeded on the first call: no failure, no retry, no run re-run, no number re-computed; each record's write-once \`test\` field is set (32 of 32). The guard, \`flyprior/eval/final.py\` and the registered configs were not modified. Per-run copies are in \`results/ext3/test/\`, tables in \`results/ext3/summary_test.md\`.

Test results, mean over 8 seeds with 95% interval. One group missing: C-fly 98.83, C-null 98.72, C-dense-early 98.69, C-dense-late 98.93; differences against C-fly -0.11 [-0.18, -0.05], -0.14 [-0.22, -0.07], +0.09 [0.04, 0.14]. Z1 (verdict of record): all three intervals lie inside +-1.0, so SUPPORT: with group dropout in training the designs are equalized on the one-group mean to within 0.2 points. Two groups missing (Z2): 90.53, 90.14, 88.63, 98.07; differences -0.39 [-1.85, 1.03], -1.90 [-2.72, -1.05], +7.54 [6.95, 8.12]. So the designs are not equalized on two missing groups: C-dense-late is 7.5 points ahead and C-dense-early 1.9 behind, C-null is level. Clean top-1 99.21, 99.13, 99.00, 99.20 (C-dense-early is 0.22 below C-fly, [-0.28, -0.16]); one-group worst group 98.60, 98.03, 98.46, 98.42. The test numbers match the validation preview within 0.15 on every cell (Z1 differences on validation -0.06, -0.07, +0.04; Z2 -0.45, -1.78, +7.42). Parameters and FLOPs as registered: C-dense-early +0.80% and +0.19%, C-dense-late +0.20% and -1.13% against C-fly.

What the result does and does not say: it holds for this protocol, in which a missing group is filled with its training mean and group-dropout training uses the same fill, so the one-group condition is the one trained for; it is not a statement about the fly wiring, since C-dense-late, which has no mixing before the head, is as good or better on every condition, and the validation-only noise fill separated the designs by far more (C-dense-early 36, C-fly 67, C-dense-late 93). The registered C verdicts are unchanged. The noise, haze and effective-channel conditions were not computed on the test set (the registered path does not; see the plan).
