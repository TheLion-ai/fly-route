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

Screen result (30 epochs, seeds 0 and 1, validation; tables from `uv run python scripts/dev_c_table.py --epochs 30 --base C2`, records in `results/dev_c/`). All 56 runs finished. Base C2: clean 98.93, single-group mean 70.70, worst single group 40.04 (visible), two-group mean 47.71, brightness and contrast mean 77.49. Differences to the base, mean of the two seeds (clean / single-group mean / worst group / brightness and contrast):

- E, group dropout 0.25: C2 +0.07 / +27.56 / +57.20 / +2.18. With the same training C-fly reaches single-group mean 98.29 and C-dense-late 98.18 against C2's 98.26; two-group mean 93.36, 96.41 and 91.36. The gain comes from training and all three models take it, as expected before the runs.
- A, masks: `[]` +0.15 / +7.80 / +18.07 / +5.66; `[2]` +0.07 / +4.65 / +17.30 / +1.53; `[1,2]` +0.06 / +3.00 / +10.65 / +2.00; `[0,2]` +0.06 / +2.73 / +7.35 / +1.42; `[1]` +0.24 / +1.47 / +4.19 / +3.85; `[0,1]` +0.09 / +1.29 / +0.89 / +1.58; `[0]` +0.06 / -0.12 / +3.33 / +2.48. The mask with no shared-branch connection is the best one. Learned strengths (`mix_gain`): +0.02 / +1.93 / +5.11 / +0.43.
- B, branch operators: lowpass, contrast, identity +0.09 / +2.47 / +0.35 / +2.16; contrast twice +0.07 / +1.98 / -6.00 / +2.66; lowpass twice (same-cost control) +0.06 / -0.74 / -1.72 / +1.34.
- C, reception: `recv_gate` -0.11 / +1.05 / -2.69 / +0.63; `msg_norm` +0.02 / +0.03 / +6.54 / +1.13. Two-block base against C2: -0.04 / +1.33 / +11.17 / +1.37. Against the two-block base: decay 0.5 +0.04 / -0.90 / -3.96 / +0.40; learned decay +0.07 / +3.18 / +7.52 / +0.50.
- D, auxiliary heads: weight 0.1 -0.04 / +1.16 / +2.67 / +1.41; 0.3 -0.02 / +2.60 / +4.48 / +0.60; 1.0 -0.02 / +2.31 / +1.19 / -0.53.
- References at 30 epochs: C-fly +0.09 / +6.84 / +21.78 / +5.66; C-dense-late -0.11 / +13.03 / +24.20 / +5.56; C-null +0.02 / +5.37 / +12.81 / +2.74; swap +0.07 / +5.33 / +18.78 / +2.20.

The two seeds of one configuration differ by up to 35 points on visible dropout (the `[]` mask), so the worst-group criterion is passed by most variants on noise alone and the single-group mean decides. Passing the rule: all of the above except `[0,1]`, `recv_gate`, decay 0.5 and auxiliary weight 0.1 (lowpass twice, the same-cost control of B, passes on brightness and contrast alone). The six with the largest single-group mean go on, as written: group dropout (with C-fly and C-dense-late under the same training), masks `[]`, `[2]`, `[1,2]`, `[0,2]`, and learned decay (with its two-block base). Not taken on although they passed: auxiliary weights 0.3 and 1.0, the three operator sets of B, `[1]`, `[0]`, `mix_gain`, `msg_norm`. Full-schedule lists: `results/pilot/fC3a.txt` (masks, `flyprior-c`) and `results/pilot/fC3b.txt` (the rest, `flyprior-1`).

The existing arms at 100 epochs on the same validation protocol (`--epochs 100`): single-group mean C-dense-late 85.94, C-fly 78.27, C-null 77.21, C2 69.45 (2 seeds), C-dense-early 56.00; clean 99.02 to 99.12 for all.

Confirmation and combination (100 epochs, validation; all 28 runs finished, no failures). Seeds 0 to 7, mean and sample sd; C2 base seeds 0 and 1 are the Athena runs, seeds 2 to 7 were trained on the pods.

| Model | clean | single-group mean | worst single group | two-group mean | brightness and contrast |
|---|---|---|---|---|---|
| C2 | 99.11 ± 0.09 | 69.43 ± 2.39 | 41.94 ± 6.08 | 45.28 ± 2.10 | 79.67 ± 1.19 |
| C-fly | 99.12 ± 0.09 | 78.27 ± 3.42 | 59.88 ± 5.25 | 52.72 ± 3.05 | 86.97 ± 0.47 |
| C-dense-late | 99.02 ± 0.13 | 85.94 ± 0.99 | 55.10 ± 5.11 | 64.13 ± 1.21 | 84.81 ± 1.30 |
| C2, group dropout | 99.10 ± 0.08 | 98.78 ± 0.05 | 98.22 ± 0.17 | 91.71 ± 0.50 | 81.02 ± 0.78 |
| C-fly, group dropout | 99.10 ± 0.04 | 98.73 ± 0.08 | 98.50 ± 0.12 | 90.78 ± 1.30 | 87.52 ± 0.36 |
| C-dense-late, group dropout | 99.07 ± 0.09 | 98.78 ± 0.08 | 98.37 ± 0.13 | 98.03 ± 0.07 | 85.20 ± 1.67 |

Paired differences over the eight seeds with 95% bootstrap intervals (`--base "C2 group_drop=0.25"` and `--base C2`):

- Group dropout on C2 against C2: clean -0.00 [-0.11, +0.08], single-group mean +29.34 [+27.58, +30.58], two-group mean +46.43 [+45.01, +47.70], brightness and contrast +1.36 [+0.36, +2.39]. On seeds 2 to 7 alone: +29.35 [+27.03, +30.95], +46.58 [+44.66, +48.13], +1.15 [-0.08, +2.45].
- Under group dropout, C-fly minus C2: clean +0.00 [-0.06, +0.06], single-group mean -0.05 [-0.10, +0.01], two-group mean -0.93 [-1.66, -0.18], brightness and contrast +6.50 [+5.96, +7.09].
- Under group dropout, C-dense-late minus C2: clean -0.03 [-0.07, +0.01], single-group mean +0.01 [-0.06, +0.06], two-group mean +6.32 [+6.06, +6.65], brightness and contrast +4.18 [+3.06, +5.18]. C-fly minus C-dense-late: two-group mean -7.25 [-8.04, -6.37], brightness and contrast +2.32 [+1.26, +3.43].
- Combination, seeds 0 and 1: group dropout with mask `[]` single-group mean 98.73, two-group mean 91.13, brightness and contrast 87.34; with mask `[2]` 98.81, 93.14, 80.93. Against group dropout alone on the same seeds the single-group mean moves by -0.04 and +0.04.

Mechanism measurements (`diagnostics` in `results/dev_c/`), 8 seeds unless noted. Frozen linear probes per tower barely change with group dropout (C2: 62.0, 85.7, 87.8, 97.8, 97.9, 98.4 without and 63.0, 86.0, 88.8, 97.9, 97.7, 98.3 with; C-dense-late's red-edge and SWIR towers rise from 87.9 and 84.8 to 92.1 and 92.4). Zeroing the shared-branch input of the mixed towers of a trained C2 leaves 56.1% clean accuracy and zeroing the bottleneck message 94.4%; after group dropout 93.2% and 94.1%. With visible dropped, mean-ablating one more tower of C2 leaves 26 to 50% without and 87 to 98% with group dropout. The learned message decay stayed at 0.87 from an initial 0.88 (2 seeds), and the learned mixing strengths were not taken past the screen. The worst pair under group dropout is visible with NIR for C2 (74.5) and C-dense-late (95.8), red edge with NIR for C-fly (60.8), the two groups its first mixed tower reads.

Conclusion of the round: no architecture variant of C2 gives a convincing gain. Group dropout in training removes the single-group weakness of every model at no cost in clean accuracy; under it the C2 design is level with C-fly and C-dense-late on one dropped group, below C-dense-late on two, and below both on brightness and contrast. Selective mixing does not beat separation: the mask without shared-branch connections is the best mask, and independent towers with late fusion are the most robust model under the same training. Nothing here is a test-set number.


Full schedule (100 epochs, seeds 0 and 1, validation; `--epochs 100 --base C2`). All 18 runs finished; `flyprior-1` restarted once at 04:11 UTC and three runs resumed from a checkpoint. Base C2 (the two Athena runs): clean 99.11, single-group mean 69.45, worst group 41.17, two-group mean 45.63, brightness and contrast 79.23. Differences to it (clean / single-group mean / worst group / two-group mean / brightness and contrast):

- Group dropout: C2 -0.04 / +29.32 / +57.07 / +45.97 / +1.98. Absolute values under the same training: single-group mean C2 98.77, C-fly 98.82, C-dense-late 98.74; two-group mean 91.59, 90.59, 98.02; brightness and contrast 81.21, 87.18, 84.83; clean 99.07, 99.13, 99.04.
- Mask `[]`: +0.09 / +8.91 / +19.59 / +7.81 / +8.27, that is single-group mean 78.36 and brightness and contrast 87.50, the level of C-fly (78.27 and 86.97 over 8 seeds) and below C-dense-late (85.94).
- Mask `[2]`: +0.04 / +4.47 / +3.65 / +2.08 / +0.42. Mask `[1,2]`: +0.07 / +3.00 / +11.48 / +1.31 / -0.16. Mask `[0,2]`: -0.04 / +1.06 / +2.06 / -0.73 / +0.67 (fails).
- Learned decay against its two-block base: +0.03 / +1.08 / +4.61 / +2.36 / +0.76; passes on the worst group only, with a base whose two seeds differ by 24 points there.

Reading: the masks help in the order of how much mixing they remove, and the one that removes all of it only brings C2 back to C-fly. No architecture variant comes near C-dense-late, and group dropout lifts every model to the same single-group level. Decision for the last stage, written before its runs: the variant confirmed on seeds 0 to 7 is group dropout on C2, and because it is a training method its controls C-fly and C-dense-late get the same training on the same seeds; C2 base seeds 2 to 7 are trained as planned. The combination is group dropout with mask `[]` and with mask `[2]` on seeds 0 and 1; its ablations are the parts alone, already run. Learned decay is not combined (two-block base, marginal pass). Lists `results/pilot/kC3a.txt` (seeds 2 to 4 and `[]`, `flyprior-c`) and `results/pilot/kC3b.txt` (seeds 5 to 7 and `[2]`, `flyprior-1`): every seed has its four configurations on one machine.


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

### Results of screen B2 and of `seg_all` for Principle B (17 Nov, validation only, dev runs)

Screen B2 (`results/pilot/sB2.txt`): Tiny-ImageNet, 30 epochs, seeds 0 and 1, RTX 4090 pods, records in `results/dev/`. Top-1 is the last epoch's validation value; "2x down" is validation top-1 on images downsampled 2x and resized back (`scripts/dev_robustness.py`). Budgets are in the table of the 16 Nov entry.

| Variant | top-1 s0 / s1 | mean | vs B-fly | vs B-null | 2x down s0 / s1 | s per epoch |
|---|---|---|---|---|---|---|
| B-fly, unchanged | 55.27 / 54.89 | 55.08 | | -0.62 / -1.37 | 15.04 / 14.85 | 93 |
| B-null, unchanged | 55.89 / 56.26 | 56.08 | +0.62 / +1.37 | | 12.41 / 12.53 | 11 |
| `pool_down` + `neighbours` | 55.87 / 55.37 | 55.62 | +0.60 / +0.48 | -0.02 / -0.89 | 16.01 / 17.27 | 70 |
| `gradual` | 57.93 / 57.60 | 57.77 | +2.66 / +2.71 | +2.04 / +1.34 | 14.54 / 17.29 | 68 |
| all three | 56.48 / 56.55 | 56.52 | +1.21 / +1.66 | +0.59 / +0.29 | 13.20 / 15.85 | 54 |

- `gradual` alone is the best variant: 2.7 points above B-fly on both seeds and 1.3 to 2.0 above B-null, the first B variant above the pyramid control on both seeds at matched parameters and FLOPs.
- `pool_down` + `neighbours` gains about half a point over B-fly and does not reach B-null. Adding them to `gradual` costs 1.0 to 1.5 points against `gradual` alone.
- Top-1 under 2x downsampling is 12 to 17% for every model and its spread between the two seeds of one variant (up to 2.7 points) is as large as the differences between variants. B-null is lowest on both seeds; no ranking among the multi-resolution variants can be read from it.
- Confound: each variant also has its own `group_blocks` (and `base_width` for the first), chosen to match the budget, so a row is "option plus the depth that the freed budget buys", not the option in isolation.
- Two seeds, 30 of 100 epochs, seeds used for selection: a ranking, not a finding. The A follow-up saw a short-schedule lead disappear on the full schedule.

`seg_all` (`results/pilot/sB2_seg.txt`, Athena job 3556859): Pet fine-tune from the finished 100-epoch grid checkpoints of B-fly and B-null, seeds 0 and 1, with the head reading all resolutions. Dev records `results/dev/B-*-seg-*.json`; the four records in `results/runs/` are byte-identical before and after (md5). Validation IoU in points.

| Run | head input | mIoU | pet | background | border |
|---|---|---|---|---|---|
| B-fly s0 / s1 | full-resolution group (grid) | 60.34 / 59.79 | 72.95 / 72.84 | 84.55 / 84.75 | 23.51 / 21.78 |
| B-fly s0 / s1 | all four groups | 61.83 / 61.69 | 72.84 / 73.36 | 85.47 / 85.47 | 27.17 / 26.25 |
| B-null s0 / s1 | last stage (grid) | 59.20 / 59.06 | 71.77 / 71.42 | 84.36 / 84.15 | 21.46 / 21.61 |
| B-null s0 / s1 | all four stages | 64.99 / 64.68 | 74.15 / 73.93 | 85.63 / 85.59 | 35.18 / 34.50 |

- Reading all resolutions helps both models, and B-null far more (+5.7 mIoU against +1.5 to +1.9 for B-fly). With `seg_all` B-null is 3.0 to 3.2 mIoU above B-fly; the grid's B-fly lead of 0.7 to 1.1 is reversed. Almost all of the change is in the border class.
- The grid's B-null head reads only its last, lowest-resolution stage, while B-fly's reads a full-resolution group that has already exchanged with the other three. The grid's mIoU comparison therefore measures the head's input resolution together with the backbone. This does not change the pre-registered result, which stands as run; it is a caveat for how the paper words it.
- Expectation of the 16 Nov entry (larger effect in mIoU and 2x downsample than in classification): not met for `seg_all` (the control gains more), not decidable for 2x downsample.

### Results of screen B3: channel ratio between resolutions (17 Nov, validation only, dev runs)

Screen B3 (`results/pilot/sB3.txt`): `width_ratio` 1.5, 2.5 and 3 on `pool_down` + `neighbours` + `gradual`, whose ratio-2 reference is the last row of screen B2. Tiny-ImageNet, 30 epochs, seeds 0 and 1, same pods and measurements as B2.

| `width_ratio` | params / FLOPs vs B-fly | top-1 s0 / s1 | mean | vs ratio 2 | vs B-fly | vs B-null | 2x down s0 / s1 | s per epoch |
|---|---|---|---|---|---|---|---|---|
| 1.5 | -36.6% / +1.1% | 54.25 / 55.31 | 54.78 | -2.23 / -1.24 | -1.02 / +0.42 | -1.64 / -0.95 | 14.15 / 13.68 | 66 |
| 2 (from B2) | -0.8% / +0.8% | 56.48 / 56.55 | 56.52 | | +1.21 / +1.66 | +0.59 / +0.29 | 13.20 / 15.85 | 54 |
| 2.5 | -0.5% / -0.1% | 57.73 / 57.64 | 57.69 | +1.25 / +1.09 | +2.46 / +2.75 | +1.84 / +1.38 | 14.41 / 14.15 | 46 |
| 3 | +1.6% / -1.9% | 57.49 / 57.39 | 57.44 | +1.01 / +0.84 | +2.22 / +2.50 | +1.60 / +1.13 | 14.98 / 17.33 | 61 |

- Ratios above 2 gain about one point over ratio 2 on both seeds; 2.5 and 3 are within 0.25 of each other. Ratio 2.5 with all three options equals `gradual` alone at ratio 2 (57.77), with default `group_blocks` and the shortest epoch of any multi-resolution variant (46 s against 93 s for B-fly).
- Ratio 1.5 is the worst and is not parameter-matched (it has 37% fewer parameters at the same FLOPs), so its row cannot separate the ratio from the parameter count.
- The fly's own ratio is not known to this precision; the SPEC arm uses 2. The screen says that more channels at low resolution help at fixed budget, which is also what the pyramid control does (B-null's stage widths are matched by ratio). It is not evidence for the abundance rule against a pyramid.
- Same confounds as B2 (`group_blocks` and `base_width` differ between rows) and the same limits: two selection seeds, 30 of 100 epochs.

Not run: `gradual` + `width_ratio` 2.5 without `pool_down` and `neighbours`, any full-schedule run, any 8-seed run, the segmentation fine-tune of a follow-up variant. No B variant is taken to seeds 0 to 7. Pods flyprior-2, 3 and 4 were removed after the screen; their final checkpoints, records and logs are in `results/pod_backup/`.

## 2026-12-16

### Interaction of band groups: the R(0) term (v3, Principle C, Figure 5B)

The probe computed S_ij = R(i+j) - R(i) - R(j), where R is the mean absolute logit with only the named band groups present. The response to an all-zero input, R(0), was left out, so a network without interaction got -R(0) instead of 0. The formula is now S_ij = R(i+j) - R(i) - R(j) + R(0) (`band_group_synergy` in `flyprior/probes/neurophys.py`), with a test on an additive network, and the probe also stores `zero_response`.

The run files are unchanged. `paper_figures/export_inputs.py` measures R(0) on each `best.pt` and adds it. Check: the probe re-run from the 64 checkpoints of `confirm_c1_2k` and `confirm_c2` on the same 16 validation patches reproduces the stored uncorrected values within 0.003.

Mean of the 10 pairs on EuroSAT with 2,000 training patches, 8 seeds, before and after (SD after): C-fly -1.27, 0.02 (0.07); C-dense-early -1.00, 0.06 (0.16); C-dense-late -1.16, 0.01 (0.03); C-null -1.46, 0.04 (0.06). The earlier differences between models were differences in R(0), and the corrected mean is within one SD of zero in every model. C-dense-late adds its towers in a linear head, so its logits have no interaction by construction; its non-zero pairs (up to 0.12) come from the absolute value in R and show how small a value this probe can resolve.

### Principle C statistics: complete family, two-sided test (v3)

What the record did not say until now. The first confirmation round of Principle C (`hypotheses_v3_C`, 7 Dec) was tested two-sided and rejected nothing. The second round (`hypotheses_v3_C_rev`, 8 Dec) changed the model after those test results had been computed and committed: coastal_atmos replaced SWIR as the second pure route, the visible branch no longer fed the mixed towers, lowpass and contrast read the full stage-1 output, and C-null rejects the {visible, coastal_atmos} pair in either order. It ran on the same seeds 0 to 7 and the same test sets, and its statistics used a one-sided test. `hypotheses_v3_C_rev.yaml` has the same content as `hypotheses_v3_C.yaml`, so neither the model change nor the test direction was registered. The reason given in the code for coastal_atmos is its low correlation with the other groups, measured in November (`4a1c02e`); the record does not say whether the first-round results played a part. The locked files stay as they are; this entry is the disclosure, and the paper reports both rounds and says that the second one is a revision made after the first round's test results existed.

Two registered contrasts were also never tested: band dropout of C-fly against C-null, on BigEarthNet and on EuroSAT 2k.

Changes in `scripts/run_v3_stats.py`: both contrasts are in family C, which now has 12 rows (the 10 registered ones on BigEarthNet and EuroSAT 2k, and the 500-patch and band-dropout-training rows kept from the earlier list); the two-sided test decides, and the one-sided test is always printed next to it instead of being a command-line choice; a contrast without runs is listed as missing and still counts in Holm. Both C reports in `results/summary/v3/` are regenerated from the unchanged runs; all ten earlier rows keep their means, intervals and raw p-values.

Results:

- Two-sided, Holm over 12: no rejection in either round. With 8 seeds the sign-flip test cannot go below p = 2/256, which is 0.094 after Holm, so no result could have passed (with the earlier 10 rows: 0.078). "Not rejected" here is a limit of the design, not evidence of no effect.
- One-sided, Holm over 12: 5 of 12 in the first round, 7 of 12 in the revision.
- Against C-dense-early and C-dense-late the intervals of the revision exclude zero in all eight rows, in favour of C-fly (largest: band dropout +19.5 on BigEarthNet and +14.4 on EuroSAT 2k).
- Against C-null C-fly has no advantage on any registered metric, with either test: photometric shift -0.14 [-0.51, +0.25] and +0.21 [-0.76, +1.21]; band dropout -1.70 [-3.14, -0.43] on BigEarthNet and -2.74 [-5.88, +0.26] on EuroSAT 2k.

H-C1 requires an advantage over both C-dense-early and C-null, so it is not supported. The data fit a benefit of the sparse routing topology over early and late fusion; they do not show a benefit of the fly's assignment of band groups to routes over a random one.
