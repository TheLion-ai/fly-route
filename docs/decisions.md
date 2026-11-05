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
