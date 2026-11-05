# flyprior: implementation spec

Source document: "Fly visual organization as inductive bias, revised proposal for AAAI 2027 NeuroAI workshop" (A. Obuchowski, 1 Nov 2026). This spec turns that proposal into a codebase that Claude Code can build. Where the proposal gives a number, this spec repeats it. Where the proposal is silent, this spec picks a default and lists it in section 20. Every item in section 20 must be closed and recorded before the design freeze on 8 November 2026.

The proposal's two schematic figures (the three designs beside their controls; the five lanes and three gates) were not readable from the document. Their captions and surrounding text are reflected in sections 8 to 10 and 19.

## 0. What we are building

A PyTorch research codebase that:

1. Trains compact three-stage vision networks (1.0 to 1.5 M parameters) in which one of three connectome-derived principles is imposed as an inductive bias, each beside budget-matched synthetic controls, 8 seeds per arm.
2. Runs the connectome's own propagation metrics (input-normalized weight graph, flow-model fractional layers, feedforward/lateral/feedback share, input-channel barcodes and their entropy, like-to-like, effective receptive field) on every trained network with one code path, after reproducing Hoeller et al.'s published numbers on their public optic-lobe matrix.
3. Evaluates pre-registered hypotheses A1 to A3, B1 to B2, C1 to C3 with bootstrap confidence intervals over seeds and emits one verdict per row.
4. Produces the tables and five figures for an 8-page AAAI-27 workshop paper, with a 4-page fallback cut from the same material.

Principle A (recurrence budget with sign structure) runs on CIFAR-100. Principle B (abundance sets resolution) runs on Tiny-ImageNet with an Oxford-IIIT Pet segmentation head. Principle C (channel reliance narrows with depth) runs on 13-band EuroSAT grouped into five physical channels. Total budget is about 110 GPU-hours.

## 1. Rules the code enforces

These are not conventions. Each one has a script or guard that fails loudly.

| Rule | Enforced by |
|---|---|
| Hypotheses are pre-registered before any training run | `hypotheses.lock` (sha256 + git sha + UTC timestamp); `tests/test_prereg.py` |
| Design freeze (opt-in, planned 8 Nov): once frozen, no architecture, control, or shared hyperparameter changes | git tag `design-freeze`; `configs/frozen.lock`; `scripts/check_frozen.py` runs at the top of every training entrypoint and enforces the lock when it exists |
| Within a principle, every arm matches its controls within ±3% in parameters and unrolled FLOPs | `scripts/check_match.py`; the trainer refuses to start on a failed match |
| Test sets are touched once per trained model | `flyprior.data.heldout.TestGuard`: test loaders build only with `final=True`; a run record's `test` field is write-once |
| One shared learning rate per dataset, chosen on validation, then frozen | `scripts/sweep_lr.py` writes `configs/harness.lr.yaml`; trainers read LR only from there |
| Every hypothesis row gets a verdict, whatever its direction | `scripts/make_tables.py` fails if any row in `hypotheses.yaml` has no verdict |
| The metric pipeline reproduces the fly before it touches a network | `scripts/crosscheck.py` must write `results/crosscheck/PASS` before `scripts/analyze.py` will run |
| Seeds 0 to 7 for every arm; the seed also fixes the random realization of null arms | `flyprior.util.seed.seed_everything`; grid launcher rejects any other seed set |

## 2. Repository layout

```
flyprior/
  CLAUDE.md                      operating rules for Claude Code
  SPEC.md                        this file
  README.md                      one-page overview and quickstart
  pyproject.toml                 uv-managed; ruff, pytest config
  hypotheses.yaml                pre-registered hypothesis table (appendix A)
  hypotheses.lock                written by scripts/preregister.py; never edited
  docs/
    decisions.md                 dated log of every choice made under section 20
  configs/                       Hydra config tree (section 4)
    train.yaml                   primary config: defaults list, seed, wandb settings
    harness.yaml                 shared training config (optimizer, schedule, epochs, aug)
    harness.lr.yaml              output of the LR sweep; one LR per dataset
    connectome.yaml              analysis settings (section 20 items 12, 13, 14, 20)
    frozen.lock                  sha256 of every composed arm config and its source files at freeze
    arm/                         one file per arm, named by the exact arm string:
                                 A-fly A-null A-ff A-free B-fly B-null B-shuffle
                                 C-fly C-dense-early C-dense-late C-null (.yaml)
    matched/                     matcher output: <arm>.yaml
  flyprior/
    __init__.py
    util/      seed.py  config.py  record.py  logging.py
    data/      cifar100.py  cifar100c.py  tiny_imagenet.py  oxford_pet.py  eurosat.py
               splits.py  heldout.py  transforms.py
    models/    blocks.py  gates.py  backbone.py
               principle_a.py  principle_b.py  principle_c.py  heads.py  registry.py
    budget/    count.py  match.py
    train/     loop.py  sweep.py  seg_finetune.py  checkpoint.py
    eval/      classify.py  corruption.py  band_dropout.py  downsample.py  segmentation.py
    connectome/ graph.py  flow.py  barcode.py  liketolike.py  erf.py
                crosscheck.py  fly_reference.py
    stats/     bootstrap.py  power.py  verdict.py
    energy/    nvml.py  protocol.py
    figures/   fig1_map.py  fig2_a.py  fig3_b.py  fig4_c.py  fig5_recovery.py  style.py
    report/    tables.py  recovery.py
  scripts/
    download_data.py   group_eurosat_bands.py   fetch_hoeller.py
    preregister.py     freeze.py   check_frozen.py   check_match.py
    sweep_lr.py        train.py    run_grid.py       smoke.py
    crosscheck.py      analyze.py  evaluate_final.py
    energy.py          make_tables.py   make_figures.py   archive.py
  tests/
  results/                       gitignored except results/summary/ and results/crosscheck/
    runs/                        one JSON per (arm, seed)
    checkpoints/
    crosscheck/
    tables/
    summary/
  paper/                         not in this repo; figures are copied out by make_figures.py
```

## 3. Environment and tooling

- Python 3.11. PyTorch 2.3 or newer (needed for `torch.utils.flop_counter.FlopCounterMode`). torchvision, numpy, scipy, scikit-learn (Ward clustering, Spearman), pandas, matplotlib, pyyaml, pynvml, rasterio or tifffile (EuroSAT multispectral), tqdm.
- `uv` manages the environment. `uv sync` must produce a working install from `pyproject.toml` and `uv.lock`.
- `ruff check` and `ruff format --check` pass. `pytest -m "not slow"` runs in under two minutes on CPU. `pytest -m slow` includes the Hoeller cross-check and one-epoch smoke runs.
- Hardware target: two RTX 4090-class GPUs or one A100. A single consumer GPU is supported if `configs/B/*.yaml` epochs are cut to 60 (section 16).
- Determinism: set `torch.use_deterministic_algorithms(True, warn_only=True)`, `cudnn.benchmark=False`, and seed every RNG. bf16 autocast is on by default (section 20, item 19). Record the actual device, driver, and torch version in every run record.
- wandb mirrors metrics for viewing (private project `flyprior`; run name = run id, group = arm). Run records in `results/runs/*.json` remain the only source for tables and figures; nothing reads from wandb. Tests run with `WANDB_MODE=disabled`. Stdout and file logs go through loguru. (Changed 4 Nov from "no experiment tracker"; `docs/decisions.md`.)

## 4. Configuration

Hydra (hydra-core 1.3) composes the config (changed 4 Nov from plain YAML; `docs/decisions.md`). `configs/train.yaml` is the primary config; its defaults list pulls in `harness`, `harness.lr`, `connectome` and one arm, `arm/<arm>.yaml`, which in turn pulls in its matcher output from `matched/<arm>.yaml` when it exists. Structured-config dataclasses registered in Hydra's ConfigStore define the schema. `flyprior.util.config` converts the composed config to a frozen dataclass tree, so library code never imports Hydra. Hydra runs with `hydra.job.chdir=false` and writes its own output under `results/hydra/<run_id>/`.

A run is fully determined by (arm, seed): `python scripts/train.py arm=A-fly seed=0`. Other command-line overrides are allowed but make a dev run: it writes to `results/dev/`, is tagged `dev` in wandb, lists its overrides, and never reaches tables (decided 4 Nov). Sweeps and smoke runs set `job=sweep|smoke` and write to `results/sweeps/` and `results/smoke/`. Every arm config has:

```yaml
arm: A-fly                 # exact arm name, section 16
principle: A
dataset: cifar100
model:
  type: principle_a        # registry key
  ...                      # architecture fields, section 8 to 10
match:
  target: A-fly            # which arm this one is matched to (null for the fly arm)
  dims: [params, flops]    # or [flops]: A-ff, B-shuffle (section 20 item 4; decisions.md)
  tol: 0.03
  knobs:                   # search space for the matcher, section 7
    base_width: {min: 16, max: 160, step: 2}
    blocks_per_stage: {choices: [1, 2, 3]}
```

Arm configs set only `arm`, `principle`, `dataset`, `model` and `match`; `train` always comes from `harness.yaml` (never per arm). `flyprior.util.config.hash(config)` returns a sha256 of the composed, resolved config as canonical YAML, without `seed`, `wandb` and `hydra`. The freeze lock stores those hashes.

## 5. Data

All downloads go through `scripts/download_data.py --root $FLYPRIOR_DATA`. Nothing in the code reads from an absolute path. Validation splits are stratified, drawn once with split seed 0, and saved as index files under `$FLYPRIOR_DATA/splits/` so every arm sees the same split.

| Dataset | Use | Train / val / test | Resolution | Notes |
|---|---|---|---|---|
| CIFAR-100 | Principle A | 45,000 / 5,000 (from train) / 10,000 (official test) | 32×32 | torchvision |
| CIFAR-100-C | A2 robustness | test only | 32×32 | Hendrycks & Dietterich; 15 corruptions at severity 3 (the four "extra" corruptions are excluded); download from the Zenodo record |
| Tiny-ImageNet | Principle B | 90,000 / 10,000 (from train) / 10,000 (official val, used as test since test labels are not public) | 64×64 | 200 classes |
| Oxford-IIIT Pet | B1 segmentation | official trainval / 10% of it as val / official test | 64×64 (section 20 item 8) | trimap, 3 classes (pet, background, border); mIoU over the 3 classes |
| EuroSAT MS | Principle C | 80 / 10 / 10 stratified (no official split) | 64×64, 13 bands | 27,000 images, 10 classes; GeoTIFF |

Augmentation lives in `flyprior/data/transforms.py` and is identical across arms of a principle:

- CIFAR-100: random crop 32 with 4 px padding, horizontal flip, per-channel normalization.
- Tiny-ImageNet: random crop 64 with 8 px padding, horizontal flip, per-channel normalization. Pet (fine-tune): horizontal flip only, applied to image and mask together.
- EuroSAT: horizontal and vertical flips, 90-degree rotations, per-band normalization from train-split statistics saved to `$FLYPRIOR_DATA/eurosat/band_stats.json`.

### 5.1 EuroSAT band grouping

`scripts/group_eurosat_bands.py` writes `$FLYPRIOR_DATA/eurosat/groups.json`. The 13 Sentinel-2 bands in the EuroSAT GeoTIFF order (B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12; verify against the dataset README and record the check in `docs/decisions.md`) map to five physical groups:

| Group | Bands | Tensor indices |
|---|---|---|
| visible | B02, B03, B04 | 1, 2, 3 |
| red_edge | B05, B06, B07 | 4, 5, 6 |
| nir | B08, B8A | 7, 8 |
| swir | B11, B12 | 11, 12 |
| coastal_atmos | B01, B09, B10 | 0, 9, 10 |

The tensor indices above assume B8A sits after B08. TorchGeo lists B8A last (indices nir 7, 12; swir 10, 11; coastal_atmos 0, 8, 9). `group_eurosat_bands.py` decides the order from the data (the 60 m bands B01, B09, B10 are the three smoothest) and stops if neither order fits; the indices in `groups.json` are the ones the code uses. Checked 4 Nov on sampled images: the files use TorchGeo's order (`docs/decisions.md`).

The script also computes, on the train split, each group's mean absolute Pearson correlation with all bands outside the group and writes it to `groups.json`. Principle C uses that number to choose which two groups stay channel-pure (section 10, section 20 item 10).

### 5.2 Held-out guard

`flyprior.data.heldout.TestGuard` wraps every test loader. It raises unless (a) the caller passed `final=True` and (b) the run record's `test` field is empty. (The freeze-lock condition was dropped on 4 Nov when the freeze became opt-in.) `scripts/evaluate_final.py` is the only script that passes `final=True`. All sweeps, smoke runs, and development evaluation use the validation split.

## 6. Shared harness

### 6.1 Backbone shape

Three stages. The proposal ties this to the fly's optic lobe resolving to three processing layers. Each stage holds a feature map at a fixed resolution and channel count. Stage resolutions for a plain pyramid are 1, 1/2, 1/4 of input (CIFAR: 32, 16, 8; Tiny-ImageNet and EuroSAT: 64, 32, 16). Principles A and B change what a stage is; section 8 to 10 say how. A stem of one 3×3 convolution plus BatchNorm and ReLU precedes stage 1.

`flyprior.models.blocks.ConvBlock(in_ch, out_ch, stride, depth)` is the only block primitive: `depth` repetitions of 3×3 conv, BatchNorm, ReLU, with a residual connection when shapes allow (1×1 projection otherwise). Default `depth=2`.

Heads live in `flyprior/models/heads.py`: `ClassifierHead` (global average pool, dropout 0, linear) and `SegHead` (1×1 conv to class logits, bilinear upsample to input size).

Target total size 1.0 to 1.5 M trainable parameters for the fly arm of each principle; the matcher sets controls relative to it.

### 6.2 Training

Everything below is in `configs/harness.yaml` and is shared by every arm. Nothing here may be overridden per arm.

| Item | Value | Source |
|---|---|---|
| Optimizer | SGD, momentum 0.9, Nesterov off | proposal |
| Weight decay | 5e-4, not applied to BatchNorm or bias | section 20 item 1 |
| Schedule | cosine to zero, 5-epoch linear warm-up | proposal (cosine); warm-up is item 1 |
| Label smoothing | 0.1 | proposal |
| Batch size | 128 | item 1 |
| Epochs | CIFAR-100: 200. Tiny-ImageNet: 100. EuroSAT: 100. Pet fine-tune: 20 | proposal |
| Learning rate | one per dataset from `harness.lr.yaml`; sweep grid {0.05, 0.1, 0.2} | proposal (three LRs); grid is item 1 |
| Gradient clipping | global norm 5.0, all arms | proposal names clipping for A; applying it everywhere keeps the harness shared |
| Recurrent timesteps | 3, fixed | proposal |
| Loss | cross-entropy on the readout at the final timestep | item 5 |
| Mixed precision | bf16 autocast | item 19 |
| Checkpoints | every 10 epochs and at end; resumable | needed for the grid |

`flyprior/train/loop.py` exposes `train(config, seed, out_record) -> RunRecord`. It evaluates on validation every epoch, writes the record after every epoch (so a crash loses at most one epoch of log), and never touches the test set.

### 6.3 Learning-rate sweep

`scripts/sweep_lr.py --dataset cifar100` trains the fly arm of the principle at each LR in the grid for the full epoch count on one seed, scores on validation, and writes the best LR to `configs/harness.lr.yaml`. One sweep per dataset, run on the fly arm only (A-fly, B-fly, C-fly). Controls inherit that LR. The sweep runs on 6 and 7 November and its output is frozen with everything else on 8 November.

### 6.4 Segmentation fine-tune (Principle B)

`flyprior/train/seg_finetune.py` loads a trained B arm checkpoint, replaces the head with `SegHead`, and fine-tunes all weights for 20 epochs on Pet at the same LR scaled by 0.1 (item 8). Cross-entropy over the three trimap classes. mIoU on the Pet test set, once, via the held-out guard.

## 7. Budget matching

### 7.1 Counting

`flyprior.budget.count.measure(model, input_shape) -> {params, flops}`:

- `params`: trainable parameter count.
- `flops`: `torch.utils.flop_counter.FlopCounterMode` over one forward pass at batch 1. Recurrent models unroll their three timesteps inside `forward`, so one call counts the unrolled graph. At timestep 1 the lateral and feedback inputs are zero and those blocks are skipped, both in execution and in the count. State the counter's convention (it reports 2 per multiply-accumulate) in the paper.

### 7.2 Matcher

`flyprior.budget.match.match(config) -> matched_config`:

1. Load the target arm's matched config and measure its (params, flops).
2. Search the candidate's `match.knobs`. Models are built and run on the meta device (shapes only) for both params and FLOPs. Because params and FLOPs grow with `base_width`, the search binary-searches `base_width` for each combination of the other knobs and measures every width between the crossings of the matched dimensions; this finds the same optimum as enumerating the grid (changed 4 Nov). Arms with `match.per_seed` (A-null, B-shuffle) are matched per seed, because their random structure changes the budget.
3. Pick the candidate minimizing `max(|Δparams|, |Δflops|)` over the dimensions listed in `match.dims`.
4. If the best candidate exceeds `match.tol` (0.03) on any listed dimension, raise `MatchError` with the three closest candidates in the message.
5. Write `configs/matched/<arm>.yaml` with the chosen knob values and the measured numbers (`scripts/check_match.py --rematch`).

Knobs (4 Nov, `docs/decisions.md`): `base_width` everywhere; `blocks_per_stage` for the plain, multi-resolution and late-fusion arms; the stage width ratio `width_ratio` (stage widths C, rC, r²C; fly arms keep r = 2) for A-null, A-free, C-dense-early and C-dense-late, without which no candidate met ±3% on both dimensions.

`scripts/check_match.py --principle A` re-measures every matched config and prints a table (arm, params, flops, Δ vs target). It exits non-zero if any arm is out of tolerance. `scripts/train.py` and `scripts/run_grid.py` call it first.

The fly arm of each principle has `match.target: null` and is measured, not matched. Both numbers appear in every results table.

## 8. Principle A: recurrence budget with sign structure

Dataset CIFAR-100. Fly reference: optic-lobe synapses are 45% feedforward, 43% lateral, 12% feedback; feedforward is 81% excitatory; feedback is 69% inhibitory; feedforward and feedback run through largely disjoint neuron populations.

### 8.1 State and update

Each stage s in {1, 2, 3} holds a state `h_s(t)` of shape (C_s, H_s, W_s). `h_0(t) = stem(x)` for all t. For t in 1..3:

```
u_s(t) = FF_s(h_{s-1}(t))                                # feedforward, stage s-1 -> s, same timestep
       (+/-) Lat_s(h_s(t-1))                             # lateral, stage s -> s, one timestep later
       (gate) FB_s(h_{s+1}[fb_slice](t-1))               # feedback, stage s+1 -> s, one timestep later
h_s(t) = ReLU(BN(u_s(t)))
readout = ClassifierHead(h_3(3))
```

With `h_s(0) = 0`, the lateral and feedback terms vanish at t = 1 and are skipped.

Blocks:

- `FF_s`: `ConvBlock`, stride 2 for s in {2, 3}. Three of them (0→1 is the stem's successor, 1→2, 2→3). Sign unconstrained.
- `Lat_s`: `ConvBlock`, stride 1, three of them (one per stage).
- `FB_s`: `ConvBlock` followed by 2× bilinear upsample, two of them (2→1, 3→2). Stage 3 receives no feedback.

### 8.2 Parameter split

Parameters are split 45/43/12 across the FF, lateral, and feedback blocks (stem and head excluded from the split but included in the total). The model constructor takes `base_width` and three per-kind width multipliers; the matcher knob `kind_split_tol: 0.01` makes the constructor search multipliers so that each kind's share is within one point of its target. Record the achieved split in the run record.

### 8.3 Sign structure (`flyprior/models/gates.py`)

A gate takes a block output `f` and a target pre-activation `u` and returns the gated sum. Magnitudes are made non-negative with softplus so that the sign is structural, in the spirit of Dale's law, not learnable.

- Feedback gate. Per-channel mask over the feedback block's output channels: 31% additive, 69% inhibitory. The inhibitory channels are split equally between subtractive and divisive (item 6). Additive: `u_c + f_c`. Subtractive: `u_c - f_c`. Divisive: `u_c / (1 + f_c + beta_c)` with `beta_c = softplus(b_c)` a learnable non-negative floor, `b_c` initialized so that `beta_c = 0.5`. The floor is the proposal's stability mitigation.
- Lateral gate. 50% additive (facilitative), 50% subtractive. No divisive channels.
- Feedforward. No gate; the block output is added as is, signs free.

The mask is drawn once per model from the model's structure RNG (section 8.6) and stored in the state dict as a buffer. `tests/test_gates.py` asserts the fractions to within one channel.

### 8.4 Disjoint feedforward and feedback populations

Each stage's channels are partitioned into a feedforward slice and a feedback-source slice. `FF_{s+1}` reads only the feedforward slice of `h_s`. `FB_s` (into stage s) reads only the feedback-source slice of `h_{s+1}`. The lateral block reads and writes the whole state. The head reads the whole of `h_3`. Stage 1 has no feedback-source slice (nothing below it receives feedback). The slice fraction `rho` defaults to 0.25 of each of stages 2 and 3 (item 2).

### 8.5 Arms

| Arm | Definition | Matched on |
|---|---|---|
| A-fly | As above: 45/43/12 split, 31/69 feedback gate, 50/50 lateral gate, disjoint slices | measured (target) |
| A-null | Same block set and parameter count. The (45, 43, 12) shares are permuted across the three kinds by a permutation drawn per seed from the five non-identity permutations. Every feedback channel is additive with probability 0.5, else inhibitory (split equally subtractive/divisive); every lateral channel additive with probability 0.5, else subtractive. Slices as A-fly. One realization per seed (item 17) | params, flops |
| A-ff | All non-stem parameters in feedforward blocks (no lateral, no feedback, no gates, no slices, one timestep). Widened by the matcher to A-fly's unrolled FLOPs. This is the deep-feedforward control | flops (item 4) |
| A-free | Same block set as A-fly, equal-thirds parameter split, no gates (plain additive sums, signs free, no softplus), `rho = 0`. Used only for the A3 measurement | params, flops |

### 8.6 Structure RNG

Null arms derive their random structure from `torch.Generator().manual_seed(seed * 1000 + 7)` so that the structure and the weight initialization come from different streams. The chosen permutation, the gate masks, and (for C-null) the gate matrix are written into the run record under `realization`.

### 8.7 Smoke-run sweep of the gate share

On 6 to 7 November, `scripts/smoke.py --principle A --gate_share 0.50,0.69,0.85` trains A-fly for 20 epochs at each inhibitory share on one seed and reports validation accuracy and any NaN. If 0.69 trains stably it is kept. If not, the best-training share is frozen for A-fly and the sweep is reported in the supplement, as the proposal's fallback says. A3 is unaffected either way.

## 9. Principle B: abundance sets resolution

Dataset Tiny-ImageNet (classification), Oxford-IIIT Pet (segmentation head). Fly reference: receptive-field size correlates with hierarchical layer at r = 0.30 but with neuron count per cell type at r = −0.36; every pathway class spans more than 10× in receptive-field size; hundreds of high-resolution neurons persist at every depth.

### 9.1 B-fly

Every stage holds four resolution groups at 1, 1/2, 1/4, 1/8 of input resolution (64, 32, 16, 8) with channel counts C, 2C, 4C, 8C. "Units" means channels × spatial positions, so the full-resolution group holds the most units with the smallest receptive fields, and each halving of resolution halves the unit count. Each stage spans a >10× range of receptive-field area.

- Stem: 3×3 conv to C at full resolution. Four initial branches: identity (group 1) and strided 3×3 convs to 2C, 4C, 8C at the three lower resolutions, so all four groups exist from stage 1.
- Stage: `blocks_per_stage` repetitions of [one `ConvBlock` per group (stride 1), then an exchange unit]. The exchange unit is HRNet-style: every group receives the sum over all groups of a resampled 1×1 projection of that group's output (strided 3×3 convs to go down, bilinear upsample plus 1×1 to go up). The cross-group exchange after every block is the proposal's requirement.
- Head (classification): a final exchange, then global average pool of each group, concatenated, linear (item 7).
- Head (segmentation): a final exchange, then `SegHead` on the full-resolution group. No upsampling needed at 64×64.
- "Stage index" for B2 is 1, 2, 3; it indexes depth, not resolution.

### 9.2 Arms

| Arm | Definition | Matched on |
|---|---|---|
| B-fly | As above | measured (target) |
| B-null | Conventional pyramid: one resolution per stage over B-fly's four resolutions (64, 32, 16, 8, with C', rC', r²C', r³C'), `ConvBlock` stacks, stride-2 transitions, GAP head; `SegHead` on the last stage with 8× bilinear upsample. Four stages, not three, so it can match both params and FLOPs (decided 4 Nov) | params, flops |
| B-shuffle | Four groups per stage as B-fly, but the channel vector (C, 2C, 4C, 8C) is permuted across the four resolutions by a non-identity permutation drawn per seed. The matcher rescales `base_width` and, if needed, `blocks_per_stage` | flops (decided 4 Nov) |

Some permutations put 8C at full resolution and may not be matchable within 3% on both numbers with the available knobs. The matcher raises `MatchError` in that case; the fallback is to draw the next permutation for that seed and record the substitution. Item 9.

### 9.3 Unit counts

`PrincipleB.unit_counts() -> {(stage, group): channels * H * W}` is used by B2 and by `tests/test_principle_b.py`, which asserts that unit count strictly decreases with resolution level in B-fly and is a permutation of that in B-shuffle.

## 10. Principle C: channel reliance narrows with depth

Dataset EuroSAT, 13 bands grouped into the five physical channels of section 5.1. Fly reference: central-brain visual neurons draw on fewer effective input channels than optic-lobe projection neurons (median 3.2 versus 4.1 of 8); single-channel pathways (polarization, luminance, OFF) survive many synapses; the optic-lobe-to-central-brain class mapping is sparse and block-structured.

### 10.1 C-fly

- Stage 1: five towers, one per group, each reading only its group's bands (channel-pure). Width w1 each.
- Gate 1→2: a fixed binary matrix G of shape (K, 5) with K = 5 stage-2 blocks and at most two ones per row. Two rows have exactly one 1 (the pure routes); the three remaining rows pair the three non-pure groups in all three ways. Stage-2 block k reads the concatenation of the stage-1 outputs selected by row k.
- Stage 3: the two pure towers continue with `ConvBlock`s only and never read the bottleneck. The three mixed towers share a bottleneck `z` of 4 channels at stage-3 resolution, after Nagrani et al.'s four bottleneck tokens. Per block: `z <- z + sum_t Proj_t(h_t)` (1×1 conv to 4 channels), then `h_t <- ConvBlock(concat(h_t, z))` for each mixed tower t.
- Head: global average pool of each of the five stage-3 towers, concatenated, linear to 10 classes.
- Pure groups: the two groups with the lowest mean absolute correlation to bands outside the group, read from `groups.json` (item 10). The choice is written into the arm config at freeze time, not computed at run time.

### 10.2 Arms

| Arm | Definition | Matched on |
|---|---|---|
| C-fly | As above | measured (target) |
| C-dense-early | All 13 bands concatenated at the input, plain three-stage backbone, GAP head | params, flops |
| C-dense-late | Five towers through all three stages, no exchange, concatenated at the head | params, flops |
| C-null | Same K and the same row-sparsity pattern as C-fly (two one-group rows, three two-group rows); the group assignment and which rows are pure are drawn per seed from the structure RNG, rejecting C-fly's exact matrix. Stage-3 bottleneck as C-fly | params, flops |

`tests/test_principle_c.py` asserts that each row of G has at most two ones, that the pure towers have no path from the bottleneck in the weight graph of section 11, and that C-null's G differs from C-fly's.

## 11. Connectome metric pipeline (AI-for-Neuro)

One code path (`flyprior/connectome/`) runs on the Hoeller optic-lobe type-to-type matrix and on every trained network. The fly values it is compared against live in `fly_reference.py` and nowhere else:

```python
FLY = dict(
    ff_lat_fb_share=(0.45, 0.43, 0.12),
    ff_excitatory=0.81,
    fb_inhibitory=0.69,
    rf_corr_unit_count=-0.36,
    rf_corr_layer=0.30,
    eff_channels_optic_lobe=4.1,
    eff_channels_central_brain=3.2,
    n_input_channels=8,
    n_pathway_classes=9,
    t4_saturation_fraction=0.10,
)
```

### 11.1 Input-normalized weight graph (`graph.py`)

`build_weight_graph(model, input_groups, signed=False) -> WeightGraph`.

- Nodes: one per channel per module output. Input nodes: one per input band, tagged with its group (CIFAR and Tiny-ImageNet: three nodes in one group "rgb"; EuroSAT: 13 nodes in five groups).
- Edges from each weight tensor. Convolution with kernel (O, I, kh, kw): edge i→o with weight sum |k| over the kernel; grouped convolutions only within their groups. Linear: |w|. BatchNorm folded in: every incoming edge of output channel o is scaled by |γ_o| / sqrt(var_o + eps) (item 12).
- Parameter-free connections: residual identity, pooling, bilinear resampling, and the A-fly gate pass-throughs (feedback block output channel c to target channel c) each contribute an edge of weight 1.0 per channel before normalization (item 12). A sensitivity run with these edges removed is reported in the supplement.
- Recurrent models use the static graph with cycles: lateral and feedback blocks contribute edges like any other. No unrolling. The flow model of section 11.2 handles cycles and is the thing that labels edges feedforward, lateral, or feedback after the fact.
- `inprop(W)`: normalize each node's incoming edge weights to sum to one. This is the connectome's `inprop` matrix (reiserlab/visualpathways).
- Signs are dropped by default, as in the Cell analysis. `signed=True` keeps sign(sum k) per edge and is run once per network as a check and for the A3 sign ratio.
- The graph is stored as a scipy CSR matrix with node metadata (module name, channel index, module depth index, stage, group).

### 11.2 Fractional layer and the FF/lateral/FB share (`flow.py`)

The one-parameter flow model used on the connectome, applied unchanged. Match the public implementation in reiserlab/visualpathways; the cross-check in section 11.6 is the test that it was matched. Working description:

```
P[u, v]   = min(1, inprop[u, v] / theta)        # traversal probability, linear to saturation
a_v(0)    = 1 if v in seeds else 0
a_v(t)    = 1 - prod_u (1 - a_u(t-1) * P[u, v])   # at least one input active
f_v(t)    = max(0, a_v(t) - a_v(t-1))            # probability of first activation at step t
layer(v)  = sum_t t * f_v(t) / sum_t f_v(t)      # mean activation step
```

Iterate until every node's activation changes by less than 1e-6 or 64 steps.

The public implementation differs from this description in seven ways and is what the code follows (cumulative activation, 20-step horizon, theta fixed at 0.1 on the fly, raw synapse counts for the fly's share, among others); see `flyprior/connectome/flow.py` and `docs/decisions.md` (4 Nov).

Calibration. `theta` is the only free parameter. The fly calibrated it on T4 so that saturation sits at 10% of input. We calibrate so that the mean layer of the stem's first block's channels is 1.0 (item 13), by bisection on `theta`. Every layer-dependent number is reported at `theta`, `theta/2`, and `2*theta`.

Block-level graph for the share (decided 4 Nov). On the per-channel graph the flow model labels edges by their position inside a block (state-to-block edges feedforward, within-block edges lateral, only identity pass-throughs feedback), so the share would measure topology, not training. The FF/lateral/feedback share and the per-class inhibitory fractions are therefore computed on a block-level graph whose nodes are the channels between blocks (for Principle A the states h_s); each block becomes one edge set whose weight is the sum of path products through it, residual and gate pass-through included. Barcodes, effective channels, pathway classes and like-to-like stay on the per-channel graph. The per-channel share is kept as a supplementary number.

Edge classes. With layers assigned, each edge u→v is feedforward if `layer(v) - layer(u) > 0.5`, lateral if the difference is within ±0.5, feedback if below −0.5. The share of total normalized weight in each class is reported beside the fly's 45/43/12.

Sign ratios (signed graph). For each class, the inhibitory fraction is the sum of normalized weight on edges whose signed kernel sum is negative, divided by the class total. A3 reads the feedback and lateral inhibitory fractions of A-free. For A-fly, A-null, and A-ff the same numbers are a sanity check that the imposed budget survived training (A-ff should show a near-zero feedback share).

### 11.3 Barcodes and effective input channels (`barcode.py`)

- Trimmed adjacency: keep only edges labelled feedforward by section 11.2 (the Cell analysis used an unsigned, feedforward-trimmed graph).
- Effective weight from input group g to unit u: sum over all forward paths of the product of normalized weights, computed as `sum_{k=1}^{D} (P_trim^k)[g, u]` with D the network depth in modules, seeded with weight 1 on each input node and summed within group.
- Barcode of u: the vector over groups, normalized to sum to one.
- Effective number of input channels: `exp(H(barcode))`, Shannon entropy in nats. Reported per block as the mean over that block's units, giving a curve over depth (C2). The fly's 4.1 → 3.2 marks the plot.
- Pathway classes: Ward linkage on barcodes, k = 9 clusters to mirror the fly's nine classes (item 20). Cluster labels go into the run record for the like-to-like and for a supplementary figure.

### 11.4 Like-to-like (`liketolike.py`)

For every connected pair (u, v) in the trimmed graph, regress the normalized weight on the cosine similarity of their barcodes. Report the slope and Pearson r with a bootstrap CI over edges. Control: shuffle the weights among edges within the same (source module, target module) pair, 200 shuffles, and report the control's r distribution. C3 counts as support when the real r is positive and its CI excludes zero and the control's 97.5th percentile.

### 11.5 Effective receptive field (`erf.py`)

Gradient-based effective receptive field after Luo et al. For each (stage, group) of B-fly and B-shuffle: take the center spatial unit of the group's output after the stage's last exchange, sum the gradient of its channel-mean with respect to the input over 256 validation images, take the absolute value, and define the area as the number of input pixels in the smallest set holding 95% of the total gradient mass (item 14). Regress log area on log unit count and on stage index across all (stage, group) cells; report both Pearson r values per seed and their CIs beside the fly's −0.36 and 0.30 (B2).

### 11.6 Cross-check on the connectome (`crosscheck.py`)

`scripts/fetch_hoeller.py` downloads the public optic-lobe type-to-type matrix and the published per-type layer assignments from the reiserlab/visualpathways repository into `$FLYPRIOR_DATA/hoeller/`. File names and formats must be confirmed against that repository's README on 2 November and recorded in `docs/decisions.md` (item 15).

`scripts/crosscheck.py` runs sections 11.1 and 11.2 on that matrix with the T4-based calibration and asserts:

- Spearman correlation between our layer assignments and the published ones ≥ 0.95.
- Our feedforward/lateral/feedback share within two points of 45/43/12 on each component.

On success it writes `results/crosscheck/PASS` with the numbers and the commit sha. `scripts/analyze.py` refuses to run without it. This is the proposal's proof that the metric transfers unchanged and the 3 November deliverable.

### 11.7 Analysis entrypoint

`scripts/analyze.py --run results/runs/A-fly-s0.json` loads the checkpoint, builds the graph (unsigned and signed), runs sections 11.2 to 11.5 as applicable to the arm, and writes the outputs into the run record under `connectome`. Budget: about one GPU-hour per network, mostly the ERF on B arms; the graph computations are CPU and sparse.

## 12. Evaluation protocols (`flyprior/eval/`)

All test-set evaluation goes through `scripts/evaluate_final.py`, which runs once per trained model after the freeze and writes the `test` field of the run record.

| Principle | Primary | Robustness | Procedure |
|---|---|---|---|
| A | CIFAR-100 top-1 | Mean accuracy drop on CIFAR-100-C, severity 3, averaged over the 15 corruptions | `corruption.py`: clean minus corrupted accuracy, per corruption and mean |
| B | Tiny-ImageNet top-1; Pet mIoU after the 20-epoch fine-tune | Top-1 on test images downsampled 2× (bilinear to 32×32) and upsampled back to 64×64 | `downsample.py` |
| C | EuroSAT top-1 | Top-1 with one channel group zeroed after normalization, averaged over the five groups; also averaged over the ten two-group drops | `band_dropout.py` |

Zeroing a group after normalization sets it to its training mean, which is the intended "missing input" condition.

## 13. Statistics and reporting (`flyprior/stats/`)

- Seeds 0 to 7 per arm. Arms sharing a seed are paired by seed.
- `bootstrap.diff(a, b, paired=True, n=10000, seed=0)` returns the mean difference and a percentile 95% CI. Used for every arm-versus-control comparison.
- `power.mdd(sd, n=8, alpha=0.05, power=0.8)` computes the minimum detectable difference for a two-sided test. With the proposal's 0.4-point seed SD on CIFAR-100 this is about 0.56 points at 8 seeds (0.7 at 5). The script recomputes it from the observed SD and prints both.
- `verdict.decide(row, mean_diff, ci, mdd)` returns one of `support`, `inconclusive`, `null`:
  - `support` if the CI excludes zero, `mean_diff >= row.threshold`, and `mean_diff >= mdd`.
  - `inconclusive` if not support and `mean_diff >= row.inconclusive_floor` (0.3 points for the 0.5-point clean-accuracy rows; the floor for other rows is set in `hypotheses.yaml`).
  - `null` otherwise.
  - Measurement rows (A3, B2, C2, C3) use the row's own rule, encoded as a named function in `verdict.py` and referenced from `hypotheses.yaml`.
- No p-value is printed without its interval. `scripts/make_tables.py` prints mean ± CI, params, FLOPs, and the fly value beside every connectome metric, one table per principle, plus the recovery table (section 17, figure 5).

## 14. Energy protocol (secondary; `flyprior/energy/`)

Runs only on the final model of each arm (one seed, the median-accuracy seed), after everything else, and goes in the supplement unless a Jetson-class device is available by 12 November.

- NVML power sampling at 10 Hz on one GPU, fixed clocks via `nvidia-smi -lgc` where the driver allows (record whether it did).
- Idle power measured for 30 s before each run and subtracted.
- Batch 64 and batch 1, each: 10 s warm-up, then a 60 s timed loop over the test images; joules per image = integrated idle-corrected power / images processed.
- Five repeats per (arm, batch), with the order of arms randomized per repeat.
- Latency p50, p90, p99 per image recorded alongside.
- Output: `results/summary/energy.json`, and a supplement table.

If a Jetson is present, the same protocol runs there with its board power sensor; otherwise the paper makes no deployment-energy claim.

## 15. Pre-registration, freeze, and gates

### 15.1 Pre-registration (2 Nov)

`hypotheses.yaml` (appendix A) is committed before any training run. `scripts/preregister.py` writes `hypotheses.lock` with the file's sha256, the git sha, and a UTC timestamp, and commits it. `tests/test_prereg.py` fails if the hash no longer matches. A hypothesis may only change through an `amendments:` entry in `hypotheses.yaml` with a date and reason, followed by a re-lock; both the original and the amendment go into the supplement.

### 15.2 Design freeze (8 Nov)

`scripts/freeze.py` requires `configs/harness.lr.yaml` and a passing `check_match.py` for all three principles. It does not require `results/crosscheck/PASS` (changed 4 Nov; `docs/decisions.md`): nothing in training depends on the cross-check, the analysis settings in `configs/connectome.yaml` are frozen here with everything else, and `scripts/analyze.py` still refuses to run without PASS, so the cross-check always passes before any trained network is analyzed. It writes `configs/frozen.lock` (sha256 of every composed arm config, every matched config, `harness.yaml`, `harness.lr.yaml`, and `connectome.yaml`) and creates the git tag `design-freeze`. `scripts/check_frozen.py` recomputes the hashes and fails on any difference. Every training entrypoint calls it and refuses to run on failure unless `post_freeze=true` is passed, which sets `post_freeze: true` in the run record and excludes the run from `make_tables.py`.

The freeze is opt-in (decided 4 Nov). With no `configs/frozen.lock`, `check_frozen.py` reports "unfrozen" and lets runs proceed; their records carry `frozen: false`. The paper claims a design freeze only for runs whose records carry `frozen: true`.

### 15.3 Long-or-short gate (14 Nov)

`scripts/make_tables.py --gate` prints the gate criteria with their current status:

- Go long if all three principles have complete 8-seed results and at least one of A1/A2, B1/B2, C1/C2 has a CI excluding zero, or if the recovery table (figure 5) is complete and interpretable either way.
- Go short if any principle is incomplete or any matcher failed; the short paper carries the two complete principles and the cross-check.

The decision is human; the script only reports.

### 15.4 Submission (19 Nov)

`scripts/make_figures.py` and `make_tables.py` produce the paper assets. `scripts/archive.py` builds an anonymized code archive (strips git history and author names) containing `hypotheses.yaml`, `hypotheses.lock`, `configs/`, `flyprior/`, `scripts/`, `results/summary/`, and `results/crosscheck/`.

## 16. Experiment grid and compute

Arm names are exact strings used in configs, run records, and tables.

| Principle | Arms × seeds | Runs | Epochs | Approx. GPU-h |
|---|---|---|---|---|
| A | A-fly, A-null, A-ff, A-free × 8 | 32 | 200 | 45 |
| B | B-fly, B-null, B-shuffle × 8 (+ 24 seg fine-tunes) | 24 | 100 (+20) | 40 |
| C | C-fly, C-dense-early, C-dense-late, C-null × 8 | 32 | 100 | 15 |
| Cross-check | Hoeller matrix | 1 | | 1 |
| Analysis | section 11 on every trained network | 88 | | ~10 (mostly B ERF) |

`scripts/run_grid.py --principle A --gpus 0,1` keeps a simple queue, one run per GPU, resumes from checkpoints, and writes `results/summary/grid_<principle>.json` with status per run. Launch order: A on 8 Nov, C on 9 Nov, B on 9 to 10 Nov (B last because it is slowest). Two 4090-class GPUs or one A100 fit the ~110 GPU-hours between 8 and 13 November. On one consumer GPU, set `train.epochs: 60` in `configs/B/*.yaml` before the freeze and record it.

## 17. Figures and tables (`flyprior/figures/`, `flyprior/report/`)

All figures are vector PDF from matplotlib, colorblind-safe palette in `style.py`, one function per figure, reading only run records and `fly_reference.py`.

1. `fig1_map.py`. Source-to-architecture map: one row per principle; left the fly statistic with its number, right the architectural element it fixes, below the control that keeps the budget and removes the structure. Drawn as a schematic from a small declarative table in the script.
2. `fig2_a.py`. Accuracy and CIFAR-100-C drop for A-fly, A-null, A-ff at matched FLOPs, 8 seeds with intervals; inset the trained FF/lateral/FB share of A-free beside 45/43/12.
3. `fig3_b.py`. Accuracy and mIoU for B-fly, B-null, B-shuffle; scatter of effective receptive-field area against unit count with the stage-index regression as the counter-example.
4. `fig4_c.py`. Clean and band-dropout accuracy for the four C arms; the effective-input-channel curve over depth for C-dense-early and C-fly with the fly's 4.1 → 3.2 marked.
5. `fig5_recovery.py`. Recovery table as a figure. Rows: the fly's five statistics (FF/lateral/FB share; feedback inhibitory fraction; RF-area correlation with unit count versus stage; effective input channels narrowing with depth; like-to-like). Columns: every trained arm. Cell: measured value with a mark when within tolerance (tolerances in `hypotheses.yaml` under `recovery:`).

Tables (`report/tables.py`): one per principle with params, FLOPs, clean metric, robustness metric, the principle's connectome metric beside the fly value, and the verdict column. `report/recovery.py` emits the figure-5 data as a table for the supplement.

## 18. Tests

`pytest` with markers `slow` and `gpu`. Fast tests run on CPU at tiny widths.

- `test_models.py`: every arm instantiates and runs a forward pass at tiny width on the right input shape; recurrent arms skip lateral/feedback at t = 1.
- `test_gates.py`: feedback mask is 31/69 and lateral mask 50/50 within one channel; divisive floor is non-negative; softplus keeps magnitudes non-negative.
- `test_principle_a.py`: parameter split within one point of target; disjoint slices are respected (gradient from FB input does not reach FF-slice channels of the source).
- `test_principle_b.py`: four groups per stage; unit counts follow the abundance rule; B-shuffle permutation is not identity; segmentation head outputs at input resolution.
- `test_principle_c.py`: G row sums ≤ 2; pure towers unreachable from the bottleneck in the weight graph; C-null's G ≠ C-fly's; stage-1 towers read only their bands.
- `test_budget.py`: matcher finds a known solution on a synthetic model and raises `MatchError` on an impossible one; FLOP count of a recurrent model equals 3×FF + 2×Lat + 2×FB blocks.
- `test_flow.py`: on a three-node chain the layers are 0, 1, 2; on a chain with a back edge the back edge is labelled feedback; calibration returns a `theta` that puts the first block at layer 1.
- `test_barcode.py`: barcodes on a hand-built two-group graph match a hand calculation; effective channel count of a uniform barcode over 5 groups is 5.
- `test_liketolike.py`: shuffled control has r near zero on a random graph.
- `test_heldout.py`: test loader refuses without the freeze lock; refuses without `final=True`; a second write to `test` raises.
- `test_prereg.py`: `hypotheses.lock` matches `hypotheses.yaml`.
- `test_frozen.py` (after 8 Nov): `check_frozen.py` passes on HEAD.
- `test_stats.py`: bootstrap CI covers a known difference; `mdd(0.4, 8)` ≈ 0.56; verdict rules on constructed cases.
- `test_crosscheck.py` (`slow`): the Hoeller cross-check passes.
- `test_smoke.py` (`slow`, `gpu`): one epoch of every arm on the real data.

## 19. Milestones, 2 to 19 November 2026

| Date | Deliverable | Done when |
|---|---|---|
| 2 Nov | Repo, environment, data for all three datasets, `hypotheses.lock`, EuroSAT band grouping | `uv sync` works; `download_data.py` completes; `test_prereg.py` passes; `groups.json` exists |
| 3 Nov | Metric pipeline coded against the Hoeller matrix | `results/crosscheck/PASS` |
| 4 Nov | Shared backbone, matcher, A arms runnable on CIFAR-100 | `check_match.py --principle A` passes; `test_smoke.py -k A` passes |
| 5 Nov | B arms runnable on Tiny-ImageNet; C arms on EuroSAT | `check_match.py` passes for B and C; smoke tests pass |
| 6 to 7 Nov | LR sweep on validation; smoke runs of every arm at one seed; gate-share sweep; profiler traces confirming unrolled FLOPs | `harness.lr.yaml` written; `results/summary/smoke.json`; traces in `results/summary/traces/` |
| 8 Nov | Design freeze; launch A grid (32 runs) | tag `design-freeze`; `frozen.lock`; grid running |
| 9 to 10 Nov | Launch C (32) and B (24); write Methods while they run | grids running |
| 11 Nov | A results, CIFAR-100-C evaluation, A3 on A-free | `A-*` run records have `test` and `connectome` |
| 12 Nov | C results, band dropout, C2 and C3; energy on final A and C models | `C-*` records complete; `energy.json` |
| 13 Nov | B results, segmentation fine-tune, ERF, B2 regression | `B-*` records complete |
| 14 Nov | Long-or-short gate; figure 5 drafted | `make_tables.py --gate` output in `docs/decisions.md`; `fig5.pdf` |
| 15 to 16 Nov | Full draft: introduction, results, figures 1 to 5, limitations | outside this repo |
| 17 Nov | Internal review by one colleague; fix the two largest objections | outside this repo |
| 18 Nov | Final figures, supplement, code archive, author-kit formatting | `make_figures.py`; `archive.py` |
| 19 Nov | Submit | outside this repo |

Risks the code should anticipate (from the proposal's risk table): the 69% inhibitory gate destabilizing training (section 8.7 and the divisive floor cover this); Tiny-ImageNet plus segmentation not fitting the window (the `epochs: 60` switch and running B last); EuroSAT band dropout being too easy (the two-group drop is already in section 12); the cross-check failing (fallback is to keep the metrics as descriptive statistics and drop the quantitative fly comparison, which `make_tables.py --no-fly-comparison` supports).

## 20. Open decisions

The proposal does not fix these. Each has a default here. Use the default, log the choice with a date in `docs/decisions.md`, and close every item before `scripts/freeze.py` runs on 8 November. After that they are frozen with everything else.

1. Harness values the proposal leaves open: weight decay 5e-4, batch size 128, LR grid {0.05, 0.1, 0.2}, 5-epoch warm-up, gradient clip 5.0 for all arms.
2. Feedback-source slice fraction `rho` = 0.25 of stages 2 and 3 (section 8.4).
3. A-null's "random placement" is implemented as a non-identity permutation of the (45, 43, 12) shares across kinds, with gate signs Bernoulli(0.5). An alternative is a Dirichlet draw of the split with a 5% floor per kind. Decide and record.
4. A-ff is matched on FLOPs only. A three-timestep recurrent net reuses parameters across steps, so a feedforward net matched on unrolled FLOPs has about 2.5× its parameters; matching both within 3% is not possible. The proposal says "widened to the same FLOPs". The table reports both numbers and the paper states the asymmetry.
5. Loss at the final timestep only, not averaged across timesteps.
6. The 69% inhibitory feedback channels split equally between subtractive and divisive; the divisive floor initializes at 0.5.
7. B-fly classification head concatenates the pooled output of all four groups after a final exchange. The alternative (pool the full-resolution group only) reads the proposal's "runs to the head" more literally but discards three groups.
8. Segmentation at 64×64 to keep the matched FLOPs honest; 3-class trimap mIoU; fine-tune LR = 0.1 × the dataset LR.
9. B-shuffle double matching may be infeasible for some permutations; the fallback is the next permutation for that seed, recorded in `realization`.
10. C-fly pure groups chosen by lowest out-of-group correlation; K = 5 stage-2 blocks; 4-channel bottleneck. The fly's surviving single-channel pathways (polarization, luminance, OFF) motivate the rule but do not pick the groups.
11. EuroSAT split 80/10/10 stratified with split seed 0.
12. Weight-graph conventions: parameter-free edges (residual, pooling, resampling, gate pass-through) weigh 1.0 before normalization; BatchNorm folded into incoming edges by |γ|/σ; activation functions ignored. Supplement reports the no-identity-edge variant.
13. Flow-model calibration target: the mean layer of the first post-stem block's channels equals 1.0.
14. ERF area is the smallest pixel set holding 95% of the gradient mass.
15. Hoeller matrix and published-layer file names and formats in reiserlab/visualpathways (and the connectome_interpreter toolkit if needed) to be confirmed on 2 November.
16. Validation split sizes: CIFAR-100 5,000; Tiny-ImageNet 10,000; Pet 10% of trainval; EuroSAT 10%.
17. The Methods text says "five realizations" for A-null and C-null, and the A1 row says "across 5 seeds", while the experimental design and the power calculation use 8 seeds with one realization per seed. The grid and `hypotheses.yaml` follow the design table: 8 seeds, one realization per seed.
18. Tiny-ImageNet official val is the test set; validation for the sweep is carved from train.
19. bf16 autocast on. Switch off for a principle if any smoke run shows NaN or a seed-SD above 1.0 point.
20. Ward clustering with k = 9 pathway classes.
21. The proposal's "81% excitatory feedforward" is reported as a measured statistic on trained networks but not imposed, since A-fly leaves feedforward signs free.

## Appendix A: hypotheses.yaml

```yaml
# Pre-registered on 2026-11-02 before any training run. Locked by hypotheses.lock.
version: 2
source: "Fly visual organization as inductive bias, revised proposal, 2026-11-01"
seeds: [0, 1, 2, 3, 4, 5, 6, 7]
alpha: 0.05
ci: {method: bootstrap_percentile, n: 10000, paired_by_seed: true}
mdd: {sd_assumed: 0.4, n: 8, power: 0.8}   # ~0.56 points; recomputed from observed SD

hypotheses:
  - id: A1
    principle: A
    kind: comparison
    metric: cifar100_top1
    arm: A-fly
    against: [A-null, A-ff]
    threshold: 0.5            # points, mean gain over A-null
    inconclusive_floor: 0.3
    support: ">= 0.5 pt mean gain over A-null, 95% CI excluding 0, 8 seeds"
    "null": "CI includes 0"
  - id: A2
    principle: A
    kind: comparison
    metric: cifar100c_sev3_drop   # smaller is better; sign flipped in verdict
    arm: A-fly
    against: [A-null, A-ff]
    threshold: 1.0
    inconclusive_floor: 0.5
    support: ">= 1.0 pt smaller drop, CI excluding 0"
    "null": "CI includes 0"
  - id: A3
    principle: A
    kind: measurement
    metric: trained_ff_lat_fb_share_and_fb_sign
    arm: A-free
    rule: within_10_points_of_fly_share_and_fb_more_inhibitory_than_lateral
    support: "trained share within ±10 points of 45/43/12 and feedback more inhibitory than lateral"
    "null": "share stays near initialization or drifts away"
  - id: B1
    principle: B
    kind: comparison
    metric: [tinyimagenet_top1, pet_miou]
    arm: B-fly
    against: [B-null, B-shuffle]
    threshold: {tinyimagenet_top1: 0.5, pet_miou: 1.0}
    inconclusive_floor: {tinyimagenet_top1: 0.3, pet_miou: 0.5}
    support: ">= 0.5 pt accuracy or >= 1.0 mIoU gain, CI excluding 0"
    "null": "CI includes 0"
  - id: B2
    principle: B
    kind: measurement
    metric: erf_area_correlations
    arm: [B-fly, B-shuffle]
    rule: abs_r_unit_count_exceeds_abs_r_stage
    support: "|r| with unit count exceeds |r| with stage index, as in the fly (-0.36 vs 0.30)"
    "null": "stage index dominates"
  - id: C1
    principle: C
    kind: comparison
    metric: [eurosat_top1, eurosat_top1_one_group_dropped]
    arm: C-fly
    against: [C-dense-early, C-dense-late, C-null]
    threshold: {eurosat_top1: 0.5, eurosat_top1_one_group_dropped: 2.0}
    inconclusive_floor: {eurosat_top1: 0.3, eurosat_top1_one_group_dropped: 1.0}
    support: ">= 0.5 pt clean gain or >= 2.0 pt gain under band dropout, CI excluding 0"
    "null": "CI includes 0"
  - id: C2
    principle: C
    kind: measurement
    metric: effective_input_channels_by_depth
    arm: C-dense-early
    rule: monotone_decrease_after_stem_across_seeds
    support: "monotone decrease after the stem across seeds (fly: 4.1 -> 3.2)"
    "null": "flat or increasing"
  - id: C3
    principle: C
    kind: measurement
    metric: like_to_like_r
    arm: C-dense-early
    against: [weight_shuffled_control]
    rule: positive_r_ci_excludes_zero_and_control
    support: "positive correlation, CI excluding 0"
    "null": "no correlation"

recovery:   # figure 5 tolerances, one per fly statistic
  ff_lat_fb_share: {tolerance_points: 10}
  fb_inhibitory_fraction: {tolerance: 0.15}
  rf_corr_sign_pattern: {rule: abs_r_unit_count_gt_abs_r_stage}
  eff_channels_narrowing: {rule: monotone_decrease_after_stem}
  like_to_like: {rule: positive_r_ci_excludes_zero}

reporting_rule: >
  Every row is reported whatever the outcome. If A1, B1 and C1 are null but A3, B2, C2 and C3
  replicate the fly's statistics, the paper is a positive AI-for-Neuro result. If the
  measurements also fail to match, the paper is submitted short, reporting that a
  budget-matched synthetic control explains the fly's organization at this scale.

amendments: []
```

## Appendix B: run record schema

`results/runs/<arm>-s<seed>.json`, written by `flyprior.util.record.RunRecord`:

```json
{
  "run_id": "A-fly-s0",
  "arm": "A-fly", "principle": "A", "dataset": "cifar100", "seed": 0,
  "git_sha": "...", "config_hash": "...", "frozen": true, "post_freeze": false,
  "realization": {"kind_permutation": null, "fb_mask_counts": {"add": 31, "sub": 34, "div": 35}, "gate_matrix": null},
  "budget": {"params": 1234567, "flops": 1.23e9, "kind_split": [0.45, 0.43, 0.12], "match": {"target": null, "delta_params": 0.0, "delta_flops": 0.0}},
  "train": {"lr": 0.1, "epochs": 200, "batch_size": 128, "wall_s": 5100, "device": "NVIDIA RTX 4090", "torch": "2.4.0", "val_top1": [..per epoch..], "nan_events": 0},
  "test": {"top1": 0.0, "cifar100c_sev3": {"mean_drop": 0.0, "per_corruption": {}}, "evaluated_at": "..."},
  "segmentation": {"pet_miou": null},
  "connectome": {
    "theta": 0.0, "theta_sensitivity": {"half": {}, "double": {}},
    "share": {"ff": 0.0, "lat": 0.0, "fb": 0.0},
    "inhibitory_fraction": {"ff": 0.0, "lat": 0.0, "fb": 0.0},
    "eff_channels_by_block": [], "pathway_classes": {"k": 9, "sizes": []},
    "like_to_like": {"r": 0.0, "ci": [0.0, 0.0], "control_p975": 0.0},
    "erf": {"cells": [{"stage": 1, "group": 0, "units": 0, "area": 0.0}], "r_unit_count": 0.0, "r_stage": 0.0}
  },
  "energy": null,
  "timestamps": {"started": "...", "finished": "...", "analyzed": "..."}
}
```

`test` is write-once. `connectome` and `energy` may be rewritten by re-analysis; each rewrite appends to `timestamps.analysis_history`.

## Appendix C: fly reference values and where they are used

| Fly statistic (Hoeller et al. 2026) | Value | Used by |
|---|---|---|
| Feedforward / lateral / feedback synapse share | 45 / 43 / 12 % | A-fly split; A3; cross-check; figure 2 inset; figure 5 |
| Feedforward excitatory | 81 % | reported, not imposed (item 21) |
| Feedback inhibitory | 69 % | A-fly gate; A3; figure 5 |
| Processing layers in the optic lobe | 3 | backbone depth |
| RF size vs hierarchical layer | r = 0.30 | B2; figure 3; figure 5 |
| RF size vs neuron count per type | r = −0.36 | B2; figure 3; figure 5 |
| RF spread per pathway class | > 10× | B-fly group design |
| Effective input channels, optic lobe → central brain | 4.1 → 3.2 of 8 | C2; figure 4; figure 5 |
| Input channels | 8 | analogue: 5 EuroSAT groups |
| Pathway classes | 9 | Ward k |
| T4 saturation | 10 % of input | calibration reference |
| Validation of their model | ON/OFF 45/54 types; RF r = 0.96 | paper text only |
