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

SPEC section 5.1 places B8A after B08; TorchGeo's loader lists B8A last. These give different tensor indices for nir, swir and coastal_atmos. `scripts/group_eurosat_bands.py` decides from the data: the 60 m bands (B01, B09, B10) are the three smoothest, and their positions differ between the two orders. It stops if neither order fits. Result to be recorded here after the script runs on the downloaded data.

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
