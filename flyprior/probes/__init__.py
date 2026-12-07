"""In silico neurophysiology & causal XAI probes for FlyPrior v3 (SPEC_v3.md Section 5)."""

from flyprior.probes.neurophys import (
    cross_seed_umap,
    effective_rank,
    erf_radius,
    measure_dsi_osi,
    measure_fri_c50,
    measure_r_traces,
    measure_size_tuning,
    measure_spectral_probes,
    run_all_probes,
    signed_erf_2d,
)
from flyprior.probes.stimuli import (
    bar_stimuli,
    canonical_panel,
    compute_fri_and_c50,
    flash_and_contrast_stimuli,
    mazurek_indices,
    size_tuning_disks,
)

__all__ = [
    "bar_stimuli",
    "canonical_panel",
    "compute_fri_and_c50",
    "cross_seed_umap",
    "effective_rank",
    "erf_radius",
    "flash_and_contrast_stimuli",
    "mazurek_indices",
    "measure_dsi_osi",
    "measure_fri_c50",
    "measure_r_traces",
    "measure_size_tuning",
    "measure_spectral_probes",
    "run_all_probes",
    "signed_erf_2d",
    "size_tuning_disks",
]
