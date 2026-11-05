"""Fly reference values (Hoeller et al. 2026). The only place these numbers live.

See SPEC.md section 11 and appendix C for where each value is used.
"""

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
