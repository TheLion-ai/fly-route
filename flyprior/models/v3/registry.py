"""Model registry and arm definitions for FlyPrior v3 (SPEC_v3.md Section 2 & 4.1)."""

from __future__ import annotations

from torch import nn

from flyprior.models.v3.principle_a import FlyLatticeA
from flyprior.models.v3.principle_b import GradualMultiResB, SegModelV3
from flyprior.models.v3.principle_c import DenseEarlyV3, DenseLateV3, SwitchboardC
from flyprior.util.seed import structure_rng

# 13-band EuroSAT (torchgeo order) and 12-band BigEarthNet (S2A/L2A without B10)
EUROSAT_BANDS = {
    "visible": [1, 2, 3],
    "red_edge": [4, 5, 6],
    "nir": [7, 12],
    "swir": [10, 11],
    "coastal_atmos": [0, 8, 9],
}

# Sentinel-2 12-band L2A order: B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12
BIGEARTHNET_BANDS = {
    "visible": [1, 2, 3],
    "red_edge": [4, 5, 6],
    "nir": [7, 8],
    "swir": [10, 11],
    "coastal_atmos": [0, 9],
}

V3_ARMS = {
    "A": ["A-fly", "A-ff-flops", "A-ff-params", "A-stateless-mod", "A-null-sign", "A-free"],
    "B": ["B-fly", "B-pyramid", "B-uniform", "B-anti-fly"],
    "C": ["C-fly", "C-dense-early", "C-dense-late", "C-null"],
}


def build_v3_model(
    arm: str,
    *,
    in_ch: int = 3,
    num_classes: int = 100,
    seed: int = 0,
    bands: dict[str, list[int]] | None = None,
    segmentation: bool = False,
    regime: str | None = None,
    **overrides,
) -> nn.Module:
    gen = structure_rng(seed)

    # Principle A arms (balanced [w, 2w, 4w, 4w] widths; A-ff-flops matches A1 or 4-fr A2 FLOPs)
    if arm == "A-fly":
        kw = dict(base_width=48, timesteps=4, gates="fly", recurrent=True, stateless=False)
        kw.update(overrides)
        return FlyLatticeA(in_ch=in_ch, num_classes=num_classes, gen=gen, **kw)
    if arm == "A-ff-flops":
        default_w = 48 if regime == "A2" else 81
        kw = dict(base_width=default_w, timesteps=1, gates="none", recurrent=False)
        kw.update(overrides)
        return FlyLatticeA(in_ch=in_ch, num_classes=num_classes, gen=gen, **kw)
    if arm == "A-ff-params":
        kw = dict(base_width=49, timesteps=1, gates="none", recurrent=False)
        kw.update(overrides)
        return FlyLatticeA(in_ch=in_ch, num_classes=num_classes, gen=gen, **kw)
    if arm == "A-stateless-mod":
        kw = dict(base_width=48, timesteps=4, gates="fly", recurrent=True, stateless=True)
        kw.update(overrides)
        return FlyLatticeA(in_ch=in_ch, num_classes=num_classes, gen=gen, **kw)
    if arm == "A-null-sign":
        kw = dict(
            base_width=48,
            timesteps=4,
            gates="fly",
            recurrent=True,
            fb_inhibitory=0.31,
            lat_fb_ratio=(43, 12),
        )
        kw.update(overrides)
        return FlyLatticeA(in_ch=in_ch, num_classes=num_classes, gen=gen, **kw)
    if arm == "A-free":
        kw = dict(base_width=48, timesteps=4, gates="free", recurrent=True)
        kw.update(overrides)
        return FlyLatticeA(in_ch=in_ch, num_classes=num_classes, gen=gen, **kw)

    # Principle B arms
    b_map = {
        "B-fly": dict(variant="fly", base_width=12, blocks_per_stage=1),
        "B-pyramid": dict(
            variant="pyramid", base_width=16, blocks_per_stage=1, group_blocks=[2, 4, 3, 2]
        ),
        "B-uniform": dict(
            variant="uniform", base_width=20, blocks_per_stage=1, group_blocks=[1, 1, 1, 1]
        ),
        "B-anti-fly": dict(
            variant="anti_fly", base_width=2, blocks_per_stage=1, group_blocks=[2, 2, 3, 4]
        ),
    }
    if arm in b_map:
        kw = {**b_map[arm], **overrides}
        backbone = GradualMultiResB(in_ch=in_ch, num_classes=num_classes, gen=gen, **kw)
        return SegModelV3(backbone, num_classes) if segmentation else backbone

    # Principle C arms
    if bands is None:
        bands = EUROSAT_BANDS if in_ch == 13 else BIGEARTHNET_BANDS
    if arm == "C-fly":
        kw = dict(base_width=20, blocks_per_stage=1, random_roles=False)
        kw.update(overrides)
        return SwitchboardC(in_ch=in_ch, num_classes=num_classes, gen=gen, bands=bands, **kw)
    if arm == "C-null":
        kw = dict(base_width=20, blocks_per_stage=1, random_roles=True)
        kw.update(overrides)
        return SwitchboardC(in_ch=in_ch, num_classes=num_classes, gen=gen, bands=bands, **kw)
    if arm == "C-dense-early":
        kw = dict(base_width=38, stage_blocks=[1, 2, 3])
        kw.update(overrides)
        return DenseEarlyV3(in_ch=in_ch, num_classes=num_classes, gen=gen, **kw)
    if arm == "C-dense-late":
        kw = dict(base_width=22, stage_blocks=[1, 1, 2])
        kw.update(overrides)
        return DenseLateV3(in_ch=in_ch, num_classes=num_classes, gen=gen, bands=bands, **kw)

    raise KeyError(f"Unknown v3 arm: {arm}")
