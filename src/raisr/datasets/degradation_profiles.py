"""Named degradation profiles (spec 9). Bicubic-AA is the primary controlled profile and is EXACTLY the Phase 0 operator
(`raisr.degradation.downsample`: Pillow float-mode antialiased bicubic, half-pixel centres, clamp boundary)."""
from __future__ import annotations

from ..config import DegradationConfig

PROFILES = {
    "bicubic_aa": dict(config=DegradationConfig("bicubic", True, 0.0),
                       note="Pillow BICUBIC (a=-0.5) with support scaling (antialias), float32 mode, no 8-bit quantisation"),
    "bilinear_aa": dict(config=DegradationConfig("bilinear", True, 0.0), note="Pillow BILINEAR with support scaling"),
    "area": dict(config=DegradationConfig("area", True, 0.0), note="exact box average over scale x scale blocks"),
    "gaussian": dict(config=DegradationConfig("bicubic", False, 1.0),
                     note="Gaussian prefilter sigma=1.0 (scipy, mode=nearest) then point-sampled bicubic (no antialias)"),
}
EXPLICIT = ("explicit_pair", "rendered_pair")      # LR images are supplied, not derived


def profile_config(name: str) -> DegradationConfig:
    if name not in PROFILES:
        raise KeyError(f"degradation profile {name!r} is not a derived profile (known: {sorted(PROFILES)})")
    return PROFILES[name]["config"]


def profile_metadata(name: str, scale: int) -> dict:
    if name in EXPLICIT:
        return dict(profile=name, operator="user-provided LR images", scale=scale)
    c = profile_config(name)
    return dict(profile=name, operator=c.method, antialias=c.antialias, prefilter_sigma=c.prefilter_sigma, scale=scale,
                coordinate_convention="half_pixel", boundary="clamp/nearest", precision_in="float32",
                precision_out="float32", random_parameters=None, note=PROFILES[name]["note"],
                implementation="raisr.degradation.downsample")
