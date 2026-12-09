"""Theoretical GPU cost model (spec 32). Derived from the algorithm definition; NOT measured shader time."""
from __future__ import annotations

import math

# per LR pixel (= one 2x2 output block)
def _features(variant: str, hash_mode: str, window: int):
    """Per LR pixel: (evaluation counts, hr_luma_needed, tensor support text). HR-domain features need the dense bilinear
    HR luma and its gradient field (4 HR positions per LR pixel) even when only one tensor is consumed (V4-A)."""
    if variant in ("V0", "V1", "V2"):
        return dict(gradient=4, tensor=4, eigen=4, hashq=4), True, f"HR {window}x{window} Gaussian window"
    if variant == "V4":
        one = hash_mode == "anchor"
        return (dict(gradient=4, tensor=1 if one else 4, eigen=1, hashq=1), True,
                f"HR {window}x{window} Gaussian window ({'anchor phase 0' if one else 'pooled over 4 HR tensors'})")
    if variant == "V3":
        return dict(gradient=1, tensor=1, eigen=1, hashq=1), False, f"LR {window}x{window} Gaussian window"
    if variant == "V5":
        return (dict(gradient=1, tensor=1, eigen=4, hashq=4), False,
                f"LR {window}x{window} window + 2x2 bilinear tensor interpolation")
    raise ValueError(variant)


def cost_row(variant: str, filter_size: int, window: int, hash_count: int = 216, hash_mode: str = "auto",
             filter_domain: str | None = None) -> dict:
    taps = filter_size ** 2
    dom = filter_domain or ("hr" if variant == "V0" else "lr")
    g, hr_luma, tensor_support = _features(variant, hash_mode, window)
    feat_radius = window // 2 + 1                                   # gradient radius 1 + window radius
    if variant == "V5":
        feat_halo = window // 2 + 2                                  # + 1 LR pixel of tensor interpolation
    elif variant == "V3":
        feat_halo = feat_radius
    else:                                                            # HR features on the bilinear luma: LR support
        feat_halo = math.ceil((feat_radius + 1) / 2)                 # of an HR radius (+ bilinear footprint)
    filt_halo = math.ceil((filter_size // 2 + 1) / 2) if variant == "V0" else filter_size // 2   # HR radius -> exact LR support
    halo = max(filt_halo, feat_halo)
    taps_macs = taps * 4                                             # per LR pixel (4 outputs)
    per_phase = variant in ("V0", "V1", "V2", "V5")
    filters = hash_count * 4
    gx = gy = 8
    tile = (gx + 2 * halo) * (gy + 2 * halo)
    return dict(variant=variant, filter_domain=dom, filter_size=filter_size, taps=taps,
                hash_count=hash_count, phase_specific_filters=filters, hash_granularity="per-phase" if per_phase else "shared",
                gradient_evals_per_lr_pixel=g["gradient"], structure_tensor_evals_per_lr_pixel=g["tensor"],
                eigen_evals_per_lr_pixel=g["eigen"], hash_quantizations_per_lr_pixel=g["hashq"],
                structure_tensor_support=tensor_support, filter_macs_per_lr_pixel=taps_macs,
                filter_macs_per_hr_pixel=taps_macs / 4, required_lr_halo=halo,
                unique_lr_samples_per_output_block=taps,
                coefficient_bytes_per_block_fp32=4 * taps * 4,      # 4 phase filters x taps x 4 B (V0: 4 HR filters of its taps)
                coefficient_table_kib_fp32=filters * taps * 4 / 1024,
                coefficient_table_kib_fp16=filters * taps * 2 / 1024,
                hr_luma_intermediate_required=hr_luma, tile_8x8_samples_per_lr_pixel=tile / (gx * gy),
                one_thread_per_lr_pixel=("good: 1 hash, 1 patch, 4 outputs per thread" if not hr_luma and not per_phase else
                                         "workable: 4 hashes per thread" if not hr_luma else
                                         "poor: needs the bilinear HR luma and per-HR-pixel features (4 x work per thread)"),
                label="THEORETICAL (derived from the algorithm, not measured)")


def tile_loading(halo: int, gx: int = 8, gy: int = 8) -> dict:
    tw, th = gx + 2 * halo, gy + 2 * halo
    return dict(halo=halo, tile=f"{tw}x{th}", tile_samples=tw * th, samples_per_lr_pixel=tw * th / (gx * gy))
