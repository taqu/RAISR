"""Generate golden numerical reference data with the SCALAR implementation only.

    uv run python tools/make_golden.py --output tests/fixtures/golden --force

Golden data is NEVER regenerated automatically; updating it is a deliberate act
(document the reason in docs/phase0_report.md). Refuses to overwrite without --force.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from raisr.color import rgb_to_ycbcr, ycbcr_to_rgb
from raisr.config import RaisrConfig
from raisr.model import MODEL_FORMAT_VERSION
from raisr.synthetic import random_scene
from reference import scalar as S

LR_H, LR_W, SEED = 10, 12, 20240601


def golden_weights(cfg: RaisrConfig) -> np.ndarray:
    f = cfg.features
    shape = (f.angle_bins, f.strength_bins, f.coherence_bins, cfg.pixel_types, cfg.filter_size, cfg.filter_size)
    rng = np.random.default_rng(SEED)
    w = 0.01 * rng.standard_normal(shape)
    w[..., cfg.radius, cfg.radius] += 1.0
    return w


def golden_input() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    hr = random_scene(LR_H * 2, LR_W * 2, rng)
    lr = hr.reshape(LR_H, 2, LR_W, 2, 3).mean(axis=(1, 3))
    lr = lr + 0.03 * rng.standard_normal(lr.shape)  # extra structure so all bins are exercised
    return np.clip(lr, 0, 1).astype(np.float32)


def compute(cfg: RaisrConfig, lr: np.ndarray, weights: np.ndarray) -> dict:
    """Full scalar pipeline (hamming blend, no back projection)."""
    ycc = rgb_to_ycbcr(lr)
    init = S.upscale_bilinear(ycc[..., 0], cfg.scale)
    ft = S.features_scalar(init, cfg.features)
    fid = S.filter_ids_scalar(ft, cfg)
    wf = weights.reshape(-1, cfg.filter_size ** 2)
    raw = S.apply_filters_scalar(init, fid, wf, cfg.filter_size)
    cw = S.hamming_weight_scalar(init, raw, cfg.blend.census_threshold, cfg.blend.hamming_max)
    final = init + cw * (raw - init)
    chroma = np.stack([S.upscale_bilinear(ycc[..., c], cfg.scale) for c in (1, 2)], axis=-1)
    rgb = np.clip(ycbcr_to_rgb(np.concatenate([final[..., None], chroma], axis=-1)), 0, 1)
    f = cfg.features
    hid = fid // cfg.pixel_types
    return dict(
        input_lr=lr, initial_hr=init, gradient_x=ft["gx"], gradient_y=ft["gy"],
        structure_tensor=np.stack([ft["A"], ft["B"], ft["C"]], axis=-1),
        eigenvalues=np.stack([ft["lambda1"], ft["lambda2"]], axis=-1),
        angle=ft["angle"], strength=ft["strength"], coherence=ft["coherence"],
        feature_hash=hid.astype(np.int32), pixel_type=(fid % cfg.pixel_types).astype(np.int32),
        filter_id=fid.astype(np.int32), weights=weights, filtered_luma=raw,
        census_weights=cw, output_rgb=rgb.astype(np.float32))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("tests/fixtures/golden"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if (a.output / "metadata.json").exists() and not a.force:
        print("golden data exists; pass --force to deliberately overwrite", file=sys.stderr)
        return 2
    cfg = RaisrConfig().validate()
    data = compute(cfg, golden_input(), golden_weights(cfg))
    a.output.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for k, v in data.items():
        np.save(a.output / f"{k}.npy", v)
        arrays[k] = dict(shape=list(v.shape), dtype=v.dtype.str)
    meta = dict(
        description="Golden reference produced by reference/scalar.py (pure Python loops)",
        generator="tools/make_golden.py", seed=SEED, model_format_version=MODEL_FORMAT_VERSION,
        lr_size=[LR_W, LR_H], hr_size=[LR_W * 2, LR_H * 2], byte_order="little-endian ('<' dtype strings)",
        arrays=arrays, blend_mode="hamming", back_projection_iterations=0,
        coordinate_conventions=dict(origin="upper-left", indexing="[y, x]",
                                    interpolation="lr = (hr + 0.5)/scale - 0.5, clamp-to-edge",
                                    pixel_type="(y % 2) * 2 + (x % 2) on absolute HR coords"),
        filter_layout=dict(weights="[angle, strength, coherence, pixel_type, tap_y, tap_x]",
                           hash="(angle*S + strength)*C + coherence",
                           filter_id="hash * pixel_types + pixel_type",
                           flat_weights="weights.reshape(-1, filter_size**2)[filter_id]",
                           tap_order="row-major, center at (radius, radius)"),
        tolerances=dict(indices="exact", fp64_intermediates="atol=1e-10 rtol=1e-8",
                        fp32_output="atol=1e-5 rtol=1e-5"),
        config=cfg.to_dict())
    with open(a.output / "metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"wrote golden data to {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
