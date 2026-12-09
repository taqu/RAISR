"""Generate V3 golden reference data with the SCALAR polyphase reference only.

    uv run python tools/make_polyphase_golden.py --force

Never regenerated automatically; refuses to overwrite without --force. Any update must be documented.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from raisr.color import rgb_to_ycbcr, ycbcr_to_rgb
from raisr.polyphase.config import load_polyphase_config
from raisr.polyphase.filter_conversion import bilinear_phase_filters
from raisr.synthetic import random_scene
from reference import polyphase_scalar as PS

ROOT = Path(__file__).resolve().parents[1]
SEED, LR_H, LR_W = 20241201, 9, 11
STRENGTH_T, COHERENCE_T = [1.0e-3, 1.0e-2], [0.65, 0.92]


def golden_config():
    cfg = load_polyphase_config(ROOT / "configs" / "polyphase_lr_hash_x2.toml", need_thresholds=False)
    return cfg.with_thresholds(STRENGTH_T, COHERENCE_T)


def golden_weights(cfg):
    rng = np.random.default_rng(SEED)
    return bilinear_phase_filters(cfg.filter_size)[None] + 0.03 * rng.standard_normal((cfg.hash_count, cfg.taps, 4))


def golden_input():
    rng = np.random.default_rng(SEED)
    hr = random_scene(LR_H * 2, LR_W * 2, rng)
    lr = hr.reshape(LR_H, 2, LR_W, 2, 3).mean(axis=(1, 3)) + 0.02 * rng.standard_normal((LR_H, LR_W, 3))
    return np.clip(lr, 0, 1).astype(np.float32)


def run_luma(lr_y, cfg, weights):
    fcfg = cfg.feature_config()
    f = PS.lr_features_scalar(lr_y, fcfg)
    phases = PS.polyphase_phases_scalar(lr_y, f["hash"], weights, cfg.filter_size)
    return f, phases, PS.interleave_scalar(phases)


def boundary_cases(cfg):
    n = 11
    y, x = np.mgrid[0:n, 0:n].astype(float)
    s = np.sqrt(STRENGTH_T[0])
    ramp = lambda slope: np.tile(np.arange(n) * slope, (n, 1))
    rng = np.random.default_rng(SEED + 1)
    return {
        "constant": np.full((n, n), 0.4),
        "horizontal_edge": (y >= 5).astype(float) * 0.6 + 0.2,
        "vertical_edge": (x >= 5).astype(float) * 0.6 + 0.2,
        "diagonal_edge": ((x + y) >= 10).astype(float) * 0.6 + 0.2,
        "random": rng.random((n, n)),
        "nearly_isotropic": np.exp(-((x - 5) ** 2 + (y - 5) ** 2) / 4.0),
        "threshold_strength_below": ramp(s * (1 - 1e-6)),
        "threshold_strength_above": ramp(s * (1 + 1e-6)),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT / "tests" / "fixtures" / "polyphase_golden")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if (a.output / "metadata.json").exists() and not a.force:
        print("golden data exists; pass --force to deliberately overwrite", file=sys.stderr)
        return 2
    cfg = golden_config()
    W = golden_weights(cfg)
    lr_rgb = golden_input()
    ycc = rgb_to_ycbcr(lr_rgb)
    lr_y = ycc[..., 0]
    f, phases, hr_luma = run_luma(lr_y, cfg, W)
    pcb, pcr = PS.phase_bilinear_scalar(ycc[..., 1]), PS.phase_bilinear_scalar(ycc[..., 2])
    rgb = np.zeros((2 * LR_H, 2 * LR_W, 3))
    for y in range(LR_H):
        for x in range(LR_W):
            for p in range(4):
                rgb[2 * y + (p >> 1), 2 * x + (p & 1)] = np.clip(
                    ycbcr_to_rgb(np.array([phases[y, x, p], pcb[y, x, p], pcr[y, x, p]])), 0, 1)
    coords = np.array([(0, 0), (0, LR_W - 1), (LR_H - 1, 0), (LR_H - 1, LR_W - 1), (0, 5), (4, 0), (4, 5), (8, 5)])
    patches = np.stack([PS.extract_patch_scalar(lr_y, int(y), int(x), cfg.filter_size) for y, x in coords])
    arrays = dict(
        input_lr_rgb=lr_rgb, input_lr_luma=lr_y, gradient_x=f["gx"], gradient_y=f["gy"],
        structure_tensor=np.stack([f["A"], f["B"], f["C"]], -1), eigenvalues=np.stack([f["lambda1"], f["lambda2"]], -1),
        angle=f["angle"], strength=f["strength"], coherence=f["coherence"],
        angle_bin=f["bins"][..., 0].astype(np.int32), strength_bin=f["bins"][..., 1].astype(np.int32),
        coherence_bin=f["bins"][..., 2].astype(np.int32), hash=f["hash"].astype(np.int32),
        selected_patch_coords=coords.astype(np.int32), selected_patches=patches,
        weights_fp64=W, weights_fp32=W.astype(np.float32), output_phases=phases, output_hr_luma=hr_luma,
        output_hr_rgb=rgb.astype(np.float32))
    a.output.mkdir(parents=True, exist_ok=True)
    spec = {}
    for k, v in arrays.items():
        np.save(a.output / f"{k}.npy", v)
        spec[k] = dict(shape=list(v.shape), dtype=v.dtype.str)
    cases = {}
    bdir = a.output / "boundary_cases"
    for name, img in boundary_cases(cfg).items():
        cf, cph, chr_ = run_luma(img, cfg, W)
        d = bdir / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "input_lr_luma.npy", img)
        np.save(d / "hash.npy", cf["hash"].astype(np.int32))
        np.save(d / "strength.npy", cf["strength"])
        np.save(d / "output_phases.npy", cph)
        cases[name] = dict(shape=list(img.shape), center_hash=int(cf["hash"][5, 5]),
                           boundary_sensitive=name.startswith("threshold") or name == "nearly_isotropic",
                           note="strength within 1e-6 relative of strength_thresholds[0]" if name.startswith("threshold")
                           else ("A==C, B==0 at the center: coherence 0, angle degenerate" if name == "nearly_isotropic" else ""))
    meta = dict(
        description="V3 (shared LR hash) golden data from reference/polyphase_scalar.py (pure Python loops)",
        generator="tools/make_polyphase_golden.py", seed=SEED, lr_size=[LR_W, LR_H], hr_size=[2 * LR_W, 2 * LR_H],
        byte_order="little-endian ('<' dtype strings)", arrays=spec, boundary_cases=cases,
        phase_tensor="output_phases[y][x][phase]; hr[2y + (phase>>1), 2x + (phase&1)] = output_phases[y,x,phase]",
        coordinate_conventions=dict(origin="upper-left", indexing="[y, x]", sample="lr = (hr + 0.5)/2 - 0.5",
                                    boundary="clamp-to-edge", phase="phase = phase_y*2 + phase_x"),
        coefficient_layout=dict(weights="weights[hash][tap][phase]", flat_index="((hash*taps + tap)*4 + phase)",
                                tap_order="row-major tap_y*filter_size + tap_x, center (r, r)",
                                hash="(angle*S + strength)*C + coherence"),
        selected_patches="selected_patches[i] is the clamp-padded 5x5 patch (row-major) centered on selected_patch_coords[i] = (y, x)",
        thresholds=dict(strength=STRENGTH_T, coherence=COHERENCE_T),
        tolerances=dict(coordinate_mapping="exact", phase_indexing="exact", hash="exact for unambiguous cases",
                        coefficient_ordering="exact", fp64_scalar_vs_vectorized="atol=1e-10 rtol=1e-8",
                        fp32_runtime="atol=1e-5 rtol=1e-5"),
        config=cfg.to_dict())
    with open(a.output / "metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"wrote golden data to {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
