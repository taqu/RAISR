"""Wrap a raisr-polyphase-export-1 runtime model directory as a polyphase .npz file.

Allows frozen Phase 5 models (stored only in runtime format) to be loaded
by `raisr compare-models` and other tools that use load_polyphase_model.

Usage:
    uv run python tools/wrap_runtime_as_polyphase.py \\
        --model outputs/phase5/runtime_models/J0 \\
        --output outputs/phase5/polyphase_npz/j0.npz

Or batch:
    uv run python tools/wrap_runtime_as_polyphase.py --all-phase5
    uv run python tools/wrap_runtime_as_polyphase.py --all-phase10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raisr.polyphase.model import (
    POLY_FORMAT_VERSION, POLY_ALGORITHM, COEFFICIENT_LAYOUT,
    PolyphaseModel, save_polyphase_model,
)
from raisr.polyphase.config import polyphase_config_from_dict


def wrap_runtime_model(model_dir: str | Path, output_npz: str | Path) -> None:
    """Convert a runtime export directory to a polyphase .npz file."""
    model_dir = Path(model_dir)
    output_npz = Path(output_npz)

    meta_path = model_dir / "metadata.json"
    weights_path = model_dir / "weights_fp32.bin"

    if not meta_path.is_file():
        raise FileNotFoundError(f"metadata.json not found in {model_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"weights_fp32.bin not found in {model_dir}")

    m = json.loads(meta_path.read_text(encoding="utf-8"))
    if m.get("format") != "raisr-polyphase-export-1":
        raise ValueError(f"unsupported format: {m.get('format')!r}")

    ws = m["weights_shape"]  # [hash_count, taps, 4]
    weights_fp32 = np.frombuffer(weights_path.read_bytes(), dtype=np.float32).reshape(ws)
    weights = weights_fp32.astype(np.float64)

    f = m["features"]
    fs = int(m["filter_size"])
    tap_count = ws[1]  # may be < fs*fs for sparse models

    # Build polyphase-format metadata
    poly_meta = {
        "model_format_version": POLY_FORMAT_VERSION,
        "algorithm": POLY_ALGORITHM,
        "filter_domain": "lr",
        "feature_domain": f["domain"],
        "hash_granularity": "lr_pixel",
        "filter_generation_method": "direct_training",
        "variant": m.get("variant", "V3"),
        "hash_mode": f.get("hash_mode", "auto"),
        "upscale_factor": int(m.get("scale", 2)),
        "filter_size": fs,
        "filter_radius": fs // 2,
        "filter_tap_count": tap_count,
        "phase_count": 4,
        "phase_layout": "row_major_2x2",
        "phase_mapping": "phase = phase_y*2 + phase_x; HR(2x+px, 2y+py)",
        "coefficient_layout": COEFFICIENT_LAYOUT,
        "coefficient_index": "((hash*tap_count + tap)*4 + phase); tap = tap_y*filter_size + tap_x; "
                             "hash = (angle*S + strength)*C + coherence",
        "coefficient_precision": "float64",
        "gradient_operator": f["gradient_operator"],
        "gradient_window": f["gradient_window"],
        "gradient_sigma": f["gaussian_sigma"],
        "angle_bins": f["angle_bins"],
        "strength_bins": f["strength_bins"],
        "coherence_bins": f["coherence_bins"],
        "strength_thresholds": f["strength_thresholds"],
        "coherence_thresholds": f["coherence_thresholds"],
        "threshold_mode": "fixed",
        "flat_epsilon": f["flat_epsilon"],
        "tensor_snap_rel": f["tensor_snap_rel"],
        "interpolation": "bilinear",
        "chroma_interpolation": "bilinear",
        "coordinate_convention": m.get("coordinate_convention", "half_pixel: lr = (hr + 0.5)/2 - 0.5"),
        "boundary_handling": "clamp_to_edge",
        "color_space": "ycbcr_bt601_full",
        "hash_mode": f.get("hash_mode", "auto"),
        "required_lr_halo": m.get("required_lr_halo", max(fs // 2, 2)),
        "model_fingerprint": m.get("model_fingerprint"),
        "training_dataset_fingerprint": m.get("training_dataset_fingerprint", "unknown"),
        "training_sample_count": m.get("training_sample_count", 0),
        "source_runtime_model": str(model_dir),
        "source_format": "raisr-polyphase-export-1",
        "solver_configuration": {
            "mode": "reference", "regularization": 0.0, "min_samples": 250,
            "rank_rtol": 1e-12, "dc": False, "first_moment": False,
            "prior_strength": 0.0, "max_cond": 0.0, "min_rank_fraction": 0.0,
        },
        "sampling": {"mode": "auto", "weighting": "uniform", "margin": max(fs // 2, 2)},
        "blend": {"census_threshold": 0.0, "lcc_saturation": 3, "hamming_max": 4},
        "gaussian_window": f["gradient_window"],
        "tap_order": "row_major tap_y*filter_size + tap_x",
        "color_conversion": "BT.601 full-range YCbCr; chroma: phase-specific bilinear",
        "intensity_normalization": "float [0,1], gamma-encoded RGB",
    }

    if tap_count < fs * fs:
        # Sparse kernel
        if "tap_offsets_x" in m:
            poly_meta["tap_offsets_x"] = m["tap_offsets_x"]
            poly_meta["tap_offsets_y"] = m["tap_offsets_y"]
            # inference.py dispatches to filter_polyphase_sparse only when sparse_offsets is present
            poly_meta["sparse_offsets"] = [[x, y] for x, y in zip(m["tap_offsets_x"], m["tap_offsets_y"])]
        if "kernel_support" in m:
            poly_meta["kernel_support"] = m["kernel_support"]

    # Build embedded PolyphaseConfig (required by validate())
    config_dict = {
        "algorithm": "raisr_polyphase",
        "interpolation": "bilinear",
        "chroma_interpolation": "bilinear",
        "color_space": "ycbcr_bt601_full",
        "boundary": "clamp",
        "coordinate_convention": "half_pixel",
        "upscale": {"factor": int(m.get("scale", 2))},
        "filter": {"size": fs, "domain": "lr"},
        "features": {
            "domain": f["domain"],
            "gradient_operator": f["gradient_operator"],
            "gradient_window": int(f["gradient_window"]),
            "gaussian_sigma": float(f["gaussian_sigma"]),
            "angle_bins": int(f["angle_bins"]),
            "strength_bins": int(f["strength_bins"]),
            "coherence_bins": int(f["coherence_bins"]),
            "strength_thresholds": list(f["strength_thresholds"]),
            "coherence_thresholds": list(f["coherence_thresholds"]),
            "threshold_mode": "fixed",
            "flat_epsilon": float(f["flat_epsilon"]),
            "tensor_snap_rel": float(f["tensor_snap_rel"]),
            "hash_mode": f.get("hash_mode", "auto"),
        },
        "solver": {
            "mode": "reference", "regularization": 0.0, "min_samples": 1000,
            "rank_rtol": 1e-12, "dc": False, "first_moment": False,
            "prior_strength": 0.0, "max_cond": 0.0, "min_rank_fraction": 0.0,
        },
        "sampling": {"mode": "all_valid", "weighting": "none", "margin": 0},
        "blend": {"census_threshold": 0.0, "lcc_saturation": 3, "hamming_max": 4},
        "back_projection": {"iterations": 0, "beta": 1.0},
    }
    cfg = polyphase_config_from_dict(config_dict)
    poly_meta["config"] = cfg.to_dict()

    # For save_polyphase_model, we need a minimal stats array
    hash_count = ws[0]
    stats = {"fallback": np.zeros(hash_count, dtype=np.int32)}
    model = PolyphaseModel(weights, poly_meta, stats)
    model.validate()
    save_polyphase_model(model, output_npz)
    print(f"  {model_dir.name} -> {output_npz}  ({ws})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="Single runtime model directory")
    ap.add_argument("--output", default=None, help="Output .npz path (required with --model)")
    ap.add_argument("--all-phase5", action="store_true", help="Wrap all Phase 5 frozen models")
    ap.add_argument("--all-phase10", action="store_true", help="Wrap all Phase 10 R1 models")
    ap.add_argument("--phase5-root", default="outputs/phase5/runtime_models")
    ap.add_argument("--phase10-root", default="outputs/phase10/runtime_models")
    ap.add_argument("--phase5-npz-dir", default="outputs/phase5/polyphase_npz")
    ap.add_argument("--phase10-npz-dir", default="outputs/phase10/polyphase_npz")
    a = ap.parse_args(argv)

    if a.model:
        if not a.output:
            ap.error("--output is required with --model")
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        wrap_runtime_model(a.model, a.output)
        return 0

    tasks: list[tuple[Path, Path]] = []
    _missing_dirs: list[str] = []

    if a.all_phase5:
        p5_root = Path(a.phase5_root)
        if not p5_root.exists():
            print(f"  [SKIP] Phase 5 runtime models not found at {p5_root}")
            _missing_dirs.append("phase5")
        else:
            npz_dir = Path(a.phase5_npz_dir)
            npz_dir.mkdir(parents=True, exist_ok=True)
            for d in sorted(p5_root.iterdir()):
                if d.is_dir() and (d / "metadata.json").exists():
                    tasks.append((d, npz_dir / f"{d.name.lower()}.npz"))

    if a.all_phase10:
        p10_root = Path(a.phase10_root)
        if not p10_root.exists():
            print(f"  [SKIP] Phase 10 runtime models not found at {p10_root}")
            _missing_dirs.append("phase10")
        else:
            npz_dir = Path(a.phase10_npz_dir)
            npz_dir.mkdir(parents=True, exist_ok=True)
            for d in sorted(p10_root.iterdir()):
                if d.is_dir() and (d / "metadata.json").exists():
                    tasks.append((d, npz_dir / f"{d.name.lower().replace('-', '_')}.npz"))

    if not tasks:
        # If the only reason we have no tasks is missing directories from --all-* flags,
        # treat as a warning rather than a hard error.
        if _missing_dirs and not (a.all_phase5 and "phase5" not in _missing_dirs) \
                and not (a.all_phase10 and "phase10" not in _missing_dirs):
            print("  [WARN] No models wrapped (all requested directories were missing). Nothing to do.")
            return 0
        ap.error("Specify --model/--output, --all-phase5, or --all-phase10")

    for src, dst in tasks:
        try:
            wrap_runtime_model(src, dst)
        except Exception as e:
            print(f"  ERROR {src.name}: {e}", file=sys.stderr)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
