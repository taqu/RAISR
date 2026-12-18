"""Export Phase 10 retrained models to the raisr-polyphase-export-1 runtime format.

Usage:
    uv run python tools/export_phase10_models.py --model outputs/phase10/training/j10_r1.npz --id J10-R1 --output outputs/phase10/runtime_models/J10-R1

Writes:
    <output>/metadata.json
    <output>/weights_fp32.bin

Handles both dense (S25, S9) and sparse (D13) polyphase models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

# D13 canonical offsets (dx, dy) sorted by (dy, then dx) — matches kernel_support.D13.offsets
D13_OFFSETS: list[tuple[int, int]] = [
    (0, -2), (-1, -1), (0, -1), (1, -1),
    (-2, 0), (-1, 0),  (0,  0), (1,  0), (2, 0),
    (-1, 1), (0,  1),  (1,  1),
    (0,  2),
]
D13_OFFSETS_X = [o[0] for o in D13_OFFSETS]
D13_OFFSETS_Y = [o[1] for o in D13_OFFSETS]

COORDINATE_CONVENTION = "half_pixel: lr = (hr + 0.5)/2 - 0.5, origin upper-left, [y,x]"
COLOR_CONVERSION = "BT.601 full-range YCbCr; chroma: phase-specific bilinear"
OUTPUT_CLAMP = ("saturate(YCbCr->RGB) clips reconstructed RGB to [0,1]; "
                "raw luma is not clamped before colour conversion; alpha=1")
HASH_INDEX = "((angle * strength_bins) + strength) * coherence_bins + coherence"
WEIGHTS_LAYOUT = "[hash][tap][phase], tap row-major (dy-major), phase = py*2+px"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_fingerprint(model_id: str, weights: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(model_id.encode())
    h.update(np.ascontiguousarray(weights).tobytes())
    return h.hexdigest()


def export_model(model_path: str | Path, model_id: str, output_dir: str | Path) -> Path:
    """Export a solved polyphase .npz model to the runtime format."""
    from raisr.polyphase.model import load_polyphase_model

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    m = load_polyphase_model(model_path)
    md = m.metadata

    weights = np.ascontiguousarray(m.weights.astype("<f4"))
    raw = weights.tobytes()
    sha = sha256_hex(raw)
    fp = model_fingerprint(model_id, weights)

    hash_count, tap_count, phases = weights.shape
    assert phases == 4

    fs = int(md["filter_size"])
    is_sparse = tap_count < fs * fs

    halo = max(fs // 2, 2)  # gradient halo = 2 (window 3, radius 1 + 1)

    cfg = m.config
    f = cfg.features

    meta: dict = {
        "format": "raisr-polyphase-export-1",
        "model_id": model_id,
        "variant": m.variant,
        "scale": 2,
        "weights_file": "weights_fp32.bin",
        "weights_shape": list(weights.shape),
        "weights_layout": WEIGHTS_LAYOUT,
        "weights_sha256": sha,
        "model_fingerprint": fp,
        "filter_size": fs,
        "hash_count": hash_count,
        "hash_index": HASH_INDEX,
        "required_lr_halo": halo,
        "boundary": "clamp",
        "coordinate_convention": COORDINATE_CONVENTION,
        "color_conversion": COLOR_CONVERSION,
        "output_clamp": OUTPUT_CLAMP,
        "hash_mode": md.get("hash_mode", "auto"),
        "features": {
            "domain": f.domain,
            "gradient_operator": f.gradient_operator,
            "gradient_window": f.gradient_window,
            "gaussian_sigma": f.gaussian_sigma,
            "angle_bins": f.angle_bins,
            "strength_bins": f.strength_bins,
            "coherence_bins": f.coherence_bins,
            "strength_thresholds": list(f.strength_thresholds),
            "coherence_thresholds": list(f.coherence_thresholds),
            "flat_epsilon": f.flat_epsilon,
            "tensor_snap_rel": f.tensor_snap_rel,
            "hash_mode": md.get("hash_mode", "auto"),
        },
        "training_dataset_fingerprint": md.get("training_dataset_fingerprint"),
        "training_sample_count": md.get("training_sample_count"),
        "accumulator_summary": md.get("accumulator_summary"),
        "solver_configuration": md.get("solver_configuration"),
    }

    if is_sparse:
        # Identify D13 or other sparse kernels by tap count + filter size
        if fs == 5 and tap_count == 13:
            meta["active_tap_count"] = 13
            meta["tap_offsets_x"] = D13_OFFSETS_X
            meta["tap_offsets_y"] = D13_OFFSETS_Y
            meta["kernel_support"] = "d13"
        else:
            # Generic: try to get offsets from model metadata (set during projection)
            if "tap_offsets_x" in md:
                meta["active_tap_count"] = tap_count
                meta["tap_offsets_x"] = md["tap_offsets_x"]
                meta["tap_offsets_y"] = md["tap_offsets_y"]
            else:
                raise ValueError(
                    f"Unknown sparse kernel: filter_size={fs}, tap_count={tap_count}. "
                    "Add tap_offsets_x/y to model metadata or extend this script."
                )

    out.mkdir(parents=True, exist_ok=True)
    (out / "weights_fp32.bin").write_bytes(raw)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    kernel_name = meta.get("kernel_support", "s25" if fs == 5 else "s9")
    print(f"  {model_id} ({kernel_name}, {hash_count} hashes, {tap_count} taps) -> {out}")
    print(f"    weights_sha256={sha[:16]}...  fingerprint={fp[:16]}...")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Solved polyphase model .npz")
    ap.add_argument("--id", required=True, dest="model_id", help="Model identifier (e.g. J10-R1)")
    ap.add_argument("--output", required=True, help="Output directory for runtime model files")
    a = ap.parse_args(argv)

    export_model(a.model, a.model_id, a.output)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
