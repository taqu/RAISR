"""Export Phase 5 models from outputs/phase5/joint_search/ to the runtime raisr-polyphase-export-1 format.

    uv run python tools/export_phase5_runtime_models.py

Reads model_manifest.json and exports J0, J3, J7, J9, J10 to outputs/phase5/runtime_models/<ID>/.
Thresholds are read from outputs/phase5/reference/r1/thresholds.json.

Kernel types:
  s25 (5x5 dense)  : filter_size=5, active_tap_count omitted (dense)
  d13 (5x5 sparse) : filter_size=5, active_tap_count=13, tap_offsets_x/y set
  s9  (3x3 dense)  : filter_size=3, active_tap_count omitted (dense)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

# D13 canonical offsets (dx, dy) sorted by (dy, dx) — matches kernel_support.D13.offsets
D13_OFFSETS: list[tuple[int, int]] = [
    (0, -2), (-1, -1), (0, -1), (1, -1),
    (-2, 0), (-1, 0),  (0,  0), (1,  0), (2, 0),
    (-1, 1), (0,  1),  (1,  1),
    (0,  2),
]
D13_OFFSETS_X = [o[0] for o in D13_OFFSETS]
D13_OFFSETS_Y = [o[1] for o in D13_OFFSETS]

EXPORT_MODELS = ["J0", "J3", "J7", "J9", "J10"]

KERNEL_INFO = {
    "s25": dict(filter_size=5, active_tap_count=None, tap_offsets_x=None, tap_offsets_y=None),
    "d13": dict(filter_size=5, active_tap_count=13, tap_offsets_x=D13_OFFSETS_X, tap_offsets_y=D13_OFFSETS_Y),
    "s9":  dict(filter_size=3, active_tap_count=None, tap_offsets_x=None, tap_offsets_y=None),
}

COORDINATE_CONVENTION = "half_pixel: lr = (hr + 0.5)/2 - 0.5, origin upper-left, [y,x]"
COLOR_CONVERSION = "BT.601 full-range YCbCr; chroma: phase-specific bilinear"
OUTPUT_CLAMP = ("saturate(YCbCr->RGB) clips reconstructed RGB to [0,1]; "
                "raw luma is not clamped before colour conversion; alpha=1")
HASH_INDEX = "((angle * strength_bins) + strength) * coherence_bins + coherence"
WEIGHTS_LAYOUT = "[hash][tap][phase], tap row-major (dy-major), phase = py*2+px"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_fingerprint(config_id: str, weights: np.ndarray) -> str:
    """Deterministic fingerprint from config id + weight bytes."""
    h = hashlib.sha256()
    h.update(config_id.encode())
    h.update(np.ascontiguousarray(weights).tobytes())
    return h.hexdigest()


def export_model(
    config_id: str,
    manifest_entry: dict,
    thresholds: dict,
    joint_search_root: Path,
    out_root: Path,
) -> Path:
    kernel = manifest_entry["kernel"]
    ki = KERNEL_INFO[kernel]
    fs = ki["filter_size"]
    active_tap_count = ki["active_tap_count"]
    tap_offsets_x = ki["tap_offsets_x"]
    tap_offsets_y = ki["tap_offsets_y"]

    angle_bins = manifest_entry["angle_bins"]
    strength_bins = manifest_entry["strength_bins"]
    coherence_bins = manifest_entry["coherence_bins"]
    hash_count = manifest_entry["hash_count"]
    tap_count = manifest_entry["tap_count"]

    # Load weights
    weights_path = joint_search_root / config_id / "weights.npy"
    weights = np.load(str(weights_path))
    assert weights.shape == (hash_count, tap_count, 4), (
        f"{config_id}: expected shape ({hash_count},{tap_count},4), got {weights.shape}"
    )
    weights = np.ascontiguousarray(weights.astype("<f4"))

    # Thresholds — from the lr domain
    lr_thresholds = thresholds["domains"]["lr"]
    strength_thresholds = lr_thresholds["strength_thresholds"]
    coherence_thresholds = lr_thresholds["coherence_thresholds"]

    # Trim thresholds to the right bin counts
    strength_thresholds = strength_thresholds[: strength_bins - 1]
    coherence_thresholds = coherence_thresholds[: coherence_bins - 1]

    raw = weights.tobytes()
    sha = sha256_hex(raw)
    fp = model_fingerprint(config_id, weights)

    # required_lr_halo: max(filter_radius, gradient_window/2 + 1) = max(fs//2, 3//2+1) = max(fs//2, 2)
    gradient_window = 3
    halo = max(fs // 2, gradient_window // 2 + 1)

    active_taps = active_tap_count if active_tap_count is not None else tap_count
    weights_shape = [hash_count, active_taps, 4]

    meta: dict = {
        "format": "raisr-polyphase-export-1",
        "variant": "V3",
        "scale": 2,
        "weights_file": "weights_fp32.bin",
        "weights_shape": weights_shape,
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
        "hash_mode": "auto",
        "features": {
            "domain": "lr",
            "gradient_operator": "central_difference",
            "gradient_window": gradient_window,
            "gaussian_sigma": 1.0,
            "angle_bins": angle_bins,
            "strength_bins": strength_bins,
            "coherence_bins": coherence_bins,
            "strength_thresholds": strength_thresholds,
            "coherence_thresholds": coherence_thresholds,
            "flat_epsilon": 1e-12,
            "tensor_snap_rel": 1e-12,
            "hash_mode": "auto",
        },
    }

    # Add sparse fields if applicable
    if active_tap_count is not None:
        meta["active_tap_count"] = active_tap_count
        meta["tap_offsets_x"] = tap_offsets_x
        meta["tap_offsets_y"] = tap_offsets_y

    out_dir = out_root / config_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights_fp32.bin").write_bytes(raw)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  {config_id} ({kernel}) -> {out_dir}  shape={weights_shape}  sha256={sha[:16]}...")
    return out_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint-search", default="outputs/phase5/joint_search",
                    help="Phase 5 joint_search root directory (default: outputs/phase5/joint_search)")
    ap.add_argument("--thresholds", default="outputs/phase5/reference/r1/thresholds.json",
                    help="Frozen thresholds JSON file")
    ap.add_argument("--output", default="outputs/phase5/runtime_models",
                    help="Output directory (default: outputs/phase5/runtime_models)")
    ap.add_argument("--models", nargs="+", default=EXPORT_MODELS,
                    help=f"Models to export (default: {' '.join(EXPORT_MODELS)})")
    a = ap.parse_args(argv)

    joint_search = Path(a.joint_search)
    thresholds_path = Path(a.thresholds)
    out_root = Path(a.output)

    manifest_path = joint_search / "model_manifest.json"
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 1
    if not thresholds_path.is_file():
        print(f"ERROR: thresholds not found: {thresholds_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))

    print(f"Exporting {len(a.models)} models to {out_root}")
    for config_id in a.models:
        if config_id not in manifest:
            print(f"  WARNING: {config_id} not in manifest, skipping", file=sys.stderr)
            continue
        export_model(config_id, manifest[config_id], thresholds, joint_search, out_root)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
