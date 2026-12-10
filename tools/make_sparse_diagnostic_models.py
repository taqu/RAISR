"""Deterministic synthetic model packages for D13 and S9 (sparse/non-square kernel validation).

    uv run python tools/make_sparse_diagnostic_models.py --thresholds outputs/phase5/reference/r1/thresholds.json

Creates three coefficient tables for each kernel shape:
  center_tap   all hashes, all phases: 1.0 at the center tap
  hash_id      hash k: (k+1)/100.0 at center tap for all phases; 0 elsewhere
  impulse_tap  all hashes, all phases: 1.0 at a specific non-center tap

Output is written to outputs/phase5/runtime_models/synthetic_d13/ and
                       outputs/phase5/runtime_models/synthetic_s9/
in full raisr-polyphase-export-1 format so they can be loaded by the runtime model loader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# D13 canonical offsets (dx, dy) sorted by (dy, dx)
# ---------------------------------------------------------------------------
D13_OFFSETS: list[tuple[int, int]] = [
    (0, -2), (-1, -1), (0, -1), (1, -1),
    (-2, 0), (-1,  0), (0,  0), (1,  0), (2, 0),
    (-1,  1), (0,  1), (1,  1),
    (0,  2),
]
D13_CENTER = 6   # index of (0,0) in canonical order
D13_IMPULSE = 1  # index of (-1,-1) — off-center in both axes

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


def build_tables_d13(hashes: int) -> dict[str, np.ndarray]:
    """Three deterministic D13 coefficient tables."""
    taps = len(D13_OFFSETS)  # 13
    t: dict[str, np.ndarray] = {}

    z = lambda: np.zeros((hashes, taps, 4), dtype="<f4")

    # center_tap: 1.0 at (0,0) for all hashes and phases
    c = z(); c[:, D13_CENTER, :] = 1.0
    t["center_tap"] = c

    # hash_id: (hash+1)/100.0 at center tap for every phase
    h = z()
    for k in range(hashes):
        h[k, D13_CENTER, :] = (k + 1) / 100.0
    t["hash_id"] = h

    # impulse_tap: 1.0 at (-1,-1) for all hashes and phases
    im = z(); im[:, D13_IMPULSE, :] = 1.0
    t["impulse_tap"] = im

    return t


def build_tables_s9(hashes: int) -> dict[str, np.ndarray]:
    """Three deterministic S9 coefficient tables."""
    taps = 9
    center = taps // 2  # 4
    impulse = 0  # tap at (-1,-1) in row-major 3x3

    t: dict[str, np.ndarray] = {}
    z = lambda: np.zeros((hashes, taps, 4), dtype="<f4")

    c = z(); c[:, center, :] = 1.0
    t["center_tap"] = c

    h = z()
    for k in range(hashes):
        h[k, center, :] = (k + 1) / 100.0
    t["hash_id"] = h

    im = z(); im[:, impulse, :] = 1.0
    t["impulse_tap"] = im

    return t


def build_metadata_base(
    filter_size: int,
    hash_count: int,
    angle_bins: int,
    strength_bins: int,
    coherence_bins: int,
    active_tap_count: int | None,
    tap_offsets_x: list[int] | None,
    tap_offsets_y: list[int] | None,
    strength_thresholds: list[float],
    coherence_thresholds: list[float],
) -> dict:
    taps = active_tap_count if active_tap_count is not None else filter_size * filter_size
    gradient_window = 3
    halo = max(filter_size // 2, gradient_window // 2 + 1)
    meta: dict = {
        "format": "raisr-polyphase-export-1",
        "variant": "V3",
        "scale": 2,
        "weights_file": "weights_fp32.bin",
        "weights_shape": [hash_count, taps, 4],
        "weights_layout": WEIGHTS_LAYOUT,
        "weights_sha256": "",          # filled in per table
        "model_fingerprint": "",       # filled in per table
        "filter_size": filter_size,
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
        "note": "DIAGNOSTIC filter bank for implementation validation only; not a trained model",
    }
    if active_tap_count is not None:
        meta["active_tap_count"] = active_tap_count
        meta["tap_offsets_x"] = tap_offsets_x
        meta["tap_offsets_y"] = tap_offsets_y
    return meta


def write_tables(
    tables: dict[str, np.ndarray],
    base_meta: dict,
    out_dir: Path,
    label: str,
) -> None:
    for name, tab in tables.items():
        raw = np.ascontiguousarray(tab).tobytes()
        sha = sha256_hex(raw)
        fp = hashlib.sha256(f"synthetic-{label}-{name}".encode() + raw[:64]).hexdigest()
        m = dict(base_meta)
        m["weights_sha256"] = sha
        m["model_fingerprint"] = f"synthetic-{label}-{name}-{fp[:16]}"
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "weights_fp32.bin").write_bytes(raw)
        (d / "metadata.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"  {label}/{name}  shape={tab.shape}  sha256={sha[:16]}...")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thresholds", default="outputs/phase5/reference/r1/thresholds.json",
                    help="Frozen thresholds JSON (default: outputs/phase5/reference/r1/thresholds.json)")
    ap.add_argument("--output", default="outputs/phase5/runtime_models",
                    help="Output root (default: outputs/phase5/runtime_models)")
    a = ap.parse_args(argv)

    thresholds_path = Path(a.thresholds)
    out_root = Path(a.output)

    if not thresholds_path.is_file():
        print(f"ERROR: thresholds not found: {thresholds_path}", file=sys.stderr)
        return 1

    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
    lr = thresholds["domains"]["lr"]
    strength_thresholds_full: list[float] = lr["strength_thresholds"]
    coherence_thresholds_full: list[float] = lr["coherence_thresholds"]

    # --- D13 synthetic model -------------------------------------------
    # Uses real 8x3x2 hash layout and golden thresholds (like J3)
    d13_angle, d13_strength, d13_coherence = 8, 3, 2
    d13_hash_count = d13_angle * d13_strength * d13_coherence  # 48
    d13_st = strength_thresholds_full[: d13_strength - 1]
    d13_co = coherence_thresholds_full[: d13_coherence - 1]

    d13_meta = build_metadata_base(
        filter_size=5,
        hash_count=d13_hash_count,
        angle_bins=d13_angle,
        strength_bins=d13_strength,
        coherence_bins=d13_coherence,
        active_tap_count=13,
        tap_offsets_x=D13_OFFSETS_X,
        tap_offsets_y=D13_OFFSETS_Y,
        strength_thresholds=d13_st,
        coherence_thresholds=d13_co,
    )
    d13_tables = build_tables_d13(d13_hash_count)
    d13_out = out_root / "synthetic_d13"
    print(f"D13 synthetic models -> {d13_out}")
    write_tables(d13_tables, d13_meta, d13_out, "d13")

    # --- S9 synthetic model --------------------------------------------
    # Minimal 1-hash model for non-adaptive execution testing
    s9_angle, s9_strength, s9_coherence = 1, 1, 1
    s9_hash_count = 1
    s9_st: list[float] = []   # strength_bins=1 -> 0 thresholds
    s9_co: list[float] = []   # coherence_bins=1 -> 0 thresholds

    s9_meta = build_metadata_base(
        filter_size=3,
        hash_count=s9_hash_count,
        angle_bins=s9_angle,
        strength_bins=s9_strength,
        coherence_bins=s9_coherence,
        active_tap_count=None,  # 3x3 is fully dense
        tap_offsets_x=None,
        tap_offsets_y=None,
        strength_thresholds=s9_st,
        coherence_thresholds=s9_co,
    )
    s9_tables = build_tables_s9(s9_hash_count)
    s9_out = out_root / "synthetic_s9"
    print(f"S9 synthetic models -> {s9_out}")
    write_tables(s9_tables, s9_meta, s9_out, "s9")

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
