"""DC response diagnostics for a RAISR V3 FP32 model (Phase 4.5 §10).

Reports:
  - Coefficient sum per hash per phase (should equal 1.0 for unit DC gain).
  - Constant-image (flat-field) output response (mean and range per phase).
  - Phase-dependent constant-image bias (deviation from input value).
  - Maximum absolute deviation from unit DC gain across all hashes and phases.

The trained reference model is NOT unit-DC-gain constrained; deviations are expected.
This tool diagnoses the deviations without normalising the coefficients.

Usage:
    uv run python tools/dc_response_diagnostics.py --model tests/fixtures/phase3_golden/model
    uv run python tools/dc_response_diagnostics.py --model tests/fixtures/phase3_golden/model --output outputs/phase4_5/dc_response
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def load_model(model_dir: Path):
    """Load metadata.json + weights_fp32.bin and return (meta, weights: ndarray [H,T,4])."""
    with open(model_dir / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    shape = meta["weights_shape"]   # [hash_count, taps, 4]
    n_floats = shape[0] * shape[1] * shape[2]
    raw = (model_dir / "weights_fp32.bin").read_bytes()
    if len(raw) != n_floats * 4:
        raise ValueError(f"weights_fp32.bin: expected {n_floats*4} bytes, got {len(raw)}")
    weights = np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float64)
    return meta, weights


def coeff_sums(weights: np.ndarray) -> np.ndarray:
    """Return sum of filter taps per (hash, phase).  Shape: [hash_count, 4]."""
    return weights.sum(axis=1)   # sum over taps, keep hash and phase


def flat_image_response(weights: np.ndarray, v: float = 0.5) -> np.ndarray:
    """Compute the output luma for a constant input v.

    For a constant-luma input the patch contains only the value v at every tap.
    The filtered output is v * sum(coeffs[hash, :, phase]).
    Returns shape [hash_count, 4].
    """
    return v * coeff_sums(weights)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="directory containing metadata.json + weights_fp32.bin")
    ap.add_argument("--output", default=None, help="write dc_response.json and dc_response.csv here (optional)")
    ap.add_argument("--input-value", type=float, default=0.5, help="constant-image luma value (default: 0.5)")
    a = ap.parse_args(argv)

    model_dir = Path(a.model)
    meta, weights = load_model(model_dir)
    hash_count = meta["hash_count"]
    taps = meta["weights_shape"][1]

    sums = coeff_sums(weights)          # [hash_count, 4]
    response = flat_image_response(weights, a.input_value)   # [hash_count, 4]
    deviation = sums - 1.0              # deviation from unit DC gain

    max_abs_dev = float(np.abs(deviation).max())
    max_sum = float(sums.max())
    min_sum = float(sums.min())

    phase_labels = ["p0 (x=0,y=0)", "p1 (x=1,y=0)", "p2 (x=0,y=1)", "p3 (x=1,y=1)"]

    print(f"Model: {model_dir}")
    print(f"  hash_count={hash_count}  taps={taps}  filter_size={meta['filter_size']}")
    print(f"  input_value_for_flat_image_test={a.input_value}")
    print()
    print(f"Coefficient sum statistics (ideal=1.0 per hash/phase):")
    print(f"  global max abs deviation from 1.0 : {max_abs_dev:.6e}")
    print(f"  global min sum                    : {min_sum:.8f}")
    print(f"  global max sum                    : {max_sum:.8f}")
    print()
    print("Per-phase coefficient sum statistics:")
    for p in range(4):
        ps = sums[:, p]
        print(f"  {phase_labels[p]}:  mean={ps.mean():.8f}  min={ps.min():.8f}  max={ps.max():.8f}"
              f"  max|dev|={np.abs(ps - 1.0).max():.6e}")
    print()
    print(f"Flat-image ({a.input_value}) output luma per phase (ideal={a.input_value}):")
    for p in range(4):
        pr = response[:, p]
        bias = pr - a.input_value
        print(f"  {phase_labels[p]}:  mean={pr.mean():.8f}  bias_mean={bias.mean():.8e}  max|bias|={np.abs(bias).max():.8e}")

    # Flag hashes with the largest deviations for investigation
    worst_dev = np.abs(deviation).max(axis=1)   # max over phases per hash
    top_k = min(5, hash_count)
    top_idx = np.argsort(worst_dev)[::-1][:top_k]
    print()
    print(f"Top-{top_k} hashes by max|deviation| from unit DC gain:")
    for h in top_idx:
        angle_bin = h // (meta["features"]["strength_bins"] * meta["features"]["coherence_bins"])
        rem = h % (meta["features"]["strength_bins"] * meta["features"]["coherence_bins"])
        str_bin = rem // meta["features"]["coherence_bins"]
        coh_bin = rem % meta["features"]["coherence_bins"]
        print(f"  hash {h:3d} (angle={angle_bin} str={str_bin} coh={coh_bin}):  "
              f"sums={[f'{sums[h,p]:.6f}' for p in range(4)]}  max|dev|={worst_dev[h]:.6e}")

    if a.output:
        out_dir = Path(a.output)
        out_dir.mkdir(parents=True, exist_ok=True)

        result = {
            "model": str(model_dir.resolve()),
            "hash_count": hash_count,
            "taps": taps,
            "filter_size": meta["filter_size"],
            "input_value_for_flat_test": a.input_value,
            "max_abs_deviation_from_unit_dc_gain": max_abs_dev,
            "min_coefficient_sum": min_sum,
            "max_coefficient_sum": max_sum,
            "per_phase": [
                {
                    "phase": p,
                    "mean_sum": float(sums[:, p].mean()),
                    "min_sum": float(sums[:, p].min()),
                    "max_sum": float(sums[:, p].max()),
                    "max_abs_deviation": float(np.abs(sums[:, p] - 1.0).max()),
                    "flat_response_mean": float(response[:, p].mean()),
                    "flat_bias_mean": float((response[:, p] - a.input_value).mean()),
                    "flat_max_abs_bias": float(np.abs(response[:, p] - a.input_value).max()),
                }
                for p in range(4)
            ],
            "top_deviant_hashes": [
                {
                    "hash": int(h),
                    "max_abs_deviation": float(worst_dev[h]),
                    "coeff_sums": [float(sums[h, p]) for p in range(4)],
                }
                for h in top_idx
            ],
        }
        json_path = out_dir / "dc_response.json"
        json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nWrote {json_path}")

        # CSV: one row per (hash, phase)
        csv_path = out_dir / "dc_response.csv"
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("hash,phase,coeff_sum,deviation_from_unit,flat_response,flat_bias\n")
            for h in range(hash_count):
                for p in range(4):
                    f.write(f"{h},{p},{sums[h,p]:.10f},{deviation[h,p]:.10e},"
                            f"{response[h,p]:.10f},{(response[h,p]-a.input_value):.10e}\n")
        print(f"Wrote {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
