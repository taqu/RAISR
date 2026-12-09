"""Export sparse runtime model packages (metadata.json + weights_fp32.bin).

Reads trained sparse kernel weights from outputs/phase5/kernel_search/ and
creates structured model packages for each kernel.

Usage:
    python experiments/phase5/export_sparse_models.py \\
        --kernel-dir outputs/phase5/kernel_search \\
        --model-dir outputs/phase5/models \\
        --quality-csv outputs/phase5/kernel_search/quality_metrics.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from raisr.polyphase.kernel_support import get_kernel
from raisr.polyphase.model import load_polyphase_model


def _hlsl_tap_offsets(offsets: list[tuple[int, int]], kernel_name: str) -> str:
    pairs = ", ".join(f"int2({dx},{dy})" for dx, dy in offsets)
    n = len(offsets)
    return f"const int2 RAISR_TAP_OFFSETS[{n}] = {{{pairs}}};"


def export_kernel(kernel_name: str, kernel_dir: Path, model_dir: Path,
                  quality_row: dict | None, thresholds: dict) -> dict:
    ks = get_kernel(kernel_name)
    weights_path = kernel_dir / kernel_name / "weights.npy"
    if not weights_path.exists():
        # Try .npz with 'weights' key
        npz_path = kernel_dir / kernel_name / "model.npz"
        if npz_path.exists():
            m = load_polyphase_model(npz_path)
            weights = m.weights
        else:
            raise FileNotFoundError(f"weights not found for kernel {kernel_name}")
    else:
        weights = np.load(str(weights_path))

    out_dir = model_dir / kernel_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Write weights_fp32.bin
    w_fp32 = weights.astype(np.float32)
    H, T, P = w_fp32.shape
    assert T == ks.tap_count, f"tap count mismatch: {T} vs {ks.tap_count}"
    assert P == 4, f"phase count must be 4, got {P}"
    expected_bytes = H * T * P * 4
    bin_path = out_dir / "weights_fp32.bin"
    w_fp32.tofile(str(bin_path))
    actual_bytes = bin_path.stat().st_size
    assert actual_bytes == expected_bytes, (
        f"binary size mismatch: {actual_bytes} vs {expected_bytes}"
    )

    # Fingerprint
    with open(bin_path, "rb") as fh:
        fp = hashlib.sha256(fh.read()).hexdigest()

    # HLSL config
    offsets = list(ks.offsets)
    hlsl = {
        "RAISR_ANGLE_BINS": 8,
        "RAISR_STRENGTH_BINS": 3,
        "RAISR_COHERENCE_BINS": 2,
        "RAISR_TAP_COUNT": ks.tap_count,
        "RAISR_FILTER_RADIUS": ks.radius,
        "RAISR_TAP_OFFSETS_HLSL": _hlsl_tap_offsets(offsets, kernel_name),
    }

    psnr = float(quality_row["psnr_luma"]) if quality_row else None
    dc_fp32 = float(quality_row["dc_residual_fp32"]) if quality_row else None
    dc_fp64 = float(quality_row["dc_residual_fp64"]) if quality_row else None

    metadata = {
        "kernel_name": kernel_name,
        "active_tap_count": ks.tap_count,
        "bounding_radius": ks.radius,
        "tap_offsets": [[dx, dy] for dx, dy in offsets],
        "tap_ordering": "canonical_row_major",
        "hash_count": H,
        "angle_bins": 8,
        "strength_bins": 3,
        "coherence_bins": 2,
        "strength_thresholds": thresholds.get("strength_thresholds", []),
        "coherence_thresholds": thresholds.get("coherence_thresholds", []),
        "gradient_operator": "central_difference",
        "gradient_window": 3,
        "gradient_sigma": 1.0,
        "flat_epsilon": 1e-12,
        "tensor_snap_rel": 1e-12,
        "phase_count": 4,
        "phase_ordering": "row_major_2x2",
        "coefficient_layout": "hash_tap_phase",
        "output_range": [0.0, 1.0],
        "output_clipping": "clamp",
        "model_fingerprint": fp,
        "binary_size_bytes": actual_bytes,
        "evaluation_label": "EVAL_ONLY_EXPANDED_DENSE",
        "solver": quality_row["solver"] if quality_row else "S2_dc_only",
        "psnr_luma_synthetic": psnr,
        "ssim_luma_synthetic": float(quality_row["ssim_luma"]) if quality_row else None,
        "psnr_rgb_synthetic": float(quality_row["psnr_rgb"]) if quality_row else None,
        "dc_residual_fp32": dc_fp32,
        "dc_residual_fp64": dc_fp64,
        "hlsl_config": hlsl,
    }

    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    return {
        "kernel": kernel_name,
        "tap_count": ks.tap_count,
        "hash_count": H,
        "binary_size_bytes": actual_bytes,
        "expected_size_bytes": expected_bytes,
        "size_valid": actual_bytes == expected_bytes,
        "fingerprint": fp[:16],
        "psnr_luma": psnr,
        "output_dir": str(out_dir),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel-dir", default="outputs/phase5/kernel_search")
    ap.add_argument("--model-dir", default="outputs/phase5/models")
    ap.add_argument("--quality-csv", default="outputs/phase5/kernel_search/quality_metrics.csv")
    ap.add_argument("--thresholds", default="outputs/phase5/reference/r1/thresholds.json")
    args = ap.parse_args(argv)

    kernel_dir = Path(args.kernel_dir)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Load thresholds
    thr_path = Path(args.thresholds)
    thresholds = json.loads(thr_path.read_text()) if thr_path.exists() else {}

    # Load quality metrics
    quality = {}
    csv_path = Path(args.quality_csv)
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                quality[row["kernel"]] = row

    kernels = ["s9", "d13", "k17", "n21", "s25"]
    results = []
    for kname in kernels:
        print(f"Exporting {kname}...")
        try:
            r = export_kernel(kname, kernel_dir, model_dir,
                              quality.get(kname), thresholds)
            results.append(r)
            print(f"  taps={r['tap_count']} hash={r['hash_count']}"
                  f" size={r['binary_size_bytes']}B valid={r['size_valid']}"
                  f" psnr={r['psnr_luma']} fp={r['fingerprint']}")
        except Exception as e:
            print(f"  FAILED: {e}")
            results.append({"kernel": kname, "error": str(e)})

    summary_path = model_dir / "export_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
