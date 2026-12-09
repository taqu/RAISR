"""Generate GPU validation packages for shortlisted sparse models.

For each kernel, produces:
  outputs/phase5/gpu_validation/fixtures/<kernel>/
    input_lr.npy           - LR input image (float32 RGB)
    input_lr.png           - LR input image (8-bit PNG)
    hash_map.npy           - CPU-computed hash map (uint8, shape (H, W))
    expected_luma.npy      - CPU reference luma output (float64)
    expected_rgb.npy       - CPU reference RGB output (float64)
    expected_rgb.png       - CPU reference RGB output (8-bit PNG)
    expected_coeff_bytes   - expected coefficient buffer size (int, text)
    dispatch_dims.json     - expected GPU dispatch dimensions
    fixed_hash_diagnostic/ - outputs using a fixed hash value for all pixels

Usage:
    python experiments/phase5/generate_gpu_validation.py \\
        --kernel-dir outputs/phase5/kernel_search \\
        --model-dir outputs/phase5/models \\
        --dataset outputs/phase5/datasets/r1_synthetic \\
        --output outputs/phase5/gpu_validation/fixtures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from raisr.color import rgb_to_ycbcr
from raisr.dataset import load_manifest, load_pair, select_entries
from raisr.image_io import save_image
from raisr.polyphase.color import reconstruct_rgb
from raisr.polyphase.coordinates import interleave_phases
from raisr.polyphase.features import compute_hashes
from raisr.polyphase.inference import PolyphaseOptions, filter_polyphase
from raisr.polyphase.kernel_support import get_kernel
from raisr.polyphase.model import load_polyphase_model
from raisr.polyphase.sparse import expand_sparse_weights, filter_sparse


def _load_weights(kernel_name: str, kernel_dir: Path) -> np.ndarray:
    w_path = kernel_dir / kernel_name / "weights.npy"
    if w_path.exists():
        return np.load(str(w_path))
    npz_path = kernel_dir / kernel_name / "model.npz"
    if npz_path.exists():
        m = load_polyphase_model(npz_path)
        return m.weights
    raise FileNotFoundError(f"weights not found for {kernel_name}")


def generate_fixture(
    kernel_name: str,
    kernel_dir: Path,
    reference_model,
    lr_rgb: np.ndarray,
    image_id: str,
    out_dir: Path,
) -> dict:
    ks = get_kernel(kernel_name)
    weights = _load_weights(kernel_name, kernel_dir)
    H, T, P = weights.shape
    opts = PolyphaseOptions(backend="vectorized")

    # Compute hash map using reference model's feature config
    ycc = rgb_to_ycbcr(lr_rgb)
    lr_luma = ycc[..., 0]
    hash_map, _, _ = compute_hashes(lr_luma, reference_model.config)

    # Sparse inference reference
    phase_luma = filter_sparse(lr_luma, hash_map, weights, ks.offsets)
    out_luma = interleave_phases(phase_luma)

    # Chroma reconstruction
    pred_rgb = reconstruct_rgb(out_luma, ycc[..., 1], ycc[..., 2], opts.tile_rows)

    # Dense expansion for diagnostics
    dense_w = expand_sparse_weights(weights, ks.offsets, radius=ks.radius)
    size = 2 * ks.radius + 1
    phase_dense = filter_polyphase(lr_luma, hash_map, dense_w, size)
    out_luma_dense = interleave_phases(phase_dense)
    pred_rgb_dense = reconstruct_rgb(out_luma_dense, ycc[..., 1], ycc[..., 2], opts.tile_rows)

    # Fixed-hash diagnostic (hash_id=0 for all pixels)
    h_lr, w_lr = lr_luma.shape
    fixed_hash = np.zeros((h_lr, w_lr), dtype=np.int32)
    phase_fixed = filter_sparse(lr_luma, fixed_hash, weights, ks.offsets)
    out_luma_fixed = interleave_phases(phase_fixed)
    pred_rgb_fixed = reconstruct_rgb(out_luma_fixed, ycc[..., 1], ycc[..., 2], opts.tile_rows)

    # Save fixtures
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(str(out_dir / "input_lr.npy"), lr_rgb.astype(np.float32))
    save_image(out_dir / "input_lr.png", lr_rgb)
    np.save(str(out_dir / "hash_map.npy"), hash_map.astype(np.int32))
    np.save(str(out_dir / "expected_luma.npy"), out_luma)
    np.save(str(out_dir / "expected_rgb.npy"), pred_rgb)
    save_image(out_dir / "expected_rgb.png", pred_rgb)
    (out_dir / "expected_coeff_bytes.txt").write_text(str(H * T * P * 4), encoding="utf-8")

    h_hr, w_hr = out_luma.shape
    h_lr, w_lr = lr_luma.shape
    dispatch = {
        "lr_height": int(h_lr),
        "lr_width": int(w_lr),
        "hr_height": int(h_hr),
        "hr_width": int(w_hr),
        "dispatch_x": int(w_lr),
        "dispatch_y": int(h_lr),
        "dispatch_note": "one thread per LR pixel; dispatch dims are LR input dims",
    }
    (out_dir / "dispatch_dims.json").write_text(json.dumps(dispatch, indent=2), encoding="utf-8")

    # Fixed-hash diagnostic
    fixed_dir = out_dir / "fixed_hash_diagnostic"
    fixed_dir.mkdir(exist_ok=True)
    np.save(str(fixed_dir / "fixed_hash_map.npy"), fixed_hash.astype(np.int32))
    np.save(str(fixed_dir / "expected_luma_hash0.npy"), out_luma_fixed)
    np.save(str(fixed_dir / "expected_rgb_hash0.npy"), pred_rgb_fixed)

    # Sparse/dense agreement check
    max_diff = float(np.max(np.abs(out_luma - out_luma_dense)))

    return {
        "kernel": kernel_name,
        "image": image_id,
        "lr_shape": list(lr_rgb.shape),
        "hr_shape": list(pred_rgb.shape),
        "hash_count": int(H),
        "tap_count": int(T),
        "coeff_bytes": int(H * T * P * 4),
        "sparse_dense_max_abs_diff": max_diff,
        "output_dir": str(out_dir),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel-dir", default="outputs/phase5/kernel_search")
    ap.add_argument("--model-dir", default="outputs/phase5/models")
    ap.add_argument("--reference-model", default="outputs/phase5/reference/r1/model.npz")
    ap.add_argument("--dataset", default="outputs/phase5/datasets/r1_synthetic")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-images", type=int, default=1,
                    help="number of test images to use as fixtures")
    ap.add_argument("--output", default="outputs/phase5/gpu_validation/fixtures")
    args = ap.parse_args(argv)

    kernel_dir = Path(args.kernel_dir)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    reference_model = load_polyphase_model(args.reference_model)

    manifest = load_manifest(args.dataset)
    entries = select_entries(manifest, args.split)
    if not entries:
        print(f"No entries in split {args.split!r}", file=sys.stderr)
        return 1
    entries = entries[: args.n_images]

    kernels = ["s9", "d13", "k17", "n21", "s25"]
    all_results = {}

    for kname in kernels:
        print(f"\nGenerating fixtures for {kname}...")
        results = []
        for e in entries:
            lr, hr = load_pair(Path(args.dataset), e, 2)
            image_id = e["id"]
            fixture_dir = out_root / kname / image_id
            try:
                r = generate_fixture(kname, kernel_dir, reference_model,
                                     lr, image_id, fixture_dir)
                results.append(r)
                print(f"  {image_id}: sparse/dense diff={r['sparse_dense_max_abs_diff']:.2e}")
            except Exception as ex:
                print(f"  {image_id}: FAILED: {ex}")
                results.append({"kernel": kname, "image": image_id, "error": str(ex)})
        all_results[kname] = results

    summary_path = out_root / "fixture_summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nWrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
