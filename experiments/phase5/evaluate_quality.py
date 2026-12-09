"""Phase 5.2 quality evaluation script.

Evaluates PolyphaseModel .npz files and sparse weights.npy + kernel combos on a dataset.

Usage examples:

  # Solver quality (S0–S4)
  uv run python experiments/phase5/evaluate_quality.py \
    --dataset outputs/phase5/datasets/r1_synthetic \
    --models outputs/phase5/solver_search/S0/model.npz \
             outputs/phase5/solver_search/S1/model.npz \
    --output outputs/phase5/solver_search/quality_metrics.csv

  # Sparse kernel quality
  uv run python experiments/phase5/evaluate_quality.py \
    --dataset outputs/phase5/datasets/r1_synthetic \
    --kernels s9 d13 k17 n21 s25 \
    --kernel-dir outputs/phase5/kernel_search \
    --output outputs/phase5/kernel_search/quality_metrics.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

# Allow running directly from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from raisr.color import luma, rgb_to_ycbcr
from raisr.dataset import load_manifest, load_pair, select_entries
from raisr.metrics import evaluate_pair
from raisr.polyphase.color import reconstruct_rgb
from raisr.polyphase.coordinates import interleave_phases
from raisr.polyphase.features import compute_hashes
from raisr.polyphase.inference import (
    PolyphaseOptions,
    filter_polyphase,
    upscale_rgb as poly_upscale,
)
from raisr.polyphase.kernel_support import get_kernel
from raisr.polyphase.model import load_polyphase_model
from raisr.polyphase.sparse import expand_sparse_weights


# ---------------------------------------------------------------------------
# DC residual computation
# ---------------------------------------------------------------------------

def compute_dc_residual(weights: np.ndarray, dtype) -> float:
    """Compute max |sum_taps(w) - 1| over all (hash, phase) pairs."""
    w = weights.astype(dtype)
    sums = w.sum(axis=1)  # (hash, phase)
    return float(np.max(np.abs(sums - 1.0)))


# ---------------------------------------------------------------------------
# Single-image evaluation helpers
# ---------------------------------------------------------------------------

def _upscale_with_weights(lr_rgb: np.ndarray, model, weights: np.ndarray,
                           opts: PolyphaseOptions) -> np.ndarray:
    """Upscale using model config but given weights array (dense, shape (H, fs^2, 4))."""
    from raisr.polyphase.inference import upscale_luma_with_weights
    ycc = rgb_to_ycbcr(lr_rgb)
    res = upscale_luma_with_weights(ycc[..., 0], model, weights, opts)
    rgb = reconstruct_rgb(res.final_luma, ycc[..., 1], ycc[..., 2], opts.tile_rows)
    return rgb


def evaluate_model_on_dataset(
    model,
    weights: np.ndarray,
    dataset_dir: str | Path,
    split: str = "test",
    border: int = 4,
    opts: PolyphaseOptions | None = None,
) -> dict:
    """Evaluate a model on a dataset split, return aggregated metrics dict."""
    opts = opts or PolyphaseOptions(backend="vectorized")
    dataset_dir = Path(dataset_dir)
    manifest = load_manifest(dataset_dir)
    entries = select_entries(manifest, split)
    if not entries:
        raise ValueError(f"no images in split {split!r} of dataset {dataset_dir}")

    psnr_luma_list, ssim_luma_list, psnr_rgb_list = [], [], []
    for e in entries:
        lr, hr = load_pair(dataset_dir, e, 2)
        pred = _upscale_with_weights(lr, model, weights, opts)
        eff = max(0, min(border, (min(hr.shape[:2]) - 8) // 2))
        res = evaluate_pair(pred, hr.astype(np.float64), eff)
        psnr_luma_list.append(res["luma_border"]["psnr"])
        ssim_luma_list.append(res["luma_border"]["ssim"])
        psnr_rgb_list.append(res["rgb_border"]["psnr"])

    return dict(
        psnr_luma=float(np.mean(psnr_luma_list)),
        ssim_luma=float(np.mean(ssim_luma_list)),
        psnr_rgb=float(np.mean(psnr_rgb_list)),
        n_images=len(entries),
    )


# ---------------------------------------------------------------------------
# Model info extraction
# ---------------------------------------------------------------------------

def _solver_info(model) -> dict:
    sc = model.metadata.get("solver_configuration", {})
    return dict(
        solver=sc.get("mode", "unknown"),
        dc=bool(sc.get("dc", False)),
        prior_strength=float(sc.get("prior_strength", 0.0)),
        first_moment=bool(sc.get("first_moment", False)),
    )


# ---------------------------------------------------------------------------
# Main evaluation routines
# ---------------------------------------------------------------------------

def evaluate_npz_models(models: list[Path], dataset_dir: Path, split: str, output_csv: Path):
    """Evaluate full PolyphaseModel .npz files."""
    rows = []
    opts = PolyphaseOptions(backend="vectorized")
    for model_path in models:
        print(f"  Evaluating {model_path.name} ...")
        model = load_polyphase_model(model_path)
        weights = model.weights  # use model's own weights

        metrics = evaluate_model_on_dataset(model, weights, dataset_dir, split)
        dc_fp32 = compute_dc_residual(weights, np.float32)
        dc_fp64 = compute_dc_residual(weights, np.float64)
        si = _solver_info(model)
        row = dict(
            model_id=model_path.parent.name,
            kernel=f"s{model.filter_size ** 2}",
            taps=model.taps,
            solver=si["solver"],
            dc=si["dc"],
            prior_strength=si["prior_strength"],
            first_moment=si["first_moment"],
            psnr_luma=round(metrics["psnr_luma"], 4),
            ssim_luma=round(metrics["ssim_luma"], 6),
            psnr_rgb=round(metrics["psnr_rgb"], 4),
            dc_residual_fp32=f"{dc_fp32:.6e}",
            dc_residual_fp64=f"{dc_fp64:.6e}",
            n_images=metrics["n_images"],
        )
        rows.append(row)
        print(f"    psnr_luma={row['psnr_luma']:.4f}  ssim_luma={row['ssim_luma']:.6f}  "
              f"psnr_rgb={row['psnr_rgb']:.4f}  dc_fp32={dc_fp32:.2e}")

    _write_csv(output_csv, rows)
    print(f"  Wrote {output_csv}")
    return rows


def evaluate_sparse_kernels(
    kernel_names: list[str],
    kernel_dir: Path,
    reference_model_path: Path,
    dataset_dir: Path,
    split: str,
    output_csv: Path,
    parity_json: Path | None = None,
) -> list[dict]:
    """Evaluate sparse weights.npy kernels using expand_sparse_weights + dense inference."""
    model = load_polyphase_model(reference_model_path)
    opts = PolyphaseOptions(backend="vectorized")
    rows = []
    parity_results = {}

    for kname in kernel_names:
        weights_path = kernel_dir / kname / "weights.npy"
        dc_path = kernel_dir / kname / "dc_response.json"
        if not weights_path.exists():
            print(f"  WARNING: {weights_path} not found, skipping")
            continue

        print(f"  Evaluating kernel {kname} ...")
        ks = get_kernel(kname)
        sparse_w = np.load(weights_path)  # (48, T, 4)

        # Expand to dense for existing dense inference
        radius = model.filter_size // 2  # e.g. 2 for filter_size=5
        dense_w = expand_sparse_weights(sparse_w, ks.offsets, radius=radius)

        # Evaluate quality
        metrics = evaluate_model_on_dataset(model, dense_w, dataset_dir, split, opts=opts)
        dc_fp32 = compute_dc_residual(sparse_w, np.float32)
        dc_fp64 = compute_dc_residual(sparse_w, np.float64)

        # Load dc_response.json for solver info if available
        solver_info = "unknown"
        dc_from_file = None
        if dc_path.exists():
            with open(dc_path) as f:
                dc_data = json.load(f)
            dc_from_file = dc_data.get("global_max_abs_deviation")
            solver_info = "S2 (dc-only)" if abs(dc_data.get("global_max_abs_deviation", 1.0)) < 1e-10 else "other"

        row = dict(
            model_id=kname,
            kernel=kname,
            taps=ks.tap_count,
            solver=solver_info,
            psnr_luma=round(metrics["psnr_luma"], 4),
            ssim_luma=round(metrics["ssim_luma"], 6),
            psnr_rgb=round(metrics["psnr_rgb"], 4),
            dc_residual_fp32=f"{dc_fp32:.6e}",
            dc_residual_fp64=f"{dc_fp64:.6e}",
            n_images=metrics["n_images"],
        )
        rows.append(row)
        print(f"    psnr_luma={row['psnr_luma']:.4f}  ssim_luma={row['ssim_luma']:.6f}  "
              f"psnr_rgb={row['psnr_rgb']:.4f}  dc_fp32={dc_fp32:.2e}")

        if parity_json is not None:
            parity_results[kname] = _compute_parity(model, sparse_w, dense_w, ks, dataset_dir, split)

    _write_csv(output_csv, rows)
    print(f"  Wrote {output_csv}")

    if parity_json is not None:
        with open(parity_json, "w") as f:
            json.dump(parity_results, f, indent=2)
        print(f"  Wrote {parity_json}")

    return rows


def _compute_parity(model, sparse_w, dense_w, ks, dataset_dir, split):
    """Compute scalar vs vectorized vs dense-expanded agreement on first test image."""
    from raisr.polyphase.sparse import filter_sparse, filter_sparse_scalar

    manifest = load_manifest(dataset_dir)
    entries = select_entries(manifest, split)
    if not entries:
        return {"error": "no test images"}

    e = entries[0]
    lr, hr = load_pair(dataset_dir, e, 2)
    ycc = rgb_to_ycbcr(lr)
    lr_y = np.asarray(ycc[..., 0], dtype=np.float64)
    cfg = model.config

    class DummyCounter:
        evaluations = 0
        def add(self, n): self.evaluations += n

    from raisr.polyphase.diagnostics import NullTimer, FeatureCounter
    counter = FeatureCounter()
    hash_map, _, _ = compute_hashes(lr_y, cfg, counter, NullTimer())

    scalar_out = filter_sparse_scalar(lr_y, hash_map, sparse_w, ks.offsets)
    vec_out = filter_sparse(lr_y, hash_map, sparse_w, ks.offsets)
    dense_out = filter_polyphase(lr_y, hash_map, dense_w, model.filter_size)

    scalar_vs_vec = float(np.max(np.abs(scalar_out - vec_out)))
    scalar_vs_dense = float(np.max(np.abs(scalar_out - dense_out)))
    vec_vs_dense = float(np.max(np.abs(vec_out - dense_out)))

    return dict(
        image=e["id"],
        scalar_vs_vectorized_max_abs=scalar_vs_vec,
        scalar_vs_dense_max_abs=scalar_vs_dense,
        vectorized_vs_dense_max_abs=vec_vs_dense,
        agree_1e10=scalar_vs_vec < 1e-10 and vec_vs_dense < 1e-10,
    )


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        if not rows:
            return
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 5.2 quality evaluation")
    parser.add_argument("--dataset", required=True, help="Dataset directory")
    parser.add_argument("--split", default="test", help="Dataset split to evaluate (default: test)")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--models", nargs="*", default=[], help=".npz PolyphaseModel files")
    parser.add_argument("--kernels", nargs="*", default=[],
                        help="Sparse kernel names (s9, d13, k17, n21, s25)")
    parser.add_argument("--kernel-dir", default="outputs/phase5/kernel_search",
                        help="Directory with kernel_name/weights.npy subdirs")
    parser.add_argument("--reference-model",
                        default="outputs/phase5/reference/r1/model.npz",
                        help="Reference model for sparse kernel evaluation")
    parser.add_argument("--parity-json", default=None,
                        help="Output JSON for scalar/vec/dense parity (kernel evaluation only)")
    parser.add_argument("--projection-json", default=None,
                        help="Output JSON for accumulator projection validation")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    output_csv = Path(args.output)

    if args.models:
        model_paths = [Path(p) for p in args.models]
        print(f"Evaluating {len(model_paths)} .npz models on {args.split} split ...")
        evaluate_npz_models(model_paths, dataset_dir, args.split, output_csv)

    if args.kernels:
        ref_model_path = Path(args.reference_model)
        if not ref_model_path.exists():
            print(f"ERROR: reference model not found: {ref_model_path}", file=sys.stderr)
            sys.exit(1)
        kernel_dir = Path(args.kernel_dir)
        parity_json = Path(args.parity_json) if args.parity_json else None
        print(f"Evaluating sparse kernels {args.kernels} on {args.split} split ...")
        evaluate_sparse_kernels(
            args.kernels,
            kernel_dir,
            ref_model_path,
            dataset_dir,
            args.split,
            output_csv,
            parity_json=parity_json,
        )


if __name__ == "__main__":
    main()
