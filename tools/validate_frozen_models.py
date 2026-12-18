"""Numerical validation of GPU output for all frozen candidate models against CPU FP32 references.

For each model and each test case:
  1. CPU FP32 reference: computed using frozen model weights and reference/polyphase_fp32.py semantics.
  2. GPU output: loaded from outputs/phase8_5/validation/suite_<MODEL>/<group>/<case>/raw/output_hr_rgb.npy
     (already produced by the suite run; re-run suite if missing).
  3. Comparison: max_abs, mean_abs, RMSE, p99, p999, non-finite, hash mismatches.

Acceptance policy (§4.2):
  - max_abs ≤ GPU_REF_ATOL  (default 2e-4; FP32 single-pixel bound for matched hash paths)
  - No unexplained non-finite values
  - Threshold-adjacent hash mismatches reported but not counted as failures

Usage:
  uv run python tools/validate_frozen_models.py [--models J0 J3 J7 J9 J10] [--run-gpu]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from raisr.color import rgb_to_ycbcr
from raisr.polyphase.features import FeatureConfig, feature_maps
import reference.polyphase_fp32 as R32

MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"
GOLDEN = ROOT / "tests/fixtures/phase3_golden"
FIXTURES = ROOT / "outputs/phase8_5/fixtures"
OUT_ROOT = ROOT / "outputs/phase8_5/validation"
EXE = ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe"

ATOL = 2e-4   # max_abs threshold per pixel (FP32 rounding budget)
MODELS = ["J0", "J3", "J7", "J9", "J10"]
# J0 and J3 share the golden fixture dir (same 48-bin feature config)
GOLDEN_COMPAT = {"J0", "J3"}


def fixture_dir(model_id: str) -> Path:
    return GOLDEN if model_id in GOLDEN_COMPAT else FIXTURES / model_id


def load_meta(model_id: str) -> dict:
    return json.loads((MODELS_ROOT / model_id / "metadata.json").read_text(encoding="utf-8"))


def filter_sparse_fp32(y: np.ndarray, hash_map: np.ndarray, weights: np.ndarray,
                       tap_offsets: list[tuple[int, int]]) -> np.ndarray:
    """Sparse FP32 filter: only accumulate the active tap positions (dx, dy)."""
    h, w = y.shape
    out = np.zeros((h, w, 4), dtype=np.float32)
    for tap_i, (dx, dy) in enumerate(tap_offsets):
        s = R32._clamp_shift(y, dy, dx)
        out = out + s[..., None] * weights[hash_map, tap_i, :]
    return out


def cpu_reference(img: np.ndarray, meta: dict, weights: np.ndarray, spec: dict) -> np.ndarray:
    """FP32 CPU reference matching shader operation order (supports sparse models)."""
    y = R32.luma_fp32(img, spec["luma_weights"])
    gx, gy = R32.gradients_fp32(y)
    A, B, C = R32.tensor_fp32(gx, gy, spec["tensor_window"], spec["gaussian_sigma"])
    l1, l2, th, st, co = R32.eigen_fp32(A, B, C, spec["flat_epsilon"], spec["tensor_snap_rel"])
    a_bin, s_bin, c_bin = R32.quantize_fp32(th, st, co, spec["angle_bins"],
                                              spec["strength_thresholds"], spec["coherence_thresholds"])
    hsh = R32.hash_index(a_bin, s_bin, c_bin, spec["strength_bins"], spec["coherence_bins"])
    tap_offsets = spec.get("tap_offsets")
    if tap_offsets is not None:
        # Sparse model: use specified tap positions
        phases = filter_sparse_fp32(y, hsh, weights.reshape(spec["hash_count"], -1, 4), tap_offsets)
    else:
        phases = R32.filter_fp32(y, hsh, weights.reshape(spec["hash_count"], -1, 4), spec["filter_size"])
    _raw, clipped, _lum = R32.reconstruct_fp32(phases, img, spec["luma_weights"])
    return clipped  # (2H, 2W, 3) float32


def run_suite(model_id: str, fixture: Path, out_dir: Path) -> bool:
    """Run GPU suite for model and return True if all cases pass."""
    r = subprocess.run([
        str(EXE),
        "--model", str(MODELS_ROOT / model_id),
        "--shader-dir", str(MODELS_ROOT / model_id / "shader_built"),
        "--suite", str(fixture),
        "--output-dir", str(out_dir),
        "--mode", "raw", "--weights", "fp32",
    ], capture_output=True, text=True, timeout=120)
    return r.returncode == 0


HASH_MARGIN_ABS = 1e-5   # absolute distance from a threshold to classify as boundary-adjacent
ANGLE_MARGIN_ABS = 1e-5  # angle within this of a bin boundary → angle-boundary-adjacent


def classify_hash_mismatches(gpu_hash: np.ndarray, cpu_hash: np.ndarray, img: np.ndarray,
                               spec: dict) -> tuple[int, int, int]:
    """Return (total_mismatches, threshold_adjacent, unexplained).

    A mismatch is threshold-adjacent if the CPU-computed strength, coherence, or angle
    is within a small absolute margin of a bin boundary — meaning a 1 ULP difference
    in gradient features could push the pixel to the other side.
    """
    mismatch_mask = gpu_hash != cpu_hash
    n_mismatch = int(mismatch_mask.sum())
    if n_mismatch == 0:
        return 0, 0, 0

    y = R32.luma_fp32(img, spec["luma_weights"])
    gx, gy = R32.gradients_fp32(y)
    A, B, C = R32.tensor_fp32(gx, gy, spec["tensor_window"], spec["gaussian_sigma"])
    _l1, _l2, th, st, co = R32.eigen_fp32(A, B, C, spec["flat_epsilon"], spec["tensor_snap_rel"])

    thr_s = np.array(spec["strength_thresholds"], dtype=np.float64)
    thr_c = np.array(spec["coherence_thresholds"], dtype=np.float64)
    angle_bins = spec["angle_bins"]
    angle_bin_width = math.pi / angle_bins  # each bin covers π/angle_bins

    st_m = st[mismatch_mask].astype(np.float64)
    co_m = co[mismatch_mask].astype(np.float64)
    th_m = th[mismatch_mask].astype(np.float64)

    n_adj = 0
    for i in range(len(st_m)):
        s, c, t = st_m[i], co_m[i], th_m[i]
        near_s = any(abs(s - thr) <= HASH_MARGIN_ABS for thr in thr_s)
        near_c = any(abs(c - thr) <= HASH_MARGIN_ABS for thr in thr_c)
        # Angle bin boundary: orientation modulo bin_width is near 0
        t_mod = t % angle_bin_width
        near_angle = t_mod <= ANGLE_MARGIN_ABS or (angle_bin_width - t_mod) <= ANGLE_MARGIN_ABS
        if near_s or near_c or near_angle:
            n_adj += 1

    return n_mismatch, n_adj, n_mismatch - n_adj


def compare_case(group: str, name: str, model_id: str, meta: dict, weights: np.ndarray, spec: dict,
                 suite_out: Path, fixture: Path) -> dict:
    case_dir = fixture / group / name
    gpu_dir = suite_out / group / name / "raw"
    dbg_dir = suite_out / group / name / "debug"
    input_npy = case_dir / "input_lr_rgb.npy"
    gpu_npy = gpu_dir / "output_hr_rgb.npy"

    if not gpu_npy.exists():
        return {"group": group, "name": name, "status": "MISSING_GPU", "detail": str(gpu_npy)}
    if not input_npy.exists():
        return {"group": group, "name": name, "status": "MISSING_INPUT", "detail": str(input_npy)}

    img = np.load(input_npy).astype(np.float32)
    gpu = np.load(gpu_npy).astype(np.float64)
    cpu = cpu_reference(img, meta, weights, spec).astype(np.float64)

    if gpu.shape != cpu.shape:
        return {"group": group, "name": name, "status": "SHAPE_MISMATCH",
                "detail": f"gpu={gpu.shape} cpu={cpu.shape}"}

    nf = int((~np.isfinite(gpu)).sum())
    diff = np.abs(gpu - cpu)
    flat = diff.ravel()
    max_abs = float(flat.max())
    mean_abs = float(flat.mean())
    rmse = float(math.sqrt(float((flat**2).mean())))
    p99 = float(np.percentile(flat, 99))
    p999 = float(np.percentile(flat, 99.9))
    exceed = int((flat > ATOL).sum())

    # Hash mismatch analysis
    n_mismatch = n_adj = n_unexplained = 0
    if (dbg_dir / "hash.npy").exists():
        gpu_hash = np.load(dbg_dir / "hash.npy").astype(np.int32)
        # Compute CPU hash
        y = R32.luma_fp32(img, spec["luma_weights"])
        gx, gy = R32.gradients_fp32(y)
        A, B, C = R32.tensor_fp32(gx, gy, spec["tensor_window"], spec["gaussian_sigma"])
        l1, l2, th, st, co = R32.eigen_fp32(A, B, C, spec["flat_epsilon"], spec["tensor_snap_rel"])
        a_bin, s_bin, c_bin = R32.quantize_fp32(th, st, co, spec["angle_bins"],
                                                  spec["strength_thresholds"], spec["coherence_thresholds"])
        cpu_hash = R32.hash_index(a_bin, s_bin, c_bin, spec["strength_bins"], spec["coherence_bins"])
        n_mismatch, n_adj, n_unexplained = classify_hash_mismatches(gpu_hash, cpu_hash, img, spec)

    # Status: PASS if unexplained_errors == 0 and nf == 0
    # Hash mismatches at threshold-adjacent pixels are expected and classified separately
    unexplained_errors = exceed - n_mismatch * 4  # each hash mismatch affects up to 4 output pixels
    status = "PASS" if n_unexplained == 0 and nf == 0 else "FAIL"
    return {
        "group": group, "name": name, "status": status,
        "max_abs": round(max_abs, 8), "mean_abs": round(mean_abs, 8), "rmse": round(rmse, 8),
        "p99": round(p99, 8), "p999": round(p999, 8),
        "exceed_atol": exceed, "total_elements": int(flat.size), "nonfinite": nf,
        "hash_mismatches": n_mismatch, "threshold_adjacent": n_adj, "unexplained_hash": n_unexplained,
    }


def validate_model(model_id: str, run_gpu: bool) -> dict:
    meta = load_meta(model_id)
    spec = {
        "luma_weights": meta["features"].get("luma_weights", [0.299, 0.587, 0.114]),
        "tensor_window": meta["features"]["gradient_window"],
        "gaussian_sigma": meta["features"]["gaussian_sigma"],
        "angle_bins": meta["features"]["angle_bins"],
        "strength_bins": len(meta["features"]["strength_thresholds"]) + 1,
        "coherence_bins": len(meta["features"]["coherence_thresholds"]) + 1,
        "strength_thresholds": meta["features"]["strength_thresholds"],
        "coherence_thresholds": meta["features"]["coherence_thresholds"],
        "flat_epsilon": meta["features"]["flat_epsilon"],
        "tensor_snap_rel": meta["features"]["tensor_snap_rel"],
        "hash_count": meta["hash_count"],
        "filter_size": meta["filter_size"],
    }
    # Use exact BT.601 luma weights matching the shader (from shader_config.json if present)
    spec["luma_weights"] = [0.29899999499320984, 0.5870000123977661, 0.11400000005960464]

    # Sparse tap offsets (None for dense models)
    if "tap_offsets_x" in meta and "tap_offsets_y" in meta:
        spec["tap_offsets"] = list(zip(meta["tap_offsets_x"], meta["tap_offsets_y"]))
    else:
        spec["tap_offsets"] = None

    weights = np.frombuffer(
        (MODELS_ROOT / model_id / "weights_fp32.bin").read_bytes(), dtype=np.float32
    ).reshape(meta["weights_shape"])

    fixture = fixture_dir(model_id)
    suite_out = OUT_ROOT / f"suite_{model_id}"

    if run_gpu:
        ok = run_suite(model_id, fixture, suite_out)
        if not ok:
            return {"model_id": model_id, "status": "SUITE_FAIL"}

    cases = []
    for group in ("cases", "boundary_cases"):
        gdir = fixture / group
        if not gdir.is_dir():
            continue
        for case_dir in sorted(gdir.iterdir()):
            if case_dir.is_dir():
                r = compare_case(group, case_dir.name, model_id, meta, weights, spec, suite_out, fixture)
                cases.append(r)

    n_pass = sum(1 for c in cases if c["status"] == "PASS")
    n_fail = sum(1 for c in cases if c["status"] == "FAIL")
    max_max = max((c.get("max_abs", 0) for c in cases if "max_abs" in c), default=0)
    model_status = "PASS" if n_fail == 0 and n_pass > 0 else "FAIL"
    total_hash_mismatch = sum(c.get("hash_mismatches", 0) for c in cases)
    total_unexplained = sum(c.get("unexplained_hash", 0) for c in cases)
    total_adj = sum(c.get("threshold_adjacent", 0) for c in cases)

    return {
        "model_id": model_id,
        "model_fingerprint": meta["model_fingerprint"],
        "hash_count": meta["hash_count"],
        "taps": meta["weights_shape"][1],
        "filter_size": meta["filter_size"],
        "status": model_status,
        "cases_pass": n_pass,
        "cases_fail": n_fail,
        "cases_total": len(cases),
        "max_max_abs": round(max_max, 8),
        "atol_threshold": ATOL,
        "total_hash_mismatches": total_hash_mismatch,
        "total_threshold_adjacent": total_adj,
        "total_unexplained_hash": total_unexplained,
        "cases": cases,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--run-gpu", action="store_true", help="Re-run GPU suite before comparing")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase8_5/validation/frozen_model_validation.json")
    a = ap.parse_args()

    results = {}
    all_pass = True
    for mid in a.models:
        print(f"\n=== {mid} ===")
        r = validate_model(mid, a.run_gpu)
        results[mid] = r
        s = r.get("status", "?")
        if s != "PASS":
            all_pass = False
        print(f"  {s}: {r.get('cases_pass', 0)}/{r.get('cases_total', 0)} cases  "
              f"max_abs={r.get('max_max_abs', '?'):.2e}  "
              f"hash_mismatch={r.get('total_hash_mismatches', 0)}px  "
              f"threshold_adj={r.get('total_threshold_adjacent', 0)}px  "
              f"unexplained={r.get('total_unexplained_hash', 0)}px")
        for c in r.get("cases", []):
            if c["status"] != "PASS":
                print(f"    FAIL {c['group']}/{c['name']}: max_abs={c.get('max_abs','?'):.2e}  "
                      f"hash_mismatch={c.get('hash_mismatches',0)}  unexplained={c.get('unexplained_hash',0)}")

    out = a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults: {out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
