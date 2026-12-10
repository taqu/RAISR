"""Model-specific GPU validation fixtures for the Phase 7 coefficient representations.  NO D3D12 adapter is needed to generate them.

Per model the generator writes (``<out>/<model_id>/``):

    manifest.json                 full SHA-256 identities, shapes, tolerances, case list, representation sizes, provenance of every stimulus
    weights_fp32.bin              canonical little-endian FP32 ``[hash][tap][phase]`` (identity 1)
    weights_fp16_packed.bin       uint2-per-element binary16 payload (identity 3)
    weights_fp16_decoded_fp32.bin the decoded packed values as FP32 (expected ``f16tof32`` output, bit exact)
    subnormals.json               exact (hash, tap, phase, FP32 value, binary16 bits, decoded value) of every subnormal / flushed coefficient
    constant_response.json        actual constant-image reconstruction (fp64 CPU reference and FP32 shader-like), natural and forced hashes
    model_fp16_decoded/           (dense Phase 2 exports only) a loadable export whose FP32 table is the decoded binary16 values: the
                                  oracle for "packed shader == FP32 shader on decoded coefficients" bit-identity on a device
    cases/<name>/                 input_lr_rgb.npy, hash.npy, fixed_hash_orig_fp32.npz, fixed_hash_quantized_fp32.npz, fixed_hash_quantized_fp64.npz

References are computed with the FP32 shader-order reference (``reference/polyphase_fp32.py``; sequential tap accumulation, no FMA) and
an FP64 reference.  They are CPU references, not bit-exact GPU emulations (a GPU ``mad`` may fuse).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from . import fp16, hlsl, identity, response

ROOT = Path(__file__).resolve().parents[3]

# Tolerances inherited from the Phase 3 numerical validation contract (tools/compare_gpu_reference.py TOL): (atol, rtol).
TOLERANCES = {"fixed_hash_phases": (1e-5, 1e-5), "fixed_hash_rgb": (2e-5, 1e-5)}

RETAINED = {  # id -> (kernel, angle_bins, strength_bins, coherence_bins); from the Phase 5/6 candidate table
    "J0": ("s25", 8, 3, 2), "J3": ("d13", 8, 3, 2), "J7": ("d13", 8, 1, 1), "J9": ("d13", 1, 1, 1), "J10": ("s9", 1, 1, 1),
}


def _r32():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from reference import polyphase_fp32 as R32
    return R32


def _save_npz(path: Path, **arrs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.ascontiguousarray(v) for k, v in arrs.items()})


def fixed_hash_reference(rgb32: np.ndarray, hash_map: np.ndarray, weights32: np.ndarray, offsets) -> dict:
    """FP32 shader-order fixed-hash reference: raw luma phases, unclipped and clipped final RGB."""
    R32 = _r32()
    rgb32 = np.asarray(rgb32, np.float32)
    y = R32.luma_fp32(rgb32)
    phases = response.filter_fp32_shader_like(y, hash_map, weights32, offsets)
    raw, clipped, lum = R32.reconstruct_fp32(phases, rgb32)
    return dict(raw_output_phases=phases, output_hr_luma=lum, output_hr_rgb_unclipped=raw, output_hr_rgb=clipped)


def fixed_hash_reference_fp64(rgb32: np.ndarray, hash_map: np.ndarray, weights: np.ndarray, offsets) -> dict:
    from ..polyphase.sparse import filter_sparse
    from ..color import rgb_to_ycbcr
    y = rgb_to_ycbcr(np.asarray(rgb32, np.float64))[..., 0]
    return dict(raw_output_phases=filter_sparse(y, hash_map, np.asarray(weights, np.float64), offsets))


def _constant_cases(rng: np.random.Generator) -> dict[str, np.ndarray]:
    out = {}
    for lv in (0.0, 0.25, 0.5, 0.75, 1.0):
        out[f"const_{str(lv).replace('.', 'p')}_9x11"] = np.full((11, 9, 3), lv, np.float32)
    return out


def collect_images(image_root: Path | None, rng: np.random.Generator) -> dict[str, tuple[np.ndarray, np.ndarray | None, str]]:
    """name -> (rgb float32, cpu hash map or None, group).  Images come from the Phase 3 golden library when available."""
    cases: dict[str, tuple[np.ndarray, np.ndarray | None, str]] = {}
    if image_root is not None:
        for group in ("cases", "boundary_cases"):
            for d in sorted((image_root / group).glob("*")) if (image_root / group).is_dir() else []:
                f = d / "input_lr_rgb.npy"
                if f.is_file():
                    h = d / "hash.npy"
                    cases[f"{group}/{d.name}"] = (np.load(f).astype(np.float32), np.load(h) if h.is_file() else None, group)
    for n, im in _constant_cases(rng).items():
        cases[f"constant/{n}"] = (im, None, "constant")
    return cases


def generate_model_fixtures(model_id: str, weights: np.ndarray, offsets: Sequence[tuple[int, int]], out_root: Path, *, metadata: dict,
                            image_root: Path | None = None, export_dir: Path | None = None, natural_hash: int | None = None,
                            cpu_hash_hashcount: int | None = None, seed: int = 7, historical_label: str | None = None) -> dict:
    """Generate every hardware-independent fixture for one model and return the manifest (also written to manifest.json)."""
    w32 = np.ascontiguousarray(np.asarray(weights).astype("<f4"))
    H, T, _ = w32.shape
    if T != len(offsets):
        raise ValueError(f"{model_id}: {T} taps but {len(offsets)} offsets")
    out = Path(out_root) / model_id
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rng = np.random.default_rng(seed)

    canon = identity.canonical_coefficient_bytes(w32)
    (out / "weights_fp32.bin").write_bytes(canon)
    payload = fp16.pack_uint2(w32)
    (out / "weights_fp16_packed.bin").write_bytes(payload)
    decoded = fp16.unpack_uint2(payload, H, T)
    (out / "weights_fp16_decoded_fp32.bin").write_bytes(np.ascontiguousarray(decoded.astype("<f4")).tobytes())
    cat = fp16.subnormal_catalogue(w32)
    (out / "subnormals.json").write_text(json.dumps(cat, indent=2), encoding="utf-8")

    decoded_export = None
    if export_dir is not None:
        decoded_export = out / "model_fp16_decoded"
        decoded_export.mkdir()
        md = json.loads((Path(export_dir) / "metadata.json").read_text(encoding="utf-8"))
        wb = np.ascontiguousarray(decoded.astype("<f4")).tobytes()
        md["weights_sha256"] = identity.sha256_hex(wb)
        md["model_fingerprint"] = identity.complete_model_fingerprint(decoded, {"derived_from": "binary16 decode of " + identity.source_coefficient_fingerprint(w32)})
        md["note"] = "DERIVED ORACLE: FP32 table = decoded binary16 coefficients (Phase 7). Not a retrained or normalised model."
        (decoded_export / md["weights_file"]).write_bytes(wb)
        (decoded_export / "metadata.json").write_text(json.dumps(md, indent=2), encoding="utf-8")

    resp = response.constant_image_response(w32, offsets, natural_hash=natural_hash)
    (out / "constant_response.json").write_text(json.dumps(resp, indent=1), encoding="utf-8")
    resp_q = response.constant_image_response(decoded, offsets, natural_hash=natural_hash)
    (out / "constant_response_quantized.json").write_text(json.dumps(resp_q, indent=1), encoding="utf-8")

    cases_meta = []
    for name, (rgb, cpu_hash, group) in collect_images(image_root, rng).items():
        # CPU feature hashes only describe a model whose hash space matches the one they were computed in.
        use_cpu = cpu_hash is not None and cpu_hash.shape == rgb.shape[:2] and cpu_hash_hashcount == H and int(cpu_hash.max()) < H
        if use_cpu:
            hm, src = cpu_hash.astype(np.uint32), "cpu_reference_feature_hash(phase3_golden, 48-hash space)"
        else:
            hm, src = rng.integers(0, H, rgb.shape[:2]).astype(np.uint32), "uniform_random_stimulus(not a CPU feature hash)"
        d = out / "cases" / name
        d.mkdir(parents=True)
        np.save(d / "input_lr_rgb.npy", rgb)
        np.save(d / "hash.npy", hm)
        hmi = hm.astype(np.int64)
        _save_npz(d / "fixed_hash_orig_fp32.npz", **fixed_hash_reference(rgb, hmi, w32, offsets))
        _save_npz(d / "fixed_hash_quantized_fp32.npz", **fixed_hash_reference(rgb, hmi, decoded, offsets))
        _save_npz(d / "fixed_hash_quantized_fp64.npz", **fixed_hash_reference_fp64(rgb, hmi, decoded, offsets))
        cases_meta.append({"name": name, "group": group, "lr_width": int(rgb.shape[1]), "lr_height": int(rgb.shape[0]), "hash_source": src,
                           "full_8x8_groups": bool(rgb.shape[1] % 8 == 0 and rgb.shape[0] % 8 == 0)})

    manifest = identity.build_identity_manifest(model_id, w32, metadata, payload, None, None, historical_label)
    manifest.update({
        "fixture_schema": "raisr.phase7.fixtures/1",
        "hardware_required_to_generate": False,
        "representations": {
            "fp32_structured": {"bytes": H * T * 16, "element_stride": 16},
            "packed_fp16": {"bytes": len(payload), "element_stride": 8, "payload_sha256": identity.packed_payload_fingerprint(payload)},
            "fp32_cbv": hlsl.cbv_layout(H, T) if H * T * 16 <= hlsl.CBV_MAX_BYTES else {"payload_bytes": H * T * 16, "fits_64k_limit": False},
            "embedded_fp32": "available" if H == 1 else "not_applicable(hash_count>1)",
        },
        "fp16_conversion": fp16.conversion_stats(w32),
        "subnormal_count": cat["subnormal_count"], "flushed_to_zero_count": cat["flushed_to_zero_count"],
        "tolerances": {k: {"atol": a, "rtol": r} for k, (a, r) in TOLERANCES.items()},
        "tolerance_basis": "Phase 3 numerical validation contract (tools/compare_gpu_reference.py)",
        "reference": "FP32 shader-order (sequential tap accumulation, no FMA) and FP64; CPU references, not bit-exact GPU emulation",
        "decoded_oracle_export": "model_fp16_decoded" if decoded_export else None,
        "natural_flat_hash": natural_hash, "kernel_offsets": [list(o) for o in offsets],
        "cases": cases_meta,
    })
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
