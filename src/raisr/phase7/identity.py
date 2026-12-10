"""Stable SHA-256 identities for Phase 7 artefacts (docs/phase7_report.md, "Stable identity").

Five INDEPENDENT identifiers are maintained.  None depends on Python's per-process ``hash()`` randomisation.

1. ``source_coefficients``  SHA-256 of the canonical FP32 coefficient bytes.
2. ``complete_model``       SHA-256 of canonical JSON that binds (1) to the model configuration (kernel, bins, thresholds, ...).
3. ``packed_fp16_payload``  SHA-256 of the derived uint2-per-element binary16 payload.
4. ``shader_config``        SHA-256 of the generated HLSL configuration text (newlines normalised to LF).
5. ``shader_bytecode``      SHA-256 of the compiled DXIL container bytes.

Canonical coefficient representation: little-endian IEEE binary32, C-contiguous, logical layout ``[hash][tap][phase]``
with ``phase == 4``.  The byte stream is exactly what ``weights_fp32.bin`` holds, so identity (1) equals the file's SHA-256.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SCHEMA = "raisr.phase7.identity/1"
PHASES = 4


class IdentityError(ValueError):
    pass


def _check_layout(weights: np.ndarray) -> None:
    if weights.ndim != 3 or weights.shape[2] != PHASES:
        raise IdentityError(f"coefficients must have logical layout [hash][tap][phase=4], got shape {weights.shape}")
    if weights.shape[0] < 1 or weights.shape[1] < 1:
        raise IdentityError(f"empty coefficient table {weights.shape}")


def canonical_coefficient_bytes(weights: np.ndarray) -> bytes:
    """Little-endian FP32, C-contiguous, ``[hash][tap][phase]``.  Rejects non-finite values and wrong layouts.

    The cast to FP32 is exact for FP32 input; FP64 input is rounded to nearest-even (documented, not hidden).
    """
    w = np.asarray(weights)
    _check_layout(w)
    if not np.issubdtype(w.dtype, np.floating):
        raise IdentityError(f"coefficients must be floating point, got {w.dtype}")
    w32 = np.ascontiguousarray(w.astype("<f4"))
    if not np.isfinite(w32).all():
        raise IdentityError("non-finite coefficient")
    return w32.tobytes(order="C")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_coefficient_fingerprint(weights: np.ndarray) -> str:
    return sha256_hex(canonical_coefficient_bytes(weights))


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON: sorted keys, no whitespace, ASCII only, finite numbers only."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def complete_model_fingerprint(weights: np.ndarray, metadata: Mapping[str, Any]) -> str:
    """Binds the coefficient identity and the configuration (kernel, bin counts, thresholds, ...) into one digest."""
    w = np.asarray(weights)
    doc = {
        "schema": SCHEMA,
        "coefficients": {
            "sha256": source_coefficient_fingerprint(w),
            "shape": list(w.shape),
            "dtype": "<f4",
            "layout": "[hash][tap][phase]",
        },
        "metadata": dict(metadata),
    }
    return sha256_hex(canonical_json(doc))


def packed_payload_fingerprint(payload: bytes) -> str:
    return sha256_hex(payload)


def shader_config_fingerprint(text: str) -> str:
    """SHA-256 of generated HLSL/JSON configuration text with CRLF/CR normalised to LF (platform independent)."""
    return sha256_hex(text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8"))


def file_fingerprint(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_identity_manifest(model_id: str, weights: np.ndarray, metadata: Mapping[str, Any], packed_payload: bytes | None = None,
                            shader_config_text: str | None = None, bytecode_path: str | Path | None = None,
                            historical_hash_fingerprint: str | None = None) -> dict:
    """Machine-readable manifest; FULL digests only (truncate for display elsewhere).

    ``historical_hash_fingerprint`` is the legacy process-dependent integer recorded by Phase 5.  It is carried verbatim as an
    UNVERIFIED label and is never compared with anything: it cannot be reproduced (see ``historical_status``).
    """
    w = np.asarray(weights)
    m: dict[str, Any] = {
        "schema": SCHEMA,
        "model_id": model_id,
        "shape": list(w.shape),
        "identities": {
            "source_coefficients_sha256": source_coefficient_fingerprint(w),
            "complete_model_sha256": complete_model_fingerprint(w, metadata),
            "packed_fp16_payload_sha256": packed_payload_fingerprint(packed_payload) if packed_payload is not None else None,
            "shader_config_sha256": shader_config_fingerprint(shader_config_text) if shader_config_text is not None else None,
            "shader_bytecode_sha256": file_fingerprint(bytecode_path) if bytecode_path is not None else None,
        },
        "metadata": dict(metadata),
        "historical": {
            "recorded_label": historical_hash_fingerprint,
            "reproduction": "NOT_REPRODUCIBLE",
            "identity": "UNVERIFIED",
            "reason": "recorded with Python hash() under an unrecorded PYTHONHASHSEED; matching shape/dtype/DC does not establish identical content",
        },
    }
    return m
