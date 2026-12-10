"""Ordinary IEEE binary16 coefficient packing (no normalisation, no correction, no flush-to-zero).

Packed layout: one ``uint2`` per (hash, tap) element, element index = ``hash * taps + tap``::

    x = bits(phase0) | bits(phase1) << 16        y = bits(phase2) | bits(phase3) << 16

Eight bytes per element, little-endian.  HLSL (``StructuredBuffer<uint2>``, stride 8)::

    float4(f16tof32(p.x & 0xFFFF), f16tof32(p.x >> 16), f16tof32(p.y & 0xFFFF), f16tof32(p.y >> 16))
"""
from __future__ import annotations

import numpy as np

from .identity import PHASES, _check_layout

FP16_MIN_NORMAL = 2.0 ** -14
FP16_MIN_SUBNORMAL = 2.0 ** -24


class Fp16Error(ValueError):
    pass


def to_half_bits(weights: np.ndarray) -> np.ndarray:
    """FP32 -> binary16 bit patterns (uint16), round-to-nearest-even.  Raises on overflow to infinity."""
    w = np.asarray(weights)
    _check_layout(w)
    w32 = np.ascontiguousarray(w.astype("<f4"))
    with np.errstate(over="ignore"):
        h = w32.astype("<f2")
    if not np.isfinite(h).all():
        raise Fp16Error("coefficient overflows binary16")
    return h.view("<u2")


def decode_half_bits(bits: np.ndarray) -> np.ndarray:
    """binary16 bit patterns -> FP32 (exact; every binary16 value is representable in binary32)."""
    return np.ascontiguousarray(bits, dtype="<u2").view("<f2").astype("<f4")


def pack_uint2(weights: np.ndarray) -> bytes:
    bits = to_half_bits(weights).astype("<u4")                    # (H, T, 4)
    x = bits[..., 0] | (bits[..., 1] << 16)
    y = bits[..., 2] | (bits[..., 3] << 16)
    packed = np.stack([x, y], axis=-1).reshape(-1, 2).astype("<u4")
    return packed.tobytes(order="C")


def unpack_uint2(payload: bytes, hashes: int, taps: int) -> np.ndarray:
    """Inverse of :func:`pack_uint2`; returns FP32 ``[hash][tap][phase]``."""
    if len(payload) != hashes * taps * 8:
        raise Fp16Error(f"payload is {len(payload)} bytes, expected {hashes * taps * 8}")
    u = np.frombuffer(payload, dtype="<u4").reshape(hashes, taps, 2)
    bits = np.stack([u[..., 0] & 0xFFFF, u[..., 0] >> 16, u[..., 1] & 0xFFFF, u[..., 1] >> 16], axis=-1).astype("<u2")
    return decode_half_bits(bits)


def decode_half_reference(bits: int) -> float:
    """Independent pure-Python binary16 decoder (no numpy ``float16``) used to cross-check hardware ``f16tof32``."""
    s = -1.0 if bits & 0x8000 else 1.0
    e = (bits >> 10) & 0x1F
    m = bits & 0x3FF
    if e == 0:
        return s * m * 2.0 ** -24              # zero and subnormals
    if e == 0x1F:
        return s * float("inf") if m == 0 else float("nan")
    return s * (1.0 + m / 1024.0) * 2.0 ** (e - 15)


def subnormal_catalogue(weights: np.ndarray) -> dict:
    """Every coefficient that becomes a binary16 subnormal (or would flush to zero), with its exact location."""
    w32 = np.ascontiguousarray(np.asarray(weights).astype("<f4"))
    _check_layout(w32)
    bits = to_half_bits(w32)
    dec = decode_half_bits(bits)
    exp = (bits >> 10) & 0x1F
    man = bits & 0x3FF
    sub = (exp == 0) & (man != 0)
    flushed = (exp == 0) & (man == 0) & (w32 != 0)
    f32_bits = w32.view("<u4")

    def rows(mask):
        out = []
        for h, t, p in zip(*np.nonzero(mask)):
            out.append({
                "hash": int(h), "tap": int(t), "phase": int(p),
                "fp32_value": float(w32[h, t, p]),
                "fp32_bits": f"0x{int(f32_bits[h, t, p]):08X}",
                "fp16_bits": f"0x{int(bits[h, t, p]):04X}",
                "decoded_fp32_value": float(dec[h, t, p]),
                "decoded_fp32_bits": f"0x{int(dec.view('<u4')[h, t, p]):08X}",
                "abs_error": float(abs(float(w32[h, t, p]) - float(dec[h, t, p]))),
                "packed_element_index": int(h * w32.shape[1] + t),
                "packed_word": "y" if p >= 2 else "x",
                "packed_half": "high" if p % 2 else "low",
            })
        return out

    return {"subnormal": rows(sub), "flushed_to_zero": rows(flushed),
            "subnormal_count": int(sub.sum()), "flushed_to_zero_count": int(flushed.sum())}


def conversion_stats(weights: np.ndarray) -> dict:
    w32 = np.ascontiguousarray(np.asarray(weights).astype("<f4"))
    dec = decode_half_bits(to_half_bits(w32))
    err = np.abs(w32.astype(np.float64) - dec.astype(np.float64))
    return {"max_abs_error": float(err.max()), "mean_abs_error": float(err.mean()),
            "rms_error": float(np.sqrt((err ** 2).mean())), "count": int(w32.size)}
