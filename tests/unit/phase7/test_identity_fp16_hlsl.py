"""Phase 7 hardware-independent tests: stable identity, binary16 packing, subnormal handling, embedded/CBV generation, response."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from raisr.phase7 import fp16, hlsl, identity, response


def _weights(h=3, t=13, seed=1):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.2, (h, t, 4)).astype(np.float32)
    w[:, t // 2, :] += 1.0
    return w


# ---------------------------------------------------------------------------------------------------------- identity
def test_source_fingerprint_equals_sha256_of_little_endian_file_bytes():
    import hashlib
    w = _weights()
    assert identity.source_coefficient_fingerprint(w) == hashlib.sha256(w.astype("<f4").tobytes()).hexdigest()


def test_fingerprint_independent_of_memory_layout_and_dtype_byte_order():
    w = _weights()
    fortran = np.asfortranarray(w)
    big = w.astype(">f4")
    assert identity.source_coefficient_fingerprint(fortran) == identity.source_coefficient_fingerprint(w)
    assert identity.source_coefficient_fingerprint(big) == identity.source_coefficient_fingerprint(w)


def test_fingerprint_changes_with_one_ulp_and_with_axis_order():
    w = _weights()
    w2 = w.copy()
    w2[1, 2, 3] = np.nextafter(w2[1, 2, 3], np.float32(10))
    assert identity.source_coefficient_fingerprint(w2) != identity.source_coefficient_fingerprint(w)
    swapped = np.ascontiguousarray(w.transpose(1, 0, 2))
    assert identity.source_coefficient_fingerprint(swapped) != identity.source_coefficient_fingerprint(w)


@pytest.mark.parametrize("bad", [np.zeros((3, 13)), np.zeros((3, 13, 3), np.float32), np.zeros((0, 13, 4), np.float32),
                                 np.zeros((3, 13, 4), np.int32)])
def test_layout_validation(bad):
    with pytest.raises(identity.IdentityError):
        identity.canonical_coefficient_bytes(bad)


def test_non_finite_rejected():
    w = _weights()
    w[0, 0, 0] = np.nan
    with pytest.raises(identity.IdentityError):
        identity.canonical_coefficient_bytes(w)


def test_complete_model_identity_binds_metadata_and_coefficients():
    w = _weights()
    meta = {"kernel": "d13", "angle_bins": 8}
    a = identity.complete_model_fingerprint(w, meta)
    assert a == identity.complete_model_fingerprint(w, dict(reversed(list(meta.items()))))      # key order irrelevant
    assert a != identity.complete_model_fingerprint(w, {**meta, "angle_bins": 9})
    assert a != identity.source_coefficient_fingerprint(w)                                       # independent identifiers
    w2 = w.copy(); w2[0, 0, 0] += 1e-3
    assert a != identity.complete_model_fingerprint(w2, meta)


def test_shader_config_fingerprint_normalises_newlines():
    assert identity.shader_config_fingerprint("a\r\nb\n") == identity.shader_config_fingerprint("a\nb\n")


def test_five_identities_are_independent_and_historical_is_unverified(tmp_path):
    w = _weights()
    payload = fp16.pack_uint2(w)
    f = tmp_path / "x.dxil"; f.write_bytes(b"DXBC-test")
    m = identity.build_identity_manifest("T", w, {"k": 1}, payload, "#define A 1\n", f, historical_hash_fingerprint="123")
    ids = [v for v in m["identities"].values()]
    assert len(ids) == 5 and all(isinstance(v, str) and len(v) == 64 for v in ids) and len(set(ids)) == 5
    assert m["historical"]["identity"] == "UNVERIFIED" and m["historical"]["reproduction"] == "NOT_REPRODUCIBLE"
    json.dumps(m)                                                                                  # machine readable


def test_fingerprints_identical_across_separate_python_processes():
    """Regression for the Phase 7 defect: Python hash() is randomised per process; SHA-256 identities must not be."""
    code = textwrap.dedent("""
        import json, numpy as np
        from raisr.phase7 import identity, fp16
        rng = np.random.default_rng(42)
        w = rng.normal(0, 0.3, (5, 9, 4)).astype(np.float32)
        print(json.dumps(identity.build_identity_manifest("T", w, {"kernel": "s9"}, fp16.pack_uint2(w), "cfg", None)["identities"]))
    """)
    outs, hash_outs = set(), set()
    for seed in ("0", "1", "12345", "random"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        outs.add(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout)
        hash_outs.add(subprocess.run([sys.executable, "-c", "print(hash(b'raisr'))"], capture_output=True, text=True, env=env,
                                     check=True).stdout)
    assert len(outs) == 1
    assert len(hash_outs) > 1        # the premise: Python hash() really is process dependent (guards against a silent no-op test)


# -------------------------------------------------------------------------------------------------------------- binary16
def test_pack_unpack_roundtrip_matches_numpy_half_exactly():
    w = _weights(48, 13)
    payload = fp16.pack_uint2(w)
    assert len(payload) == 48 * 13 * 8
    back = fp16.unpack_uint2(payload, 48, 13)
    assert back.dtype == np.float32 and np.array_equal(back, w.astype(np.float16).astype(np.float32))


def test_phase_ordering_in_uint2_words():
    w = np.zeros((1, 1, 4), np.float32)
    w[0, 0] = [1.0, -2.0, 0.5, 3.0]
    x, y = np.frombuffer(fp16.pack_uint2(w), "<u4")
    assert x & 0xFFFF == 0x3C00 and x >> 16 == 0xC000       # phase0 = 1.0 (low), phase1 = -2.0 (high)
    assert y & 0xFFFF == 0x3800 and y >> 16 == 0x4200       # phase2 = 0.5 (low),  phase3 = 3.0 (high)


def test_element_index_is_hash_major_then_tap():
    w = _weights(2, 3)
    u = np.frombuffer(fp16.pack_uint2(w), "<u4").reshape(2, 3, 2)
    h = w.astype(np.float16).view(np.uint16).astype(np.uint32)
    assert u[1, 2, 0] == (h[1, 2, 0] | (h[1, 2, 1] << 16)) and u[1, 2, 1] == (h[1, 2, 2] | (h[1, 2, 3] << 16))


def test_independent_decoder_matches_numpy_for_every_binary16_pattern():
    bits = np.arange(65536, dtype=np.uint16)
    ref = fp16.decode_half_bits(bits)
    for b in range(65536):
        v = fp16.decode_half_reference(b)
        if np.isnan(v):
            assert np.isnan(ref[b])
        else:
            assert v == float(ref[b]), hex(b)


def test_subnormals_preserved_never_flushed():
    sub_val = np.float32(3 * 2.0 ** -24)                      # exact binary16 subnormal 0x0003
    w = np.zeros((2, 2, 4), np.float32)
    w[1, 0, 2] = sub_val
    w[0, 1, 3] = -np.float32(2.0 ** -24)
    w[0, 0, 0] = np.float32(2.0 ** -26)                        # below half the smallest subnormal -> rounds to zero
    cat = fp16.subnormal_catalogue(w)
    assert cat["subnormal_count"] == 2 and cat["flushed_to_zero_count"] == 1
    r = {(x["hash"], x["tap"], x["phase"]): x for x in cat["subnormal"]}
    e = r[(1, 0, 2)]
    assert e["fp16_bits"] == "0x0003" and e["decoded_fp32_value"] == float(sub_val) and e["packed_word"] == "y" and e["packed_half"] == "low"
    assert e["packed_element_index"] == 1 * 2 + 0
    assert r[(0, 1, 3)]["fp16_bits"] == "0x8001" and r[(0, 1, 3)]["packed_half"] == "high"
    back = fp16.unpack_uint2(fp16.pack_uint2(w), 2, 2)
    assert back[1, 0, 2] == sub_val and back[0, 1, 3] == -np.float32(2.0 ** -24)       # NOT silently replaced by zero


def test_overflow_is_an_error():
    w = np.full((1, 1, 4), 7e4, np.float32)
    with pytest.raises(fp16.Fp16Error):
        fp16.pack_uint2(w)


def test_conversion_error_bounded_by_half_ulp():
    w = _weights()
    st = fp16.conversion_stats(w)
    assert st["max_abs_error"] <= 2.0 ** -11 * float(np.abs(w).max()) * 1.0001


# ------------------------------------------------------------------------------------------------- embedded / constant buffer
def test_embedded_hlsl_roundtrip_exact_tap_and_phase_order():
    w = _weights(1, 13)
    text = hlsl.emit_embedded_hlsli(w, [(i - 6, 0) for i in range(13)], "T")
    back = hlsl.parse_embedded_hlsli(text)
    assert back.shape == (1, 13, 4) and np.array_equal(back, w)        # bit exact FP32
    assert identity.source_coefficient_fingerprint(back) == identity.source_coefficient_fingerprint(w)
    assert f"sha256: {identity.source_coefficient_fingerprint(w)}" in text


def test_embedded_rejects_multi_hash():
    with pytest.raises(ValueError):
        hlsl.emit_embedded_hlsli(_weights(2, 3))


@pytest.mark.parametrize("hashes,taps,payload,aligned", [(8, 13, 1664, 1792), (1, 13, 208, 256), (1, 9, 144, 256)])
def test_cbv_sizing_matches_specification(hashes, taps, payload, aligned):
    r = hlsl.cbv_layout(hashes, taps)
    assert r["payload_bytes"] == payload and r["aligned_cbv_bytes"] == aligned and r["fits_64k_limit"]


# --------------------------------------------------------------------------------------------------------------- response
def test_constant_response_unit_gain_filter_reproduces_input():
    taps = response.dense_offsets(5)
    w = np.zeros((2, 25, 4), np.float32)
    w[:, 12, :] = 1.0
    r = response.constant_image_response(w, taps, levels=(0.25, 0.75), natural_hash=0, size=8)
    for prec in ("fp64", "fp32"):
        assert r["summary"][prec]["worst_raw_luma_error"] < 1e-6
        assert r["summary"][prec]["worst_final_rgb_error"] < 1e-5


def test_constant_response_detects_dc_gain_error_and_phase_differences():
    taps = response.dense_offsets(3)
    w = np.zeros((1, 9, 4), np.float32)
    w[0, 4, :] = [1.0, 1.001, 0.999, 1.0]
    r = response.constant_image_response(w, taps, levels=(0.5,), size=8)
    s = r["summary"]["fp64"]
    assert s["worst_raw_luma_error"] == pytest.approx(0.0005, rel=1e-3)
    assert s["worst_phase_to_phase_difference"] == pytest.approx(0.001, rel=1e-3)
    assert s["worst_periodic_2x2_residual_energy"] > 0


def test_fp32_shader_like_matches_fp64_within_fp32_rounding():
    rng = np.random.default_rng(0)
    luma = rng.random((12, 15))
    offs = [(-2, 0), (-1, -1), (0, 0), (1, 1), (2, 0)]
    w = rng.normal(0, 0.3, (4, 5, 4)).astype(np.float32)
    hm = rng.integers(0, 4, luma.shape)
    from raisr.polyphase.inference import filter_polyphase_sparse
    ref = filter_polyphase_sparse(luma.astype(np.float32).astype(np.float64), hm, w.astype(np.float64), offs)
    got = response.filter_fp32_shader_like(luma, hm, w, offs)
    assert np.abs(got - ref).max() < 5e-6
