"""Staged CPU/GPU numerical comparison for the Phase 3 HLSL prototype.

    raisr_gpu_test --suite tests/fixtures/phase3_golden --output-dir outputs/phase3/gpu_run ...
    raisr_gpu_test --probe tensor  --probe-input tests/fixtures/phase3_golden/threshold_probes/tensor_probes_input.npy  --output-dir outputs/phase3/gpu_run/probes
    raisr_gpu_test --probe feature --probe-input tests/fixtures/phase3_golden/threshold_probes/feature_probes_input.npy --output-dir outputs/phase3/gpu_run/probes
    uv run python tools/compare_gpu_reference.py --reference tests/fixtures/phase3_golden --gpu-output outputs/phase3/gpu_run --output outputs/phase3/validation

Stages (docs/shader_numerical_validation.md): B fixed-hash filtering, C feature extraction, D/E hash agreement + classification of every mismatch,
E full-pipeline output, F boundary cases, threshold / tensor probes. The tolerances are the provisional engineering targets of the Phase 3 brief
(not measured Phase 2 results); a tolerance is never relaxed here to make a test pass.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

TOL = dict(  # (atol, rtol)
    input_lr_luma=(2e-6, 1e-5), gradient_x=(2e-6, 1e-5), gradient_y=(2e-6, 1e-5), tensor_abc=(2e-6, 1e-5),
    fixed_hash_phases=(1e-5, 1e-5), fixed_hash_rgb=(2e-5, 1e-5), matching_hash_phases=(1e-5, 1e-5), matching_hash_rgb=(2e-5, 1e-5))
EPS32 = float(np.finfo(np.float32).eps)


def stats(gpu: np.ndarray, ref: np.ndarray, atol: float, rtol: float) -> dict:
    g, r = gpu.astype(np.float64), ref.astype(np.float64)
    if g.shape != r.shape:
        return dict(n=int(g.size), error=f"shape mismatch gpu {g.shape} ref {r.shape}", exceed=int(g.size), nonfinite=0, max_abs=float("nan"))
    d = np.abs(g - r)
    nf = int((~np.isfinite(g)).sum())
    ok = d <= atol + rtol * np.abs(r)
    flat = d.ravel() if d.size else np.zeros(1)
    return dict(n=int(d.size), max_abs=float(flat.max()), mean_abs=float(flat.mean()), rmse=float(math.sqrt(float((flat ** 2).mean()))),
                max_rel=float((d / np.maximum(np.abs(r), atol)).max()) if d.size else 0.0, p50=float(np.percentile(flat, 50)),
                p99=float(np.percentile(flat, 99)), p999=float(np.percentile(flat, 99.9)), exceed=int((~ok).sum()), nonfinite=nf)


def case_dirs(root: Path):
    for group in ("cases", "boundary_cases"):
        if (root / group).is_dir():
            for d in sorted((root / group).iterdir()):
                if d.is_dir():
                    yield group, d.name, d


def circ_dist(a, b):
    d = np.abs(a - b)
    return np.minimum(d, math.pi - d)


def classify(i, ref, gpu, bins_ref, bins_gpu, spec) -> tuple[str, dict]:
    """Classify one hash mismatch. ref/gpu: dict of feature arrays at the pixel. Returns (class, distances)."""
    nb = spec["angle_bins"]
    thr_s = np.array(spec["strength_thresholds"], dtype=np.float64)
    thr_c = np.array(spec["coherence_thresholds"], dtype=np.float64)
    th_r, th_g = ref["orientation"], gpu["orientation"]
    s_r, s_g, c_r, c_g = ref["strength"], gpu["strength"], ref["coherence"], gpu["coherence"]
    tr = ref["A"] + ref["C"]
    dist = {}
    # distance of the reference orientation to the nearest angle-bin boundary (k*pi/nb, circular)
    bnd = np.arange(nb + 1) * math.pi / nb
    dist["angle_boundary"] = float(np.min(np.abs(bnd - th_r)))
    dist["strength_boundary_rel"] = float(np.min(np.abs(thr_s - s_r) / thr_s)) if thr_s.size else float("inf")
    dist["coherence_boundary_abs"] = float(np.min(np.abs(thr_c - c_r))) if thr_c.size else float("inf")
    flat = (ref["lambda1"] <= 4 * spec["flat_epsilon"] and ref["lambda1"] >= 0.25 * spec["flat_epsilon"]) or (s_r == 0) != (s_g == 0)
    iso = tr > 0 and (abs(ref["A"] - ref["C"]) <= 1e-4 * tr and abs(ref["B"]) <= 1e-4 * tr)
    if bins_ref[1] != bins_gpu[1]:
        bd = float(np.min(np.abs(thr_s - s_r)))
        if flat: return "Flat-region policy", dist
        if bd <= abs(s_g - s_r) + 8 * EPS32 * abs(s_r): return "Strength boundary", dist
    if bins_ref[2] != bins_gpu[2]:
        bd = float(np.min(np.abs(thr_c - c_r)))
        if bd <= abs(c_g - c_r) + 8 * EPS32: return "Coherence boundary", dist
    if bins_ref[0] != bins_gpu[0]:
        if iso: return "Degenerate orientation", dist
        d_theta = float(circ_dist(th_r, th_g))
        near = float(np.min(np.abs(bnd - th_r)))
        near_g = float(np.min(np.abs(bnd - th_g)))
        if min(near, near_g) <= d_theta + 8 * EPS32 * math.pi: return "Angle boundary", dist
    if flat: return "Flat-region policy", dist
    return "Unexpected mismatch", dist


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--gpu-output", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    ref_root, gpu_root, out = Path(a.reference), Path(a.gpu_output), Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ref_root / "metadata.json").read_text(encoding="utf-8"))
    spec = meta["shader_spec"]
    spec["flat_epsilon"] = float(spec["flat_epsilon"])

    rows_fixed, rows_feat, rows_out, rows_mis, rows_bnd, rows_probe = [], [], [], [], [], []
    summary: dict = dict(reference=str(ref_root), gpu_output=str(gpu_root), tolerances={k: dict(atol=v[0], rtol=v[1]) for k, v in TOL.items()}, stages={})
    tot = dict(pixels=0, hash_mismatch=0, classes={}, fixed_exceed=0, feature_exceed=0, matching_exceed=0, nonfinite=0, cases=0, cases_missing=0)
    pix_vs_fp32 = dict(pixels=0, mismatch=0)

    for group, name, d in case_dirs(ref_root):
        g = gpu_root / group / name
        if not (g / "debug" / "hash.npy").exists():
            tot["cases_missing"] += 1
            continue
        tot["cases"] += 1
        m64 = np.load(d / "fp64_master.npz"); c64 = np.load(d / "fp64_fp32coef.npz"); s32 = np.load(d / "fp32_shader.npz")
        gd = {k: np.load(g / "debug" / f"{k}.npy") for k in ("input_lr_luma", "gradient_x", "gradient_y", "tensor_abc", "eigenvalues", "orientation", "strength", "coherence",
                                                          "angle_bin", "strength_bin", "coherence_bin", "hash", "raw_output_phases", "output_hr_luma", "output_hr_rgb_unclipped", "output_hr_rgb")}
        gf = {k: np.load(g / "fixed_hash" / f"{k}.npy") for k in ("raw_output_phases", "output_hr_rgb_unclipped", "output_hr_rgb", "hash")}
        raw_rgb = np.load(g / "raw" / "output_hr_rgb.npy")
        rows = rows_bnd if group == "boundary_cases" else rows_feat

        # ---- Stage B: fixed-hash filtering (CPU: FP64 arithmetic, FP32 coefficients, FP64 hash map) -----------------------------
        for key, ref_arr, tkey in (("raw_output_phases", c64["raw_output_phases"], "fixed_hash_phases"), ("output_hr_rgb_unclipped", c64["output_hr_rgb_unclipped"], "fixed_hash_rgb")):
            st = stats(gf[key], ref_arr, *TOL[tkey])
            rows_fixed.append(dict(group=group, case=name, quantity=key, **st)); tot["fixed_exceed"] += st["exceed"]; tot["nonfinite"] += st["nonfinite"]
        if not np.array_equal(gf["hash"], np.load(d / "hash.npy").astype(np.uint32)):
            tot["fixed_exceed"] += 1
            rows_fixed.append(dict(group=group, case=name, quantity="hash_roundtrip", exceed=1, error="fixed-hash input hash not reproduced"))
        # ---- Stage C: feature extraction ------------------------------------------------------------------------------------
        for key in ("input_lr_luma", "gradient_x", "gradient_y", "tensor_abc"):
            st = stats(gd[key], m64[key], *TOL[key]); r = dict(group=group, case=name, quantity=key, vs="fp64_master", **st)
            rows_feat.append(r); tot["feature_exceed"] += st["exceed"]; tot["nonfinite"] += st["nonfinite"]
            st32 = stats(gd[key], s32[key], *TOL[key]); rows_feat.append(dict(group=group, case=name, quantity=key, vs="fp32_shader", **st32))
        for key in ("eigenvalues", "orientation", "strength", "coherence"):
            st = stats(gd[key], m64[key], 2e-6, 1e-5)      # reported, not gated: feature sensitivity near rank-one / flat tensors is characterised, not hidden
            rows_feat.append(dict(group=group, case=name, quantity=key, vs="fp64_master", gated="no", **st)); tot["nonfinite"] += st["nonfinite"]
        # ---- Stage D/E: hash agreement and classification ------------------------------------------------------------------
        hr, hg = m64["hash"].astype(np.int64), gd["hash"].astype(np.int64)
        n = hr.size
        tot["pixels"] += n
        bad = np.argwhere(hr != hg)
        tot["hash_mismatch"] += len(bad)
        pix_vs_fp32["pixels"] += n; pix_vs_fp32["mismatch"] += int((s32["hash"].astype(np.int64) != hg).sum())
        for (y, x) in bad:
            ref = dict(orientation=float(m64["orientation"][y, x]), strength=float(m64["strength"][y, x]), coherence=float(m64["coherence"][y, x]),
                       A=float(m64["tensor_abc"][y, x, 0]), B=float(m64["tensor_abc"][y, x, 1]), C=float(m64["tensor_abc"][y, x, 2]), lambda1=float(m64["eigenvalues"][y, x, 0]))
            gp = dict(orientation=float(gd["orientation"][y, x]), strength=float(gd["strength"][y, x]), coherence=float(gd["coherence"][y, x]))
            br = (int(m64["angle_bin"][y, x]), int(m64["strength_bin"][y, x]), int(m64["coherence_bin"][y, x]))
            bg = (int(gd["angle_bin"][y, x]), int(gd["strength_bin"][y, x]), int(gd["coherence_bin"][y, x]))
            cls, dist = classify((y, x), ref, gp, br, bg, spec)
            tot["classes"][cls] = tot["classes"].get(cls, 0) + 1
            rows_mis.append(dict(group=group, case=name, y=int(y), x=int(x), cpu_hash=int(hr[y, x]), gpu_hash=int(hg[y, x]), fp32_ref_hash=int(s32["hash"][y, x]),
                                 cpu_bins=br, gpu_bins=bg, cpu_orientation=ref["orientation"], gpu_orientation=gp["orientation"], cpu_strength=ref["strength"],
                                 gpu_strength=gp["strength"], cpu_coherence=ref["coherence"], gpu_coherence=gp["coherence"], classification=cls, **dist))
        match = (hr == hg)
        # output parity restricted to LR pixels with identical hash (matching-hash pixels must satisfy the fixed-hash tolerances)
        mph = np.repeat(match[..., None], 4, axis=2)
        ph_gpu, ph_ref = gd["raw_output_phases"], c64["raw_output_phases"]
        d = np.abs(ph_gpu.astype(np.float64) - ph_ref)
        okm = d <= TOL["matching_hash_phases"][0] + TOL["matching_hash_phases"][1] * np.abs(ph_ref)
        ex = int((~okm & mph).sum()); tot["matching_exceed"] += ex
        hm = np.repeat(np.repeat(match, 2, axis=0), 2, axis=1)
        dr = np.abs(gd["output_hr_rgb_unclipped"].astype(np.float64) - c64["output_hr_rgb_unclipped"])
        okr = dr <= TOL["matching_hash_rgb"][0] + TOL["matching_hash_rgb"][1] * np.abs(c64["output_hr_rgb_unclipped"])
        exr = int((~okr & hm[..., None]).sum()); tot["matching_exceed"] += exr
        rd = np.abs(gd["output_hr_rgb"].astype(np.float64) - c64["output_hr_rgb"].astype(np.float64))
        # raw (production-style) shader must be identical to the debug build
        same_raw = bool(np.array_equal(raw_rgb, gd["output_hr_rgb"]))
        rows_out.append(dict(group=group, case=name, lr_pixels=int(n), hash_mismatch=int(len(bad)), matching_phase_exceed=ex, matching_rgb_exceed=exr,
                             max_abs_rgb_matching=float(dr[hm[..., None].repeat(3, axis=2)].max()) if match.any() else 0.0,
                             max_abs_rgb_all=float(rd.max()), mean_abs_rgb_all=float(rd.mean()), raw_equals_debug_build=same_raw,
                             nonfinite=int((~np.isfinite(gd["output_hr_rgb"])).sum())))
        tot["nonfinite"] += int((~np.isfinite(gd["output_hr_rgb"])).sum())
        if not same_raw: tot["feature_exceed"] += 1

    # ---- probes ---------------------------------------------------------------------------------------------------------------
    probe_ok = dict(feature_strength_coherence_exact=None, feature_all_bins_exact=None, feature_angle_mismatch=0, tensor_unexpected=0, tensor_mismatch=0)
    pdir = gpu_root / "probes"
    fp = ref_root / "threshold_probes"
    if (pdir / "feature_probe_uints.npy").exists():
        P = np.load(fp / "feature_probes.npz"); u = np.load(pdir / "feature_probe_uints.npy"); tags = [str(t) for t in P["tags"]]
        exp32, exp64 = P["fp32_threshold_rule_bins"], P["fp64_rule_bins"]
        sc_bad = all_bad = 0
        for i, t in enumerate(tags):
            g = u[i, :3].astype(np.int64)
            eq32, eq64 = bool(np.array_equal(g, exp32[i])), bool(np.array_equal(g, exp64[i]))
            kind = "angle" if t.startswith("angle") else "strength/coherence" if t.startswith(("strength", "coherence")) else "bin" if t.startswith("bin_") else "other"
            rows_probe.append(dict(set="feature", tag=t, kind=kind, gpu_bins=g.tolist(), expected_fp32_threshold_rule=exp32[i].tolist(), expected_fp64_rule=exp64[i].tolist(),
                                   exact_vs_fp32_rule=eq32, exact_vs_fp64_rule=eq64, gpu_hash=int(u[i, 3]), input=P["input_osc"][i].tolist()))
            if kind == "strength/coherence" and not eq32: sc_bad += 1
            if kind in ("bin", "other") and not eq32: all_bad += 1
            if kind == "angle" and not eq32: probe_ok["feature_angle_mismatch"] += 1
        probe_ok["feature_strength_coherence_exact"] = sc_bad == 0
        probe_ok["feature_all_bins_exact"] = all_bad == 0
        probe_ok["feature_strength_coherence_failures"] = sc_bad
    if (pdir / "tensor_probe_uints.npy").exists():
        P = np.load(fp / "tensor_probes.npz"); u = np.load(pdir / "tensor_probe_uints.npy"); f = np.load(pdir / "tensor_probe_floats.npy")
        tags = [str(t) for t in P["tags"]]; abc = P["input_abc"].astype(np.float64)
        for i, t in enumerate(tags):
            g = u[i, :3].astype(np.int64); e64, e32 = P["fp64_bins"][i], P["fp32_bins"][i]
            ok64, ok32 = bool(np.array_equal(g, e64)), bool(np.array_equal(g, e32))
            probe_ok["tensor_mismatch"] += (not ok64)
            if not ok64:
                ref = dict(orientation=float(P["fp64_orientation"][i]), strength=float(P["fp64_strength"][i]), coherence=float(P["fp64_coherence"][i]),
                           A=abc[i, 0], B=abc[i, 1], C=abc[i, 2], lambda1=float(P["fp64_lambda1"][i]))
                gp = dict(orientation=float(f[i, 2]), strength=float(f[i, 3]), coherence=float(f[i, 4]))
                cls, dist = classify(i, ref, gp, tuple(e64), tuple(g), spec)
                if cls == "Unexpected mismatch": probe_ok["tensor_unexpected"] += 1
            else:
                cls, dist = "match", {}
            rows_probe.append(dict(set="tensor", tag=t, kind="tensor", gpu_bins=g.tolist(), expected_fp64=e64.tolist(), expected_fp32_ref=e32.tolist(), match_fp64=ok64,
                                   match_fp32_ref=ok32, classification=cls, input=abc[i].tolist(), gpu_lambda1=float(f[i, 0]), gpu_strength=float(f[i, 3]), gpu_coherence=float(f[i, 4]),
                                   gpu_orientation=float(f[i, 2]), cpu_orientation=float(P["fp64_orientation"][i]), cpu_strength=float(P["fp64_strength"][i]),
                                   cpu_coherence=float(P["fp64_coherence"][i]), **dist))
            tot["nonfinite"] += int(not np.all(np.isfinite(f[i])))

    def write_csv(name, rows):
        if not rows:
            (out / name).write_text("", encoding="utf-8"); return
        keys = []
        for r in rows:
            for k in r:
                if k not in keys: keys.append(k)
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

    write_csv("fixed_hash_errors.csv", rows_fixed)
    write_csv("feature_errors.csv", rows_feat)
    write_csv("hash_mismatches.csv", rows_mis)
    write_csv("threshold_probes.csv", rows_probe)
    write_csv("boundary_results.csv", [r for r in rows_out if r["group"] == "boundary_cases"])
    write_csv("output_errors.csv", rows_out)

    agree = 1.0 - tot["hash_mismatch"] / max(tot["pixels"], 1)
    unexpected = tot["classes"].get("Unexpected mismatch", 0)
    checks = {
        "cases_compared": tot["cases"] > 0 and tot["cases_missing"] == 0,
        "fixed_hash_within_tolerance": tot["fixed_exceed"] == 0,
        "luma_gradient_tensor_within_tolerance": tot["feature_exceed"] == 0,
        "no_non_finite": tot["nonfinite"] == 0,
        "no_unexpected_hash_mismatch": unexpected == 0,
        "matching_hash_output_within_tolerance": tot["matching_exceed"] == 0,
        # The 99.9 % hash-agreement goal applies to REPRESENTATIVE images and is gated in tools/evaluate_gpu_quality.py (Phase 2 test
        # split). These fixtures deliberately contain adversarial patterns (exact diagonals, checkerboards) whose orientation sits exactly
        # on an angle-bin boundary, so their agreement is reported but not gated; every mismatch must still be classified.
        "every_mismatch_classified": all(r["classification"] != "Unexpected mismatch" for r in rows_mis),
        "probe_strength_coherence_exact": probe_ok["feature_strength_coherence_exact"],
        "probe_all_bins_exact": probe_ok["feature_all_bins_exact"],
        "tensor_probes_no_unexpected": (probe_ok["tensor_unexpected"] == 0) if rows_probe else None,
    }
    summary.update(totals=tot, hash_agreement=agree, hash_agreement_vs_fp32_reference=1.0 - pix_vs_fp32["mismatch"] / max(pix_vs_fp32["pixels"], 1),
                   probes=probe_ok, checks=checks, passed=all(v is True for v in checks.values()),
                   note="checks that are null were not executed (missing GPU output); a null is not a pass")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(dict(passed=summary["passed"], checks=checks, hash_agreement=agree, mismatches=tot["hash_mismatch"], classes=tot["classes"]), indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
