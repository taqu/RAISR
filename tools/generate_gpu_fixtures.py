"""Generate the Phase 3 GPU golden fixtures (tests/fixtures/phase3_golden/).

    uv run python tools/generate_gpu_fixtures.py --export outputs/phase2/export/V3_red_c_prior1e-3 \
        --master tests/fixtures/phase2_golden/model.npz --output tests/fixtures/phase3_golden [--force]

Per case (cases/<name>/ and boundary_cases/<name>/): input_lr_rgb.npy (float32, the exact values the GPU receives) and three reference
modes, each one compressed .npz holding the arrays listed in metadata.json:
    fp64_master.npz     FP64 arithmetic, FP64 master coefficients          (original Phase 2 reference)
    fp64_fp32coef.npz   FP64 arithmetic, exported FP32 coefficients        (isolates coefficient storage; only the coefficient-dependent
                        arrays - features/hash are identical to fp64_master and asserted equal)
    fp32_shader.npz     FP32 arithmetic, shader operation order            (reference/polyphase_fp32.py; NOT bit-exact GPU emulation)
threshold_probes/: tensor_probes.npz, feature_probes.npz (inputs + expected values/bins/hash under the FP64-threshold rule and under
the FP32-rounded-threshold rule that the shader contract implements).

Fixtures are never regenerated automatically: an existing output directory requires --force (document the reason in the commit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

from raisr.color import rgb_to_ycbcr, ycbcr_to_rgb
from raisr.polyphase.color import phase_bilinear
from raisr.polyphase.coordinates import interleave_phases
from raisr.polyphase.features import feature_maps
from raisr.polyphase.inference import filter_polyphase
from raisr.polyphase.model import PolyphaseModel, load_polyphase_model
from raisr.synthetic import random_scene
from reference import polyphase_fp32 as R32
from reference import scalar as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from generate_shader_config import validate_export  # noqa: E402


# --------------------------------------------------------------------------------------------------------------- images
def _grid(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    return y, x


def _gray(v):  # v (h,w) -> rgb
    return np.repeat(v[..., None], 3, axis=2)


def make_images(rng: np.random.Generator) -> dict[str, np.ndarray]:
    h, w = 36, 40            # 36 is not a multiple of 8
    y, x = _grid(h, w)
    im: dict[str, np.ndarray] = {}
    im["black"] = np.zeros((h, w, 3))
    im["gray"] = np.full((h, w, 3), 0.5)
    im["white"] = np.ones((h, w, 3))
    im["hramp"] = _gray(x / (w - 1))
    im["vramp"] = _gray(y / (h - 1))
    im["dramp"] = _gray((x + y) / (h + w - 2))
    im["hedge"] = _gray(np.where(y >= h // 2, 0.9, 0.1))
    im["vedge"] = _gray(np.where(x >= w // 2, 0.9, 0.1))
    im["dedge"] = _gray(np.where(x + y >= (h + w) // 2, 0.9, 0.1))
    im["thin_line_h"] = _gray(np.where(y == h // 2, 1.0, 0.1))
    im["thin_line_v"] = _gray(np.where(x == w // 2, 1.0, 0.1))
    im["subpixel_line"] = _gray(0.1 + 0.9 * np.clip(1.0 - np.abs(x - (w / 2 + 0.3) - 0.4 * (y - h / 2)) / 1.5, 0, 1))
    im["checker"] = _gray(((x.astype(int) + y.astype(int)) % 2).astype(np.float64) * 0.8 + 0.1)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    ang, rad = np.arctan2(y - cy, x - cx), np.hypot(x - cx, y - cy)
    im["siemens"] = _gray(0.5 + 0.5 * np.sign(np.sin(12 * ang)) * (rad < 17))
    im["zoneplate"] = _gray(0.5 + 0.5 * np.cos(0.012 * ((x - cx) ** 2 + (y - cy) ** 2)))
    imp = np.zeros((h, w)); imp[h // 2, w // 2] = 1.0; imp[3, 5] = 1.0; imp[h - 2, w - 2] = 1.0
    im["impulse"] = _gray(imp)
    im["noise"] = rng.random((h, w, 3))
    col = np.zeros((h, w, 3)); col[:, : w // 3] = (1, 0, 0); col[:, w // 3: 2 * w // 3] = (0, 1, 0); col[:, 2 * w // 3:] = (0, 0, 1)
    col[h // 2:, :] = 1 - col[h // 2:, :]
    im["color_bands"] = col
    sec = np.array([(0, 0, 0), (1, 1, 1), (0.5, 0.5, 0.5), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1)])
    cs = np.zeros((9, 9, 3))
    for i, c in enumerate(sec):
        cs[i, :] = c
    cs[:, 4] = rng.random((9, 3))
    im["colors"] = cs
    for k, (hh, ww) in enumerate([(24, 32), (31, 45)]):
        im[f"scene{k}"] = random_scene(hh, ww, np.random.default_rng(20261209 + k), shapes=10)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in im.items()}


def make_boundary_images(rng) -> dict[str, np.ndarray]:
    out = {}
    for (h, w) in [(1, 1), (1, 7), (7, 1), (2, 2), (2, 9), (3, 3), (4, 5), (5, 5), (8, 8), (9, 9), (13, 17), (16, 16), (1, 33), (33, 1)]:
        out[f"rand_{h}x{w}"] = rng.random((h, w, 3)).astype(np.float32)
    y, x = _grid(11, 13)
    out["edge_11x13"] = np.ascontiguousarray(_gray(np.where(x + 0.5 * y >= 9, 0.95, 0.05)), dtype=np.float32)
    out["scene_odd_19x21"] = random_scene(19, 21, np.random.default_rng(777), shapes=8).astype(np.float32)
    return out


# ---------------------------------------------------------------------------------------------------------- references
def ref_fp64(rgb32: np.ndarray, model: PolyphaseModel) -> dict:
    rgb = rgb32.astype(np.float64)
    ycc = rgb_to_ycbcr(rgb)
    y = ycc[..., 0]
    f = feature_maps(y, model.config.feature_config())
    phases = filter_polyphase(y, f["hash"], model.weights, model.filter_size)
    h, w = y.shape
    pcb, pcr = phase_bilinear(ycc[..., 1]), phase_bilinear(ycc[..., 2])
    ly = np.stack([phases, pcb, pcr], -1)                    # (h,w,4,3)
    raw = interleave_phases(ycbcr_to_rgb(ly))                # unclipped
    return dict(
        input_lr_luma=y, gradient_x=f["gx"], gradient_y=f["gy"], tensor_abc=np.stack([f["A"], f["B"], f["C"]], -1),
        eigenvalues=np.stack([f["lambda1"], f["lambda2"]], -1), orientation=f["angle"], strength=f["strength"],
        coherence=f["coherence"], angle_bin=f["angle_bin"], strength_bin=f["strength_bin"], coherence_bin=f["coherence_bin"],
        hash=f["hash"], raw_output_phases=phases, output_hr_luma=interleave_phases(phases),
        output_hr_rgb_unclipped=raw, output_hr_rgb=np.clip(raw, 0, 1).astype(np.float32))


def ref_fp32(rgb32: np.ndarray, w32: np.ndarray, spec: dict) -> dict:
    y = R32.luma_fp32(rgb32, spec["luma_weights"])
    gx, gy = R32.gradients_fp32(y)
    A, B, C = R32.tensor_fp32(gx, gy, spec["tensor_window"], spec["gaussian_sigma"])
    l1, l2, th, st, co = R32.eigen_fp32(A, B, C, spec["flat_epsilon"], spec["tensor_snap_rel"])
    a, s, c = R32.quantize_fp32(th, st, co, spec["angle_bins"], spec["strength_thresholds"], spec["coherence_thresholds"])
    hsh = R32.hash_index(a, s, c, spec["strength_bins"], spec["coherence_bins"])
    phases = R32.filter_fp32(y, hsh, w32.reshape(spec["hash_count"], spec["filter_size"] ** 2, 4), spec["filter_size"])
    raw, clipped, lum = R32.reconstruct_fp32(phases, rgb32, spec["luma_weights"])
    return dict(
        input_lr_luma=y, gradient_x=gx, gradient_y=gy, tensor_abc=np.stack([A, B, C], -1), eigenvalues=np.stack([l1, l2], -1),
        orientation=th, strength=st, coherence=co, angle_bin=a, strength_bin=s, coherence_bin=c, hash=hsh,
        raw_output_phases=phases, output_hr_luma=lum, output_hr_rgb_unclipped=raw, output_hr_rgb=clipped)


COEF_DEPENDENT = ("raw_output_phases", "output_hr_luma", "output_hr_rgb_unclipped", "output_hr_rgb")


def save_npz(path: Path, arrs: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.ascontiguousarray(v) for k, v in arrs.items()})


# ------------------------------------------------------------------------------------------------------------- probes
def _prev(v, n=1):
    for _ in range(n):
        v = np.nextafter(np.float32(v), np.float32(-np.inf))
    return np.float32(v)


def _next(v, n=1):
    for _ in range(n):
        v = np.nextafter(np.float32(v), np.float32(np.inf))
    return np.float32(v)


def tensor_from_eigen(l1, l2, theta):
    c, s = math.cos(theta), math.sin(theta)
    return (l1 * c * c + l2 * s * s, (l1 - l2) * s * c, l1 * s * s + l2 * c * c)


def make_tensor_probes(spec: dict, rng) -> tuple[np.ndarray, list[str]]:
    P: list[tuple[float, float, float]] = []
    tags: list[str] = []

    def add(t, tag):
        P.append(t); tags.append(tag)

    nb = spec["angle_bins"]
    st, co = spec["strength_thresholds"], spec["coherence_thresholds"]
    # angular boundaries k*pi/nb with offsets in radians, at the three strength bins / two coherence levels
    for k in range(0, nb + 1):
        for off in (-1e-2, -1e-4, -1e-6, -1e-7, 0.0, 1e-7, 1e-6, 1e-4, 1e-2):
            th = k * math.pi / nb + off
            for l1 in (st[0] * 0.1, (st[0] + st[1]) / 2, st[1] * 4):
                for ratio in (0.02, 0.9):
                    add(tensor_from_eigen(l1, l1 * ratio, th), f"angle_k{k}_off{off:+.0e}")
    # strength thresholds (rank-one tensors -> coherence 1, orientation 0 and pi/2)
    for ti, t in enumerate(st):
        for scale in (1 - 1e-3, 1 - 1e-6, 1 - 1e-7, 1.0, 1 + 1e-7, 1 + 1e-6, 1 + 1e-3):
            for th in (0.0, math.pi / 4, math.pi / 2 + 0.3):
                add(tensor_from_eigen(t * scale, 0.0, th), f"strength{ti}_x{scale:.7f}")
    # coherence thresholds: l2/l1 = ((1-c)/(1+c))^2
    for ti, t in enumerate(co):
        for dc in (-1e-3, -1e-6, -1e-7, 0.0, 1e-7, 1e-6, 1e-3):
            c = t + dc
            for l1 in ((st[0] + st[1]) / 2, st[1] * 4):
                add(tensor_from_eigen(l1, l1 * ((1 - c) / (1 + c)) ** 2, 0.3), f"coherence{ti}_d{dc:+.0e}")
    # flat / tiny / isotropic / axis-aligned / diagonal / huge
    fe = spec["flat_epsilon"]
    for sc in (0.0, 0.25, 0.5, 0.99, 1.0, 1.01, 2.0, 100.0):
        add((fe * sc / 2, 0.0, fe * sc / 2), f"flat_eps_x{sc}")
        add((fe * sc, 0.0, 0.0), f"flat_eps_axis_x{sc}")
    for a in (1e-8, 1e-4, 1e-2, 1.0):
        add((a, 0.0, a), "isotropic"); add((a, a * 1e-13, a), "isotropic_noise"); add((a, a * 1e-6, a), "near_isotropic")
        add((a, 0.0, 0.5 * a), "axis_x"); add((0.5 * a, 0.0, a), "axis_y")
        add((a, a * 0.999, a), "diag_pos"); add((a, -a * 0.999, a), "diag_neg"); add((a, a, a), "rank1_diag")
    add((0.0, 0.0, 0.0), "zero"); add((1e-20, 0.0, 1e-20), "denormal_ish"); add((1e4, 0.0, 1e4), "large_isotropic")
    # random PSD tensors (log-uniform strength, uniform orientation and anisotropy)
    for i in range(1000):
        l1 = 10 ** rng.uniform(-6, 0); l2 = l1 * rng.random() ** 2
        add(tensor_from_eigen(l1, l2, rng.uniform(0, math.pi)), "random")
    return np.array(P, dtype=np.float64).astype(np.float32), tags


def fp64_expected(inp: np.ndarray, spec: dict, fcfg_like) -> dict:
    """Scalar FP64 oracle on the float32 inputs (exact same numbers the GPU sees)."""
    n = len(inp)
    out = dict(lambda1=np.zeros(n), lambda2=np.zeros(n), orientation=np.zeros(n), strength=np.zeros(n), coherence=np.zeros(n),
               bins=np.zeros((n, 3), np.int64), hash=np.zeros(n, np.int64))
    for i, (a, b, c) in enumerate(inp.astype(np.float64)):
        l1, l2, th, s, co = S.eigen_scalar(a, b, c, fcfg_like.flat_epsilon, fcfg_like.tensor_snap_rel)
        out["lambda1"][i], out["lambda2"][i], out["orientation"][i], out["strength"][i], out["coherence"][i] = l1, l2, th, s, co
        ab = min(int(th / math.pi * fcfg_like.angle_bins), fcfg_like.angle_bins - 1)
        sb = sum(1 for t in fcfg_like.strength_thresholds if s >= t)
        cb = sum(1 for t in fcfg_like.coherence_thresholds if co >= t)
        out["bins"][i] = (ab, sb, cb)
        out["hash"][i] = (ab * fcfg_like.strength_bins + sb) * fcfg_like.coherence_bins + cb
    return out


def make_feature_probes(spec: dict) -> tuple[np.ndarray, list[str]]:
    """(orientation, strength, coherence) probes: every hash bin, every threshold +-ulps, every angle boundary +-ulps."""
    P, tags = [], []
    nb, sb_, cb_ = spec["angle_bins"], spec["strength_bins"], spec["coherence_bins"]
    st = [np.float32(t) for t in spec["strength_thresholds"]]
    co = [np.float32(t) for t in spec["coherence_thresholds"]]
    s_mid = [np.float32(st[0] * 0.5)] + [np.float32((st[i] + st[i + 1]) / 2) for i in range(len(st) - 1)] + [np.float32(st[-1] * 2)]
    c_mid = [np.float32(co[0] * 0.5)] + [np.float32((co[i] + co[i + 1]) / 2) for i in range(len(co) - 1)] + [np.float32(min(1.0, co[-1] + (1 - co[-1]) / 2))]
    for a in range(nb):
        for s in range(sb_):
            for c in range(cb_):
                P.append((np.float32((a + 0.5) * math.pi / nb), s_mid[s], c_mid[c])); tags.append(f"bin_{a}_{s}_{c}")
    mid_t = np.float32(math.pi / nb * 0.5)
    for ti, t in enumerate(st):
        for n in (-4, -2, -1, 0, 1, 2, 4):
            v = _next(t, n) if n > 0 else _prev(t, -n) if n < 0 else t
            P.append((mid_t, v, co[0])); tags.append(f"strength{ti}_ulp{n:+d}")
        for rel in (-1e-3, 1e-3, -0.1, 0.1):
            P.append((mid_t, np.float32(t * (1 + rel)), co[0])); tags.append(f"strength{ti}_rel{rel:+.0e}")
    for ti, t in enumerate(co):
        for n in (-4, -2, -1, 0, 1, 2, 4):
            v = _next(t, n) if n > 0 else _prev(t, -n) if n < 0 else t
            P.append((mid_t, st[0], v)); tags.append(f"coherence{ti}_ulp{n:+d}")
        for rel in (-1e-3, 1e-3, -0.1, 0.1):
            P.append((mid_t, st[0], np.float32(t * (1 + rel)))); tags.append(f"coherence{ti}_rel{rel:+.0e}")
    for k in range(0, nb + 1):
        b = np.float32(k * math.pi / nb)
        for n in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
            v = _next(b, n) if n > 0 else _prev(b, -n) if n < 0 else b
            if k == 0 and v < 0:
                continue
            P.append((v, st[0], co[0])); tags.append(f"angle_k{k}_ulp{n:+d}")
    P.append((np.float32(0.0), np.float32(0), np.float32(0))); tags.append("zero")
    P.append((_prev(np.float32(math.pi)), st[0], co[0])); tags.append("angle_pi_minus_ulp")
    return np.array(P, dtype=np.float32), tags


def fp64_feature_expected(inp, spec, thr_rule: str) -> dict:
    """bins/hash for (orientation, strength, coherence) probes. thr_rule: 'fp64' (metadata thresholds) or 'fp32' (rounded)."""
    nb, sb_, cb_ = spec["angle_bins"], spec["strength_bins"], spec["coherence_bins"]
    ss, cc = spec["strength_thresholds_fp64"], spec["coherence_thresholds_fp64"]
    if thr_rule == "fp32":
        ss, cc = [float(np.float32(t)) for t in ss], [float(np.float32(t)) for t in cc]
    bins = np.zeros((len(inp), 3), np.int64)
    for i, (th, s, c) in enumerate(inp.astype(np.float64)):
        bins[i] = (min(int(th / math.pi * nb), nb - 1), sum(1 for t in ss if s >= t), sum(1 for t in cc if c >= t))
    return dict(bins=bins, hash=(bins[:, 0] * sb_ + bins[:, 1]) * cb_ + bins[:, 2])


# ------------------------------------------------------------------------------------------------------------- driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True)
    ap.add_argument("--master", required=True, help="FP64 master model (.npz)")
    ap.add_argument("--output", default=str(ROOT / "tests/fixtures/phase3_golden"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    out, export = Path(a.output), Path(a.export)
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} exists; fixtures are never regenerated automatically - pass --force and document why")
    if out.exists() and a.force:
        shutil.rmtree(out)
    meta, d = validate_export(export)
    from generate_shader_config import build_spec, spec_fingerprint
    spec = build_spec(meta, d)
    spec["strength_thresholds_fp64"] = meta["features"]["strength_thresholds"]
    spec["coherence_thresholds_fp64"] = meta["features"]["coherence_thresholds"]
    master = load_polyphase_model(a.master)
    w32 = np.fromfile(export / meta["weights_file"], "<f4").reshape(tuple(meta["weights_shape"]))
    if not np.array_equal(master.weights.astype("<f4"), w32):
        raise SystemExit("master model does not round to the exported FP32 table - wrong model pair")
    m32 = PolyphaseModel(w32.astype(np.float64), dict(master.metadata))
    assert master.config.feature_config().angle_bins == spec["angle_bins"]

    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(export / meta["weights_file"], out / "weights_fp32.bin")
    (out / "model").mkdir()                       # self-contained runtime model dir (outputs/ is not tracked by git)
    shutil.copy(export / meta["weights_file"], out / "model" / "weights_fp32.bin")
    shutil.copy(export / "metadata.json", out / "model" / "metadata.json")
    (out / "model_fingerprint.txt").write_text(
        f"model_fingerprint {meta['model_fingerprint']}\nweights_sha256 {meta['weights_sha256']}\n"
        f"shader_spec_fingerprint {spec_fingerprint({k: v for k, v in spec.items() if not k.endswith('_fp64')})}\n")

    rng = np.random.default_rng(20261209)
    groups = {"cases": make_images(rng), "boundary_cases": make_boundary_images(rng)}
    index = []
    for gname, imgs in groups.items():
        for name, rgb in imgs.items():
            cdir = out / gname / name
            cdir.mkdir(parents=True, exist_ok=True)
            np.save(cdir / "input_lr_rgb.npy", rgb)
            r64m, r64c, r32 = ref_fp64(rgb, master), ref_fp64(rgb, m32), ref_fp32(rgb, w32, spec)
            assert np.array_equal(r64m["hash"], r64c["hash"])        # features do not depend on the coefficients
            np.save(cdir / "hash.npy", r64m["hash"].astype(np.uint32))      # fixed-hash shader input (plain .npy for the C++ harness)
            save_npz(cdir / "fp64_master.npz", r64m)
            save_npz(cdir / "fp64_fp32coef.npz", {k: r64c[k] for k in COEF_DEPENDENT})
            save_npz(cdir / "fp32_shader.npz", r32)
            index.append(dict(group=gname, name=name, height=int(rgb.shape[0]), width=int(rgb.shape[1])))

    pr = out / "threshold_probes"
    pr.mkdir()
    trng = np.random.default_rng(424242)
    tprobes, ttags = make_tensor_probes(spec, trng)
    fc = master.config.feature_config()
    e64 = fp64_expected(tprobes, spec, fc)
    l1, l2, th, st_, co_ = R32.eigen_fp32(tprobes[:, 0], tprobes[:, 1], tprobes[:, 2], spec["flat_epsilon"], spec["tensor_snap_rel"])
    qa, qs, qc = R32.quantize_fp32(th, st_, co_, spec["angle_bins"], spec["strength_thresholds"], spec["coherence_thresholds"])
    np.savez(pr / "tensor_probes.npz", input_abc=tprobes, tags=np.array(ttags),
             fp64_lambda1=e64["lambda1"], fp64_lambda2=e64["lambda2"], fp64_orientation=e64["orientation"], fp64_strength=e64["strength"],
             fp64_coherence=e64["coherence"], fp64_bins=e64["bins"], fp64_hash=e64["hash"],
             fp32_lambda1=l1, fp32_lambda2=l2, fp32_orientation=th, fp32_strength=st_, fp32_coherence=co_,
             fp32_bins=np.stack([qa, qs, qc], -1), fp32_hash=R32.hash_index(qa, qs, qc, spec["strength_bins"], spec["coherence_bins"]),
             strength_thresholds_fp64=np.array(spec["strength_thresholds_fp64"]), coherence_thresholds_fp64=np.array(spec["coherence_thresholds_fp64"]))
    fprobes, ftags = make_feature_probes(spec)
    e_a, e_b = fp64_feature_expected(fprobes, spec, "fp64"), fp64_feature_expected(fprobes, spec, "fp32")
    qa, qs, qc = R32.quantize_fp32(fprobes[:, 0], fprobes[:, 1], fprobes[:, 2], spec["angle_bins"], spec["strength_thresholds"], spec["coherence_thresholds"])
    np.savez(pr / "feature_probes.npz", input_osc=fprobes, tags=np.array(ftags), fp64_rule_bins=e_a["bins"], fp64_rule_hash=e_a["hash"],
             fp32_threshold_rule_bins=e_b["bins"], fp32_threshold_rule_hash=e_b["hash"],
             fp32_shader_bins=np.stack([qa, qs, qc], -1),
             rule="bin = count(thresholds <= value); 'fp64_rule' uses the metadata FP64 thresholds, 'fp32_threshold_rule' the FP32-rounded "
                  "thresholds compiled into the shader (the shader contract); they differ only for values within 1 FP32 ulp of a threshold")

    np.save(pr / "tensor_probes_input.npy", tprobes)               # plain .npy copies for the C++ harness
    np.save(pr / "feature_probes_input.npy", fprobes)
    (out / "metadata.json").write_text(json.dumps(dict(
        description="Phase 3 GPU golden fixtures (reduced-hash V3). Generated by tools/generate_gpu_fixtures.py. Never regenerate automatically.",
        model_fingerprint=meta["model_fingerprint"], weights_sha256=meta["weights_sha256"],
        shader_spec=spec, cases=index,
        arrays=dict(
            input_lr_rgb="float32 (H,W,3) gamma-encoded RGB in [0,1], C order, little endian",
            input_lr_luma="(H,W) BT.601 luma of the float32 input", gradient_x="(H,W) centred difference, clamp-to-edge", gradient_y="(H,W)",
            tensor_abc="(H,W,3) = A,B,C Gaussian-weighted tensor (gradient-field clamp)", eigenvalues="(H,W,2) lambda1, lambda2",
            orientation="(H,W) radians in [0,pi)", strength="(H,W) lambda1 (0 when flat)", coherence="(H,W)",
            angle_bin="int", strength_bin="int", coherence_bin="int", hash="int, (a*S+s)*C+c",
            raw_output_phases="(H,W,4) unclipped filtered luma, phase = py*2+px", output_hr_luma="(2H,2W) interleaved raw_output_phases",
            output_hr_rgb_unclipped="(2H,2W,3) before the final [0,1] clip", output_hr_rgb="(2H,2W,3) clipped to [0,1]"),
        coefficient_layout="weights_fp32.bin: float32 LE [hash][tap][phase], tap row-major (dy-major), phase = py*2+px",
        coordinate_convention="half_pixel: HR(2x+px, 2y+py) <- LR (x +-0.25, y +-0.25); integer texel loads, no extra offset",
        boundary="clamp-to-edge; gradient luma coords clamped, then tensor gradient-field coords clamped",
        color="BT.601 full-range YCbCr on gamma-encoded RGB; chroma phase-bilinear; RGB clipped to [0,1] (luma is not clipped)",
        reference_modes=dict(fp64_master="FP64 arithmetic, FP64 master coefficients", fp64_fp32coef="FP64 arithmetic, exported FP32 coefficients",
                             fp32_shader="FP32 arithmetic, shader operation order (no FMA, libm atan2f/sqrtf)"),
        byte_order="little endian"), indent=2, default=str), encoding="utf-8")
    (out / "README.md").write_text("Phase 3 GPU golden fixtures; see metadata.json. Generated by tools/generate_gpu_fixtures.py; "
                                   "never regenerated automatically (use --force and document the reason).\n", encoding="utf-8")
    print(f"fixtures -> {out}: {len(index)} cases, {len(tprobes)} tensor probes, {len(fprobes)} feature probes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
