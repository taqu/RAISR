"""Generate the compile-time shader specialization (RAISRModelConfig.hlsli + shader_config.json) from a Phase 2 FP32 export.

    uv run python tools/generate_shader_config.py --model outputs/phase2/export/V3_red_c_prior1e-3 --out shaders/generated

Everything numeric (thresholds, Gaussian weights, flat/snap epsilons, luma weights) is taken from the exported metadata; nothing is
invented. The script fails loudly when the export is not a supported V3 model (see `validate_export`).

`--compile-only-bins A S C` re-specializes ONLY the angle/strength/coherence bin counts of an existing export so that the other
Phase 2 hash layouts (e.g. 12x3x2) can be compile-tested. The result is flagged `compile_only` in shader_config.json and must never
be paired with a coefficient table (the weight-size check is skipped, thresholds are those of the source export).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

SUPPORTED_FORMAT = "raisr-polyphase-export-1"
COLOR_TABLE = {  # recognised colour conversions -> (KR, KG, KB). Anything else is rejected, never silently replaced.
    "BT.601 full-range YCbCr": (0.299, 0.587, 0.114),
}


class ConfigError(ValueError):
    pass


def f32(v: float) -> str:
    """FP32 literal that round-trips (9 significant digits)."""
    x = float(np.float32(v))
    s = f"{x:.9g}"
    if "e" not in s and "." not in s:
        s += ".0"
    return s + "f"


def validate_export(model_dir: Path, check_weights: bool = True) -> tuple[dict, dict]:
    """Return (metadata, derived) after strict validation; raises ConfigError."""
    mp = model_dir / "metadata.json"
    if not mp.is_file():
        raise ConfigError(f"missing {mp}")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m.get("format") != SUPPORTED_FORMAT:
        raise ConfigError(f"unsupported export format {m.get('format')!r}")
    if m.get("variant") != "V3":
        raise ConfigError(f"shader supports shared-hash V3 only, got variant {m.get('variant')!r}")
    if m.get("scale") != 2:
        raise ConfigError("only scale 2 is supported")
    f = m.get("features") or {}
    req = ["domain", "gradient_operator", "gradient_window", "gaussian_sigma", "angle_bins", "strength_bins", "coherence_bins",
           "strength_thresholds", "coherence_thresholds", "flat_epsilon", "tensor_snap_rel", "hash_mode"]
    missing = [k for k in req if k not in f]
    if missing:
        raise ConfigError(f"metadata.features is missing {missing}")
    if f["domain"] != "lr" or f["hash_mode"] != "auto":
        raise ConfigError("shader implements the LR-domain shared hash (domain=lr, hash_mode=auto) only")
    if f["gradient_operator"] != "central_difference":
        raise ConfigError(f"unsupported gradient operator {f['gradient_operator']!r}")
    if m.get("boundary") != "clamp":
        raise ConfigError(f"unsupported boundary {m.get('boundary')!r}")
    if not str(m.get("coordinate_convention", "")).startswith("half_pixel"):
        raise ConfigError("unsupported coordinate convention")
    cc = str(m.get("color_conversion", "")).split(";")[0].strip()
    if cc not in COLOR_TABLE:
        raise ConfigError(f"unsupported colour conversion {m.get('color_conversion')!r}")
    if m.get("hash_index") != "((angle * strength_bins) + strength) * coherence_bins + coherence":
        raise ConfigError("unexpected hash index definition")
    if "tap row-major" not in m.get("weights_layout", "") or "[hash][tap][phase]" not in m["weights_layout"]:
        raise ConfigError("unexpected coefficient layout")
    fs, win = int(m["filter_size"]), int(f["gradient_window"])
    a, s, c = int(f["angle_bins"]), int(f["strength_bins"]), int(f["coherence_bins"])
    if fs % 2 == 0 or win % 2 == 0:
        raise ConfigError("filter size and tensor window must be odd")
    if len(f["strength_thresholds"]) != s - 1 or len(f["coherence_thresholds"]) != c - 1:
        raise ConfigError("threshold counts inconsistent with bin counts")
    for t in (f["strength_thresholds"], f["coherence_thresholds"]):
        if any(b <= a_ for a_, b in zip(t, t[1:])):
            raise ConfigError("thresholds must be strictly increasing")
    hashes, taps = a * s * c, fs * fs
    active_taps = int(m.get("active_tap_count", taps))
    tap_offsets_x = m.get("tap_offsets_x", None)
    tap_offsets_y = m.get("tap_offsets_y", None)
    is_sparse = active_taps < taps
    if m["hash_count"] != hashes or list(m["weights_shape"]) != [hashes, active_taps, 4]:
        raise ConfigError(f"hash_count/weights_shape inconsistent: {m['hash_count']} {m['weights_shape']}")
    halo = max(fs // 2, win // 2 + 1)
    if m.get("required_lr_halo") != halo:
        raise ConfigError(f"required_lr_halo {m.get('required_lr_halo')} != derived {halo}")
    if check_weights:
        wp = model_dir / m["weights_file"]
        raw = wp.read_bytes()
        if len(raw) != hashes * active_taps * 4 * 4:
            raise ConfigError(f"{wp.name}: {len(raw)} bytes, expected {hashes * active_taps * 16}")
        if hashlib.sha256(raw).hexdigest() != m["weights_sha256"]:
            raise ConfigError("weights_sha256 mismatch (corrupted or substituted coefficient file)")
        if not np.isfinite(np.frombuffer(raw, "<f4")).all():
            raise ConfigError("non-finite coefficients")
    return m, dict(hashes=hashes, taps=active_taps, halo=halo, luma=COLOR_TABLE[cc], filter_size=fs, window=win,
                   angle=a, strength=s, coherence=c, is_sparse=is_sparse,
                   tap_offsets_x=tap_offsets_x, tap_offsets_y=tap_offsets_y)


def gaussian_weights(window: int, sigma: float) -> list[float]:
    r = window // 2
    k = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(-r, r + 1)]
    t = sum(k)
    k = [v / t for v in k]
    return [a * b for a in k for b in k]     # row-major (dy-major), identical to reference.scalar.gaussian_window_scalar


def spec_fingerprint(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def build_spec(m: dict, d: dict) -> dict:
    """Everything the compiled shader bakes in. A model is shader-compatible iff its spec equals the compiled one
    (coefficients themselves are NOT part of the spec: they may be swapped without recompiling)."""
    f = m["features"]
    spec = dict(
        scale=2, filter_size=d["filter_size"], tensor_window=d["window"], angle_bins=d["angle"], strength_bins=d["strength"],
        coherence_bins=d["coherence"], hash_count=d["hashes"], phase_count=4, coefficient_layout="[hash][tap][phase]",
        gradient_operator=f["gradient_operator"], gaussian_sigma=f["gaussian_sigma"],
        strength_thresholds=[float(np.float32(t)) for t in f["strength_thresholds"]],
        coherence_thresholds=[float(np.float32(t)) for t in f["coherence_thresholds"]],
        flat_epsilon=float(np.float32(f["flat_epsilon"])), tensor_snap_rel=float(np.float32(f["tensor_snap_rel"])),
        luma_weights=[float(np.float32(v)) for v in d["luma"]], boundary="clamp",
        threshold_rule="bin = count(thresholds <= value)")
    if d.get("is_sparse"):
        spec["filter_taps"] = d["taps"]
        spec["tap_offsets_x"] = d["tap_offsets_x"]
        spec["tap_offsets_y"] = d["tap_offsets_y"]
    return spec


def emit_hlsli(m: dict, d: dict, spec: dict, fp: str, compile_only: bool) -> str:
    f = m["features"]
    gw = gaussian_weights(d["window"], f["gaussian_sigma"])
    st, co = f["strength_thresholds"], f["coherence_thresholds"]
    arr = lambda xs: ", ".join(f32(x) for x in xs)
    is_sparse = d.get("is_sparse", False)
    L = [
        "// GENERATED by tools/generate_shader_config.py - do not edit.",
        f"// source model fingerprint : {m.get('model_fingerprint')}",
        f"// source weights sha256    : {m['weights_sha256']}",
        f"// shader spec fingerprint  : {fp}",
    ]
    if compile_only:
        L.append("// COMPILE-ONLY specialization: bin counts overridden, never to be used with a coefficient table.")
    L += [
        "#ifndef RAISR_MODEL_CONFIG_HLSLI", "#define RAISR_MODEL_CONFIG_HLSLI", "",
        f'#define RAISR_SPEC_FINGERPRINT     "{fp}"',
        f'#define RAISR_COMPILE_ONLY         {1 if compile_only else 0}', "",
    ]
    if is_sparse:
        L.append("#define RAISR_SPARSE               1")
    L += [
        "#define RAISR_SCALE                2",
        f"#define RAISR_FILTER_SIZE          {d['filter_size']}",
        f"#define RAISR_FILTER_RADIUS        {d['filter_size'] // 2}",
        f"#define RAISR_FILTER_TAPS          {d['taps']}",
        f"#define RAISR_TENSOR_WINDOW        {d['window']}",
        f"#define RAISR_TENSOR_RADIUS        {d['window'] // 2}",
        f"#define RAISR_ANGLE_BINS           {d['angle']}",
        f"#define RAISR_STRENGTH_BINS        {d['strength']}",
        f"#define RAISR_COHERENCE_BINS       {d['coherence']}",
        "#define RAISR_PHASE_COUNT          4",
        "#define RAISR_HASH_COUNT           (RAISR_ANGLE_BINS * RAISR_STRENGTH_BINS * RAISR_COHERENCE_BINS)", "",
        f"#define RAISR_FLAT_EPSILON         {f32(f['flat_epsilon'])}",
        f"#define RAISR_TENSOR_SNAP_REL      {f32(f['tensor_snap_rel'])}", "",
        f"static const float3 RAISR_LUMA_WEIGHTS = float3({arr(d['luma'])});",
        f"static const float RAISR_GAUSS_WEIGHTS[{d['window'] * d['window']}] = {{ {arr(gw)} }};",
    ]
    L.append(f"static const float RAISR_STRENGTH_THRESHOLDS[{max(len(st), 1)}] = {{ {arr(st) if st else '0.0f'} }};")
    L.append(f"static const float RAISR_COHERENCE_THRESHOLDS[{max(len(co), 1)}] = {{ {arr(co) if co else '0.0f'} }};")
    if is_sparse and d.get("tap_offsets_x") is not None and d.get("tap_offsets_y") is not None:
        ox, oy = d["tap_offsets_x"], d["tap_offsets_y"]
        pairs = ", ".join(f"int2({x}, {y})" for x, y in zip(ox, oy))
        L.append("#define RAISR_HAS_TAP_OFFSETS 1")
        L.append(f"static const int2 RAISR_TAP_OFFSETS[{d['taps']}] = {{ {pairs} }};")
    L += ["", "#define RAISR_GROUP_SIZE_X         8", "#define RAISR_GROUP_SIZE_Y         8", "", "#endif", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Phase 2 export directory")
    ap.add_argument("--out", required=True, help="output directory for RAISRModelConfig.hlsli + shader_config.json")
    ap.add_argument("--compile-only-bins", nargs=3, type=int, metavar=("ANGLE", "STRENGTH", "COHERENCE"))
    a = ap.parse_args(argv)
    model_dir, out = Path(a.model), Path(a.out)
    compile_only = a.compile_only_bins is not None
    try:
        m, d = validate_export(model_dir, check_weights=not compile_only)
    except ConfigError as e:
        print(f"generate_shader_config: ERROR: {e}", file=sys.stderr)
        return 2
    if compile_only:
        ab, sb, cb = a.compile_only_bins
        if sb != d["strength"] or cb != d["coherence"]:
            print("generate_shader_config: ERROR: --compile-only-bins may change the angle count only unless thresholds are "
                  "available for the requested strength/coherence bins (use an export that has them)", file=sys.stderr)
            return 2
        d = dict(d, angle=ab, hashes=ab * sb * cb)
    spec = build_spec(m, d)
    fp = spec_fingerprint(spec)
    out.mkdir(parents=True, exist_ok=True)
    (out / "RAISRModelConfig.hlsli").write_text(emit_hlsli(m, d, spec, fp, compile_only), encoding="utf-8", newline="\n")
    (out / "shader_config.json").write_text(json.dumps(dict(
        spec=spec, spec_fingerprint=fp, compile_only=compile_only, source_model_fingerprint=m.get("model_fingerprint"),
        source_weights_sha256=m["weights_sha256"], source_export=str(model_dir).replace("\\", "/"),
        gaussian_weights=gaussian_weights(d["window"], m["features"]["gaussian_sigma"])), indent=2), encoding="utf-8")
    print(f"generated {out}/RAISRModelConfig.hlsli  hash={d['hashes']}  spec_fingerprint={fp[:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
