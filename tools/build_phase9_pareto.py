"""Stage 9.11 — Quality–Performance Pareto Frontier.

Loads quality and performance results from earlier stages, constructs the
Pareto frontier across quality × suppression_overhead dimensions, and
proposes runtime configuration profiles.

Inputs:
    outputs/phase9/quality/quality_summary.json
    outputs/phase9/hardware/<workstation>/<adapter>/phase9_suppression/suppression_overhead.json
    outputs/phase9/formats/format_validation.json

Outputs:
    outputs/phase9/pareto/
        quality_performance_pareto.json
        selected_configurations.json
        runtime_profiles.json

Usage:
    uv run python tools/build_phase9_pareto.py [--model J9]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASE9 = ROOT / "outputs/phase9"
MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"


def _load_quality(quality_dir: Path) -> dict:
    p = quality_dir / "quality_summary.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _load_overhead(hardware_dir: Path) -> dict:
    """Find the most recent suppression_overhead.json under hardware/."""
    results = []
    for path in hardware_dir.rglob("suppression_overhead.json"):
        results.append(json.loads(path.read_text(encoding="utf-8")))
    if not results:
        return {}
    # Merge by workstation/adapter identity
    merged: dict = {}
    for r in results:
        ws = r.get("workstation_id", "unknown")
        adapter = r.get("adapter", {}).get("description", "unknown")
        key = f"{ws}/{adapter}"
        merged[key] = r.get("per_model_overhead", {})
    return merged


def _load_format_validation(formats_dir: Path) -> dict:
    p = formats_dir / "format_validation.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _build_configurations(models: list[str], quality: dict, overhead: dict, fmt_val: dict) -> list[dict]:
    """Build list of fully-specified candidate configurations."""
    configs = []

    suppression_modes = {
        "P0": {"mode": 0, "name": "P0_identity", "hlsl_define": "RAISR_ARTIFACT_SUPPRESSION_MODE=0"},
        "P1": {"mode": 1, "name": "P1_hard_clamp", "hlsl_define": "RAISR_ARTIFACT_SUPPRESSION_MODE=1"},
        "P4_range": {"mode": 4, "name": "P4_local_range", "hlsl_define": "RAISR_ARTIFACT_SUPPRESSION_MODE=4"},
        "P5_p1_bilin": {"mode": 5, "name": "P5_chroma_preserving", "hlsl_define": "RAISR_ARTIFACT_SUPPRESSION_MODE=5"},
    }

    for mid in models:
        q = quality.get(mid, {})
        p0_q = q.get("P0", {})

        for cand_key, sup_info in suppression_modes.items():
            cand_q = q.get(cand_key, {})
            if not cand_q:
                continue

            # Overhead data (from first available hardware result)
            cand_overhead_ratio = None
            cand_overhead_ms = None
            for hw_key, hw_data in overhead.items():
                mid_data = hw_data.get(mid, {})
                var_key = cand_key if cand_key != "P0" else None
                if var_key and var_key in mid_data:
                    cand_overhead_ratio = mid_data[var_key].get("overhead_ratio_mean")
                    cand_overhead_ms = mid_data[var_key].get("overhead_ms_mean")
                    break

            # Format support (inferred from compile results)
            formats_supported = ["rgba32f"]
            mid_fmt = fmt_val.get(mid, {})
            if mid_fmt.get("rgba16f", {}).get("psnr_vs_fp32_mean") is not None:
                formats_supported.append("rgba16f")
            if mid_fmt.get("rgba8", {}).get("psnr_vs_fp32_mean") is not None:
                formats_supported.append("rgba8")

            configs.append({
                "model_id": mid,
                "suppression_candidate": cand_key,
                "suppression_mode": sup_info["mode"],
                "suppression_name": sup_info["name"],
                "hlsl_define": sup_info["hlsl_define"],
                "output_format": "rgba32f",
                "psnr_luma_mean": cand_q.get("psnr_luma_full_mean"),
                "ssim_luma_mean": cand_q.get("ssim_luma_full_mean"),
                "a0_mean": cand_q.get("a0_ringing_near_edge_mean"),
                "a1_mean": cand_q.get("a1_overshoot_frac_mean"),
                "a9_grad_ratio_mean": cand_q.get("a9_grad_ratio_mean"),
                "psnr_delta_vs_p0": (
                    round(cand_q.get("psnr_luma_full_mean", 0) - p0_q.get("psnr_luma_full_mean", 0), 4)
                    if p0_q.get("psnr_luma_full_mean") is not None else None
                ),
                "overhead_ratio": cand_overhead_ratio,
                "overhead_ms": cand_overhead_ms,
                "formats_supported": formats_supported,
                "numerics_validated": cand_key in ("P0", "P1", "P4_range"),
            })

    return configs


def _pareto_dominates(a: dict, b: dict) -> bool:
    """Return True if configuration a dominates b on (psnr, -overhead_ratio)."""
    a_psnr = a.get("psnr_luma_mean") or 0
    b_psnr = b.get("psnr_luma_mean") or 0
    a_oh = a.get("overhead_ratio") or 1.0
    b_oh = b.get("overhead_ratio") or 1.0

    return a_psnr >= b_psnr and a_oh <= b_oh and (a_psnr > b_psnr or a_oh < b_oh)


def _build_pareto(configs: list[dict]) -> list[dict]:
    """Return Pareto-optimal subset (maximize psnr, minimize overhead_ratio)."""
    pareto = []
    for c in configs:
        if not c.get("numerics_validated", False):
            continue
        dominated = any(_pareto_dominates(other, c) for other in configs if other is not c
                        and other.get("model_id") == c.get("model_id")
                        and other.get("numerics_validated", False))
        if not dominated:
            pareto.append(c)
    return pareto


def _select_runtime_profiles(pareto: list[dict], all_configs: list[dict]) -> dict:
    """Select Reference, Quality, Balanced, Performance profiles."""
    profiles: dict = {}

    # Reference: P0, RGBA32F, any model (prefer J9 or J10)
    ref_candidates = [c for c in all_configs if c["suppression_candidate"] == "P0"
                      and c["output_format"] == "rgba32f"]
    if ref_candidates:
        ref = sorted(ref_candidates, key=lambda c: (c["model_id"] not in ("J9", "J10")))[0]
        profiles["Reference"] = {
            **ref,
            "rationale": "P0 identity mode, RGBA32F, frozen model — numerical reference configuration",
        }

    # Quality: best PSNR among Pareto + good artifact reduction
    quality_cands = sorted(
        [c for c in pareto if c.get("a0_mean") is not None],
        key=lambda c: (-(c.get("psnr_luma_mean") or 0), c.get("a0_mean") or 1.0)
    )
    if quality_cands:
        profiles["Quality"] = {
            **quality_cands[0],
            "rationale": "Best artifact reduction without PSNR regression, RGBA32F",
        }

    # Balanced: P4_range (best artifact reduction, low overhead)
    balanced_cands = [c for c in pareto if c["suppression_candidate"] == "P4_range"]
    if balanced_cands:
        profiles["Balanced"] = {
            **balanced_cands[0],
            "rationale": "P4 local-range suppression — best measured artifact reduction with minimal overhead",
        }

    # Performance: P0 or P1 on a lightweight model
    perf_cands = [c for c in all_configs
                  if c["suppression_candidate"] in ("P0", "P1")
                  and c["model_id"] in ("J9", "J10")
                  and c["output_format"] == "rgba32f"]
    if perf_cands:
        perf = sorted(perf_cands, key=lambda c: (c["suppression_candidate"] == "P1", 0))[0]
        profiles["Performance"] = {
            **perf,
            "rationale": "Non-adaptive sparse model, suppression disabled or minimal — lowest overhead",
        }

    return profiles


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+",
                    default=["J0", "J3", "J7", "J9", "J10"])
    ap.add_argument("--quality-dir", type=Path, default=PHASE9 / "quality")
    ap.add_argument("--hardware-dir", type=Path, default=PHASE9 / "hardware")
    ap.add_argument("--formats-dir", type=Path, default=PHASE9 / "formats")
    ap.add_argument("--out", type=Path, default=PHASE9 / "pareto")
    a = ap.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)

    quality = _load_quality(a.quality_dir)
    overhead = _load_overhead(a.hardware_dir)
    fmt_val = _load_format_validation(a.formats_dir)

    if not quality:
        print("WARNING: quality_summary.json not found — Pareto will be quality-dimension-only",
              file=sys.stderr)

    configs = _build_configurations(a.models, quality, overhead, fmt_val)
    pareto = _build_pareto(configs)
    profiles = _select_runtime_profiles(pareto, configs)

    # Annotate dominated status
    dominated_set = {id(c) for c in configs if c not in pareto}
    for c in configs:
        c["pareto_optimal"] = id(c) not in dominated_set

    pareto_doc = {
        "note": (
            "Pareto frontier maximizing psnr_luma × minimizing overhead_ratio. "
            "Only numerically validated configurations included. "
            "Overhead data may be absent if benchmark has not been run."
        ),
        "dimensions": ["psnr_luma_mean (maximize)", "overhead_ratio (minimize, default=1.0 when unavailable)"],
        "all_configurations": configs,
        "pareto_optimal": pareto,
        "total": len(configs),
        "pareto_count": len(pareto),
    }

    (a.out / "quality_performance_pareto.json").write_text(
        json.dumps(pareto_doc, indent=2), encoding="utf-8")
    print(f"Written: quality_performance_pareto.json  ({len(pareto)}/{len(configs)} Pareto-optimal)")

    (a.out / "selected_configurations.json").write_text(
        json.dumps(configs, indent=2), encoding="utf-8")
    print(f"Written: selected_configurations.json  ({len(configs)} configs)")

    (a.out / "runtime_profiles.json").write_text(
        json.dumps(profiles, indent=2), encoding="utf-8")
    print(f"Written: runtime_profiles.json  ({len(profiles)} profiles)")

    # Print profiles
    print("\n--- Runtime Profiles ---")
    for pname, pcfg in profiles.items():
        print(f"\n  {pname}:")
        print(f"    Model: {pcfg.get('model_id')}  "
              f"Suppression: {pcfg.get('suppression_candidate')}  "
              f"Format: {pcfg.get('output_format')}")
        print(f"    PSNR: {pcfg.get('psnr_luma_mean')}  "
              f"A0: {pcfg.get('a0_mean')}  "
              f"Overhead: {pcfg.get('overhead_ratio', 'N/A')}")
        print(f"    {pcfg.get('rationale', '')}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
