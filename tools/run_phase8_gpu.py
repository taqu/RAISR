"""Phase 8 GPU tensor-classification validation: executes the tensor-only diagnostic shader (H0..H5) on the device for identical tensors,
compares against R64 / R32 / the CPU algebraic classifiers and classifies every deviation.  Hardware required; results are NOT
reconstruction timings and NOT trained-model validation (the thresholds are labelled per configuration).

    uv run python tools/run_phase8_gpu.py --exe build/tests/gpu/Release/raisr_gpu_test.exe --out outputs/phase8/gpu_validation --adapter-index 0
Exit codes: 0 all executed comparisons within the derived bounds, 1 unexplained / error-class deviations, 10 no adapter, 2 usage.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raisr.phase8 import boundary_analysis as ba  # noqa: E402
from raisr.phase8 import fast_hash, reference, tensors  # noqa: E402
from raisr.phase8.degeneracy import DegeneracyPolicy  # noqa: E402
from raisr.phase8.reference import HashSpec  # noqa: E402
from raisr.phase8.shader_config import render_hash_config, render_model_config  # noqa: E402

_s = importlib.util.spec_from_file_location("compile_phase7_variants", ROOT / "tools/compile_phase7_variants.py")
p7 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p7)

OK_CLASSES = {"EXACT_MATCH", "HISTORICAL_REFERENCE_BOUNDARY_DIFFERENCE", "NEW_FLOATING_POINT_BOUNDARY_DIFFERENCE", "DEGENERACY_POLICY_DIFFERENCE"}


def golden_spec(model_dir: Path) -> HashSpec:
    md = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    f = md["features"]
    return HashSpec(f["angle_bins"], tuple(f["strength_thresholds"]), tuple(f["coherence_thresholds"]),
                    DegeneracyPolicy(f["tensor_snap_rel"], f["flat_epsilon"]), f"golden model thresholds (stand-in; NOT J0) weights_sha256={md['weights_sha256']}")


def run_probe(exe: Path, shader_dir: Path, model: Path, dxil: Path, inp: Path, out: Path, adapter: list[str], log: list) -> tuple[np.ndarray, np.ndarray]:
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(exe), "--model", str(model), "--shader-dir", str(shader_dir), *adapter, "--probe", "tensor", "--probe-input", str(inp), "--probe-dxil", str(dxil), "--output-dir", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    log.append({"cmd": cmd, "exit_code": p.returncode, "stdout_tail": p.stdout.strip().splitlines()[-2:], "stderr_tail": p.stderr.strip().splitlines()[-3:]})
    if p.returncode != 0:
        raise RuntimeError(f"probe failed ({p.returncode}): {p.stderr.strip()[-300:]}")
    return np.load(out / "tensor_probe_uints.npy"), np.load(out / "tensor_probe_floats.npy")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path, default=ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe")
    ap.add_argument("--shader-dir", type=Path, default=ROOT / "build/shaders")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "tests/fixtures/phase3_golden/model")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase8/gpu_validation")
    ap.add_argument("--adapter-index", type=int)
    ap.add_argument("--random", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    adapter = ["--adapter-index", str(a.adapter_index)] if a.adapter_index is not None else []
    base = (a.shader_dir / "RAISRModelConfig.hlsli").read_text(encoding="utf-8") if (a.shader_dir / "RAISRModelConfig.hlsli").is_file() else (ROOT / "shaders/generated/RAISRModelConfig.hlsli").read_text(encoding="utf-8")
    lst = subprocess.run([str(a.exe), "--list-adapters", *adapter], capture_output=True, text=True)
    adapters = [json.loads(l) for l in lst.stdout.splitlines() if l.startswith("{")]
    hw = [x for x in adapters if not x.get("software")]
    if not hw:
        print("no hardware D3D12 adapter: SKIPPED (BLOCKED_NO_GPU)")
        return 10
    specs = {"golden_thresholds_8x3x2": golden_spec(a.model_dir), "synthetic_8x3x2b": tensors.SYNTH_8x3x2b, "synthetic_8x4x3": tensors.SYNTH_8x4x3, "synthetic_8x1x1": tensors.SYNTH_8x1x1}
    log: list = []
    report: dict = {"adapters": adapters, "selected_adapter_args": adapter, "dxc": p7.dxc_path(), "seed": a.seed, "random_tensors": a.random, "configs": {}}
    worst = 0
    for sname, spec in specs.items():
        cfg = a.out / f"cfg_{sname}"
        cfg.mkdir(exist_ok=True)
        (cfg / "RAISRModelConfig.hlsli").write_text(render_model_config(base, spec), encoding="utf-8", newline="\n")
        text, hmeta = render_hash_config(spec.coherence_thresholds, spec.strength_thresholds, spec.source)
        (cfg / "RAISRHashConfig.hlsli").write_text(text, encoding="utf-8", newline="\n")
        Ab, Bb, Cb, lab = tensors.boundary_tensors(spec, a.seed)
        Ar, Br, Cr = tensors.random_tensors(a.random, a.seed)
        A, B, C = (np.concatenate([x, y]) for x, y in ((Ab, Ar), (Bb, Br), (Cb, Cr)))
        families = np.concatenate([lab, np.full(Ar.size, "random")])
        inp = a.out / f"tensors_{sname}.npy"
        np.save(inp, np.stack([A, B, C], axis=1).astype(np.float32))
        truth = reference.reference_bins(A, B, C, spec, np.float64)
        r32 = reference.reference_bins(A, B, C, spec, np.float32)
        variants = ["H0", "H1", "H2", "H3", "H4"] + (["H5"] if spec.strength_bins == 1 and spec.coherence_bins == 1 else [])
        if spec.strength_bins == 1 and spec.coherence_bins == 1:
            variants = ["H0", "H1", "H4", "H5"]
        gpu: dict = {}
        crep = {"spec_source": spec.source, "thresholds": {"strength": list(spec.strength_thresholds), "coherence": list(spec.coherence_thresholds)},
                "hash_config_sha256": hmeta["config_sha256"], "tensors": int(A.size), "boundary_tensors": int(Ab.size), "variants": {}}
        for v in variants + (["H4_B1"] if "H4" in variants else []):
            vnum = int(v[1]); defines = [f"RAISR_HASH_VARIANT={vnum}"] + (["RAISR_ANGLE_IMPL=1"] if v.endswith("_B1") else [])
            r = p7.compile_one(a.out, f"{sname}_{v}", "Phase8TensorClassify.hlsl", defines, [cfg, ROOT / "shaders"])
            if not r["compiled"]:
                crep["variants"][v] = {"status": "SHADER_COMPILE_FAILED", "stderr": r.get("stderr_tail")}
                worst = 1
                continue
            u, f = run_probe(a.exe, a.shader_dir, a.model_dir, a.out / f"{sname}_{v}.dxil", inp, a.out / f"probe_{sname}_{v}", adapter, log)
            gpu[v] = dict(angle=u[:, 0].astype(np.int64), strength=u[:, 1].astype(np.int64), coherence=u[:, 2].astype(np.int64), hash=u[:, 3].astype(np.int64))
            crep["variants"][v] = {"status": "EXECUTED", "dxil_sha256": r["dxil_sha256"], "hash_in_range": bool(gpu[v]["hash"].max() < spec.hash_count)}
        for v, g in gpu.items():
            vb = v.split("_")[0]
            cpu = fast_hash.compute_hash(A, B, C, spec, vb, np.float32)
            repl = {"H0": (0, 0, 0), "H1": (1, 0, 0), "H2": (0, 1, 0), "H3": (0, 0, 1), "H4": (1, 1, 1), "H5": (1, 0, 0)}[vb]
            kinds = {f: ("ALG32" if rep else "R32") for f, rep in zip(("angle", "strength", "coherence"), repl)}
            if vb == "H5":
                kinds = {"angle": "ALG32", "strength": "R32", "coherence": "R32"}
            res = ba.classify_deviations(A, B, C, spec, truth, {"gpu": g}, {"gpu": kinds})["gpu"]
            entry = crep["variants"][v]
            entry["vs_R64_classes"] = {k: n for k, n in res["counts"].items() if n}
            entry["error_class_examples"] = {k: e for k, e in res["examples"].items() if k not in OK_CLASSES}
            entry["gpu_vs_cpu_same_variant_fp32_mismatches"] = {k: int((g[k] != cpu[k]).sum()) for k in ("angle", "strength", "coherence", "hash")}
            entry["gpu_vs_gpu_H0_mismatches"] = {k: int((g[k] != gpu["H0"][k]).sum()) for k in ("angle", "strength", "coherence", "hash")} if "H0" in gpu else None
            per = res["per_sample"]
            entry["by_family_deviations"] = {fam: int(((per != "EXACT_MATCH") & (families == fam)).sum()) for fam in sorted(set(families))}
            if any(n for k, n in res["counts"].items() if k not in OK_CLASSES):
                worst = 1
            # observed margins of the GPU deviations (measured, not a bound)
            m = ba.exact_margins(A, B, C, spec)
            dev = g["angle"] != truth["angle"]
            entry["observed_max_angle_margin_bins_of_deviation"] = float(m["angle_margin_bins"][dev].max()) if dev.any() else None
            print(f"{sname:<26}{v:<7} vs_R64 {entry['vs_R64_classes']}  gpu-vs-H0 {entry['gpu_vs_gpu_H0_mismatches']}")
        if "H4" in gpu and "H4_B1" in gpu:
            crep["H4_B0_vs_B1_gpu_mismatches"] = int((gpu["H4"]["hash"] != gpu["H4_B1"]["hash"]).sum())
        report["configs"][sname] = crep
    report["commands"] = log
    (a.out / "gpu_tensor_validation.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("STATUS:", "PASS" if worst == 0 else "DEVIATIONS_OUTSIDE_BOUNDS")
    return worst


if __name__ == "__main__":
    sys.exit(main())
