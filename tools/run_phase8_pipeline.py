"""Phase 8 full-pipeline GPU validation and benchmark of hash variants H0..H5 on a dense model the harness can execute.

Stages:  build   compile variant DXIL into per-variant shader directories (H0 = the CMake-built DXIL, never recompiled here)
         hash    per-pixel hash agreement: GPU variant vs GPU H0 vs CPU reference hash, every mismatch traced to exact decision margins
         recon   complete-reconstruction difference of each variant vs H0 (same coefficients, same input)
         bench   matched hardware benchmark (debug layer OFF, interleaved variant order, repetitions, stability flag)
Scope: the model is whatever --model-dir holds.  For the golden export that is a J0-shaped STAND-IN, not a frozen J model.
Exit codes: 0 ok, 1 validation failure, 10 no hardware adapter, 2 usage.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raisr.phase8 import boundary_analysis as ba  # noqa: E402
from raisr.phase8 import reference  # noqa: E402
from raisr.phase8.degeneracy import DegeneracyPolicy  # noqa: E402
from raisr.phase8.reference import HashSpec  # noqa: E402
from raisr.phase8.shader_config import render_hash_config  # noqa: E402


def _load(name: str, path: Path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


p7 = _load("compile_phase7_variants", ROOT / "tools/compile_phase7_variants.py")
g7 = _load("run_phase7_gpu", ROOT / "tools/run_phase7_gpu.py")

MODES = {"raisr_raw": (["RAISR_MODE=0"], False), "raisr_debug": (["RAISR_MODE=2"], False),
         "raisr_raw_rgba16f": (["RAISR_MODE=0", "RAISR_OUTPUT_FMT=1"], True), "raisr_raw_rgba8": (["RAISR_MODE=0", "RAISR_OUTPUT_FMT=2"], True)}
KINDS = {"H0": {"angle": "R32", "strength": "R32", "coherence": "R32"}, "H1": {"angle": "ALG32", "strength": "R32", "coherence": "R32"},
         "H2": {"angle": "R32", "strength": "ALG32", "coherence": "R32"}, "H3": {"angle": "R32", "strength": "R32", "coherence": "ALG32"},
         "H4": {"angle": "ALG32", "strength": "ALG32", "coherence": "ALG32"}, "H5": {"angle": "ALG32", "strength": "R32", "coherence": "R32"}}
OK = {"EXACT_MATCH", "HISTORICAL_REFERENCE_BOUNDARY_DIFFERENCE", "NEW_FLOATING_POINT_BOUNDARY_DIFFERENCE", "DEGENERACY_POLICY_DIFFERENCE"}


def spec_from_model(model_dir: Path) -> HashSpec:
    md = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    f = md["features"]
    return HashSpec(f["angle_bins"], tuple(f["strength_thresholds"]), tuple(f["coherence_thresholds"]), DegeneracyPolicy(f["tensor_snap_rel"], f["flat_epsilon"]),
                    f"model metadata weights_sha256={md['weights_sha256']}")


def build_variants(a, variants: list[str], spec: HashSpec, log: dict) -> dict[str, Path]:
    cfg = a.out / "cfg"
    cfg.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.shader_dir / "RAISRModelConfig.hlsli", cfg / "RAISRModelConfig.hlsli")
    text, meta = render_hash_config(spec.coherence_thresholds, spec.strength_thresholds, spec.source)
    (cfg / "RAISRHashConfig.hlsli").write_text(text, encoding="utf-8", newline="\n")
    log["hash_config_sha256"] = meta["config_sha256"]
    dirs = {}
    for v in variants:
        d = a.out / "shaders" / v
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(a.shader_dir / "shader_config.json", d / "shader_config.json")
        for name, (defs, fp16) in MODES.items():
            if v == "H0":
                shutil.copy(a.shader_dir / f"{name}.dxil", d / f"{name}.dxil")           # authoritative CMake-built reference
                continue
            vnum = int(v[1])
            extra = ["RAISR_HASH_VARIANT=%d" % vnum] + (["RAISR_ANGLE_IMPL=1"] if v.endswith("B1") else [])
            # Prefer Windows SDK DXC; VulkanSDK dxil.dll 1.10 has PSVRuntimeInfoSize mismatch.
            _winsdk_dxc = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"
            _dxc_exe = _winsdk_dxc if Path(_winsdk_dxc).exists() else "dxc"
            cmd = [_dxc_exe, "-T", "cs_6_2", "-E", "CSMain", "-O3", *sum([["-D", x] for x in defs + extra], []), *(["-enable-16bit-types"] if fp16 else []),
                   "-I", str(cfg), "-I", str(ROOT / "shaders"), "-Fo", str(d / f"{name}.dxil"), str(ROOT / "shaders/RAISR.hlsl")]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"compile {v}/{name} failed: {p.stderr[-300:]}")
        log.setdefault("dxil_sha256", {})[v] = {n: g7.sha(d / f"{n}.dxil") for n in MODES}
        dirs[v] = d
    return dirs


class Run:
    def __init__(self, exe, model, adapter, out, debug_layer):
        self.exe, self.model, self.adapter, self.out, self.debug = exe, model, adapter, out, debug_layer
        self.cmds = out / "commands.jsonl"

    def __call__(self, shader_dir: Path, args: list[str], timeout=900):
        cmd = [str(self.exe), "--model", str(self.model), "--shader-dir", str(shader_dir), *self.adapter, *(["--debug-layer"] if self.debug else []), *args]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        with self.cmds.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"cmd": cmd, "exit_code": p.returncode}) + "\n")
        return p.returncode, p.stdout + p.stderr


def stage_hash(a, run: Run, dirs, spec, cases: list[Path]) -> dict:
    rep = {"cases": len(cases), "variants": {}}
    tmp = a.out / "tmp_hash"
    allv = {v: {"pixels": 0, "vs_cpu_ref": 0, "vs_H0": 0, "per_feature_vs_H0": {"angle": 0, "strength": 0, "coherence": 0}, "classes": {}, "error_examples": {}} for v in dirs}
    conf = {v: np.zeros((spec.hash_count, spec.hash_count), np.int64) for v in dirs}
    for c in cases:
        out: dict[str, dict] = {}
        for v, d in dirs.items():
            code, text = run(d, ["--mode", "debug", "--weights", "fp32", "--input", str(c / "input_lr_rgb.npy"), "--dump-intermediates", "--output-dir", str(tmp / v)])
            if code != 0:
                raise RuntimeError(f"{v} {c.name}: harness exit {code}: {text[-300:]}")
            out[v] = {k: np.load(tmp / v / f"{k}.npy") for k in ("hash", "angle_bin", "strength_bin", "coherence_bin", "tensor_abc")}
        ref = np.load(c / "hash.npy") if (c / "hash.npy").is_file() else None
        t = out["H0"]["tensor_abc"].reshape(-1, 3)
        A, B, C = t[:, 0], t[:, 1], t[:, 2]
        truth = reference.reference_bins(A, B, C, spec, np.float64)
        for v in dirs:
            g = out[v]
            n = g["hash"].size
            e = allv[v]
            e["pixels"] += n
            if ref is not None:
                e["vs_cpu_ref"] += int((g["hash"] != ref).sum())
                if v != "H0":     # where H0 and the variant disagree: which one agrees with the CPU reference hash?
                    dis = g["hash"] != out["H0"]["hash"]
                    e["h0_vs_variant_disagreements"] = e.get("h0_vs_variant_disagreements", 0) + int(dis.sum())
                    e["h0_agrees_with_cpu_ref"] = e.get("h0_agrees_with_cpu_ref", 0) + int((dis & (out["H0"]["hash"] == ref)).sum())
                    e["variant_agrees_with_cpu_ref"] = e.get("variant_agrees_with_cpu_ref", 0) + int((dis & (g["hash"] == ref)).sum())
                    e["neither_agrees_with_cpu_ref"] = e.get("neither_agrees_with_cpu_ref", 0) + int((dis & (g["hash"] != ref) & (out["H0"]["hash"] != ref)).sum())
            e["vs_H0"] += int((g["hash"] != out["H0"]["hash"]).sum())
            np.add.at(conf[v], (out["H0"]["hash"].reshape(-1), g["hash"].reshape(-1)), 1)
            # NOTE: the debug record's per-feature bins always come from the reference path; only `hash` reflects the variant.  The variant's own
            # bins are therefore DECODED from its hash (hash = ((angle*S)+strength)*C+coherence).
            h = g["hash"].reshape(-1).astype(np.int64)
            S, Cb = spec.strength_bins, spec.coherence_bins
            bins = dict(angle=h // (S * Cb), strength=(h // Cb) % S, coherence=h % Cb, hash=h)
            if v == "H0":
                assert np.array_equal(bins["angle"], g["angle_bin"].reshape(-1)) and np.array_equal(bins["strength"], g["strength_bin"].reshape(-1))                     and np.array_equal(bins["coherence"], g["coherence_bin"].reshape(-1)), "H0 decoded bins must equal the dumped reference bins"
            e["per_feature_vs_H0"]["angle"] += int((bins["angle"] != out["H0"]["hash"].reshape(-1) // (S * Cb)).sum())
            e["per_feature_vs_H0"]["strength"] += int((bins["strength"] != (out["H0"]["hash"].reshape(-1) // Cb) % S).sum())
            e["per_feature_vs_H0"]["coherence"] += int((bins["coherence"] != out["H0"]["hash"].reshape(-1) % Cb).sum())
            res = ba.classify_deviations(A, B, C, spec, truth, {"g": bins}, {"g": KINDS[v.split("_")[0]]})["g"]
            for k, cnt in res["counts"].items():
                if cnt:
                    e["classes"][k] = e["classes"].get(k, 0) + cnt
            for k, ex in res["examples"].items():
                if k not in OK:
                    e["error_examples"].setdefault(k, {**ex, "case": c.name})
    for v, e in allv.items():
        e["agreement_vs_H0"] = 1 - e["vs_H0"] / e["pixels"]
        e["agreement_vs_cpu_reference"] = 1 - e["vs_cpu_ref"] / e["pixels"]
        rows = conf[v]
        off = rows.copy()
        np.fill_diagonal(off, 0)
        e["confusion_vs_H0_offdiag_total"] = int(off.sum())
        e["confusion_vs_H0_top_pairs"] = [{"h0": int(i), "variant": int(j), "count": int(off[i, j])} for i, j in zip(*np.unravel_index(np.argsort(-off, axis=None)[:6], off.shape)) if off[i, j]]
        np.save(a.out / f"confusion_{v}_vs_H0.npy", rows)
    rep["variants"] = allv
    return rep


def stage_recon(a, run: Run, dirs, cases: list[Path]) -> dict:
    tmp = a.out / "tmp_recon"
    tmp.mkdir(exist_ok=True)
    rep = {v: {"images": 0, "identical_images": 0, "max_abs": 0.0, "sum_abs": 0.0, "n": 0, "differing_output_pixels": 0, "output_pixels": 0, "min_psnr_db": None, "worst_case": None} for v in dirs if v != "H0"}
    for c in cases:
        outs = {}
        for v, d in dirs.items():
            code, text = run(d, ["--mode", "raw", "--weights", "fp32", "--input", str(c / "input_lr_rgb.npy"), "--output", str(tmp / f"{v}.npy")])
            if code != 0:
                raise RuntimeError(f"raw {v} {c.name}: {text[-300:]}")
            outs[v] = np.load(tmp / f"{v}.npy").astype(np.float64)
        for v in rep:
            d = np.abs(outs[v] - outs["H0"])
            e = rep[v]
            e["images"] += 1
            e["identical_images"] += int(d.max() == 0)
            e["max_abs"] = max(e["max_abs"], float(d.max()))
            e["sum_abs"] += float(d.sum())
            e["n"] += d.size
            e["differing_output_pixels"] += int((d.reshape(-1, 3).max(axis=1) > 0).sum())
            e["output_pixels"] += d.shape[0] * d.shape[1]
            mse = float((d ** 2).mean())
            psnr = float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
            if np.isfinite(psnr) and (e["min_psnr_db"] is None or psnr < e["min_psnr_db"]):
                e["min_psnr_db"], e["worst_case"] = psnr, c.name
    for e in rep.values():
        e["mean_abs"] = e.pop("sum_abs") / max(e.pop("n"), 1)
    return {"scope": "reconstruction-to-reconstruction difference vs H0, same coefficients; NOT quality against HR ground truth (no HR dataset available)", "variants": rep}


def stage_bench(a, run: Run, dirs, spec) -> dict:
    run.debug = False                                    # benchmarks ALWAYS run with the debug layer off
    w, h = (int(x) for x in a.bench_size.split("x"))
    imgs = g7.make_workloads(w, h)
    md = {"angle_bins": spec.angle_bins, "strength_thresholds": list(spec.strength_thresholds), "coherence_thresholds": list(spec.coherence_thresholds),
          "gradient_window": 3, "gaussian_sigma": 1.0}
    res = {"protocol": {"debug_layer": False, "warmup": a.warmup, "iterations": a.iterations, "repetitions": a.repetitions, "lr_size": [w, h], "format": a.format,
                        "scope": "DispatchOnly (GPU timestamps around each dispatch)", "order": "variant order rotated every repetition", "unstable_spread_pct": 10.0}, "workloads": {}}
    vs = list(dirs)
    for wl in a.workloads.split(","):
        img = a.out / f"bench_input_{wl}.npy"
        np.save(img, imgs[wl])
        med = {v: [] for v in vs}
        for rep in range(a.repetitions):
            for v in vs[rep % len(vs):] + vs[:rep % len(vs)]:
                j = a.out / f"bench_{wl}_{a.format}_{v}_{rep}.json"
                code, text = run(dirs[v], ["--benchmark", "--weights", "fp32", "--output-format", a.format, "--input-format", a.input_format,
                                           "--input", str(img), "--warmup", str(a.warmup), "--iterations", str(a.iterations),
                                           "--json", str(j), "--label", f"{wl}/{v}/rep{rep}"])
                if code != 0:
                    raise RuntimeError(f"bench {wl}/{v}: {text[-300:]}")
                med[v].append(json.loads(j.read_text(encoding="utf-8"))["gpu_ms"]["median"])
        base = statistics.median(med["H0"])
        entry = {"hash_divergence": g7.hash_divergence(imgs[wl], md), "variants": {}}
        for v, s in med.items():
            m = statistics.median(s)
            spread = 100 * (max(s) - min(s)) / m
            entry["variants"][v] = {"median_of_run_medians_ms": m, "run_medians_ms": s, "spread_pct": spread, "stable": spread <= 10.0, "speedup_vs_H0": base / m,
                                    "time_reduction_pct": 100 * (1 - m / base)}
        res["workloads"][wl] = entry
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path, default=ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe")
    ap.add_argument("--shader-dir", type=Path, default=ROOT / "build/shaders")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "tests/fixtures/phase3_golden/model")
    ap.add_argument("--cases-root", type=Path, default=ROOT / "tests/fixtures/phase3_golden")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", default="H0,H1,H2,H3,H4")
    ap.add_argument("--stages", default="build,hash,recon,bench")
    ap.add_argument("--adapter-index", type=int)
    ap.add_argument("--debug-layer", action="store_true", help="validation stages only (benchmarks always run without it)")
    ap.add_argument("--format", default="rgba32f", choices=["rgba32f", "rgba16f", "rgba8"])
    ap.add_argument("--input-format", default="rgba32f", choices=["rgba32f", "rgba16f", "rgba8"], dest="input_format")
    ap.add_argument("--workloads", default="constant,ramp,smooth_noise,zoneplate,white_noise")
    ap.add_argument("--bench-size", default="1920x1080")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--repetitions", type=int, default=5)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    adapter = ["--adapter-index", str(a.adapter_index)] if a.adapter_index is not None else []
    lst = subprocess.run([str(a.exe), "--list-adapters", *adapter], capture_output=True, text=True)
    if not [x for x in (json.loads(l) for l in lst.stdout.splitlines() if l.startswith("{")) if not x.get("software")]:
        print("no hardware D3D12 adapter: SKIPPED")
        return 10
    spec = spec_from_model(a.model_dir)
    variants = a.variants.split(",")
    stages = a.stages.split(",")
    summary: dict = {"model_dir": a.model_dir.as_posix(), "model_spec_source": spec.source, "variants": variants, "stages": {}}
    run = Run(a.exe, a.model_dir, adapter, a.out, a.debug_layer)
    dirs = build_variants(a, variants, spec, summary)
    cases = sorted(p for root in ("cases", "boundary_cases") for p in (a.cases_root / root).iterdir() if (p / "input_lr_rgb.npy").is_file())
    rc = 0
    if "hash" in stages:
        summary["stages"]["hash"] = stage_hash(a, run, dirs, spec, cases)
        for v, e in summary["stages"]["hash"]["variants"].items():
            bad = {k: n for k, n in e["classes"].items() if k not in OK}
            print(f"hash  {v}: px={e['pixels']} vs_H0={e['vs_H0']} vs_cpu_ref={e['vs_cpu_ref']} classes={e['classes']}")
            rc |= 1 if bad else 0
    if "recon" in stages:
        summary["stages"]["recon"] = stage_recon(a, run, dirs, cases)
        for v, e in summary["stages"]["recon"]["variants"].items():
            print(f"recon {v}: identical_images={e['identical_images']}/{e['images']} max_abs={e['max_abs']:.3e} mean_abs={e['mean_abs']:.3e} min_psnr={e['min_psnr_db']}")
    if "bench" in stages:
        summary["stages"]["bench"] = stage_bench(a, run, dirs, spec)
        for wl, w in summary["stages"]["bench"]["workloads"].items():
            print(f"bench {wl:<13}", {v: f"{x['median_of_run_medians_ms']:.3f}ms x{x['speedup_vs_H0']:.3f}{'' if x['stable'] else '(unstable)'}" for v, x in w["variants"].items()})
    (a.out / f"pipeline_summary{'' if a.format == 'rgba32f' else '_' + a.format}.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
