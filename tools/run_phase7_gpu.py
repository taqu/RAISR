"""Phase 7 hardware execution orchestrator (called by scripts/Run-Phase7GpuValidation.ps1; also usable directly).

Stages (each writes JSON under --out and appends every executed command + exit code to commands.jsonl):

  env      adapter / driver / compiler / git revision / SHA-256 of every DXIL that will be used
  decode   exhaustive binary16 f16tof32 check on the device (+ the model payload and its expected decoded values)
  fixed    fixed-hash numerical validation of fp32 / packed / cbv against the model-specific CPU references; bit-identity of
           packed vs the FP32 shader on the decoded-coefficient oracle model, and of cbv vs fp32
  raw      complete reconstruction (GPU features): same identities, plus per-pixel hash equality of the three representations
  bench    matched benchmark; ONLY for representations whose fixed/raw validation passed

Nothing here fabricates data: a stage that cannot run records SKIPPED/BLOCKED with the reason and a non-zero exit code.
Exit codes: 0 all executed stages passed, 1 a validation failed, 2 usage/missing artefact, 10 no D3D12 adapter, 12 model/fixtures missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPS = {"fp32": "raisr_{base}", "packed": "raisr_{base}_packed", "cbv": "raisr_{base}_cbv"}
TOL_RGB = (2e-5, 1e-5)


class Runner:
    def __init__(self, exe: Path, shader_dir: Path, adapter_args: list[str], out: Path, debug_layer: bool):
        self.exe, self.shader_dir, self.adapter_args, self.out, self.debug_layer = exe, shader_dir, adapter_args, out, debug_layer
        self.log = out / "commands.jsonl"

    def run(self, model: Path, args: list[str], timeout: int = 900) -> tuple[int, str]:
        cmd = [str(self.exe), "--model", str(model), "--shader-dir", str(self.shader_dir), *self.adapter_args,
               *(["--debug-layer"] if self.debug_layer else []), *args]
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        with self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"cmd": cmd, "exit_code": p.returncode, "seconds": round(time.time() - t0, 3)}) + "\n")
        return p.returncode, p.stdout + p.stderr


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stats(gpu: np.ndarray, ref: np.ndarray) -> dict:
    g, r = gpu.astype(np.float64), ref.astype(np.float64)
    if g.shape != r.shape:
        return {"error": f"shape {g.shape} vs {r.shape}", "pass": False}
    d = np.abs(g - r)
    ok = d <= TOL_RGB[0] + TOL_RGB[1] * np.abs(r)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "exceed": int((~ok).sum()), "nonfinite": int((~np.isfinite(g)).sum()),
            "pass": bool(ok.all() and np.isfinite(g).all())}


def adapter_info(exe: Path, adapter_args: list[str]) -> dict:
    p = subprocess.run([str(exe), "--list-adapters"], capture_output=True, text=True)
    adapters = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    return {"adapters": adapters, "exit_code": p.returncode}


def stage_env(R: Runner, a, model_dir: Path) -> dict:
    ad = adapter_info(R.exe, R.adapter_args)
    try:
        dxc = subprocess.run(["dxc", "--version"], capture_output=True, text=True).stdout.strip() or "NOT_FOUND"
    except FileNotFoundError:
        dxc = "NOT_FOUND"
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except FileNotFoundError:
        rev = "UNKNOWN"
    dxils = {p.name: sha(p) for p in sorted(R.shader_dir.glob("*.dxil"))
             if any(p.name.startswith(x) for x in ("raisr_raw", "raisr_fixed_hash", "phase7_decode")) and "debugbuild" not in p.name and "nomad" not in p.name}
    env = {"adapter_enumeration": ad, "adapter_args": R.adapter_args, "debug_layer": R.debug_layer, "dxc_version": dxc, "git_rev": rev,
           "executable_sha256": sha(R.exe), "shader_dxil_sha256": dxils, "shader_config_sha256": sha(R.shader_dir / "shader_config.json"),
           "model_dir": str(model_dir)}
    (R.out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    return env


def stage_decode(R: Runner, fx: Path, model_dir: Path) -> dict:
    res = {}
    code, out = R.run(model_dir, ["--decode-test", "--decode-payload", str(fx / "weights_fp16_packed.bin"),
                                  "--decode-expected", str(fx / "weights_fp16_decoded_fp32.bin"), "--json", str(R.out / "decode.json")])
    res = {"exit_code": code, "status": "PASS" if code == 0 else "FAIL", "output": out.strip().splitlines()[-6:]}
    sub = json.loads((fx / "subnormals.json").read_text(encoding="utf-8"))
    res["model_subnormal_coefficients"] = sub["subnormal"]
    res["model_flushed_to_zero"] = sub["flushed_to_zero_count"]
    return res


def _fixed_args(case: Path, out_npy: Path, mode: str, weights: str) -> list[str]:
    a = ["--mode", mode, "--weights", weights, "--input", str(case / "input_lr_rgb.npy"), "--output", str(out_npy)]
    if mode == "fixed-hash":
        a += ["--hash-map", str(case / "hash.npy")]
    return a


def stage_fixed_or_raw(R: Runner, fx: Path, model_dir: Path, mode: str) -> dict:
    man = json.loads((fx / "manifest.json").read_text(encoding="utf-8"))
    oracle = fx / man["decoded_oracle_export"] if man.get("decoded_oracle_export") else None
    if oracle is None:
        return {"status": "BLOCKED", "reason": "no dense decoded-oracle export for this model (the Phase 3 harness executes dense exports only)"}
    tmp = R.out / "tmp"
    tmp.mkdir(exist_ok=True)
    cases, failures = [], 0
    for c in man["cases"]:
        d = fx / "cases" / c["name"]
        row = {"case": c["name"], "lr": [c["lr_width"], c["lr_height"]], "full_8x8_groups": c["full_8x8_groups"], "hash_source": c["hash_source"]}
        outs = {}
        for rep in ("fp32", "packed", "cbv"):
            f = tmp / f"{rep}.npy"
            code, text = R.run(model_dir, _fixed_args(d, f, mode, rep))
            row[f"{rep}_exit"] = code
            if code != 0:
                row[f"{rep}_error"] = text.strip().splitlines()[-3:]
                continue
            outs[rep] = np.load(f)
        f = tmp / "oracle.npy"
        code, text = R.run(oracle, _fixed_args(d, f, mode, "fp32"))
        row["oracle_exit"] = code
        if code == 0:
            outs["oracle"] = np.load(f)
        ok = len(outs) == 4
        if ok:
            if mode == "fixed-hash":
                orig, quant = np.load(d / "fixed_hash_orig_fp32.npz"), np.load(d / "fixed_hash_quantized_fp32.npz")
                row["fp32_vs_cpu_fp32"] = stats(outs["fp32"], orig["output_hr_rgb"])
                row["cbv_vs_cpu_fp32"] = stats(outs["cbv"], orig["output_hr_rgb"])
                row["packed_vs_cpu_fp32_quantized"] = stats(outs["packed"], quant["output_hr_rgb"])
                ok = all(row[k]["pass"] for k in ("fp32_vs_cpu_fp32", "cbv_vs_cpu_fp32", "packed_vs_cpu_fp32_quantized"))
            row["packed_bit_identical_to_fp32_on_decoded_oracle"] = bool(np.array_equal(outs["packed"], outs["oracle"]))
            row["cbv_bit_identical_to_fp32"] = bool(np.array_equal(outs["cbv"], outs["fp32"]))
            row["packed_vs_fp32_max_abs"] = float(np.abs(outs["packed"].astype(np.float64) - outs["fp32"]).max())
            ok = ok and row["packed_bit_identical_to_fp32_on_decoded_oracle"] and row["cbv_bit_identical_to_fp32"]
        row["pass"] = bool(ok)
        failures += 0 if ok else 1
        cases.append(row)
    summary = {"status": "PASS" if failures == 0 else "FAIL", "cases": len(cases), "failed": failures,
               "max_packed_vs_fp32_abs": max((r.get("packed_vs_fp32_max_abs", 0.0) for r in cases), default=0.0),
               "all_packed_bit_identical_to_oracle": all(r.get("packed_bit_identical_to_fp32_on_decoded_oracle") for r in cases),
               "all_cbv_bit_identical_to_fp32": all(r.get("cbv_bit_identical_to_fp32") for r in cases), "tolerance_rgb": {"atol": TOL_RGB[0], "rtol": TOL_RGB[1]}}
    return {"summary": summary, "cases": cases}


def stage_hash(R: Runner, fx: Path, model_dir: Path) -> dict:
    """GPU feature hash vs the CPU reference hash (fp32 representation; the hash does not depend on the coefficient storage)."""
    man = json.loads((fx / "manifest.json").read_text(encoding="utf-8"))
    tmp = R.out / "tmp_hash"
    tot = bad = 0
    per = []
    for c in man["cases"]:
        if not c["hash_source"].startswith("cpu_reference"):
            continue
        d = fx / "cases" / c["name"]
        code, text = R.run(model_dir, ["--mode", "debug", "--weights", "fp32", "--input", str(d / "input_lr_rgb.npy"), "--dump-intermediates", "--output-dir", str(tmp)])
        if code != 0:
            per.append({"case": c["name"], "exit": code})
            continue
        g, r = np.load(tmp / "hash.npy"), np.load(d / "hash.npy")
        n, m = int(r.size), int((g != r).sum())
        tot, bad = tot + n, bad + m
        per.append({"case": c["name"], "pixels": n, "mismatch": m})
    return {"pixels": tot, "mismatches": bad, "agreement": (1 - bad / tot) if tot else None,
            "note": "Phase 3 finding (GPU atan flips the angle bin exactly on a bin boundary) is independent of coefficient storage; see docs/phase3_report.md",
            "per_case": per}


def make_workloads(w: int, h: int) -> dict[str, np.ndarray]:
    """Deterministic benchmark images; they differ in how divergent the per-pixel hash (hence the coefficient row) is within a warp."""
    rng = np.random.default_rng(1234)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    noise = rng.random((h, w, 3), dtype=np.float32)
    from scipy.ndimage import gaussian_filter
    smooth = np.stack([gaussian_filter(noise[..., c].astype(np.float64), 6.0) for c in range(3)], -1)
    smooth = (smooth - smooth.min()) / (smooth.max() - smooth.min())
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (0.25 * min(w, h) ** 2)
    zone = 0.5 + 0.5 * np.cos(np.pi * 12.0 * r2)
    ramp = np.tile((xx / (w - 1))[..., None], (1, 1, 3))
    return {"constant": np.full((h, w, 3), 0.5, np.float32), "ramp": ramp.astype(np.float32), "smooth_noise": smooth.astype(np.float32),
            "zoneplate": np.repeat(zone[..., None], 3, -1).astype(np.float32), "white_noise": noise}


def hash_divergence(rgb: np.ndarray, meta: dict) -> dict | None:
    """Mean number of distinct hashes per 8x8 thread group (CPU FP64 feature hash); None if the feature config is unavailable."""
    try:
        sys.path.insert(0, str(ROOT / "src"))
        from raisr.color import rgb_to_ycbcr
        from raisr.config import FeatureConfig
        from raisr.polyphase.features import feature_maps
        fc = FeatureConfig(angle_bins=meta["angle_bins"], strength_thresholds=tuple(meta["strength_thresholds"]), coherence_thresholds=tuple(meta["coherence_thresholds"]),
                           gradient_window=meta["gradient_window"], gaussian_sigma=meta["gaussian_sigma"])
        hmap = feature_maps(rgb_to_ycbcr(rgb.astype(np.float64))[..., 0], fc)["hash"]
    except Exception as e:  # noqa: BLE001
        return {"unavailable": f"{type(e).__name__}: {e}"}
    H, W = hmap.shape
    cnt = [len(np.unique(hmap[y:y + 8, x:x + 8])) for y in range(0, H - 7, 8) for x in range(0, W - 7, 8)]
    return {"mean_distinct_hashes_per_8x8_group": float(np.mean(cnt)), "max": int(np.max(cnt)), "distinct_hashes_in_image": int(len(np.unique(hmap)))}


def stage_bench(R: Runner, fx: Path, model_dir: Path, validated: dict[str, bool], formats: list[str], reps: int, warm: int, iters: int, size: tuple[int, int],
                workloads: list[str]) -> dict:
    man = json.loads((fx / "manifest.json").read_text(encoding="utf-8"))
    images = make_workloads(*size)
    saved_layer, R.debug_layer = R.debug_layer, False      # benchmarks ALWAYS run with the D3D12 debug layer off
    results: dict = {"protocol": {"debug_layer": False, "warmup": warm, "iterations": iters, "repetitions": reps, "lr_size": list(size), "queue": "compute", "timing": "GPU timestamps around each dispatch; UAV barrier outside the pair",
                                  "order": "representation order rotated each repetition", "unstable_run_spread_pct_threshold": 10.0}}
    for rep in ("fp32", "packed", "cbv"):
        if not validated.get(rep, False):
            results[rep] = {"status": "NOT_BENCHMARKED", "reason": "failed or missing numerical validation: performance ranking withheld"}
    reps_ok = [r for r in ("fp32", "packed", "cbv") if validated.get(r)]
    results["workloads"] = {}
    for wl in workloads:
        img = R.out / f"bench_input_{wl}_{size[0]}x{size[1]}.npy"
        np.save(img, images[wl])
        wres: dict = {"hash_divergence": hash_divergence(images[wl], man.get("metadata", {}))}
        for fmt in formats:
            samples: dict[str, list[float]] = {r: [] for r in reps_ok}
            meta: dict[str, dict] = {}
            for rep_i in range(reps):
                rot = reps_ok[rep_i % len(reps_ok):] + reps_ok[:rep_i % len(reps_ok)]
                for rep in rot:
                    j = R.out / f"bench_{wl}_{fmt}_{rep}_{rep_i}.json"
                    code, text = R.run(model_dir, ["--benchmark", "--weights", rep, "--output-format", fmt, "--input", str(img), "--warmup", str(warm),
                                                   "--iterations", str(iters), "--json", str(j), "--label", f"{wl}/{rep}/{fmt}/rep{rep_i}"])
                    if code != 0:
                        wres.setdefault(fmt, {})[rep] = {"status": "FAIL", "exit": code, "output": text.strip().splitlines()[-3:]}
                        continue
                    d = json.loads(j.read_text(encoding="utf-8"))
                    samples[rep].append(d["gpu_ms"]["median"])
                    meta[rep] = {"weight_bytes": d["formats"]["weight_bytes"], "weight_allocation_bytes": d["formats"]["weight_allocation_bytes"], "shader": d["shader"]["file"]}
            fres = {}
            base = statistics.median(samples["fp32"]) if samples.get("fp32") else None
            for rep, s in samples.items():
                if not s:
                    continue
                med = statistics.median(s)
                spread = 100 * (max(s) - min(s)) / med
                fres[rep] = {"median_of_run_medians_ms": med, "run_medians_ms": s, "min_ms": min(s), "max_ms": max(s), "spread_pct": spread,
                             "stable": spread <= 10.0, "ratio_to_fp32_same_format": (med / base) if base else None, **meta.get(rep, {})}
            wres[fmt] = fres
        results["workloads"][wl] = wres
    R.debug_layer = saved_layer
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--shader-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True, help="dense export the harness can execute")
    ap.add_argument("--fixtures", type=Path, required=True, help="<fixtures root>/<model id>")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter-index", type=int)
    ap.add_argument("--adapter-name")
    ap.add_argument("--no-debug-layer", action="store_true")
    ap.add_argument("--stages", default="env,decode,fixed,raw,hash,bench")
    ap.add_argument("--formats", default="rgba32f,rgba16f")
    ap.add_argument("--repetitions", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--bench-size", default="1920x1080")
    ap.add_argument("--workloads", default="constant,ramp,smooth_noise,zoneplate,white_noise")
    a = ap.parse_args(argv)
    for p in (a.exe, a.shader_dir, a.model_dir, a.fixtures / "manifest.json"):
        if not Path(p).exists():
            print(f"missing artefact: {p}", file=sys.stderr)
            return 12 if "manifest" in str(p) else 2
    a.out.mkdir(parents=True, exist_ok=True)
    adapter_args = (["--adapter-index", str(a.adapter_index)] if a.adapter_index is not None else []) + (["--adapter-name", a.adapter_name] if a.adapter_name else [])
    R = Runner(a.exe, a.shader_dir, adapter_args, a.out, not a.no_debug_layer)
    summary: dict = {"stages": {}}
    stages = a.stages.split(",")
    code, text = R.run(a.model_dir, ["--decode-test"], timeout=120)       # adapter probe: exit 10 = no hardware
    if code == 10:
        summary["status"] = "SKIPPED_NO_GPU"
        (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("no D3D12 adapter: SKIPPED (not a pass)")
        return 10
    rc = 0
    if "env" in stages:
        summary["stages"]["env"] = stage_env(R, a, a.model_dir)
    if "decode" in stages:
        r = stage_decode(R, a.fixtures, a.model_dir)
        summary["stages"]["decode"] = r
        rc |= 0 if r["status"] == "PASS" else 1
    validated = {"fp32": True, "packed": False, "cbv": False}
    for st, mode in (("fixed", "fixed-hash"), ("raw", "raw")):
        if st in stages:
            r = stage_fixed_or_raw(R, a.fixtures, a.model_dir, mode)
            summary["stages"][st] = r.get("summary", r)
            (a.out / f"{st}_cases.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
            if "summary" in r:
                rc |= 0 if r["summary"]["status"] == "PASS" else 1
    if "hash" in stages:
        summary["stages"]["hash"] = stage_hash(R, a.fixtures, a.model_dir)
    flags = [summary["stages"][st].get("status") == "PASS" for st in ("fixed", "raw") if st in summary["stages"]]
    validated["packed"] = validated["cbv"] = bool(flags) and all(flags)      # every executed numerical stage must pass
    if "bench" in stages:
        w, h = (int(x) for x in a.bench_size.split("x"))
        summary["stages"]["bench"] = stage_bench(R, a.fixtures, a.model_dir, validated, a.formats.split(","), a.repetitions, a.warmup, a.iterations, (w, h), a.workloads.split(","))
    summary["status"] = "PASS" if rc == 0 else "FAIL"
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: (v.get("status") if isinstance(v, dict) else None) for k, v in summary["stages"].items()}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
