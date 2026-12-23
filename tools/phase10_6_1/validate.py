"""Run the GPU dumps (benchmark sessions + independent AMD reference) and compare them with the CPU references.

    uv run python -m tools.phase10_6_1.validate --run artifacts/phase10_6_1/<run-id> [--debug-layer]

Writes <run>/validation/... and <run>/numerical_validation.json. Exit 0 = every *required* comparison passed
(RAISR, baselines, FSR1 wrapper vs AMD reference), 1 = a required comparison failed. FSR1 CPU-port results are
reported separately and do not change the exit code.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import common as C
from . import cpu_ref
from .compare import compare

sys.path.insert(0, str(C.ROOT / "src"))
GAMEIR = ["dynamic_town08__00__00000000", "dynamic_town08__00__00000005", "dynamic_town08__00__00000010"]


def fixtures() -> dict[str, np.ndarray]:
    sys.path.insert(0, str(C.ROOT))
    from tools.phase10_6_fsr1_validation import FIXTURES
    out = {n: g().astype(np.float32) for n, g in FIXTURES.items()}
    return out


def extra_fixtures() -> dict[str, np.ndarray]:
    yy, xx = np.mgrid[0:24, 0:40].astype(np.float32)
    asym = np.stack([(3 * xx + yy) % 17 / 16, (xx * yy) % 13 / 12, (xx + 5 * yy) % 11 / 10], axis=2)
    rng = np.random.default_rng(1061)
    noise = rng.random((32, 48, 3))
    odd = rng.random((29, 37, 3))                                             # odd size: incomplete thread groups
    # luma ramps whose lambda1 = slope^2 sits just below / at / just above the two strength thresholds
    slopes = [np.sqrt(t) * s for t in (0.0010228814365381067, 0.009069262092225033) for s in (0.999, 1.0, 1.001)]
    rows = [np.clip(0.05 + sl * np.arange(12), 0, 1) for sl in slopes]
    thr = np.repeat(np.stack([np.tile(r, (8, 1)) for r in rows]).reshape(48, 12)[..., None], 3, axis=2)
    return {k: v.astype(np.float32) for k, v in
            {"asymmetric": asym, "noise_seed1061": noise, "odd_37x29": odd, "threshold_edge": thr}.items()}


def gameir() -> tuple[dict[str, np.ndarray], list[dict]]:
    from PIL import Image
    images, records = {}, []
    for i, stem in enumerate(GAMEIR):
        p = C.ROOT / "datasets" / "gameir" / "lr" / f"{stem}__lr.rgb.png"
        if not p.is_file():
            records.append({"case": f"gameir_{i}", "status": "BLOCKED", "missing": str(p.relative_to(C.ROOT))})
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"), np.float32) / np.float32(255)
        images[f"gameir_{i}"] = rgb
        records.append({"case": f"gameir_{i}", "path": p.relative_to(C.ROOT).as_posix(), "sha256": C.sha256(p),
                        "crop": "none (full frame)", "size": [rgb.shape[1], rgb.shape[0]]})
    return images, records


def run(cmd: list, log: Path, skip: bool = False) -> None:
    if skip:
        return
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, errors="replace")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(" ".join(map(str, cmd)) + "\n" + p.stdout + p.stderr + f"\nexit={p.returncode}\n", encoding="utf-8")
    if p.returncode:
        raise SystemExit(f"command failed ({p.returncode}), see {log}\n{p.stdout}{p.stderr}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--debug-layer", action="store_true", help="separate correctness pass with the D3D12 debug layer")
    ap.add_argument("--compare-only", action="store_true", help="recompute metrics from saved inputs/outputs (no GPU)")
    ap.add_argument("--adapter-index", type=int)
    args = ap.parse_args(argv)
    run_dir = args.run.resolve()
    vdir = run_dir / ("validation_debug" if args.debug_layer else "validation")
    if (vdir / "outputs").exists() and not args.compare_only:
        raise SystemExit(f"{vdir} already holds outputs; use a fresh run directory")
    tol = json.loads((Path(__file__).parent / "tolerances.json").read_text(encoding="utf-8"))["paths"]

    core, extra = fixtures(), extra_fixtures()
    images, image_records = gameir()
    ramps = {f"ramp_{k}": C.ramp_rgb(*v) for k, v in C.SIZES.items()}   # the exact timing inputs
    cases = {**core, **extra, **images, **ramps}
    fsr_cases = {**core, **images, **extra}
    inp = vdir / "inputs"
    inp.mkdir(parents=True, exist_ok=args.compare_only)
    for name, arr in cases.items():
        if args.compare_only:
            if not np.array_equal(np.load(inp / f"{name}.npy"), arr):
                raise SystemExit(f"saved input {name} no longer matches its generator")
        else:
            np.save(inp / f"{name}.npy", arr)
    out = vdir / "outputs"

    # ---- independent AMD reference (LR -> EASU, EASU+RCAS; RCAS on the reference EASU intermediate) ----
    ref_jobs = []
    for n in fsr_cases:
        for k in ("easu", "easu_rcas"):
            ref_jobs.append(f"{k}\t{inp / (n + '.npy')}\t{out / 'ref' / f'{n}__{k}.npy'}")
    (vdir / "ref_jobs.tsv").write_text("\n".join(ref_jobs) + "\n", encoding="utf-8")
    dbg = ["--debug-layer"] if args.debug_layer else []
    if args.adapter_index is not None:
        dbg += ["--adapter-index", str(args.adapter_index)]
    ref_cmd = [C.exe("Fsr1Reference"), "--shader-dir", C.shader_dir("fsr1_easu"), "--sharpness", "0.3", *dbg]
    run(ref_cmd + ["--jobs", vdir / "ref_jobs.tsv", "--constants", vdir / "ref_constants.json"], vdir / "reference.log", args.compare_only)
    for n in fsr_cases:
        if not args.compare_only:
            np.save(inp / f"{n}__easu_ref.npy", np.load(out / "ref" / f"{n}__easu.npy")[..., :3])
    (vdir / "ref_rcas_jobs.tsv").write_text("".join(
        f"rcas\t{inp / (n + '__easu_ref.npy')}\t{out / 'ref' / f'{n}__rcas_only.npy'}\n" for n in fsr_cases), encoding="utf-8")
    run(ref_cmd + ["--jobs", vdir / "ref_rcas_jobs.tsv"], vdir / "reference_rcas.log", args.compare_only)

    # ---- the benchmark's own sessions and shaders ----
    jobs = [C.method_line(m) for m in C.METHODS]
    for n in cases:
        for m in C.BASELINES + tuple(C.MODELS):
            hashcol = [str(out / "gpu" / f"{n}__{m}__hash.npy")] if m in C.MODELS else []
            jobs.append("\t".join(["dump", m, str(inp / f"{n}.npy"), str(out / "gpu" / f"{n}__{m}.npy"), *hashcol]))
    for n, arr in fsr_cases.items():
        for m in C.FSR1:
            jobs.append(f"dump\t{m}\t{inp / (n + '.npy')}\t{out / 'gpu' / f'{n}__{m}.npy'}")
        jobs.append(f"rcas\tfsr1_easu_rcas\t{inp / (n + '__easu_ref.npy')}\t{out / 'gpu' / f'{n}__rcas_only.npy'}"
                    f"\t{arr.shape[1]}\t{arr.shape[0]}")
    (vdir / "jobs.tsv").write_text("\n".join(jobs) + "\n", encoding="utf-8")
    run([C.exe("RaisrBenchmark"), "--jobs", vdir / "jobs.tsv", "--out", vdir / "bench", *dbg], vdir / "benchmark.log", args.compare_only)

    results: list[dict] = []
    emap = vdir / "error_maps"

    def record(group: str, case: str, method: str, actual: np.ndarray, ref: np.ndarray, path: str, **extra_fields):
        r = compare(actual[..., :3], ref[..., :3], tol[path]["atol"], tol[path]["rtol"], emap / f"{group}__{case}__{method}.png")
        entry = {"group": group, "case": case, "method": method, "tolerance_path": path, "rgb": r, **extra_fields}
        if actual.shape[2] == 4:
            alpha = compare(actual[..., 3:], np.ones_like(actual[..., 3:]), tol["alpha"]["atol"], tol["alpha"]["rtol"])
            entry["alpha"] = alpha["status"]
        results.append(entry)

    models = {m: cpu_ref.load_model(C.model_dir(m)) for m in C.MODELS}
    cpu_by_case: dict[tuple[str, str], np.ndarray] = {}
    for n, arr in cases.items():
        for m in C.BASELINES:
            record("baseline", n, m, np.load(out / "gpu" / f"{n}__{m}.npy"), cpu_ref.baseline(arr, m), "baseline")
        for m, model in models.items():
            gpu = np.load(out / "gpu" / f"{n}__{m}.npy")
            gpu_hash = np.load(out / "gpu" / f"{n}__{m}__hash.npy").astype(np.int64)
            cpu, cpu_hash, sensitive = cpu_ref.raisr(arr, model)
            mism = cpu_hash != gpu_hash
            causes: dict = {}
            cpu_ref.features(cpu_ref.luma(np.asarray(arr, np.float64)), model, causes)
            remaining, breakdown = mism.copy(), {}
            for cause, mask in causes.items():          # exclusive, in the order listed
                breakdown[cause] = int((remaining & mask).sum())
                remaining &= ~mask
            breakdown["unexplained"] = int(remaining.sum())
            replay = cpu_ref.raisr(arr, model, gpu_hash)[0] if mism.any() else cpu
            r_replay = compare(gpu[..., :3], replay, tol["raisr"]["atol"], tol["raisr"]["rtol"])
            record("raisr", n, m, gpu, cpu, "raisr", classification={
                "lr_pixels": int(mism.size), "hash_mismatches": int(mism.sum()),
                "mismatches_at_threshold": int((mism & sensitive).sum()), "threshold_sensitive_pixels": int(sensitive.sum()),
                "distinct_gpu_hashes": int(np.unique(gpu_hash).size), "hash_agreement": float(1 - mism.mean()),
                "mismatch_causes": breakdown},
                convolution_replay_with_gpu_hashes={"status": r_replay["status"], "max_abs_error": r_replay["full"]["max_abs_error"]})
            cpu_by_case[n, m] = cpu

    # discrimination: each GPU output must match its own model and not the neighbouring ones
    probe = "noise_seed1061"
    discrimination = {}
    for m in C.MODELS:
        gpu = np.load(out / "gpu" / f"{probe}__{m}.npy")[..., :3]
        others = {k: cpu_by_case[probe, k] for k in C.MODELS}
        others["bilinear"] = cpu_ref.baseline(cases[probe], "bilinear")
        discrimination[m] = {k: float(np.abs(gpu - v).max()) for k, v in others.items()}

    from tools.evaluation.baselines.fsr1 import fsr1_easu, fsr1_easu_rcas, rcas
    for n, arr in fsr_cases.items():
        ref_easu = np.load(out / "ref" / f"{n}__easu.npy")
        ref_both = np.load(out / "ref" / f"{n}__easu_rcas.npy")
        ref_only = np.load(out / "ref" / f"{n}__rcas_only.npy")
        record("fsr1_wrapper", n, "fsr1_easu", np.load(out / "gpu" / f"{n}__fsr1_easu.npy"), ref_easu, "fsr1_wrapper_vs_reference")
        record("fsr1_wrapper", n, "fsr1_easu_rcas", np.load(out / "gpu" / f"{n}__fsr1_easu_rcas.npy"), ref_both, "fsr1_wrapper_vs_reference")
        record("fsr1_wrapper", n, "rcas_on_identical_input", np.load(out / "gpu" / f"{n}__rcas_only.npy"), ref_only, "fsr1_wrapper_vs_reference")
        # CPU port, called exactly as Phase 10.5/10.6 evaluation called it
        record("fsr1_cpu", n, "fsr1_easu", fsr1_easu(arr), ref_easu, "fsr1_cpu_vs_reference")
        record("fsr1_cpu", n, "fsr1_easu_rcas", fsr1_easu_rcas(arr, sharpness=0.3), ref_both, "fsr1_cpu_vs_reference")
        record("fsr1_cpu", n, "rcas_on_identical_input", rcas(ref_easu[..., :3], 0.3), ref_only, "fsr1_cpu_vs_reference")

    # Do the prior quality images represent the GPU implementation? RGB PSNR against ground truth on the 3 frames.
    from PIL import Image
    quality = []
    for i, stem in enumerate(GAMEIR):
        n = f"gameir_{i}"
        hr_path = C.ROOT / "datasets" / "gameir" / "hr" / f"{stem}__hr.rgb.png"
        if n not in cases or not hr_path.is_file():
            continue
        hr = np.asarray(Image.open(hr_path).convert("RGB"), np.float64) / 255

        def psnr(x):
            return float(-10 * np.log10(np.mean((np.clip(x[..., :3], 0, 1).astype(np.float64) - hr) ** 2)))

        row = {"case": n, "hr_sha256": C.sha256(hr_path), "bicubic": psnr(cpu_ref.baseline(cases[n], "bicubic")),
               "fsr1_easu_cpu_port": psnr(fsr1_easu(cases[n])), "fsr1_easu_gpu_reference": psnr(np.load(out / "ref" / f"{n}__easu.npy")),
               "fsr1_easu_rcas_cpu_port": psnr(fsr1_easu_rcas(cases[n], sharpness=0.3)),
               "fsr1_easu_rcas_gpu_reference": psnr(np.load(out / "ref" / f"{n}__easu_rcas.npy"))}
        for m in C.MODELS:
            row[f"{m}_cpu"] = psnr(cpu_by_case[n, m])
            row[f"{m}_gpu"] = psnr(np.load(out / "gpu" / f"{n}__{m}.npy"))
        quality.append(row)

    def tally(group: str) -> dict:
        g = [r for r in results if r["group"] == group]
        failed = [r for r in g if r["rgb"]["status"] != "PASS" or r.get("alpha", "PASS") != "PASS"]
        return {"comparisons": len(g), "failed": len(failed), "status": "PASS" if g and not failed else "FAIL"}

    summary = {g: tally(g) for g in ("baseline", "raisr", "fsr1_wrapper", "fsr1_cpu")}
    paired = sum(1 for r in results if r["group"] == "fsr1_cpu" and r["method"] != "rcas_on_identical_input"
                 and r["case"] in {**core, **images})
    doc = {
        "schema_version": "raisr-validation/1", "debug_layer": args.debug_layer, "summary": summary,
        "fsr1_reference_status": "AVAILABLE", "fsr1_required_paired_outputs": paired,
        "fsr1_cpu_port_status": summary["fsr1_cpu"]["status"],
        "inputs": {"gameir": image_records, "synthetic_sha256": {n: C.sha256(inp / f"{n}.npy") for n in {**core, **extra, **ramps}}},
        "tolerances": tol, "quality_check_psnr_rgb_db": quality, "model_discrimination_max_abs_error_on_noise": discrimination, "results": results,
    }
    C.write_json(run_dir / ("numerical_validation_debuglayer.json" if args.debug_layer else "numerical_validation.json"), doc)
    for g, s in summary.items():
        print(f"{g:14s} {s['status']}  {s['comparisons'] - s['failed']}/{s['comparisons']}")
    return 0 if all(summary[g]["status"] == "PASS" for g in ("baseline", "raisr", "fsr1_wrapper")) else 1


if __name__ == "__main__":
    sys.exit(main())
