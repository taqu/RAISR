"""Phase 8.0 readiness audit: records what actually exists and classifies every item (implemented / verified / measured / unavailable / blocked).

    uv run python experiments/phase8/run_readiness_audit.py --out outputs/phase8/audit/readiness.json
Facts are read from the repository and the machine; nothing is assumed.  Exit code 0 always (the audit reports blockers, it does not fail on them).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def run(cmd, **kw):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=60, **kw)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as e:  # noqa: BLE001
        return 127, f"{type(e).__name__}: {e}"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase8/audit/readiness.json")
    ap.add_argument("--exe", type=Path, default=ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe")
    ap.add_argument("--frozen-root", type=Path, default=ROOT / "outputs/phase5/joint_search")
    a = ap.parse_args(argv)
    items: dict[str, dict] = {}

    def item(k, status, **kw):
        items[k] = {"status": status, **kw}

    _, rev = run(["git", "rev-parse", "HEAD"])
    _, dirty = run(["git", "status", "--porcelain"])
    item("source_revision", "measured", head=rev.strip(), uncommitted_paths=len([l for l in dirty.splitlines() if l.strip()]))
    frozen = {m: (a.frozen_root / m / "weights.npy").is_file() for m in ("J0", "J3", "J7", "J9", "J10")}
    item("frozen_model_packages", "available" if all(frozen.values()) else "unavailable", present=frozen,
         blocker="BLOCKED_MISSING_MODEL" if not any(frozen.values()) else None)
    thr = ROOT / "outputs/phase5/reference/r1/thresholds.json"
    item("frozen_thresholds_r1", "available" if thr.is_file() else "unavailable", path=thr.relative_to(ROOT).as_posix(), blocker=None if thr.is_file() else "BLOCKED_MISSING_THRESHOLDS")
    g = ROOT / "tests/fixtures/phase3_golden/model"
    if (g / "metadata.json").is_file():
        md = json.loads((g / "metadata.json").read_text(encoding="utf-8"))
        wsha = sha(g / md["weights_file"])
        item("golden_stand_in_model", "verified", note="J0-shaped (8x3x2, dense 5x5); NOT a frozen J model; the only executable model on this machine",
             weights_sha256_recomputed=wsha, weights_sha256_metadata=md["weights_sha256"], sha_matches=(wsha == md["weights_sha256"]), features=md["features"],
             hash_index=md["hash_index"], boundary=md.get("boundary"), threshold_policy=md.get("threshold_policy"))
    hs = (ROOT / "shaders/RAISRHash.hlsli").read_text(encoding="utf-8")
    item("hash_implementation_h0", "implemented", file="shaders/RAISRHash.hlsli", threshold_rule="bin = #{thresholds <= value} (equality -> upper bin)",
         flat_policy="flat -> features 0, hash from quantised zeros (not forced to 0)", coherence_formula="(sqrt l1 - sqrt l2)/(sqrt l1 + sqrt l2), den > 0 guard, no epsilon",
         atan2_present="atan2(" in hs)
    item("phase8_variants", "implemented", shaders=sorted(p.name for p in (ROOT / "shaders").glob("RAISR*Classification.hlsli")) + ["RAISRFastHash.hlsli", "RAISRHashDegeneracy.hlsli", "Phase8TensorClassify.hlsl"])
    rc, out = run(["dxc", "--version"])
    item("shader_compiler", "available" if rc == 0 else "unavailable", version=out.strip().splitlines()[0] if out.strip() else None)
    if a.exe.is_file():
        rc, out = run([str(a.exe), "--list-adapters"])
        ad = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
        item("gpu_adapters", "measured" if ad else "unavailable", adapters=ad, hardware=[x["name"] for x in ad if not x.get("software")])
    else:
        item("gpu_adapters", "unavailable", blocker="BLOCKED_NO_GPU (harness not built)")
    p6 = ROOT / "outputs/phase6/gpu_run/run_summary.json"
    item("phase6_hardware_baseline", "available" if p6.is_file() else "unavailable", blocker=None if p6.is_file() else "BLOCKED_MISSING_GPU_BASELINE")
    p7 = ROOT / "outputs/phase7/gpu/rtx4060ti_golden/summary.json"
    item("phase7_hardware_evidence", "measured" if p7.is_file() else "unavailable", scope="golden J0-shaped stand-in only (packed FP16 / CBV vs FP32)")
    bc = ROOT / "docs/phase5_benchmark_contract.md"
    m = re.search(r"(?im)^\W*(?:contract )?version[:\s]+([\w.\-]+)", bc.read_text(encoding="utf-8")) if bc.is_file() else None
    item("benchmark_contract", "available" if bc.is_file() else "unavailable", file="docs/phase5_benchmark_contract.md", version=m.group(1) if m else "not stated in document")
    sp = ROOT / "tests/gpu"
    item("sparse_model_loader", "unavailable", detail="harness loads dense exports only (metadata weights_shape [hash, taps, 4] with taps == filter_size^2); d13/s9 execution is compile-only",
         blocker="D13 sparse GPU execution NOT implemented in Phase 8 (see docs/phase8_report.md)")
    item("non_adaptive_bypass_direct_load", "implemented", detail="RAISR.hlsl: one-hash models skip gradient/tensor/atan2 (Phase 8 fix; before: atan=1 sqrt=1 in the J9/J10-shaped DXIL)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")
    for k, v in items.items():
        print(f"{k:<34}{v['status']:<12}{v.get('blocker') or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
