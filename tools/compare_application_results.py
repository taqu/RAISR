"""Authoritative Python metrics for RAISR Studio outputs (adds SSIM, which the native app does not compute) and native-vs-Python parity check.

    uv run python tools/compare_application_results.py --prediction out.npy --reference hr.npy [--border 4] [--native metrics.json --method raisr]

Uses src/raisr/metrics.evaluate_pair (Phase 0-2 methodology: BT.601 luma, border crop, SSIM window rule, peak 1.0). `inf` PSNR is encoded as the string "inf".
With --native it also compares the app's metrics.json against the Python values and exits 1 when any differs by more than the tolerance.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from raisr.metrics import evaluate_pair  # noqa: E402

TOL = dict(psnr=1e-4, mae=1e-6, rmse=1e-6, max_abs_error=1e-6)      # float32 pixels vs float64 accumulation on both sides


def enc(x: float):
    return "inf" if math.isinf(x) else x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--border", type=int, default=4)
    ap.add_argument("--native", help="metrics.json written by RAISRStudio --evaluate")
    ap.add_argument("--method", default="raisr")
    ap.add_argument("--output")
    a = ap.parse_args(argv)
    pred = np.load(a.prediction).astype(np.float64)
    ref = np.load(a.reference).astype(np.float64)
    res = evaluate_pair(pred, ref, a.border)
    out = {k: {m: enc(v) for m, v in d.items()} for k, d in res.items()}
    ok = True
    if a.native:
        nat = json.loads(Path(a.native).read_text())["methods"][a.method]
        diffs = {}
        for dom, key in (("rgb", "rgb_border"), ("luma", "luma_border")):
            for m, tol in TOL.items():
                py, nv = res[key][m], nat[dom][m]
                nv = math.inf if nv == "inf" else float(nv)
                d = 0.0 if (math.isinf(py) and math.isinf(nv)) else abs(py - nv)
                diffs[f"{dom}.{m}"] = d
                ok &= d <= tol
        out["native_vs_python_abs_diff"] = diffs
        out["native_matches_python"] = bool(ok)
    text = json.dumps(out, indent=2)
    if a.output:
        Path(a.output).write_text(text)
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
