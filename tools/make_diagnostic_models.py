"""Deterministic diagnostic filter banks for implementation validation ONLY (never trained RAISR models).

    uv run python tools/make_diagnostic_models.py --base outputs/phase2/export/V3_red_c_prior1e-3 --output outputs/phase3/diagnostic_models

Each model reuses the base export's metadata (so the shader specialization is identical) but swaps in a known FP32 coefficient table and the matching
weights_sha256. Tables are [hash][tap][phase] exactly like the real export:
  center_tap   every phase = centre sample (tap 12)
  bilinear     phase p = the half-pixel bilinear filter at (+-0.25, +-0.25) on the 5x5 grid (separable weights 0.25/0.75), identical for all hashes
  phase_id     phase p = (p + 1) * 0.1 * centre sample          -> phases are distinguishable, coefficient phase order checked
  impulse_tap  every phase = tap T (T = 7 by default, off-centre in both axes)   -> tap / row-major order checked
  hash_id      centre tap of every phase = (hash + 1) / 100     -> hash index -> table row mapping checked
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

FS, TAPS, CENTER = 5, 25, 12


def build_tables(hashes: int, impulse_tap: int = 7) -> dict[str, np.ndarray]:
    t = {}
    z = lambda: np.zeros((hashes, TAPS, 4), dtype="<f4")
    c = z(); c[:, CENTER, :] = 1.0; t["center_tap"] = c
    b = z()
    for p in range(4):
        px, py = p & 1, p >> 1
        # sample at -0.25 (bit 0): 0.25 * c[-1] + 0.75 * c[0];  at +0.25 (bit 1): 0.75 * c[0] + 0.25 * c[+1]   (5x5 grid, centre index 2)
        wx, wy = np.zeros(FS), np.zeros(FS)
        wx[2], wx[3] = (0.75, 0.25) if px else (0.75, 0.0)
        wx[1] = 0.0 if px else 0.25
        wy[2], wy[3] = (0.75, 0.25) if py else (0.75, 0.0)
        wy[1] = 0.0 if py else 0.25
        for ky in range(FS):
            for kx in range(FS):
                b[:, ky * FS + kx, p] = wy[ky] * wx[kx]
    t["bilinear"] = b
    ph = z()
    for p in range(4):
        ph[:, CENTER, p] = (p + 1) * 0.1
    t["phase_id"] = ph
    im = z(); im[:, impulse_tap, :] = 1.0; t["impulse_tap"] = im
    h = z()
    for k in range(hashes):
        h[k, CENTER, :] = (k + 1) / 100.0
    t["hash_id"] = h
    return t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    base, out = Path(a.base), Path(a.output)
    meta = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    hashes = int(meta["hash_count"])
    for name, tab in build_tables(hashes).items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        raw = np.ascontiguousarray(tab).tobytes()
        (d / "weights_fp32.bin").write_bytes(raw)
        m = dict(meta)
        m["weights_sha256"] = hashlib.sha256(raw).hexdigest()
        m["model_fingerprint"] = f"diagnostic-{name}"
        m["note"] = "DIAGNOSTIC filter bank for implementation validation only; not a trained model"
        (d / "metadata.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"diagnostic models -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
