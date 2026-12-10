"""Generate Phase 7 model-specific GPU validation fixtures WITHOUT a D3D12 adapter.

Two sources (either or both):

  --frozen-root DIR   directory holding J0 J3 J7 J9 J10 as ``<id>/weights.npy`` (frozen Phase 5 models; never modified).
                      Absent models are reported as BLOCKED_MODELS_MISSING; nothing is invented or retrained.
  --export-dir DIR    a dense Phase 2 export (metadata.json + weights_fp32.bin), e.g. tests/fixtures/phase3_golden/model.
                      This is the model that the Phase 3 GPU harness can execute, so its fixtures also carry the decoded-oracle export.

Exit codes: 0 all requested models generated, 12 at least one requested frozen model is missing (fixtures for the others are still written).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from raisr.phase7 import fixtures, response  # noqa: E402


def _kernel_offsets(kernel: str):
    if kernel == "s25":
        return response.dense_offsets(5)
    from raisr.polyphase.kernel_support import get_kernel
    return [tuple(o) for o in get_kernel(kernel).offsets]


def _natural_hash(model_id: str, a: int, s: int, c: int):
    """Hash the model's own feature extractor assigns to a flat region (None when the frozen thresholds are unavailable)."""
    try:
        spec = importlib.util.spec_from_file_location("run_phase7_mod", ROOT / "experiments/phase7/run_phase7.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from raisr.polyphase.config import load_polyphase_config, resolve_thresholds
        from raisr.polyphase.features import compute_hashes
        base = resolve_thresholds(load_polyphase_config(mod.CONFIG_FILE, need_thresholds=False), mod.THRESHOLDS_FILE)
        fcfg = mod.build_feature_config(base, a, s, c)
        hmap, _, _ = compute_hashes(np.full((16, 16), 0.5), fcfg)
        vals = np.unique(hmap)
        return int(vals[0]) if vals.size == 1 else None
    except Exception as e:  # noqa: BLE001 - recorded, not hidden
        print(f"  natural flat hash unavailable for {model_id}: {type(e).__name__}: {e}")
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen-root", type=Path, help="e.g. outputs/phase5/joint_search")
    ap.add_argument("--export-dir", type=Path, help="dense Phase 2 export directory")
    ap.add_argument("--export-id", default="golden_8x3x2")
    ap.add_argument("--image-root", type=Path, default=ROOT / "tests/fixtures/phase3_golden")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/phase7/fixtures")
    a = ap.parse_args(argv)
    if not a.frozen_root and not a.export_dir:
        ap.error("give --frozen-root and/or --export-dir")
    image_root = a.image_root if a.image_root.is_dir() else None
    status: dict[str, str] = {}
    missing = False

    if a.export_dir:
        md = json.loads((a.export_dir / "metadata.json").read_text(encoding="utf-8"))
        raw = (a.export_dir / md["weights_file"]).read_bytes()
        w = np.frombuffer(raw, "<f4").reshape(md["weights_shape"]).copy()
        fs = int(md["filter_size"])
        f = md["features"]
        meta = {"source": "dense_phase2_export", "kernel": f"dense{fs}x{fs}", "angle_bins": f["angle_bins"], "strength_bins": f["strength_bins"],
                "coherence_bins": f["coherence_bins"], "strength_thresholds": f["strength_thresholds"], "coherence_thresholds": f["coherence_thresholds"],
                "gaussian_sigma": f["gaussian_sigma"], "gradient_window": f["gradient_window"], "filter_size": fs}
        nat = None
        try:
            from raisr.config import FeatureConfig
            from raisr.polyphase.features import feature_maps
            fcfg = FeatureConfig(angle_bins=f["angle_bins"], strength_thresholds=tuple(f["strength_thresholds"]),
                                 coherence_thresholds=tuple(f["coherence_thresholds"]), gradient_window=f["gradient_window"],
                                 gaussian_sigma=f["gaussian_sigma"], flat_epsilon=f["flat_epsilon"], tensor_snap_rel=f["tensor_snap_rel"])
            u = np.unique(feature_maps(np.full((16, 16), 0.5), fcfg)["hash"])
            nat = int(u[0]) if u.size == 1 else None
        except Exception as e:  # noqa: BLE001
            print(f"  natural flat hash unavailable for {a.export_id}: {type(e).__name__}: {e}")
        m = fixtures.generate_model_fixtures(a.export_id, w, response.dense_offsets(fs), a.output, metadata=meta, image_root=image_root,
                                             export_dir=a.export_dir, natural_hash=nat, cpu_hash_hashcount=int(md["hash_count"]))
        status[a.export_id] = "GENERATED"
        print(f"{a.export_id}: GENERATED  source_sha256={m['identities']['source_coefficients_sha256'][:16]}...  cases={len(m['cases'])}  "
              f"subnormals={m['subnormal_count']}  natural_hash={nat}")

    if a.frozen_root:
        for mid, (kernel, ab, sb, cb) in fixtures.RETAINED.items():
            p = a.frozen_root / mid / "weights.npy"
            if not p.is_file():
                status[mid] = "BLOCKED_MODELS_MISSING"
                missing = True
                print(f"{mid}: BLOCKED_MODELS_MISSING ({p} not found; nothing generated, nothing invented)")
                continue
            w = np.load(p).astype(np.float32)
            meta = {"source": "frozen_phase5_joint_search", "kernel": kernel, "angle_bins": ab, "strength_bins": sb, "coherence_bins": cb}
            nat = _natural_hash(mid, ab, sb, cb)
            m = fixtures.generate_model_fixtures(mid, w, _kernel_offsets(kernel), a.output, metadata=meta, image_root=image_root, natural_hash=nat,
                                                 cpu_hash_hashcount=48)
            status[mid] = "GENERATED"
            print(f"{mid}: GENERATED  source_sha256={m['identities']['source_coefficients_sha256'][:16]}...  cases={len(m['cases'])}  "
                  f"subnormals={m['subnormal_count']}  natural_hash={nat}")
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "generation_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return 12 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
