"""Generate RAISRHashConfig.hlsli (transformed coherence thresholds) from a model export's ORIGINAL thresholds.

    uv run python tools/generate_phase8_hash_config.py --model tests/fixtures/phase3_golden/model --out build/shaders

Thresholds come from the model metadata only (never guessed).  Exit code 2 when the metadata lacks them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raisr.phase8.shader_config import write_hash_config  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    meta_path = a.model / "metadata.json"
    if not meta_path.is_file():
        print(f"model metadata not found: {meta_path}", file=sys.stderr)
        return 2
    md = json.loads(meta_path.read_text(encoding="utf-8"))
    f = md.get("features", {})
    if "coherence_thresholds" not in f or "strength_thresholds" not in f:
        print("metadata lacks effective thresholds (BLOCKED_MISSING_THRESHOLDS)", file=sys.stderr)
        return 2
    if len(f["coherence_thresholds"]) != f["coherence_bins"] - 1 or len(f["strength_thresholds"]) != f["strength_bins"] - 1:
        print("threshold count does not equal bins - 1", file=sys.stderr)
        return 2
    meta = write_hash_config(a.out, f["coherence_thresholds"], f["strength_thresholds"], f"model metadata {a.model.as_posix()} weights_sha256={md.get('weights_sha256')}")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
