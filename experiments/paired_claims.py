"""Direct paired comparisons between two experiment models (not each against V0) for the claims in docs/phase2_report.md.
Uses per-image metrics.csv of the stage evaluations; image-level paired bootstrap, 10,000 iterations."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from raisr.quality.statistics import paired_bootstrap  # noqa: E402

OUT = ROOT / "outputs/phase2"

CLAIMS = [  # (id, description, (stage, tag) candidate, (stage, tag) reference)
    ("thr", "calibration: Phase 0 thresholds vs quantile (V3 5x5/g3)", ("C", "V3_k5_g3_phase0"), ("C", "V3_k5_g3_quantile")),
    ("feat_v4b", "features: V4-B (HR tensor pooled, shared hash) vs V3", ("D", "D2_V4B"), ("D", "D3_V3_g3")),
    ("feat_v4a", "features: V4-A (HR anchor, shared hash) vs V3", ("D", "D1_V4A"), ("D", "D3_V3_g3")),
    ("share", "hash sharing with HR features: V4-A (shared) vs V2 (per-phase)", ("D", "D1_V4A"), ("D", "D0_V2")),
    ("v5", "V5 (LR tensor interpolated per phase) vs V3", ("D", "D4_V5_g3"), ("D", "D3_V3_g3")),
    ("k7", "filter support: 7x7 vs 5x5 (g3)", ("F", "V3_k7_g3"), ("F", "V3_k5_g3")),
    ("k3", "filter support: 3x3 vs 5x5 (g3)", ("F", "V3_k3_g3"), ("F", "V3_k5_g3")),
    ("g5", "window: 5x5 vs 3x3 (k5)", ("E", "V3_k5_g5"), ("E", "V3_k5_g3")),
    ("g7", "window: 7x7 vs 3x3 (k5)", ("E", "V3_k5_g7"), ("E", "V3_k5_g3")),
    ("dc", "DC constraint vs none", ("G", "V3_k5_g3_dc"), ("G", "V3_k5_g3_ref")),
    ("tik", "Tikhonov 1e-4 vs none", ("G", "V3_k5_g3_tik0.0001"), ("G", "V3_k5_g3_ref")),
    ("prior", "bilinear prior 1e-3 vs none", ("G", "V3_k5_g3_prior0.001"), ("G", "V3_k5_g3_ref")),
    ("fm", "DC + first-moment vs none", ("H", "V3_k5_g3_dc_fm"), ("H", "V3_k5_g3_ref")),
    ("red_c", "reduced hash 8/3/2 vs full 24/3/3 (both quantile)", ("I", "V3_red_c_quantile"), ("I", "V3_full_24x3x3_quantile")),
    ("red_c_p", "reduced hash 8/3/2 vs full (full: Phase 0 thr), no regulariser", ("I", "V3_red_c_quantile"), ("I", "V3_full_24x3x3_phase0")),
    ("red_prior", "reduced 8/3/2 + prior 1e-3 vs reduced 8/3/2", ("K", "V3_red_c_prior0.001"), ("I", "V3_red_c_quantile")),
    ("v3red_v2", "V3 8/3/2 + prior vs V2 + prior", ("K", "V3_red_c_prior0.001"), ("K", "V2_prior1e-3")),
    ("n338_n200", "data: 338 vs 200 training images (V3)", ("B", "V3_k5_g3_n338"), ("B", "V3_k5_g3_n200")),
    ("n200_n100", "data: 200 vs 100 training images (V3)", ("B", "V3_k5_g3_n200"), ("B", "V3_k5_g3_n100")),
]


def load(stage):
    d = OUT / f"stage_{stage}"
    tm = json.loads((d / "stage.json").read_text())["label_to_tag"]
    inv = {v: k for k, v in tm.items()}
    rows = {}
    with open(d / "eval/metrics.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows[(r["method"], r["image"])] = r
    return inv, rows


def main() -> int:
    cache, res = {}, []
    for cid, desc, (sc, tc), (sr, tr) in CLAIMS:
        for s in (sc, sr):
            if s not in cache:
                cache[s] = load(s)
        out = dict(id=cid, description=desc, candidate=f"{sc}:{tc}", reference=f"{sr}:{tr}")
        imgs = sorted({i for (_, i) in cache[sc][1]})
        for key, mg in (("luma_border_psnr", -0.2), ("luma_border_ssim", -0.005)):
            c = [float(cache[sc][1][(cache[sc][0][tc], i)][key]) for i in imgs]
            r = [float(cache[sr][1][(cache[sr][0][tr], i)][key]) for i in imgs]
            out[key] = paired_bootstrap(c, r, iterations=10_000, seed=3, ids=imgs, margin=mg)
        res.append(out)
    (OUT / "paired_claims.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    lines = ["| id | comparison (candidate - reference) | dPSNR [95% CI] | dSSIM [95% CI] |", "|---|---|---|---|"]
    for o in res:
        p, s = o["luma_border_psnr"], o["luma_border_ssim"]
        lines.append(f"| {o['id']} | {o['description']} | {p['mean_diff']:+.3f} [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}] | "
                     f"{s['mean_diff']:+.4f} [{s['ci_low']:+.4f}, {s['ci_high']:+.4f}] |")
    (OUT / "paired_claims.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
