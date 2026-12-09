"""Phase 2 experiment suite (stages A-J, spec 26). Usage: uv run python experiments/run_experiment_suite.py --stage D [--eval-split val]

Every stage: builds its models (accumulator cache shared across stages), evaluates them together with baselines against the
V0 reference trained on the SAME data split, writes outputs/phase2/stage_<X>/{models,eval,stage.json}. Validation split for all
stages except J (test, once, finalists only). Nothing here is natural-image evidence: the dataset is procedural synthetic.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiment import ROOT, build_model, environment                       # noqa: E402

from raisr.training.cache import AccumulatorCache                               # noqa: E402

DATA = ROOT / "outputs/phase2/data"
MANIFEST = DATA / "ext.jsonl"
V0 = DATA / "v0_ext.npz"
OUT = ROOT / "outputs/phase2"


def S(tag, config, **kw):
    return dict(tag=tag, config=config, **kw)


GRID = [(k, g) for k in (3, 5, 7) for g in (3, 5, 7)]
STAGES = {
    "A": lambda: [S("V2_k5", "v2_k5_w9"), S("V3_k5_g3", "v3_k5_g3"), S("V3_k5_g5", "v3_k5_g5")],
    "B": lambda: [S(f"{v}_n{n}", c, train_images=n) for n in (25, 50, 100, 200, 338)
                  for v, c in (("V3_k5_g3", "v3_k5_g3"), ("V2_k5", "v2_k5_w9"))],
    "C": lambda: [S(f"V3_k5_g3_{c}", "v3_k5_g3", calib=c) for c in ("quantile", "phase0", "phase1")],
    "D": lambda: [S("D0_V2", "v2_k5_w9", margin=3), S("D1_V4A", "v4a_k5_w9", margin=3), S("D2_V4B", "v4b_k5_w9", margin=3),
                  S("D3_V3_g3", "v3_k5_g3", margin=3), S("D4_V5_g3", "v5_k5_g3", margin=3)],
    "E": lambda: [S(f"V3_k5_g{g}", f"v3_k5_g{g}") for g in (3, 5, 7)] + [S("V3_k5_g5_fixedsigma", "v3_k5_g5_fixedsigma")],
    "F": lambda: [S(f"V3_k{k}_g{g}", f"v3_k{k}_g{g}") for k, g in GRID],
    "G": lambda: ([S("V3_k5_g3_ref", "v3_k5_g3")] +
                  [S(f"V3_k5_g3_tik{r:g}", "v3_k5_g3", solver="tikhonov", strength=r) for r in (1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)] +
                  [S("V3_k5_g3_dc", "v3_k5_g3", solver="dc"), S("V3_k5_g3_tik1e-4_dc", "v3_k5_g3", solver="tikhonov", strength=1e-4, dc=True)] +
                  [S(f"V3_k5_g3_prior{p:g}", "v3_k5_g3", solver="prior", prior=p) for p in (1e-4, 1e-3, 1e-2, 1e-1)] +
                  [S("V3_k7_g5_ref", "v3_k7_g5")] +
                  [S(f"V3_k7_g5_prior{p:g}", "v3_k7_g5", solver="prior", prior=p) for p in (1e-3, 1e-2, 1e-1)] +
                  [S(f"V2_k5_prior{p:g}", "v2_k5_w9", solver="prior", prior=p) for p in (1e-3, 1e-2)]),
    "H": lambda: [S("V3_k5_g3_ref", "v3_k5_g3"), S("V3_k5_g3_dc_fm", "v3_k5_g3", solver="dc", first_moment=True),
                  S("V3_k5_g3_prior1e-2", "v3_k5_g3", solver="prior", prior=1e-2),
                  S("V3_k5_g3_prior1e-2_fm", "v3_k5_g3", solver="prior", prior=1e-2, dc=True, first_moment=True),
                  S("V3_k7_g5_ref", "v3_k7_g5"), S("V3_k7_g5_dc_fm", "v3_k7_g5", solver="dc", first_moment=True),
                  S("V2_k5_dc_fm", "v2_k5_w9", solver="dc", first_moment=True)],
    # phase0 thresholds only exist for 3 coherence bins, so reduced layouts need quantile thresholds; the full layout is run
    # with both calibrations so the comparison is like for like.
    # K: combinations of the individually best settings (validation split) -- run before choosing finalists
    "K": lambda: ([S(f"V3_red_c_prior{p:g}", "v3_k5_g3_reduced_c", calib="quantile", solver="prior", prior=p) for p in (1e-4, 1e-3)] +
                  [S(f"V3_red_b_prior{p:g}", "v3_k5_g3_reduced_b", calib="quantile", solver="prior", prior=p) for p in (1e-4, 1e-3)] +
                  [S("V3_g3_phase0_prior1e-3", "v3_k5_g3", solver="prior", prior=1e-3),
                   S("V5_g3_phase0_prior1e-3", "v5_k5_g3", solver="prior", prior=1e-3),
                   S("V4B_prior1e-3", "v4b_k5_w9", solver="prior", prior=1e-3),
                   S("V2_prior1e-3", "v2_k5_w9", solver="prior", prior=1e-3)]),
    "I": lambda: [S("V3_full_24x3x3_phase0", "v3_k5_g3"), S("V3_full_24x3x3_quantile", "v3_k5_g3", calib="quantile"),
                  S("V3_red_a_quantile", "v3_k5_g3_reduced_a", calib="quantile"),
                  S("V3_red_b_quantile", "v3_k5_g3_reduced_b", calib="quantile"),
                  S("V3_red_c_quantile", "v3_k5_g3_reduced_c", calib="quantile")],
}


FINALISTS = [  # chosen on VALIDATION results (stages G/I/K) by the profile rules in docs/phase3_recommendation.md; fixed BEFORE test evaluation
    S("V2_prior1e-3", "v2_k5_w9", solver="prior", prior=1e-3),                                           # high-quality V2
    S("V3_red_c_prior1e-3", "v3_k5_g3_reduced_c", calib="quantile", solver="prior", prior=1e-3),         # GPU V3 (8/3/2)
    S("V3_red_b_prior1e-3", "v3_k5_g3_reduced_b", calib="quantile", solver="prior", prior=1e-3),         # GPU V3 (12/3/2)
    S("V3_g3_phase0_prior1e-3", "v3_k5_g3", solver="prior", prior=1e-3),                                 # GPU V3 full 24/3/3
    S("V3_phase1style_ref", "v3_k5_g3", calib="quantile"),                                               # Phase 1 style V3 (the failing one)
    S("V5_g3_phase0_prior1e-3", "v5_k5_g3", solver="prior", prior=1e-3),                                 # optional V5
]


def run_stage(stage: str, split: str, iters: int, workers: int, extra_specs=None, calib: str = "phase0", extra_models=()) -> dict:
    from raisr.quality.evaluate import evaluate_models
    sdir = OUT / (f"stage_{stage}" if calib == "phase0" else f"stage_{stage}_{calib}")
    mdir = sdir / "models"
    cache = AccumulatorCache(OUT / "cache")
    specs = [dict(sp, calib=sp.get("calib", calib)) for sp in (extra_specs or STAGES[stage]())]
    recs, t0 = [], time.perf_counter()
    for sp in specs:
        print(f"[{stage}] building {sp['tag']} ...", flush=True)
        try:
            recs.append(build_model(sp, MANIFEST, mdir, workers=workers, cache=cache))
        except Exception as e:                                       # a failed experiment is reported, never hidden
            print(f"[{stage}] FAILED {sp['tag']}: {e}")
            recs.append(dict(tag=sp["tag"], status="failed", error=repr(e), spec=sp))
    ok = [r for r in recs if r["status"] == "completed"]
    res = evaluate_models(MANIFEST, [V0] + [str(m) for m in extra_models] + [r["model"] for r in ok], sdir / "eval", split=split,
                          bootstrap_iterations=iters, seed=1, noise=False)
    labels = list(res["meta"]["models"])
    tagmap = dict(zip(labels[1:], [Path(m).stem for m in extra_models] + [r["tag"] for r in ok]))
    stage_rec = dict(stage=stage, default_calibration=calib, eval_split=split, dataset=str(MANIFEST), dataset_fingerprint=res["meta"]["dataset_fingerprint"],
                     reference="V0 (Phase 0 operator, trained on the same train split)", environment=environment(),
                     elapsed_s=round(time.perf_counter() - t0, 1), experiments=recs, label_to_tag=tagmap,
                     note="synthetic procedural data: NOT natural-image evidence")
    (sdir / "stage.json").write_text(json.dumps(stage_rec, indent=2), encoding="utf-8")
    ref = labels[0]
    print(f"\n[{stage}] {split} split, {res['meta']['images']} images, reference {ref}: PSNR {res['aggregate'][ref]['luma_border_psnr']:.3f}")
    for lab in labels[1:]:
        c = res["confidence_intervals"][lab]
        p, s = c["luma_border_psnr"], c["luma_border_ssim"]
        print(f"  {tagmap[lab]:28s} dPSNR {p['mean_diff']:+.3f} [{p['ci_low']:+.3f},{p['ci_high']:+.3f}] {p['status']:26s} "
              f"dSSIM {s['mean_diff']:+.4f} {s['status']}")
    return stage_rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, help="A..I, or J (finalists, test split) -- comma separated allowed")
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--bootstrap-iterations", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--calib", default="phase0", help="default threshold calibration for LR-feature models (stage C compares them)")
    a = ap.parse_args(argv)
    for st in a.stage.split(","):
        if st == "J":      # finalists: test split, once, 10,000 bootstrap iterations
            run_stage("J", "test", max(a.bootstrap_iterations, 10_000), a.workers, extra_specs=FINALISTS, calib=a.calib,
                      extra_models=[OUT / "stage_J/models/V1_exact.npz"])
            continue
        run_stage(st, a.eval_split, a.bootstrap_iterations, a.workers, calib=a.calib)
    return 0


if __name__ == "__main__":
    sys.exit(main())
