"""Write the Phase 2 model configuration files (single source of truth for the controlled-comparison grid)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "configs" / "phase2" / "models"
TEMPLATE = '''# {desc}
algorithm = "raisr_polyphase"
interpolation = "bilinear"
chroma_interpolation = "bilinear"
color_space = "ycbcr_bt601_full"
boundary = "clamp"
coordinate_convention = "half_pixel"

[upscale]
factor = 2

[filter]
domain = "lr"
size = {k}

[features]
domain = "{domain}"
hash_mode = "{hash_mode}"
gradient_operator = "central_difference"
gradient_window = {w}
gaussian_sigma = {sigma}
angle_bins = {a}
strength_bins = {s}
coherence_bins = {c}
{thr}
threshold_mode = "{tmode}"
flat_epsilon = 1.0e-12
tensor_snap_rel = 1.0e-12

[degradation]
method = "bicubic"
antialias = true
prefilter_sigma = 0.0

[train]
seed = 42
batch_size = 20000
max_images = 0
max_pixels_per_image = 0
max_samples = 0
checkpoint_every = 10
val_fraction = 0.1
test_fraction = 0.1

[sampling]
mode = "all_valid"
weighting = "none"
margin = {margin}

[solver]
mode = "reference"
regularization = 0.0
min_samples = 250
rank_rtol = 1.0e-12

[blend]
census_threshold = 0.0
lcc_saturation = 3
hamming_max = 4

[back_projection]
iterations = 0
beta = 1.0
'''
HR_THR = 'strength_thresholds = [2.0e-4, 2.0e-3]   # Phase 0 HR thresholds, shared by V2/V4 for a controlled comparison\ncoherence_thresholds = [0.25, 0.5]'
LR_THR = '# thresholds come from `raisr calibrate` (training split only) via --thresholds'
SIGMA = {3: 1.0, 5: 1.667, 7: 2.333}      # window-relative policy sigma = window/3 (3 -> Phase 1's 1.0)


def write(name, desc, k, domain, hash_mode, w, sigma, bins=(24, 3, 3), margin=0):
    thr, tmode = (HR_THR, "fixed") if domain == "hr" else (LR_THR, "file")
    text = TEMPLATE.format(desc=desc, k=k, domain=domain, hash_mode=hash_mode, w=w, sigma=sigma, a=bins[0], s=bins[1],
                           c=bins[2], thr=thr, tmode=tmode, margin=margin)
    (ROOT / f"{name}.toml").write_text(text, encoding="utf-8", newline="\n")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    write("v2_k5_w9", "V2: LR 5x5, HR features (Phase 0 window 9/sigma 1.5), per-phase hashes", 5, "hr", "auto", 9, 1.5)
    write("v2_k7_w9", "V2: LR 7x7, HR features, per-phase hashes", 7, "hr", "auto", 9, 1.5)
    write("v4a_k5_w9", "V4-A: LR 5x5, HR features, hash of the HR phase-0 tensor shared by the 4 phases", 5, "hr", "anchor", 9, 1.5)
    write("v4b_k5_w9", "V4-B: LR 5x5, HR features, hash of the pooled 2x2 HR tensor shared by the 4 phases", 5, "hr", "pooled", 9, 1.5)
    for k in (3, 5, 7):
        for w in (3, 5, 7):
            write(f"v3_k{k}_g{w}", f"V3: LR {k}x{k} filter, shared LR hash, {w}x{w} Gaussian window (sigma = window/3)",
                  k, "lr", "auto", w, SIGMA[w])
    write("v3_k5_g5_fixedsigma", "V3: 5x5 filter, 5x5 window with the Phase 1 sigma 1.0 (fixed-sigma control)", 5, "lr", "auto", 5, 1.0)
    write("v5_k5_g3", "V5 (experimental): LR 5x5, LR tensor sampled per phase, per-phase hashes", 5, "lr", "phase_aware", 3, 1.0)
    write("v5_k5_g5", "V5 (experimental): LR 5x5, 5x5 window", 5, "lr", "phase_aware", 5, 1.667)
    # nested-support control: common training margin (= the 7x7/5x5-window margin) so 3x3/5x5/7x7 share samples
    for k in (3, 5, 7):
        write(f"v3_k{k}_g5_nested", f"V3 nested-support run: LR {k}x{k} with a common margin of 3", k, "lr", "auto", 5, SIGMA[5], margin=3)
    # reduced hash (Stage I): angle x strength x coherence
    for tag, bins in (("reduced_a", (12, 3, 3)), ("reduced_b", (12, 3, 2)), ("reduced_c", (8, 3, 2))):
        write(f"v3_k5_g3_{tag}", f"V3 5x5 g3, hash {bins[0]}x{bins[1]}x{bins[2]}", 5, "lr", "auto", 3, 1.0, bins=bins)


if __name__ == "__main__":
    main()
