from pathlib import Path

import numpy as np

from raisr.hashing import quantize_thresholds
from raisr.polyphase import inference as I
from raisr.polyphase.model import load_polyphase_model
from reference import polyphase_scalar as PS

G = Path(__file__).resolve().parents[2] / "fixtures" / "phase2_golden"


def test_reduced_hash_candidate_matches_golden():
    m = load_polyphase_model(G / "model.npz")
    y = np.load(G / "input_lr_luma.npy")
    assert (m.config.features.angle_bins, m.config.features.strength_bins, m.config.features.coherence_bins) == (8, 3, 2)
    h, *_ = PS.hashes_scalar(y, m.config)
    np.testing.assert_array_equal(h, np.load(G / "hash.npy"))
    for backend in ("scalar", "vectorized"):
        r = I.upscale_luma(y, m, I.PolyphaseOptions(backend=backend, tile_rows=5)).raw_luma
        np.testing.assert_allclose(r, np.load(G / "output_luma_raw.npy"), atol=1e-10)


def test_threshold_edge_rule_is_upper_bin_on_equality():
    z = np.load(G / "threshold_edge.npz")
    for kind, thr in ((0, z["strength_thresholds"]), (1, z["coherence_thresholds"])):
        for k, v in z["probes"]:
            if int(k) != kind:
                continue
            assert quantize_thresholds(np.array([v]), thr)[0] == int((thr <= v).sum())
        for t in thr:
            assert quantize_thresholds(np.array([t]), thr)[0] > quantize_thresholds(np.array([np.nextafter(t, 0)]), thr)[0]
