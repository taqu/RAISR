import numpy as np

from raisr.synthetic import generate_suite


def test_luma(w, h):
    s = generate_suite(max(w, h) // 2 + 1, max(w, h) // 2 + 1, 3, scenes=1)["scene_00"]
    reps = (h // s.shape[0] + 1, w // s.shape[1] + 1, 1)
    img = np.tile(s, reps)[:h, :w].astype(np.float64)
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
