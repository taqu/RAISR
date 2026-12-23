"""Per-case error metrics. RGB and alpha are reported separately."""
from __future__ import annotations

from pathlib import Path

import numpy as np

BORDER = 4   # HR pixels (= the 2 px LR halo)


def _stats(diff: np.ndarray, fail: np.ndarray) -> dict:
    return {
        "pixels": int(diff.shape[0]), "mae": float(diff.mean()), "rmse": float(np.sqrt((diff ** 2).mean())),
        "max_abs_error": float(diff.max()), "p99_abs_error": float(np.percentile(diff, 99)),
        "failing_pixels": int(fail.any(axis=1).sum()),
    }


def compare(actual: np.ndarray, reference: np.ndarray, atol: float, rtol: float, error_map: Path | None = None) -> dict:
    """actual, reference: (H,W,C). Non-finite values in either side always fail."""
    if actual.shape != reference.shape:
        return {"status": "FAIL", "reason": f"shape {list(actual.shape)} != {list(reference.shape)}"}
    a, r = np.asarray(actual, np.float64), np.asarray(reference, np.float64)
    finite = np.isfinite(a) & np.isfinite(r)
    diff = np.where(finite, np.abs(np.where(finite, a, 0) - np.where(finite, r, 0)), np.finfo(np.float64).max)
    fail = (~finite) | (diff > atol + rtol * np.abs(np.where(finite, r, 0)))
    h, w, c = a.shape
    border = np.zeros((h, w), bool)
    border[:BORDER], border[-BORDER:], border[:, :BORDER], border[:, -BORDER:] = True, True, True, True
    res = {"status": "FAIL" if fail.any() else "PASS", "width": w, "height": h, "channels": c,
           "finite_values": int(finite.sum()), "total_values": int(finite.size), "atol": atol, "rtol": rtol}
    if not finite.all():
        res["reason"] = "non-finite values"
        return res
    res["full"] = _stats(diff.reshape(-1, c), fail.reshape(-1, c))
    for name, mask in (("border", border), ("interior", ~border)):
        if mask.any():
            res[name] = _stats(diff[mask], fail[mask])
    y, x, ch = np.unravel_index(int(np.argmax(diff)), diff.shape)
    res["worst"] = {"x": int(x), "y": int(y), "channel": int(ch), "expected": float(r[y, x, ch]), "actual": float(a[y, x, ch])}
    if fail.any() and error_map is not None:
        from PIL import Image
        err = diff.max(axis=2)
        img = Image.fromarray((np.clip(err / max(err.max(), 1e-12), 0, 1) * 255).astype(np.uint8))
        if max(img.size) > 640:
            img.thumbnail((640, 640), Image.Resampling.BOX)
        error_map.parent.mkdir(parents=True, exist_ok=True)
        img.save(error_map)
        res["error_map"] = error_map.name
        res["error_map_scale"] = float(err.max())
    return res
