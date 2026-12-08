"""Streaming normal-equation accumulation with atomic, versioned checkpoints."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

CHECKPOINT_VERSION = 1


class CheckpointError(ValueError):
    pass


class NormalEquationAccumulator:
    def __init__(self, filters: int, taps: int):
        self.filters, self.taps = filters, taps
        self.Q = np.zeros((filters, taps, taps), dtype=np.float64)
        self.V = np.zeros((filters, taps), dtype=np.float64)
        self.counts = np.zeros(filters, dtype=np.int64)
        self.target_sq = np.zeros(filters, dtype=np.float64)
        self.target_sum = np.zeros(filters, dtype=np.float64)
        self.images = 0
        self.accepted = 0
        self.rejected = 0
        self.subsampled_out = 0
        self.completed: list[str] = []

    def add_batch(self, X: np.ndarray, y: np.ndarray, fid: np.ndarray) -> None:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.shape[1] != self.taps or X.shape[0] != y.shape[0] or fid.shape[0] != y.shape[0]:
            raise ValueError("inconsistent batch shapes")
        if fid.size and (fid.min() < 0 or fid.max() >= self.filters):
            raise ValueError("filter id out of range")
        order = np.argsort(fid, kind="stable")
        fs = fid[order]
        uniq, start = np.unique(fs, return_index=True)
        bounds = list(start) + [fs.size]
        for k, f in enumerate(uniq):
            idx = order[bounds[k]:bounds[k + 1]]
            Xf, yf = X[idx], y[idx]
            self.Q[f] += Xf.T @ Xf
            self.V[f] += Xf.T @ yf
            self.counts[f] += idx.size
            self.target_sq[f] += float(yf @ yf)
            self.target_sum[f] += float(yf.sum())
        self.accepted += int(y.size)

    def add_scalar(self, x: np.ndarray, y: float, f: int) -> None:
        """Unvectorized single-sample accumulation (test oracle)."""
        x = np.asarray(x, dtype=np.float64)
        self.Q[f] += np.outer(x, x)
        self.V[f] += x * y
        self.counts[f] += 1
        self.target_sq[f] += y * y
        self.target_sum[f] += y
        self.accepted += 1

    # ---- checkpointing --------------------------------------------------
    def save(self, path: str | Path, config_dict: dict, manifest_fingerprint: str,
             seed: int) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(format_version=CHECKPOINT_VERSION, config=config_dict,
                    manifest_fingerprint=manifest_fingerprint, completed=self.completed,
                    images=self.images, accepted=self.accepted, rejected=self.rejected,
                    subsampled_out=self.subsampled_out, filters=self.filters, taps=self.taps,
                    # sampling RNG is derived per image from (seed, image index): no mutable
                    # generator state needs to be stored for deterministic resume.
                    rng=dict(scheme="default_rng([seed, image_index])", seed=seed))
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, Q=self.Q, V=self.V, counts=self.counts, target_sq=self.target_sq,
                     target_sum=self.target_sum, meta=np.array(json.dumps(meta)))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path, config_dict: dict, manifest_fingerprint: str):
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                arrays = {k: z[k] for k in ("Q", "V", "counts", "target_sq", "target_sum")}
        except (OSError, KeyError, ValueError) as e:
            raise CheckpointError(f"cannot read checkpoint {path}: {e}") from None
        if meta.get("format_version") != CHECKPOINT_VERSION:
            raise CheckpointError(f"unsupported checkpoint version {meta.get('format_version')}")
        if meta["manifest_fingerprint"] != manifest_fingerprint:
            raise CheckpointError("checkpoint was created for a different dataset manifest")
        if _accum_relevant(meta["config"]) != _accum_relevant(config_dict):
            raise CheckpointError("checkpoint was created with an incompatible configuration")
        acc = cls(meta["filters"], meta["taps"])
        acc.Q, acc.V, acc.counts = arrays["Q"], arrays["V"], arrays["counts"]
        acc.target_sq, acc.target_sum = arrays["target_sq"], arrays["target_sum"]
        acc.images, acc.accepted = meta["images"], meta["accepted"]
        acc.rejected, acc.subsampled_out = meta["rejected"], meta["subsampled_out"]
        acc.completed = list(meta["completed"])
        return acc


def _accum_relevant(cfg: dict) -> dict:
    """Parts of the config that change what is accumulated (solver/blend may differ)."""
    keys = ("scale", "filter_domain", "filter_size", "interpolation", "color_space", "boundary",
            "features", "degradation")
    out = {k: cfg[k] for k in keys}
    out["seed"] = cfg["train"]["seed"]
    out["max_pixels_per_image"] = cfg["train"]["max_pixels_per_image"]
    return out
