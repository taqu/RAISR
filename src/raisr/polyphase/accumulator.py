"""Multi-output normal-equation accumulators (V3 shared hash / V2 per-phase hash) + checkpoints."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

CHECKPOINT_VERSION = 3      # v3 adds weighted statistics + per-bucket contributing-image counts (v2 still loads)
READABLE_VERSIONS = (2, 3)


class PolyCheckpointError(ValueError):
    pass


class PolyAccumulator:
    """granularity 'lr_pixel' (V3): Q (hash,T,T), V (hash,T,4), counts (hash,).
       granularity 'hr_pixel' (V2): Q (hash,4,T,T), V (hash,4,T), counts (hash,4)."""

    def __init__(self, hash_count: int, taps: int, granularity: str):
        if granularity not in ("lr_pixel", "hr_pixel"):
            raise ValueError("granularity must be 'lr_pixel' or 'hr_pixel'")
        self.hash_count, self.taps, self.granularity = hash_count, taps, granularity
        shared = granularity == "lr_pixel"
        self.Q = np.zeros((hash_count, taps, taps) if shared else (hash_count, 4, taps, taps))
        self.V = np.zeros((hash_count, taps, 4) if shared else (hash_count, 4, taps))
        self.counts = np.zeros(hash_count if shared else (hash_count, 4), dtype=np.int64)
        self.target_sq = np.zeros((hash_count, 4))
        self.target_sum = np.zeros((hash_count, 4))
        self.weight_sum = np.zeros(self.counts.shape)        # sum of sample weights per bucket
        self.weight_sq_sum = np.zeros(self.counts.shape)     # sum of squared weights -> effective sample count
        self.image_counts = np.zeros(self.counts.shape, dtype=np.int64)   # contributing source images per bucket
        self.images = self.accepted = self.rejected = self.subsampled_out = 0
        self.completed: list[str] = []

    @property
    def shared(self) -> bool:
        return self.granularity == "lr_pixel"

    @staticmethod
    def _groups(h: np.ndarray):
        order = np.argsort(h, kind="stable")
        hs = h[order]
        uniq, start = np.unique(hs, return_index=True)
        bounds = list(start) + [hs.size]
        for k, u in enumerate(uniq):
            yield int(u), order[bounds[k]:bounds[k + 1]]

    def add_batch(self, X: np.ndarray, Y: np.ndarray, hashes: np.ndarray, weights: np.ndarray | None = None) -> None:
        """Accumulate Q += X' D X, V += X' D Y (D = diag(weights), identity when None). FP64."""
        X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
        wv = None if weights is None else np.asarray(weights, np.float64)
        if wv is not None and (wv.shape != (X.shape[0],) or not np.all(np.isfinite(wv)) or (wv < 0).any()):
            raise ValueError("weights must be finite, non-negative, one per sample")
        if X.shape[1] != self.taps or Y.shape != (X.shape[0], 4):
            raise ValueError("inconsistent batch shapes")
        if hashes.size and (hashes.min() < 0 or hashes.max() >= self.hash_count):
            raise ValueError("hash id out of range")
        if self.shared:
            if hashes.shape != (X.shape[0],):
                raise ValueError("shared accumulator needs one hash per sample")
            for u, idx in self._groups(hashes):
                Xg, Yg = X[idx], Y[idx]
                wg = np.ones(idx.size) if wv is None else wv[idx]
                Xw = Xg * wg[:, None]
                self.Q[u] += Xw.T @ Xg
                self.V[u] += Xw.T @ Yg
                self.counts[u] += idx.size
                self.target_sq[u] += (wg[:, None] * Yg ** 2).sum(0)
                self.target_sum[u] += (wg[:, None] * Yg).sum(0)
                self.weight_sum[u] += wg.sum()
                self.weight_sq_sum[u] += (wg ** 2).sum()
        else:
            if hashes.shape != (X.shape[0], 4):
                raise ValueError("per-phase accumulator needs four hashes per sample")
            for p in range(4):
                for u, idx in self._groups(hashes[:, p]):
                    Xg, yg = X[idx], Y[idx, p]
                    wg = np.ones(idx.size) if wv is None else wv[idx]
                    Xw = Xg * wg[:, None]
                    self.Q[u, p] += Xw.T @ Xg
                    self.V[u, p] += Xw.T @ yg
                    self.counts[u, p] += idx.size
                    self.target_sq[u, p] += float(wg @ (yg ** 2))
                    self.target_sum[u, p] += float(wg @ yg)
                    self.weight_sum[u, p] += wg.sum()
                    self.weight_sq_sum[u, p] += (wg ** 2).sum()
        self.accepted += int(X.shape[0])

    def add_scalar(self, x: np.ndarray, y: np.ndarray, hashes) -> None:
        """Unvectorized single-sample accumulation (test oracle)."""
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if self.shared:
            h = int(hashes)
            self.Q[h] += np.outer(x, x)
            self.V[h] += np.outer(x, y)
            self.counts[h] += 1
            self.target_sq[h] += y * y
            self.target_sum[h] += y
            self.weight_sum[h] += 1
            self.weight_sq_sum[h] += 1
        else:
            for p in range(4):
                h = int(hashes[p])
                self.Q[h, p] += np.outer(x, x)
                self.V[h, p] += x * y[p]
                self.counts[h, p] += 1
                self.target_sq[h, p] += y[p] ** 2
                self.target_sum[h, p] += y[p]
                self.weight_sum[h, p] += 1
                self.weight_sq_sum[h, p] += 1
        self.accepted += 1

    def effective_counts(self) -> np.ndarray:
        """Kish effective sample size (sum w)^2 / sum w^2 per bucket (== counts when unweighted)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.weight_sq_sum > 0, self.weight_sum ** 2 / self.weight_sq_sum, 0.0)

    def commit_image(self, image_id: str, counts_before: np.ndarray) -> None:
        """Mark one fully accumulated source image: updates completed ids and per-bucket contributing-image counts."""
        self.image_counts += (self.counts > counts_before)
        self.images += 1
        self.completed.append(image_id)

    def merge(self, other: "PolyAccumulator") -> None:
        """Deterministic reduction of a worker-local accumulator (call in a fixed order). Never merge twice."""
        if (other.hash_count, other.taps, other.granularity) != (self.hash_count, self.taps, self.granularity):
            raise ValueError("cannot merge accumulators with different layouts")
        if set(other.completed) & set(self.completed):
            raise ValueError("duplicate work units: an image would be merged twice")
        for name in ("Q", "V", "counts", "target_sq", "target_sum", "weight_sum", "weight_sq_sum", "image_counts"):
            getattr(self, name).__iadd__(getattr(other, name))
        self.images += other.images
        self.accepted += other.accepted
        self.rejected += other.rejected
        self.subsampled_out += other.subsampled_out
        self.completed += other.completed

    def project(self, tap_indices) -> "PolyAccumulator":
        """Sparse-subset projection: extract rows/cols tap_indices from Q and V.
        Q_proj[h, i, j] = Q[h, tap_indices[i], tap_indices[j]]
        V_proj[h, i, :] = V[h, tap_indices[i], :]
        Equivalent to independent accumulation over the same taps ONLY when training
        conditions are identical (same images, features, thresholds)."""
        idx = np.asarray(tap_indices, dtype=np.intp)
        if idx.ndim != 1 or idx.min() < 0 or idx.max() >= self.taps:
            raise ValueError(f"tap_indices must be a 1D array with values in [0, {self.taps})")
        out = PolyAccumulator(self.hash_count, len(idx), self.granularity)
        out.Q = self.Q[..., idx, :][..., idx].copy()
        out.V = (self.V[..., idx, :] if self.shared else self.V[..., idx]).copy()
        for name in ("counts", "target_sq", "target_sum", "weight_sum", "weight_sq_sum", "image_counts"):
            setattr(out, name, getattr(self, name).copy())
        out.images, out.accepted, out.rejected = self.images, self.accepted, self.rejected
        out.subsampled_out, out.completed = self.subsampled_out, list(self.completed)
        return out

    def nested(self, new_filter_size: int) -> "PolyAccumulator":
        """Centered smaller-support accumulator from the same samples: Q_s = Q[sel, sel], V_s = V[sel] (row-major
        order preserved). Equivalent to independent accumulation ONLY if both runs used identical sample coordinates
        (a common training margin) -- the caller (cache.py) enforces that condition."""
        fs = int(round(self.taps ** 0.5))
        if fs * fs != self.taps or new_filter_size % 2 == 0 or new_filter_size > fs:
            raise ValueError("nested support must be an odd size <= the accumulated size")
        r0, r1 = fs // 2, new_filter_size // 2
        idx = np.array([(ty + r0 - r1) * fs + (tx + r0 - r1) for ty in range(new_filter_size)
                        for tx in range(new_filter_size)])
        out = PolyAccumulator(self.hash_count, new_filter_size ** 2, self.granularity)
        out.Q = self.Q[..., idx, :][..., idx].copy()
        out.V = (self.V[..., idx, :] if self.shared else self.V[..., idx]).copy()
        for name in ("counts", "target_sq", "target_sum", "weight_sum", "weight_sq_sum", "image_counts"):
            setattr(out, name, getattr(self, name).copy())
        out.images, out.accepted, out.rejected = self.images, self.accepted, self.rejected
        out.subsampled_out, out.completed = self.subsampled_out, list(self.completed)
        return out

    # ---- checkpointing ----------------------------------------------------------
    def save(self, path, compat: dict, manifest_fingerprint: str, seed: int, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(format_version=CHECKPOINT_VERSION, compat=compat,
                    manifest_fingerprint=manifest_fingerprint, completed=self.completed,
                    images=self.images, accepted=self.accepted, rejected=self.rejected,
                    subsampled_out=self.subsampled_out, hash_count=self.hash_count, taps=self.taps,
                    granularity=self.granularity,
                    rng=dict(scheme="default_rng([seed, unit_index]) per work unit (stateless: no RNG state to persist)",
                             seed=seed), extra=extra or {})
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, Q=self.Q, V=self.V, counts=self.counts, target_sq=self.target_sq,
                     target_sum=self.target_sum, weight_sum=self.weight_sum, weight_sq_sum=self.weight_sq_sum,
                     image_counts=self.image_counts, meta=np.array(json.dumps(meta)))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    @classmethod
    def read(cls, path) -> tuple["PolyAccumulator", dict]:
        """Load without compatibility checks (inspection / solving). Returns (accumulator, metadata)."""
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                arrays = {k: z[k] for k in z.files if k != "meta"}
        except (OSError, KeyError, ValueError) as e:
            raise PolyCheckpointError(f"cannot read checkpoint {path}: {e}") from None
        if meta.get("format_version") not in READABLE_VERSIONS:
            raise PolyCheckpointError(f"unsupported checkpoint version {meta.get('format_version')}")
        acc = cls(meta["hash_count"], meta["taps"], meta["granularity"])
        for k in ("Q", "V", "counts"):
            if arrays[k].shape != getattr(acc, k).shape:
                raise PolyCheckpointError("checkpoint accumulator layout mismatch")
        acc.Q, acc.V, acc.counts = arrays["Q"], arrays["V"], arrays["counts"]
        acc.target_sq, acc.target_sum = arrays["target_sq"], arrays["target_sum"]
        acc.weight_sum = arrays.get("weight_sum", acc.counts.astype(float))      # v2: unweighted
        acc.weight_sq_sum = arrays.get("weight_sq_sum", acc.counts.astype(float))
        acc.image_counts = arrays.get("image_counts", np.zeros(acc.counts.shape, np.int64))
        acc.images, acc.accepted = meta["images"], meta["accepted"]
        acc.rejected, acc.subsampled_out = meta["rejected"], meta["subsampled_out"]
        acc.completed = list(meta["completed"])
        return acc, meta

    @classmethod
    def load(cls, path, compat: dict, manifest_fingerprint: str) -> "PolyAccumulator":
        acc, meta = cls.read(path)
        if meta["manifest_fingerprint"] != manifest_fingerprint:
            raise PolyCheckpointError("checkpoint was created for a different dataset fingerprint")
        diff = sorted(k for k in set(meta["compat"]) | set(compat) if meta["compat"].get(k) != compat.get(k))
        if diff:
            raise PolyCheckpointError(f"incompatible checkpoint (differs in: {', '.join(diff)})")
        return acc
