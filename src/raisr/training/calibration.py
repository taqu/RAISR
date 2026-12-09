"""Streaming feature-threshold calibration (spec 14): bounded memory, deterministic, training split only.

Quantiles are estimated from fixed histograms (strength: log10 axis, coherence: linear axis); no per-pixel values are
retained. Approximation error bound: strength -- relative error <= 10**(span/bins) - 1 (default 16 decades / 8192 bins
= 0.45 %); coherence -- absolute error <= 1/bins (1.2e-4). Flat pixels (strength 0) are excluded exactly as in Phase 1.
Strategies: phase0 | phase1 | quantile | fixed | conditional (computed + reported, NOT usable by models: a
conditional hash layout needs a model-format change -- deferred)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..color import luma
from ..polyphase.config import PolyphaseConfig, load_thresholds_file
from ..polyphase.features import compute_hashes, phase_tensor_samples, _hash_from_tensor, feature_maps

LOG_LO, LOG_HI, S_BINS, C_BINS = -14.0, 2.0, 8192, 8192


class CalibrationError(ValueError):
    pass


class StreamingStats:
    def __init__(self, strength_bins: int = 3):
        self.hs = np.zeros(S_BINS, np.int64)         # log10(strength) histogram of non-flat pixels
        self.hc = np.zeros(C_BINS, np.int64)         # coherence histogram of non-flat pixels
        self.total = self.flat = 0
        self.smin, self.smax, self.csum, self.ssum = math.inf, 0.0, 0.0, 0.0
        self.below = self.above = 0                  # strength outside the histogram range (clamped)
        self.images = 0
        self.cond_hc: np.ndarray | None = None       # coherence histograms per provisional strength bin (conditional)
        self._sb = strength_bins

    def add(self, strength: np.ndarray, coherence: np.ndarray, strength_edges=None) -> None:
        s, c = np.asarray(strength, np.float64).ravel(), np.asarray(coherence, np.float64).ravel()
        if not (np.isfinite(s).all() and np.isfinite(c).all()):
            raise CalibrationError("non-finite feature values")
        self.total += s.size
        nz = s > 0
        self.flat += int((~nz).sum())
        s, c = s[nz], c[nz]
        if s.size:
            ls = np.log10(s)
            self.below += int((ls < LOG_LO).sum())
            self.above += int((ls >= LOG_HI).sum())
            i = np.clip(((ls - LOG_LO) / (LOG_HI - LOG_LO) * S_BINS).astype(np.int64), 0, S_BINS - 1)
            self.hs += np.bincount(i, minlength=S_BINS)
            j = np.clip((c * C_BINS).astype(np.int64), 0, C_BINS - 1)
            self.hc += np.bincount(j, minlength=C_BINS)
            self.smin, self.smax = min(self.smin, float(s.min())), max(self.smax, float(s.max()))
            self.csum += float(c.sum())
            self.ssum += float(s.sum())
            if strength_edges is not None:
                if self.cond_hc is None:
                    self.cond_hc = np.zeros((len(strength_edges) + 1, C_BINS), np.int64)
                sb = np.searchsorted(np.asarray(strength_edges), s, side="right")
                for b in range(self.cond_hc.shape[0]):
                    self.cond_hc[b] += np.bincount(j[sb == b], minlength=C_BINS)

    @property
    def n(self) -> int:
        return int(self.hs.sum())

    @staticmethod
    def _quantile(h: np.ndarray, q: float, lo: float, hi: float, log=False) -> float:
        cs = np.cumsum(h)
        if cs[-1] == 0:
            raise CalibrationError("no non-flat samples")
        k = int(np.searchsorted(cs, q * cs[-1], side="left"))
        k = min(k, len(h) - 1)
        prev = cs[k - 1] if k else 0
        frac = (q * cs[-1] - prev) / max(h[k], 1)
        x = lo + (k + min(max(frac, 0), 1)) * (hi - lo) / len(h)
        return float(10 ** x) if log else float(x)

    def quantiles(self, bins: int, kind: str) -> list[float]:
        if bins <= 1:
            return []
        if self.n < 100 * bins:
            raise CalibrationError(f"too few non-flat samples ({self.n}) for {bins} {kind} bins")
        qs = [i / bins for i in range(1, bins)]
        h = self.hs if kind == "strength" else self.hc
        cs = np.cumsum(h)
        pos = [int(np.searchsorted(cs, q * cs[-1], side="left")) for q in qs]
        if len(set(pos)) < len(pos):
            raise CalibrationError(f"{kind} quantile thresholds not strictly increasing: several quantiles fall into one "
                                   f"histogram bin (repeated values / degenerate distribution)")
        if kind == "strength":
            out = [self._quantile(self.hs, q, LOG_LO, LOG_HI, True) for q in qs]
        else:
            out = [self._quantile(self.hc, q, 0.0, 1.0) for q in qs]
        if not all(math.isfinite(v) for v in out) or any(b <= a for a, b in zip(out, out[1:])):
            raise CalibrationError(f"{kind} quantile thresholds not strictly increasing (repeated values / "
                                   f"degenerate distribution): {out}")
        return out

    def summary(self) -> dict:
        d = dict(total_pixels=self.total, flat_ratio=self.flat / max(self.total, 1), non_flat=self.n,
                 strength_min=self.smin if self.n else None, strength_max=self.smax,
                 strength_mean=self.ssum / max(self.n, 1), coherence_mean=self.csum / max(self.n, 1),
                 outside_histogram_range=dict(below=self.below, above=self.above),
                 approximation=dict(strength_relative_error_bound=10 ** ((LOG_HI - LOG_LO) / S_BINS) - 1,
                                    coherence_absolute_error_bound=1.0 / C_BINS, method="fixed histogram quantiles"))
        for name, h, lo, hi, lg in (("strength", self.hs, LOG_LO, LOG_HI, True), ("coherence", self.hc, 0.0, 1.0, False)):
            if self.n:
                d[f"{name}_percentiles"] = {str(p): self._quantile(h, p / 100, lo, hi, lg) for p in (1, 5, 25, 50, 75, 95, 99)}
        return d


def _domain_features(lr_y: np.ndarray, cfg: PolyphaseConfig):
    """(strength, coherence) arrays of every tensor the hash is derived from, restricted later to the valid margin."""
    f = cfg.features
    fcfg = cfg.feature_config()
    m = cfg.margin
    h, w = lr_y.shape
    if f.hash_mode == "phase_aware":
        feats = feature_maps(lr_y, fcfg)
        s, c = [], []
        for p in range(4):
            _, ff = _hash_from_tensor(*(phase_tensor_samples(feats[k], p) for k in ("A", "B", "C")), fcfg)
            s.append(ff["strength"][m:h - m, m:w - m])
            c.append(ff["coherence"][m:h - m, m:w - m])
        return np.stack(s), np.stack(c)
    _, _, feats = compute_hashes(lr_y, cfg)
    s, c = feats["strength"], feats["coherence"]
    if s.shape == (h, w):
        return s[m:h - m, m:w - m], c[m:h - m, m:w - m]
    return s[2 * m:2 * h - 2 * m, 2 * m:2 * w - 2 * m], c[2 * m:2 * h - 2 * m, 2 * m:2 * w - 2 * m]


def collect_stats(cfg: PolyphaseConfig, dataset, split="train", max_images=0, strength_edges=None) -> StreamingStats:
    st = StreamingStats(cfg.features.strength_bins)
    entries = dataset.entries(split, for_training=True)       # rejects external benchmark images
    if max_images:
        entries = entries[:max_images]
    if not entries:
        raise CalibrationError(f"no images in split {split!r}")
    for e in entries:
        lr, _ = dataset.load_pair(e, 2)
        s, c = _domain_features(luma(lr), cfg)
        st.add(s, c, strength_edges)
        st.images += 1
    return st


def calibrate_streaming(cfg: PolyphaseConfig, dataset, strategy: str, *, split="train", max_images=0,
                        phase0_config=None, thresholds_file=None, fixed=None, output=None) -> dict:
    f = cfg.features
    res = dict(strategy=strategy, split=split, dataset_fingerprint=dataset.fingerprint, domain=f.domain,
               hash_mode=f.hash_mode, bins=[f.angle_bins, f.strength_bins, f.coherence_bins])
    if split != "train":
        raise CalibrationError("thresholds may only be calibrated on the training split (never val/test)")
    if strategy == "phase0":
        from ..config import load_config
        c0 = load_config(phase0_config or "configs/original_x2.toml").features
        s, c = list(c0.strength_thresholds), list(c0.coherence_thresholds)
        res["source"] = str(phase0_config or "configs/original_x2.toml")
    elif strategy == "phase1":
        if not thresholds_file:
            raise CalibrationError("strategy 'phase1' needs thresholds_file (the Phase 1 calibrated thresholds JSON)")
        s, c = load_thresholds_file(thresholds_file)
        res["source"] = str(thresholds_file)
    elif strategy == "fixed":
        if not fixed:
            raise CalibrationError("strategy 'fixed' needs fixed=(strength_list, coherence_list)")
        s, c = list(map(float, fixed[0])), list(map(float, fixed[1]))
    elif strategy in ("quantile", "conditional"):
        st = collect_stats(cfg, dataset, split, max_images)
        s, c = st.quantiles(f.strength_bins, "strength"), st.quantiles(f.coherence_bins, "coherence")
        res["statistics"] = st.summary()
        res["images"] = st.images
        if strategy == "conditional":
            st2 = collect_stats(cfg, dataset, split, max_images, strength_edges=s)
            cond = []
            for b in range(st2.cond_hc.shape[0]):
                h = st2.cond_hc[b]
                cond.append(None if h.sum() < 100 * f.coherence_bins else
                            [StreamingStats._quantile(h, i / f.coherence_bins, 0.0, 1.0)
                             for i in range(1, f.coherence_bins)])
            res["conditional_coherence_thresholds_by_strength_bin"] = cond
            res["conditional_note"] = ("coherence quantiles conditioned on the strength bin; reported for analysis only -- "
                                       "models use the global thresholds above (a conditional hash layout would need a "
                                       "model-format change, deferred)")
    else:
        raise CalibrationError(f"unknown strategy {strategy!r}")
    if len(s) != f.strength_bins - 1 or len(c) != f.coherence_bins - 1:
        raise CalibrationError("threshold counts do not match the configured bins")
    cfg.with_thresholds(s, c)                       # validates monotonicity / finiteness
    res.update(strength_thresholds=s, coherence_thresholds=c)
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
