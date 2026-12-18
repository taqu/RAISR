"""
Stage 10.5.2 — Group-level sufficient statistics accumulator.

Provides incremental, numerically stable aggregation of image quality metrics
grouped by scene, town, sequence, and split. Supports:
  - Welford online mean/variance for numerical stability
  - Per-group and global aggregation
  - JSON serialization for checkpoint/resume
  - Stratified statistics (by town, scene type, etc.)
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


class WelfordAccumulator:
    """Numerically stable online mean and variance (Welford's algorithm)."""

    __slots__ = ("_n", "_mean", "_M2")

    def __init__(self) -> None:
        self._n: int = 0
        self._mean: float = 0.0
        self._M2: float = 0.0

    def update(self, x: float) -> None:
        if math.isnan(x) or math.isinf(x):
            return
        self._n += 1
        delta = x - self._mean
        self._mean += delta / self._n
        delta2 = x - self._mean
        self._M2 += delta * delta2

    @property
    def n(self) -> int:
        return self._n

    @property
    def mean(self) -> float:
        return self._mean if self._n > 0 else float("nan")

    @property
    def variance(self) -> float:
        return self._M2 / self._n if self._n > 1 else float("nan")

    @property
    def std(self) -> float:
        v = self.variance
        return math.sqrt(v) if not math.isnan(v) else float("nan")

    def to_dict(self) -> dict:
        return {"n": self._n, "mean": self._mean, "M2": self._M2}

    @classmethod
    def from_dict(cls, d: dict) -> "WelfordAccumulator":
        acc = cls()
        acc._n = d["n"]
        acc._mean = d["mean"]
        acc._M2 = d["M2"]
        return acc

    def merge(self, other: "WelfordAccumulator") -> "WelfordAccumulator":
        """Merge two accumulators (Chan et al. parallel Welford)."""
        if self._n == 0:
            return other
        if other._n == 0:
            return self
        combined = WelfordAccumulator()
        combined._n = self._n + other._n
        delta = other._mean - self._mean
        combined._mean = (self._mean * self._n + other._mean * other._n) / combined._n
        combined._M2 = self._M2 + other._M2 + delta ** 2 * self._n * other._n / combined._n
        return combined

    def summary(self) -> dict[str, float | int]:
        return {
            "n": self._n,
            "mean": self.mean,
            "std": self.std,
            "variance": self.variance,
        }


class MetricAccumulator:
    """
    Accumulates multiple named metrics simultaneously, grouped by an arbitrary key.

    Usage:
        acc = MetricAccumulator()
        acc.update("town01__seq01", "psnr_luma", 32.5, method="bicubic")
        acc.update("town01__seq01", "flip", 0.08, method="bicubic")
        summary = acc.group_summary("town01__seq01", "bicubic")
    """

    def __init__(self) -> None:
        # {group_key: {method: {metric_name: WelfordAccumulator}}}
        self._data: dict[str, dict[str, dict[str, WelfordAccumulator]]] = \
            defaultdict(lambda: defaultdict(lambda: defaultdict(WelfordAccumulator)))
        # Global accumulator (key="__global__")
        self._global: dict[str, dict[str, WelfordAccumulator]] = \
            defaultdict(lambda: defaultdict(WelfordAccumulator))

    def update(
        self,
        group_key: str,
        metric_name: str,
        value: float,
        method: str = "default",
    ) -> None:
        self._data[group_key][method][metric_name].update(value)
        self._global[method][metric_name].update(value)

    def update_dict(
        self,
        group_key: str,
        metrics: dict[str, float | None],
        method: str = "default",
    ) -> None:
        for name, val in metrics.items():
            if val is not None and not math.isnan(val) and not math.isinf(val):
                self.update(group_key, name, val, method)

    def group_summary(self, group_key: str, method: str) -> dict[str, dict]:
        result = {}
        for metric_name, acc in self._data[group_key][method].items():
            result[metric_name] = acc.summary()
        return result

    def method_summary(self, method: str) -> dict[str, dict]:
        result = {}
        for metric_name, acc in self._global[method].items():
            result[metric_name] = acc.summary()
        return result

    def all_methods(self) -> list[str]:
        return list(self._global.keys())

    def all_groups(self) -> list[str]:
        return list(self._data.keys())

    def full_summary(self) -> dict:
        """Return full nested summary: method → metric → {n, mean, std}."""
        result: dict = {}
        for method in self.all_methods():
            result[method] = {
                "global": self.method_summary(method),
                "by_group": {
                    group_key: self.group_summary(group_key, method)
                    for group_key in self._data
                    if method in self._data[group_key]
                },
            }
        return result

    def flat_method_summary(self) -> dict[str, dict[str, Any]]:
        """Flat summary keyed by method: mean/std per metric (global)."""
        out = {}
        for method in self.all_methods():
            row: dict[str, Any] = {}
            for metric, acc in self._global[method].items():
                s = acc.summary()
                row[f"{metric}_mean"] = round(s["mean"], 6) if not math.isnan(s["mean"]) else None
                row[f"{metric}_std"] = round(s["std"], 6) if not math.isnan(s["std"]) else None
                row[f"{metric}_n"] = s["n"]
            out[method] = row
        return out

    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict for checkpoint."""
        def ser_method_map(mm: dict) -> dict:
            return {
                mn: {
                    metric: acc.to_dict()
                    for metric, acc in metrics.items()
                }
                for mn, metrics in mm.items()
            }

        return {
            "data": {gk: ser_method_map(mm) for gk, mm in self._data.items()},
            "global": ser_method_map(self._global),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MetricAccumulator":
        acc = cls()
        for gk, mm in d.get("data", {}).items():
            for mn, metrics in mm.items():
                for metric, wacc in metrics.items():
                    acc._data[gk][mn][metric] = WelfordAccumulator.from_dict(wacc)
        for mn, metrics in d.get("global", {}).items():
            for metric, wacc in metrics.items():
                acc._global[mn][metric] = WelfordAccumulator.from_dict(wacc)
        return acc

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: str | Path) -> "MetricAccumulator":
        with open(path) as f:
            return cls.from_dict(json.load(f))


class StratifiedAccumulator:
    """
    Accumulates metrics stratified by arbitrary categorical attributes.

    Example strata: town, scene_type, split, sequence_id.
    """

    def __init__(self) -> None:
        # {stratum_name: {stratum_value: MetricAccumulator}}
        self._strata: dict[str, dict[str, MetricAccumulator]] = defaultdict(
            lambda: defaultdict(MetricAccumulator)
        )

    def update(
        self,
        metrics: dict[str, float | None],
        method: str,
        group_key: str,
        strata: dict[str, str],
    ) -> None:
        for stratum_name, stratum_value in strata.items():
            self._strata[stratum_name][stratum_value].update_dict(
                group_key, metrics, method
            )

    def stratum_summary(self, stratum_name: str) -> dict[str, dict]:
        result = {}
        for value, acc in self._strata[stratum_name].items():
            result[value] = acc.flat_method_summary()
        return result

    def all_strata(self) -> list[str]:
        return list(self._strata.keys())

    def full_summary(self) -> dict:
        return {s: self.stratum_summary(s) for s in self.all_strata()}
