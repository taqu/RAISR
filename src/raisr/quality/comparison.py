"""Pareto (non-dominated) selection -- no single weighted score (spec 33)."""
from __future__ import annotations

import numpy as np


def pareto_front(items: list[dict], maximize: list[str], minimize: list[str]) -> list[dict]:
    """Return items not dominated on the given objectives; each gets 'pareto': True/False."""
    keys = [(k, 1.0) for k in maximize] + [(k, -1.0) for k in minimize]
    M = np.array([[sgn * float(it[k]) for k, sgn in keys] for it in items])
    out = []
    for i, it in enumerate(items):
        dom = np.any(np.all(M >= M[i], axis=1) & np.any(M > M[i], axis=1))
        out.append(dict(it, pareto=bool(not dom)))
    return out


def scatter(items, x, y, path, xlabel, ylabel, title, annotate="name", logx=False, front=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for it in items:
        ax.scatter(it[x], it[y], c="#1b6ca8" if it.get("pareto", True) else "#999999", zorder=3)
        ax.annotate(str(it[annotate]), (it[x], it[y]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
