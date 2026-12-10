"""H2: direct strength-bin classification without sqrt.

strength = lambda1 = 0.5 (tr + sqrt(disc)).   lambda1 >= s  <=>  sqrt(disc) >= k,  k = 2 s - tr
   k <= 0  -> true (sqrt(disc) >= 0)         else  disc >= k^2
Strict form (used for the flat predicate, "lambda1 > e"):  k < 0 -> true, else disc > k^2.
Assumes disc >= 0 (always true for finite x, y).  FP32 error bound of the computed margin is given by ``margin_error_bound``.
"""
from __future__ import annotations

import numpy as np


def strength_at_least(tr, disc, s):
    k = (tr.dtype.type(2.0) * tr.dtype.type(s)) - tr
    return (k <= 0) | (disc >= k * k)


def strength_greater(tr, disc, s):
    k = (tr.dtype.type(2.0) * tr.dtype.type(s)) - tr
    return (k < 0) | (disc > k * k)


def classify_strength(tr, disc, thresholds, flat=None):
    """#{thresholds s : lambda1 >= s}.  Flat tensors quantise strength 0 (reference), i.e. #{s <= 0}.  No thresholds -> constant 0 and
    no arithmetic is performed."""
    tr = np.asarray(tr)
    if len(thresholds) == 0:
        return np.zeros(tr.shape, dtype=np.int64)
    out = np.zeros(tr.shape, dtype=np.int64)
    for s in thresholds:
        out += strength_at_least(tr, disc, s)
    if flat is not None:
        out = np.where(flat, sum(1 for s in thresholds if s <= 0), out)
    return out


def margin(tr, disc, s):
    """disc - k^2 for k > 0 (positive => classified >= s); for k <= 0 the condition holds unconditionally (returns +inf)."""
    k = tr.dtype.type(2.0) * tr.dtype.type(s) - tr
    return np.where(k > 0, disc - k * k, np.inf)


def margin_error_bound(tr, disc, s, eps=2.0 ** -24):
    """A-priori bound on |computed margin - exact margin| for FP32 inputs (A, B, C exactly the supplied values):
       disc: x rounding (eps|x|), x^2, y^2, sum -> <= 4 eps disc;   k: rounded subtraction and rounded tr -> |dk| <= eps (|k| + tr);
       k^2 error <= eps (3 k^2 + 2 |k| tr).   Sum: eps (4 disc + 3 k^2 + 2 |k| tr).
       Phase 8.5 addition: the threshold constant itself is rounded to this precision (|s32 - s| <= eps s), so dk gains 2 eps s and the margin
       4 eps |k| s relative to the margin computed with the ORIGINAL threshold (the one R64 uses).  Omitted in Phase 8; found by the 10M run."""
    k = np.abs(tr.dtype.type(2.0) * tr.dtype.type(s) - tr)
    return eps * (4.0 * disc + 3.0 * k * k + 2.0 * k * tr + 4.0 * k * abs(s))
