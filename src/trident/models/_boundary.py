"""Deterministic entries implied by the bipartite degree constraints."""

import numpy as np


def interior(a):
    """Peel empty and saturated margins recursively in original index space."""
    rows, cols = map(np.arange, a.shape)
    while rows.size and cols.size:
        core = a[np.ix_(rows, cols)]
        k, h = core.sum(1), core.sum(0)
        keep_r = (k > 0) & (k < cols.size)
        keep_c = (h > 0) & (h < rows.size)
        if keep_r.all() and keep_c.all():
            break
        rows, cols = rows[keep_r], cols[keep_c]
    if not rows.size or not cols.size:
        rows, cols = rows[:0], cols[:0]
    return rows, cols


def boundary(a, rows, cols):
    """Encode fixed dyads by their values and free dyads by a sentinel."""
    if (rows.size, cols.size) == a.shape:
        return None
    fixed = a.astype(np.int8)
    fixed[np.ix_(rows, cols)] = -1
    return fixed


def restore(p, fixed):
    """Insert the exact boundary values into the fitted matrix."""
    if fixed is not None:
        p = np.where(fixed < 0, p, fixed)
    return p
