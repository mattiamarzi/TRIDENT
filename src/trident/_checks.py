"""Input checks shared by the null models and motif validators."""

import numpy as np


def binary_matrix(a):
    """Return a nonempty binary matrix without imputing missing observations."""
    a = np.asarray(a)
    if a.ndim != 2 or not a.size or not np.all((a == 0) | (a == 1)):
        raise ValueError("A must be a nonempty binary matrix.")
    return a.astype(np.uint8)


def probabilities(p):
    """Require finite probabilities in the closed unit interval."""
    p = np.asarray(p, dtype=float)
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite and in [0, 1].")
    return p
