"""Poisson-binomial probabilities from products of Bernoulli polynomials."""

from functools import cached_property

import numpy as np
from scipy.stats import binom

from .._checks import probabilities


class PoiBin:
    """Evaluate the inclusive upper tail using nonnegative coefficients."""

    def __init__(self, p):
        self.p = probabilities(p).copy()
        if self.p.ndim != 1:
            raise ValueError("p must be one-dimensional.")
        self.n = self.p.size

    @cached_property
    def pmf_list(self):
        """Multiply the probability generating functions in a balanced tree."""
        q = self.p[(self.p > 0) & (self.p < 1)]
        offset = np.count_nonzero(self.p == 1)
        if not q.size:
            mass = np.ones(1)
        elif np.all(q == q[0]):
            mass = binom.pmf(np.arange(q.size + 1), q.size, q[0])
        else:
            # Combine neighboring trials in parallel before polynomial convolution.
            if q.size % 2:
                q = np.append(q, 0.0)
            a, b = q[::2], q[1::2]
            blocks = np.stack(
                ((1 - a) * (1 - b), a * (1 - b) + b * (1 - a), a * b), axis=1
            )
            while len(blocks) > 1:
                pairs = [np.convolve(x, y) for x, y in zip(blocks[::2], blocks[1::2])]
                if len(blocks) % 2:
                    pairs.append(blocks[-1])
                blocks = pairs
            mass = blocks[0][: self.n - offset + 1]
        result = np.zeros(self.n + 1)
        result[offset : offset + mass.size] = mass / mass.sum()
        return result

    @cached_property
    def cdf_list(self):
        """Return cumulative probabilities on the integer support."""
        cdf = np.minimum(np.cumsum(self.pmf_list), 1.0)
        cdf[-1] = 1.0
        return cdf

    def _check_k(self, k):
        if not isinstance(k, (int, np.integer)) or not 0 <= k <= self.n:
            raise ValueError("k must be an integer in [0, n].")

    def pmf(self, k):
        """Return the probability of exactly k successes."""
        self._check_k(k)
        return float(self.pmf_list[k])

    def cdf(self, k):
        """Return the probability of at most k successes."""
        self._check_k(k)
        return float(self.cdf_list[k])

    def pval(self, k):
        """Sum the right tail directly to avoid subtraction from unity."""
        self._check_k(k)
        if k <= np.count_nonzero(self.p == 1):
            return 1.0
        if k > np.count_nonzero(self.p):
            return 0.0
        if np.all(self.p == self.p[0]):
            return float(binom.sf(k - 1, self.n, self.p[0]))
        return min(1.0, float(self.pmf_list[k:].sum()))
