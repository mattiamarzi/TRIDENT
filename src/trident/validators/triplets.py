"""
triplets.py
════════════
Three–star (country–triplet) validator under a bipartite null model.

Given a binary bi-adjacency matrix A (rows: countries, cols: products)
and a corresponding probability matrix P (same shape), this module
computes p-values for the number of common neighbors (triple V-motifs)
of each country triplet (i, j, k) under several approximations:

    • "poisson" :  S ≈ Poisson(μ)
    • "normal"  :  CLT with inclusive upper-tail continuity correction
    • "rna"     :  refined normal approx. (skewness correction)
    • "poibin"  :  exact Poisson–binomial via convolution  (recommended)

Crucially, we enumerate **all** unordered triplets i<j<k, even if their
observed count is zero, to align with classical multiple-testing setups.

The Poisson–binomial tail is P{ S ≥ v_obs } so that smaller p-values
indicate more significant positive co-occurrence.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard libs
# ---------------------------------------------------------------------------
import math
from concurrent.futures import ProcessPoolExecutor, as_completed

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from scipy.stats import poisson, norm

from . import _vectorized as _vec

from .._checks import binary_matrix, probabilities
from ._poibin import PoiBin


def _adj_from_matrix(A: np.ndarray) -> list[set[int]]:
    """
    Row adjacency list (countries → set of products).
    A must be binary (0/1) of shape (N_countries, M_products).
    """
    return [set(np.where(A[i])[0]) for i in range(A.shape[0])]


def _triplet_counts(adj: list[set[int]], include_absent: bool = True) -> dict[int, dict[int, dict[int, int]]]:
    """
    Observed triple V-motif multiplicities for all country triplets.

    Returns
    -------
    counts : dict
        counts[i][j][k] = |N(i) ∩ N(j) ∩ N(k)| for all i < j < k.
        If include_absent is True (default) we include zero counts too,
        so **every** triplet obtains a p-value.
    """
    out: dict[int, dict[int, dict[int, int]]] = {}
    n = len(adj)
    for i in range(n):
        for j in range(i + 1, n):
            ij = adj[i] & adj[j]
            if not include_absent and not ij:
                continue
            for k in range(j + 1, n):
                c = len(ij & adj[k])
                if include_absent or c:
                    out.setdefault(i, {}).setdefault(j, {})[k] = c
    return out


# =============================================================================
# Parallel worker (uses process globals for minimal pickling)
# =============================================================================
_Pmat   = None   # NxM probability matrix
_counts = None   # observed triplet counts dict
_method = None   # p-value method string

def _init_globals(P: np.ndarray, counts: dict, method: str):
    """
    Initializer for ProcessPoolExecutor workers.
    """
    global _Pmat, _counts, _method
    _Pmat   = P
    _counts = counts
    _method = method


def _worker(task: tuple[int, int, int]):
    """
    Compute one p-value for the triplet (i, j, k).
    Uses globals set by _init_globals.
    """
    i, j, k = task
    v_obs = _counts[i][j][k]
    if v_obs == 0:
        return i, j, k, 1.0     # P{S ≥ 0} = 1, skip all computations
    probs = _Pmat[i] * _Pmat[j] * _Pmat[k]   # q_α = P_{iα} P_{jα} P_{kα}
    mu    = probs.sum()

    if _method == "poisson":
        # Upper tail of Poisson(μ)
        return i, j, k, float(poisson.sf(v_obs - 1, mu))

    if _method == "normal":
        # Include the probability mass at the observed integer count.
        var = float((probs * (1.0 - probs)).sum())
        if var <= 0.0:
            # Degenerate: if v_obs ≤ μ then P{S ≥ v_obs} = 1 else 0
            return i, j, k, (1.0 if v_obs <= mu else 0.0)
        z = (v_obs - 0.5 - mu) / math.sqrt(var)
        return i, j, k, float(norm.sf(z))

    if _method == "rna":
        # Refined normal approximation (skewness correction)
        var_arr = probs * (1.0 - probs)
        sigma   = float(np.sqrt(var_arr.sum()))
        if sigma == 0.0:
            return i, j, k, (1.0 if v_obs <= mu else 0.0)
        gamma   = float((var_arr * (1.0 - 2.0 * probs)).sum() / (sigma ** 3))
        z       = (v_obs - 0.5 - mu) / sigma
        tail = norm.sf(z) + gamma * (z**2 - 1.0) * norm.pdf(z) / 6.0
        return i, j, k, float(np.clip(tail, 0.0, 1.0))

    if _method == "poibin":
        # Exact Poisson–binomial tail P{S ≥ v_obs}
        return i, j, k, float(PoiBin(probs).pval(v_obs))

    raise ValueError("method must be one of: 'poisson', 'normal', 'rna', 'poibin'.")


# =============================================================================
# Public validator
# =============================================================================
class TripletValidator:
    """
    Validate country triplets (three-stars / triple V-motifs) against a null model.

    Parameters
    ----------
    A : ndarray of shape (N, M), dtype {0,1}
        Binary bi-adjacency (rows: countries, cols: products).
    P : ndarray of shape (N, M)
        Model probability matrix aligned with A (same shape).
    n_jobs : int, default 4
        Number of parallel worker processes. Use -1 for all cores.
    progress : bool, default True
        Show a progress bar when computing p-values.
    include_absent : bool, default True
        If True, assign a p-value to every triplet i<j<k (including those
        with observed count 0). This matches the behavior of the
        “old” code and standard multiple-testing practice.
    """
    def __init__(self,
                 A: np.ndarray,
                 P: np.ndarray,
                 n_jobs: int = 4,
                 progress: bool = True,
                 include_absent: bool = True):

        self.A        = binary_matrix(A)
        self.P        = probabilities(P).copy()
        self.n_jobs   = max(1, (os.cpu_count() if n_jobs == -1 else int(n_jobs)))
        self.progress = bool(progress)

        # Basic checks
        if self.A.shape != self.P.shape:
            raise ValueError("A and P must have the same shape (N x M).")
        # Observed counts & adjacency
        self.adj    = _adj_from_matrix(self.A)
        self.counts = _vec.triplet_counts(self.A, include_absent=include_absent)   # = _triplet_counts(self.adj, ...)

    # .........................................................................
    def compute_pvals(self, method: str = "poibin", engine: str = "auto") -> dict[int, dict[int, dict[int, float]]]:
        """
        Compute p-values for all triplets i<j<k under the requested method.

        Parameters
        ----------
        method : {"poisson", "normal", "rna", "poibin"}, default "poibin"
            Approximation of the Poisson–binomial tail (see the module docstring).
        engine : {"auto", "vectorized", "loop"}, default "auto"
            "vectorized" computes the moments of all triplets at once with array
            operations (methods "poisson", "normal", "rna"; same formulas and
            edge cases as the loop, p-values equal up to floating-point
            rounding). "loop" evaluates one triplet at a time with `n_jobs`
            workers (any method). "auto" uses "vectorized" whenever the method
            allows it.

        Returns
        -------
        pvals : dict
            Nested dict pvals[i][j][k] = p-value for i<j<k.
        """
        probabilities(self.P)
        if _vec.resolve_engine(method, engine) == "vectorized":
            p = _vec.pvalues(*_vec.triplet_moments(self.A, self.P), method)
            return _vec.nest_triplets(p, self.A.shape[0], self.counts)

        tasks = [(i, j, k)
                 for i in self.counts
                 for j in self.counts[i]
                 for k in self.counts[i][j]]
        out: dict[int, dict[int, dict[int, float]]] = {}

        # Single-process path
        if self.n_jobs == 1:
            _init_globals(self.P, self.counts, method)
            iterator = tqdm(tasks) if self.progress else tasks
            for t in iterator:
                i, j, k, p = _worker(t)
                out.setdefault(i, {}).setdefault(j, {})[k] = float(p)
            return out

        # Multi-process path
        with ProcessPoolExecutor(max_workers=self.n_jobs,
                         initializer=_init_globals,
                         initargs=(self.P, self.counts, method)) as ex:
            chunk = 5_000
            iterator = ex.map(_worker, tasks, chunksize=chunk)
            if self.progress:
                iterator = tqdm(iterator, total=len(tasks))
            for i, j, k, p in iterator:
                out.setdefault(i, {}).setdefault(j, {})[k] = float(p)
        return out

    # .........................................................................
    @staticmethod
    def _threshold(pvals: np.ndarray, alpha: float, kind: str) -> float:
        """
        Multiple-testing threshold.

        kind ∈ {"global", "bonferroni", "fdr"}:
            - global     : α
            - bonferroni : α / m
            - fdr (BH)   : largest p_k with p_(k) ≤ (k/m) α
        """
        p = probabilities(pvals).copy()
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1].")
        m = p.size
        if m == 0:
            return 0.0
        if kind == "global":
            return alpha
        if kind == "bonferroni":
            return alpha / m
        if kind == "fdr":
            p.sort()
            crit = alpha * np.arange(1, m + 1) / m
            idx  = np.where(p <= crit)[0]
            return float(p[idx[-1]]) if idx.size else 0.0
        raise ValueError("kind must be 'global', 'bonferroni', or 'fdr'.")

    def validate(self,
                 pvals_dict: dict[int, dict[int, dict[int, float]]],
                 alpha: float = 0.05,
                 method: str = "fdr",
                 names: list[str] | None = None) -> tuple[pd.DataFrame, float]:
        """
        Validate triplets at level α with the chosen multiple-testing rule.

        Returns
        -------
        df : DataFrame
            Columns: ('i', 'j', 'k', 'p') (indices or names).
        thr : float
            The p-value threshold actually used.
        """
        rec: list[tuple[int, int, int, float]] = []
        for i in pvals_dict:
            for j in pvals_dict[i]:
                for k, p in pvals_dict[i][j].items():
                    if p is None:
                        raise ValueError("Missing p-value.")
                    rec.append((i, j, k, float(p)))

        if not 0 < alpha <= 1 or method not in ("global", "bonferroni", "fdr"):
            raise ValueError("Invalid significance level or correction method.")
        if names is not None and len(names) != self.A.shape[0]:
            raise ValueError("Provide one name per row of A.")
        if not rec:
            return pd.DataFrame(columns=["i", "j", "k", "p"]), 0.0

        flat = np.fromiter((r[-1] for r in rec), dtype=float)
        thr  = self._threshold(flat, alpha, method)
        df   = pd.DataFrame(rec, columns=["i", "j", "k", "p"])
        df   = df.query("p <= @thr").reset_index(drop=True)

        if names is not None:
            rep = {idx: nm for idx, nm in enumerate(names)}
            df[["i", "j", "k"]] = df[["i", "j", "k"]].replace(rep)

        return df, float(thr)


# -----------------------------------------------------------------------------
# Small stdlib import needed late to avoid shadowing by user environments
# -----------------------------------------------------------------------------
import os  # placed at the end intentionally
