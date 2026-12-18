r"""trident.models.BiCM

Implementation of the Bipartite Configuration Model (BiCM).

The BiCM is the canonical maximum-entropy ensemble of binary bipartite
graphs reproducing, in expectation, the degree sequence of both layers.
In exponential parametrization the link probabilities read

\begin{equation}
    p_{i\alpha} = \frac{x_i y_\alpha}{1 + x_i y_\alpha},
\end{equation}

where $x_i > 0$ and $y_\alpha > 0$ are Lagrange multipliers in exponential
form. They are fitted by enforcing

\begin{align}
    k_i^* &= \sum_{\alpha} p_{i\alpha},\\
    h_\alpha^* &= \sum_i p_{i\alpha}.
\end{align}

This module provides a lightweight solver based on alternating 1D root
finding (bisection) for each multiplier, exploiting monotonicity of the
constraint equations with respect to a single variable while keeping the
other layer fixed.

Notes
-----
The implementation prioritizes numerical robustness and ease of
distribution. For very large matrices, faster Newton or quasi-Newton
schemes may be preferable; however, the present solver is adequate for
unit tests, examples, and moderate-size datasets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._checks import binary_matrix, probabilities
from ._boundary import boundary, interior, restore


@dataclass(frozen=True)
class BiCMResult:
    """Container for BiCM fitted parameters and diagnostics."""

    x: np.ndarray
    y: np.ndarray
    P: np.ndarray
    k_obs: np.ndarray
    h_obs: np.ndarray
    k_exp: np.ndarray
    h_exp: np.ndarray
    L_obs: float
    L_exp: float


def _p_from_xy(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute $P$ from exponential parameters $x$ and $y$."""
    M = np.outer(x, y)
    return M / (1.0 + M)


def _solve_positive_root_bisect(
    target: float,
    y: np.ndarray,
    *,
    tol: float,
    max_iter: int,
) -> float:
    r"""Solve for $x \ge 0$ the equation $\sum_\alpha x y_\alpha/(1+x y_\alpha)=\text{target}$.

    The left-hand side is continuous and strictly increasing in $x$ for
    $y_\alpha \ge 0$, thus bisection provides a globally convergent scheme.
    """

    if target <= 0.0:
        return 0.0

    # Numerical guard: maximum achievable sum is len(y) as x -> +inf.
    m = float(y.size)
    if target >= m:
        # Return a large value, still finite, yielding probabilities close to 1.
        return 1e12

    y = np.asarray(y, dtype=float)
    if np.all(y == 0.0):
        return 0.0

    def f(x: float) -> float:
        z = x * y
        return float(np.sum(z / (1.0 + z)))

    lo = 0.0
    hi = 1.0
    while f(hi) < target:
        hi *= 2.0
        if hi > 1e12:
            break

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        val = f(mid)
        if abs(val - target) <= tol * max(1.0, target):
            return mid
        if val < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bicm_solver(
    A: np.ndarray,
    *,
    tol: float = 1e-10,
    max_outer_iter: int = 200,
    max_bisect_iter: int = 80,
    return_probability_matrix: bool = True,
) -> dict:
    """Fit the BiCM on a binary biadjacency matrix.

    Parameters
    ----------
    A:
        Binary matrix with shape (N, M).
    tol:
        Relative tolerance used both in fitting constraints and in the
        bisection subproblems.
    max_outer_iter:
        Maximum number of alternating updates over the two layers.
    max_bisect_iter:
        Maximum number of bisection iterations per scalar subproblem.
    return_probability_matrix:
        If True, include the full $P$ matrix in the returned dictionary.

    Returns
    -------
    dict
        A result dictionary exposing fitted parameters and observed/expected
        degrees. The structure is kept intentionally simple so that it can be
        consumed by validators and user code.
    """

    A = binary_matrix(A)
    if not 0 < tol < 1 or min(max_outer_iter, max_bisect_iter) < 1:
        raise ValueError("Invalid BiCM tolerance or iteration budget.")
    k_obs, h_obs = A.sum(1, dtype=float), A.sum(0, dtype=float)
    rows, cols = interior(A)
    fixed = boundary(A, rows, cols)
    x, y = np.zeros_like(k_obs), np.zeros_like(h_obs)
    steps = 0

    def update(targets, opposite):
        """Solve once per degree class and restore the original ordering."""
        values, inverse = np.unique(targets, return_inverse=True)
        roots = [
            _solve_positive_root_bisect(
                d, opposite, tol=tol / 10, max_iter=max_bisect_iter
            )
            for d in values
        ]
        return np.asarray(roots)[inverse]

    if rows.size:
        core = A[np.ix_(rows, cols)]
        k, h = core.sum(1, dtype=float), core.sum(0, dtype=float)
        y[cols] = h / rows.size
        for steps in range(1, max_outer_iter + 1):
            x[rows] = update(k, y[cols])
            y[cols] = update(h, x[rows])
            block = _p_from_xy(x[rows], y[cols])
            if (
                np.max(abs(block.sum(1) - k) / k) <= tol
                and np.max(abs(block.sum(0) - h) / h) <= tol
            ):
                break

    P = probabilities(restore(_p_from_xy(x, y), fixed))
    k_exp = P.sum(axis=1)
    h_exp = P.sum(axis=0)
    L_obs = float(k_obs.sum())
    L_exp = float(k_exp.sum())

    err_k = np.max(abs(k_exp - k_obs) / np.maximum(k_obs, 1))
    err_h = np.max(abs(h_exp - h_obs) / np.maximum(h_obs, 1))
    if max(err_k, err_h) > tol:
        raise RuntimeError(
            f"BiCM failed after {steps} steps (relative residuals {err_k}, {err_h})."
        )
    res = dict(
        fixed=fixed,
        converged=True,
        solver_steps=steps,
        relative_residuals=dict(k=float(err_k), h=float(err_h)),
        x=x,
        y=y,
        k_obs=k_obs,
        h_obs=h_obs,
        k_exp=k_exp,
        h_exp=h_exp,
        L_obs=L_obs,
        L_exp=L_exp,
        constraint="BiCM",
    )
    if return_probability_matrix:
        res["P"] = P
    return res


def probability_matrix_from_bicm(res_bicm: dict) -> np.ndarray:
    """Construct the BiCM probability matrix from a `bicm_solver` result."""

    if "P" in res_bicm and isinstance(res_bicm["P"], np.ndarray):
        return np.asarray(res_bicm["P"], dtype=float)
    x = np.asarray(res_bicm["x"], dtype=float)
    y = np.asarray(res_bicm["y"], dtype=float)
    return restore(_p_from_xy(x, y), res_bicm.get("fixed"))
