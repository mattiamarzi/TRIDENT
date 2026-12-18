"""Public BiPLOM-IV solver and probability reconstruction."""

import numpy as np
from scipy.special import expit

from ..._checks import binary_matrix, probabilities
from .._boundary import boundary, interior, restore
from ._fit import fit_core


def probability_matrix_from_biplom(res: dict) -> np.ndarray:
    """Reconstruct free probabilities and restore structurally fixed dyads."""
    eta = (
        -res["theta_x"][:, None]
        - res["theta_y"][None, :]
        - res["theta_v"][:, None] * res["h_obs"]
    )
    return probabilities(restore(expit(eta), res.get("fixed")))


def biplom_solver(
    A,
    *,
    verbose=False,
    log_every=1000,
    method="newton",
    tol=None,
    eps=None,
    max_steps=None,
    regularise=None,
    initial_guess=None,
    print_error=False,
):
    """Fit BiPLOM-IV, checking degrees and mean-field overlaps in original units.

    The default absolute tolerance is 1e-8. Quasi-Newton uses L-BFGS with
    Newton refinement. The optional eps controls the relative objective
    tolerance of L-BFGS. A failed fit raises RuntimeError.
    """
    a = binary_matrix(A)
    tol = 1e-8 if tol is None else tol
    eps = 1e-12 if eps is None else eps
    max_steps = 100 if max_steps is None else max_steps
    if method not in ("newton", "quasinewton"):
        raise ValueError("method must be newton or quasinewton.")
    if not (0 < tol < np.inf and 0 <= eps < np.inf and max_steps >= 0):
        raise ValueError("Invalid solver tolerance or iteration limit.")
    if type(verbose) is int and verbose > 0:
        log_every = verbose
    k, h = a.sum(1, dtype=float), a.sum(0, dtype=float)
    rows, cols = interior(a)
    x, y, v = np.zeros_like(k), np.zeros_like(h), np.zeros_like(k)
    steps, change = 0, 0.0
    if rows.size:
        x[rows], y[cols], v[rows], steps, change = fit_core(
            a[np.ix_(rows, cols)],
            h[cols],
            method,
            tol,
            eps,
            max_steps,
            regularise is not False,
            initial_guess,
            log_every if verbose else 0,
        )
    res = dict(
        theta_x=x,
        theta_y=y,
        theta_v=v,
        fixed=boundary(a, rows, cols),
        k_obs=k,
        h_obs=h,
        constraint="BiPLOM-IV",
        solver_steps=int(steps),
        best_rel_change=float(change),
    )
    p = probability_matrix_from_biplom(res)
    ke, he = p.sum(1), p.sum(0)
    vo, ve = a @ h, p @ h
    errors = dict(
        k=float(abs(ke - k).max()),
        h=float(abs(he - h).max()),
        overlap=float(abs(ve - vo).max()),
    )
    if print_error or verbose:
        print(f"BiPLOM maximum absolute residuals {errors}")
    if max(errors.values()) > tol:
        raise RuntimeError(f"BiPLOM constraint tolerance exceeded: {errors}")
    so, to = k * (k - 1) / 2, h * (h - 1) / 2
    se, te = (ke**2 - (p * p).sum(1)) / 2, (he**2 - (p * p).sum(0)) / 2
    res.update(
        converged=True,
        residuals=errors,
        V_obs=vo,
        V_mf=ve,
        k_exp=ke,
        h_exp=he,
        L_obs=k.sum(),
        L_exp=ke.sum(),
        S_obs=so.sum(),
        S_exp=se.sum(),
        T_obs=to.sum(),
        T_exp=te.sum(),
        S_i_obs=so,
        S_i_exp=se,
        T_a_obs=to,
        T_a_exp=te,
    )
    return res
