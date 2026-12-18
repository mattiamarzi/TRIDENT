"""Convex dual of the BiPLOM-IV mean-field constraints."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def fit_core(a, h, method, tol, eps, max_steps, regularise, initial_guess, log_every):
    """Fit the free block, grouping columns by their original observed degree.

    Centering and scaling the column covariate preserves the span of the
    constraints. Columns of the same degree have identical probabilities.
    The redundant directions of the dual are handled by damping or
    by a minimum-norm Newton step.
    """
    degrees, first, inv, weights = np.unique(
        h, return_index=True, return_inverse=True, return_counts=True
    )
    center = h.mean()
    scale = max(h.std(), 1.0)
    z = (degrees - center) / scale
    n = a.shape[0]
    counts = np.column_stack([a[:, h == d].sum(1) for d in degrees])
    target = counts / weights
    start = np.zeros(2 * n + degrees.size)
    if initial_guess in (None, "degrees"):
        start[:n] = logit(a.mean(1))
        start[2 * n :] = logit(a[:, first].mean(0)) - logit(a.mean())
    elif initial_guess == "random":
        start = np.random.default_rng(0).normal(0, 0.1, start.size)
    elif initial_guess != "uniform":
        raise ValueError("initial_guess must be degrees, uniform or random.")

    def evaluate(t):
        """Return the negative log likelihood, gradient and grouped probabilities."""
        eta = t[:n, None] + t[n : 2 * n, None] * z + t[None, 2 * n :]
        p = expit(eta)
        residual = (p - target) * weights
        grad = np.r_[residual.sum(1), residual @ z, residual.sum(0)]
        loss = np.sum(
            counts * np.logaddexp(0, -eta) + (weights - counts) * np.logaddexp(0, eta)
        )
        return loss, grad, p

    steps = 0
    t = start
    if method == "quasinewton" and max_steps > 1:
        # Reserve iterations for Newton refinement near the likelihood optimum.
        opt = minimize(
            lambda x: evaluate(x)[:2],
            start,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max_steps // 2, "gtol": tol, "ftol": eps},
        )
        t, steps = opt.x, opt.nit

    change = 0.0
    while True:
        loss, g, p = evaluate(t)
        residual = p * weights - counts
        err = max(
            abs(residual.sum(1)).max(),
            abs(residual @ degrees).max(),
            abs(residual.sum(0) / weights).max(),
        )
        if log_every and steps % log_every == 0:
            print(f"BiPLOM step {steps}, maximum absolute residual {err:.3g}")
        if err <= tol:
            x = -t[:n] + center * t[n : 2 * n] / scale
            return x, -t[2 * n :][inv], -t[n : 2 * n] / scale, steps, change
        if steps >= max_steps or not np.isfinite(loss):
            raise RuntimeError(
                f"BiPLOM failed after {steps} steps (residual {err:.3g})."
            )

        w = weights * p * (1 - p)
        cross = np.diag(w @ z)
        H = np.block(
            [
                [np.diag(w.sum(1)), cross, w],
                [cross, np.diag(w @ (z * z)), w * z],
                [w.T, (w * z).T, np.diag(w.sum(0))],
            ]
        )
        if regularise:
            H.flat[:: H.shape[0] + 1] += max(1e-14, np.max(H.diagonal()) * 1e-15)
        try:
            delta = (
                np.linalg.solve(H, g)
                if regularise
                else np.linalg.lstsq(H, g, rcond=None)[0]
            )
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(H, g, rcond=None)[0]
        rate = min(1.0, 10.0 / max(1.0, abs(delta).max()))
        slack = 16 * np.finfo(float).eps * max(1.0, loss)
        while rate > 1e-16:
            trial = t - rate * delta
            if evaluate(trial)[0] <= loss - 1e-4 * rate * (g @ delta) + slack:
                break
            rate *= 0.5
        else:
            raise RuntimeError(f"BiPLOM line search failed (residual {err:.3g}).")
        change = np.max(abs(trial - t) / np.maximum(1, abs(t)))
        t = trial
        steps += 1
