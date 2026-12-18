"""Regression tests for structural constraints and motif tail probabilities."""

import numpy as np
import pytest

from trident import (
    TripletValidator,
    TwoStarValidator,
    biplom_solver,
    probability_matrix_from_biplom,
)

VALIDATORS = [(TwoStarValidator, 2), (TripletValidator, 3)]


def _fit_and_check(a):
    """Check all three fitted constraints directly against the observations."""
    fit = biplom_solver(a)
    p = probability_matrix_from_biplom(fit)
    assert p.shape == a.shape
    assert np.all(np.isfinite(p) & (p >= 0) & (p <= 1))
    h = a.sum(axis=0)
    for residual in ((p - a).sum(axis=1), (p - a).sum(axis=0), (p - a) @ h):
        assert np.max(np.abs(residual)) < 1e-5
    np.testing.assert_allclose(fit["k_exp"], p.sum(axis=1), rtol=0, atol=1e-8)
    np.testing.assert_allclose(fit["h_exp"], p.sum(axis=0), rtol=0, atol=1e-8)
    return p


@pytest.mark.parametrize("value", [0, 1])
def test_biplom_deterministic_matrix(value):
    """A fully deterministic fit must reproduce every entry exactly."""
    a = np.full((4, 7), value, dtype=int)
    np.testing.assert_array_equal(_fit_and_check(a), a)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("value", [0, 1])
def test_biplom_fixed_nodes_and_permutations(axis, value):
    """Row and column permutations preserve fixed entries and the fitted core."""
    core = np.random.default_rng(42).binomial(1, 0.3, (10, 30))
    a = np.insert(core, 0, value, axis=axis)
    p = _fit_and_check(a)
    np.testing.assert_array_equal(p.take(0, axis=axis), a.take(0, axis=axis))
    rng = np.random.default_rng(913)
    order = np.ix_(rng.permutation(a.shape[0]), rng.permutation(a.shape[1]))
    np.testing.assert_allclose(_fit_and_check(a[order]), p[order], atol=1e-5, rtol=0)


@pytest.mark.parametrize("validator,order", VALIDATORS)
def test_nonfinite_probabilities_rejected(validator, order):
    """Undefined link probabilities cannot support a statistical decision."""
    a = np.ones((order, 5), dtype=int)
    p = np.full(a.shape, 0.4)
    p[0, 0] = np.nan
    with pytest.raises(ValueError):
        validator(a, p, n_jobs=1, progress=False)


@pytest.mark.parametrize("validator,order", VALIDATORS)
@pytest.mark.parametrize("misses", [0, 1])
def test_heterogeneous_exact_tail(validator, order, misses):
    """Sum the probabilities of no failure and, when allowed, one failure."""
    q = np.linspace(0.01, 0.1, 20)
    a = np.ones((order, len(q)), dtype=int)
    a[0, :misses] = 0
    p = np.ones_like(a, dtype=float)
    p[0] = q
    expected = q.prod()
    if misses:
        expected *= 1 + np.sum((1 - q) / q)
    for indices in (slice(None), slice(None, None, -1)):
        val = validator(a[:, indices], p[:, indices], n_jobs=1, progress=False)
        result = val.compute_pvals(method="poibin")
        for i in range(order):
            result = result[i]
        assert result == pytest.approx(expected, rel=1e-10, abs=0)


def test_nested_boundary_and_bicm_reconstruction():
    """Successive reductions preserve a fully nested incidence matrix."""
    from trident import bicm_solver, probability_matrix_from_bicm

    a = np.tri(7, 7, dtype=int)
    for cache in [True, False]:
        fit = bicm_solver(a, return_probability_matrix=cache)
        np.testing.assert_array_equal(probability_matrix_from_bicm(fit), a)
    np.testing.assert_array_equal(_fit_and_check(a), a)


def test_quasinewton_matches_newton_and_rejects_unfinished_fits():
    """Both optimizers must meet the specified moment tolerance."""
    from trident import bicm_solver

    a = np.random.default_rng(42).binomial(1, 0.3, (20, 71))
    fit = biplom_solver(a, method="quasinewton")
    assert fit["solver_steps"] > 0 and max(fit["residuals"].values()) <= 1e-8
    np.testing.assert_allclose(
        probability_matrix_from_biplom(fit), _fit_and_check(a), rtol=0, atol=1e-7
    )
    with pytest.raises(RuntimeError):
        biplom_solver(a, max_steps=1)
    with pytest.raises(RuntimeError):
        bicm_solver(a, max_outer_iter=1)


@pytest.mark.parametrize("validator,order", VALIDATORS)
def test_invalid_observations_and_pvalues(validator, order):
    """Invalid entries must not decrease the number of hypotheses."""
    a = np.ones((order, 5))
    with pytest.raises(ValueError):
        validator(a * np.nan, a)
    val = validator(a, a, n_jobs=1, progress=False)
    for bad in [None, np.nan, -1e-16, np.inf, 1.1]:
        data = {0: {1: bad if order == 2 else {2: bad}}}
        with pytest.raises(ValueError):
            val.validate(data)


def test_exact_mass_against_enumeration():
    """Exhaustively sum every realization of a heterogeneous Bernoulli vector."""
    from itertools import product
    from trident.validators.pairs import PoiBin

    for q in [
        np.array([0, 0.1, 0.23, 0.5, 0.9, 1, 0.04]),
        np.array([0.0, 1e-9, 1e-9]),
        np.array([1.0, 1.0, 0.0]),
    ]:
        pmf = np.zeros(len(q) + 1)
        for bits in product([0, 1], repeat=len(q)):
            pmf[sum(bits)] += np.prod(np.where(bits, q, 1 - q))
        dist = PoiBin(q)
        for k in range(len(pmf)):
            assert dist.pmf(k) == pytest.approx(pmf[k], rel=1e-12, abs=0)
            assert dist.pval(k) == pytest.approx(pmf[k:].sum(), rel=1e-12, abs=0)


@pytest.mark.parametrize("validator,order", VALIDATORS)
def test_full_family_corrections(validator, order):
    """Zero counts contribute to the denominator for both correction rules."""
    a = np.zeros((order + 2, 4))
    a[:order] = 1
    val = validator(a, np.full_like(a, 0.5), n_jobs=1, progress=False)
    pvals = val.compute_pvals("poibin")
    from math import comb

    assert val.validate(pvals, method="bonferroni")[1] == 0.05 / comb(len(a), order)
    p = np.array([0.006, 0.019, 0.025, 0.8, 1.0])
    assert validator._threshold(p, 0.05, "fdr") == 0.025
