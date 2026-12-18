# TRIDENT API quick reference

This page lists the public API that most users interact with.

## Solvers

### BiCM

```python
from trident import bicm_solver, probability_matrix_from_bicm

res = bicm_solver(A)
P   = probability_matrix_from_bicm(res)
```

Returned dictionary keys (common):

- `x`, `y`: fitted exponential parameters
- `P`: probability matrix (if `return_probability_matrix=True`)
- `k_obs`, `h_obs`: observed degrees in the two layers
- `k_exp`, `h_exp`: expected degrees

### BiPLOM

```python
from trident import biplom_solver, probability_matrix_from_biplom

res = biplom_solver(A)
P   = probability_matrix_from_biplom(res)
```

BiPLOM returns `residuals` (maximum absolute errors for `k`, `h`, and
`overlap`), `V_mf`, `V_obs`, `solver_steps` and `converged`. The default
`tol=1e-8` applies to all three constraints. The default method is
`newton`. The `quasinewton` option starts with L-BFGS and uses Newton
refinement within the same `max_steps` budget. An unfinished fit raises
`RuntimeError`. BiCM checks relative degree errors and returns
`relative_residuals`. For both models, retain the entire result dictionary
for reconstruction because `fixed` records deterministic dyads.

## Validators

### Pairs (two-star, V-motifs)

```python
from trident import TwoStarValidator

val = TwoStarValidator(A, P, n_jobs=1)
pvals = val.compute_pvals(method="normal")
df, thr = val.validate(pvals, alpha=0.05, method="fdr")
```

### Triplets (three-star)

```python
from trident import TripletValidator

val = TripletValidator(A, P, n_jobs=1)
pvals = val.compute_pvals(method="normal")
df, thr = val.validate(pvals, alpha=0.05, method="fdr")
```

## Methods for p-values

All methods target the inclusive upper tail, the probability of a motif count
greater than or equal to the observed count.

Both validators accept:

- `"poisson"`: Poisson approximation
- `"normal"`: Gaussian approximation with continuity correction
- `"rna"`: refined normal approximation (skewness correction)
- `"poibin"`: Poisson-binomial via direct convolution

`compute_pvals(method, engine="auto")`: with the default `engine="auto"`, the methods
`"poisson"`, `"normal"` and `"rna"` are computed for all pairs or triplets at once
(`engine="vectorized"`); `"poibin"`, or `engine="loop"`, evaluates one tuple at a time
with `n_jobs` workers. The two engines give the same p-values up to floating-point rounding.
