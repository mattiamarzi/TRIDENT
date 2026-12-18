# TRIDENT

**TRIDENT** (TRIplets DEtectioN via staTistical validation) is a Python package
for the statistical validation of pairwise and triadic interactions in binary
bipartite data.

TRIDENT implements a maximum-entropy validation pipeline:

- **BiCM** (Bipartite Configuration Model) for validating pairs,
- **BiPLOM** (Bipartite Partial Local Overlap Model) for validating triplets,
- Poisson-binomial p-values (exact or approximated), with multiple-testing
  correction (Bonferroni or FDR, with FDR as the default) to produce validated
  networks and hypergraphs.

The methodology is described in the companion preprint
*Signatures of higher-order cooperation/coordination in the human brain*.

## Version 0.2.1

Both solvers restore empty and saturated margins and check convergence
before returning a fit. BiPLOM checks the mean-field overlap as well as both
degree sequences. Invalid inputs raise `ValueError` and unsuccessful fits
raise `RuntimeError`. Exact tails use direct convolution. For reproducible
analyses, record the version, solver tolerances, tail method, correction and
test family. See [usage](docs/usage.md) and [model assumptions](docs/math.md).

## Installation

```bash
pip install "trident-validator @ git+https://github.com/mattiamarzi/TRIDENT.git@main"
```

For development:

```bash
git clone https://github.com/mattiamarzi/TRIDENT.git
cd TRIDENT
pip install -e ".[dev]"
pytest -q
```

## Quick start

### Validate pairs (BiCM)

```python
import numpy as np

from trident import bicm_solver, probability_matrix_from_bicm
from trident import TwoStarValidator

A = ...  # binary biadjacency matrix (N x M)

res = bicm_solver(A)
P   = probability_matrix_from_bicm(res)

val = TwoStarValidator(A, P, n_jobs=1)
pvals = val.compute_pvals(method="normal")
df_pairs, thr = val.validate(pvals, alpha=0.05, method="fdr")
```

### Validate triplets (BiPLOM)

```python
from trident import biplom_solver, probability_matrix_from_biplom
from trident import TripletValidator

res = biplom_solver(A)
P   = probability_matrix_from_biplom(res)

val = TripletValidator(A, P, n_jobs=1)
pvals = val.compute_pvals(method="normal")
df_triplets, thr = val.validate(pvals, alpha=0.05, method="fdr")
```

## Performance

For `method="poisson"`, `"normal"` and `"rna"`, `compute_pvals` evaluates all pairs or
triplets at once (`engine="auto"`, the default): the moments of the Poisson-binomial
counts come from matrix products. On a 116 x 2,400 binary matrix (one resting-state fMRI
scan), the p-values of all 253,460 triplets take about 0.5 s on one laptop core (Intel
Core i5-1334U), against about 22 s with `engine="loop"`, which evaluates one triplet at a
time; the validated sets are the same.

## Documentation

Version 0.2.0 aligns the normal and refined-normal approximations with the
documented inclusive upper tail. Their p-values and validated sets can differ
from version 0.1.0; empirical analyses using these approximations should be rerun.
The Poisson and exact Poisson-binomial methods retain their existing behavior.

See the `docs/` folder:

- `docs/api_quick_reference.md`
- `docs/math.md`
- `docs/usage.md`

## Acknowledgements and citations

Software developed by [Mattia Marzi](https://mattiamarzi.github.io/).

TRIDENT builds on and extends maximum-entropy methods for bipartite networks and statistically validated projections.

If you use TRIDENT, please also consider citing the reference BiCM implementation and the following foundational works:

- Reference implementation (BiCM module): https://github.com/mat701/BiCM
- N. Vallarano, M. Bruno, E. Marchese, G. Trapani, F. Saracco, T. Squartini, G. Cimini, M. Zanon, "Fast and scalable likelihood maximization for Exponential Random Graph Models with local constraints", Scientific Reports (2021).
- F. Saracco, R. Di Clemente, A. Gabrielli, T. Squartini, "Randomizing bipartite networks: the case of the World Trade Web", Scientific Reports 5, 10595 (2015).
- F. Saracco, M. J. Straka, R. Di Clemente, A. Gabrielli, G. Caldarelli, T. Squartini, "Inferring monopartite projections of bipartite networks: an entropy-based approach", New Journal of Physics 19, 053022 (2017).

## License

MIT (see `LICENSE`).
