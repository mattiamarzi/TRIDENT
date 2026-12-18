# Mathematical notes

TRIDENT implements statistically validated projections of bipartite data.
The core objects are:

- a binary biadjacency matrix $B = (b_{i\alpha})$ with $b_{i\alpha} \in \{0,1\}$,
- pair co-occurrences
  $V_{ij} = \sum_{\alpha} b_{i\alpha} b_{j\alpha}$,
- triplet co-occurrences
  $V_{ijk} = \sum_{\alpha} b_{i\alpha} b_{j\alpha} b_{k\alpha}$.

Statistical validation is performed by comparing $V_{ij}$ and $V_{ijk}$ to their
distribution under maximum-entropy null models.

## BiCM link probabilities

The Bipartite Configuration Model (BiCM) constrains, in expectation, the degrees of both layers:

$$
    \mathbb{E}[k_i] = k_i^*, \qquad k_i = \sum_{\alpha} b_{i\alpha}, \\
    \mathbb{E}[h_\alpha] = h_\alpha^*, \qquad h_\alpha = \sum_i b_{i\alpha}.
$$

The model factorizes over edges and yields

$$
    p_{i\alpha} \equiv \mathbb{P}(b_{i\alpha}=1)
    = \frac{x_i y_\alpha}{1 + x_i y_\alpha}.
$$

The parameters $x_i$ and $y_\alpha$ are fitted by matching the constraints.

## BiPLOM link probabilities

The Bipartite Partial Local Overlap Model (BiPLOM) augments the BiCM constraints by
controlling, for each node $i$ in the bottom layer, its aggregate tendency to
co-activate with the rest of the layer.

For a random graph let $h_\alpha = \sum_j b_{j\alpha}$ and
$\tilde V_i=\sum_\alpha b_{i\alpha} h_\alpha$. BiPLOM-IV holds the column
degree covariate at its observed value when fitting the overlap constraint.

$$
    \sum_\alpha p_{i\alpha} h_\alpha^* =
    \sum_\alpha b_{i\alpha}^* h_\alpha^* = \tilde V_i^*.
$$

For independent Bernoulli edges with fitted column sums $h_\alpha^*$,
the diagonal term obeys $b_{i\alpha}^2=b_{i\alpha}$. Consequently,

$$
    \mathbb E[\tilde V_i]
    = \sum_\alpha p_{i\alpha} h_\alpha^*
      + \sum_\alpha p_{i\alpha}(1-p_{i\alpha})
    = \tilde V_i^* + \mathrm{Var}(k_i).
$$

On the free block the probabilities are

$$
    p_{i\alpha}=\mathrm{logistic}(-\theta_{x,i}-\theta_{y,\alpha}
                                  -\theta_{v,i} h_\alpha^*).
$$

The convention with a positive coefficient uses $\delta_i=-\theta_{v,i}$.
Empty and saturated margins fix all incident entries. Both solvers remove
these recursively, then restore their exact values. Original column degrees
remain the overlap covariates throughout the fit.

## Poisson-binomial distributions for motifs

### Pairs

Under independent-link models, each summand $b_{i\alpha} b_{j\alpha}$ is a Bernoulli variable with success probability

$$
    q_\alpha^{(ij)} = p_{i\alpha} p_{j\alpha}.
$$

Therefore $V_{ij}$ is Poisson-binomial:

$$
    V_{ij} = \sum_{\alpha=1}^M X_\alpha, \qquad X_\alpha \sim \mathrm{Bernoulli}\left(q_\alpha^{(ij)}\right),
$$

and TRIDENT evaluates the right-tail p-value $\mathbb{P}(V_{ij} \ge V_{ij}^*)$.

### Triplets

Similarly,

$$
    q_\alpha^{(ijk)} = p_{i\alpha} p_{j\alpha} p_{k\alpha},
$$

and $V_{ijk}$ is Poisson-binomial with heterogeneous probabilities $q_\alpha^{(ijk)}$.

## Approximations

When an exact Poisson-binomial evaluation is unnecessary or too expensive, TRIDENT implements common approximations:

- **Poisson**: $V \approx \mathrm{Poisson}(\mu)$ with $\mu = \sum_\alpha q_\alpha$.
- **Normal (CLT)**: $V \approx \mathcal{N}(\mu, \sigma^2)$ with
  $\sigma^2 = \sum_\alpha q_\alpha (1 - q_\alpha)$, using continuity correction
  for the inclusive upper tail $\mathbb{P}(V \ge V^*)$.
- **Refined normal**: a skewness-corrected Gaussian approximation.

For the exact Poisson-binomial probability mass function, TRIDENT multiplies
Bernoulli probability polynomials by direct convolution and sums the right
tail. Equal probabilities admit a binomial survival function. Values below
floating-point range can still underflow.

The normal and refined-normal approximations include the probability mass at
the observed integer count in their upper-tail boundary. A zero observed count
has p-value 1. For a deterministic count with mean $\mu$, the p-value is 1 when
$V^* \le \mu$ and 0 otherwise.

## Multiple-testing correction

Both pairwise and triadic validation in TRIDENT involve a large number of simultaneous hypothesis tests:
$\binom{N}{2}$ tests for pairs and $\binom{N}{3}$ tests for triplets. To control false positives, raw p-values
must therefore be corrected for multiple comparisons.

TRIDENT implements the following correction procedures:

- **Bonferroni** uses $\alpha/m$ and controls the family-wise error rate
  for valid p-values under arbitrary dependence.
- **Benjamini-Hochberg** uses the largest ordered p-value satisfying
  $p_{(i)} \leq i\alpha/m$. Its usual FDR guarantee requires valid p-values
  and independence or appropriate positive dependence. Shared nodes,
  fitted null parameters and approximate tails warrant calibration checks.

Corrections are applied independently for pairs and triplets, as they correspond to different null hypotheses
(BiCM and BiPLOM, respectively) and involve different numbers of statistical tests.

## Related references

The BiCM and the statistical validation of bipartite projections are described in:

- F. Saracco, R. Di Clemente, A. Gabrielli, T. Squartini, "Randomizing bipartite networks: the case of the World Trade Web", Scientific Reports 5, 10595 (2015).
- F. Saracco, M. J. Straka, R. Di Clemente, A. Gabrielli, G. Caldarelli, T. Squartini, "Inferring monopartite projections of bipartite networks: an entropy-based approach", New Journal of Physics 19, 053022 (2017).

Efficient likelihood maximization strategies for ERGMs with local constraints are discussed in:

- N. Vallarano, M. Bruno, E. Marchese, G. Trapani, F. Saracco, T. Squartini, G. Cimini, M. Zanon, "Fast and scalable likelihood maximization for Exponential Random Graph Models with local constraints", Scientific Reports (2021).
