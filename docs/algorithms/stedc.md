# stedc: divide and conquer for symmetric tridiagonals {#algo_stedc}

> **Status:** current · checked 2026-11-01.

`stedc` computes \f$T = V \Lambda V^T\f$ by Cuppen's method [1]: tear \f$T\f$ into two halves plus a rank-one
term, solve the halves, and merge them. Leaves use @ref algo_steqr. Tuning and timings: @ref perf_stedc.

## stedc: tearing T into a rank-one update

With \f$\beta\f$ the off-diagonal entry at the split, subtract \f$|\beta|\f$ from the two diagonal entries beside
it. The halves \f$\hat T_i = Q_i \Lambda_i Q_i^T\f$ are then independent, and

\f[
Q^T T Q = D + \sigma z z^T, \qquad \sigma = 2|\beta|, \qquad \|z\|_2 = 1,
\f]

where \f$D\f$ holds the eigenvalues of both halves and \f$z\f$ comes from the last row of \f$Q_1\f$ and the first
of \f$Q_2\f$.

## stedc: two deflation tests

With \f$\theta = 8\varepsilon\max(|d|, |z|)\f$, as `dlaed2`:

- Two poles closer than \f$\theta\f$ are rotated so that one \f$z_i\f$ becomes zero.
- A pole with \f$|\beta||z_i| \le \theta\f$ is already an eigenvalue.

\f$\theta\f$ assumes \f$\|T\| \approx 1\f$. The host `stedc` does not scale \f$T\f$, as LAPACK does, and deflates too much
when \f$\|T\| \ll 1\f$.

## stedc: the secular equation and interlacing

The new eigenvalues are the roots of

\f[
\frac{1}{\sigma} + \sum_{i=1}^{k} \frac{z_i^2}{d_i - \lambda} = 0, \qquad d_1 < \lambda_1 < d_2 < \dots < d_k < \lambda_k .
\f]

Each root is stored as its distance from the nearest pole, so \f$d_i - \lambda_j\f$ keeps full relative accuracy.

## stedc: the rational root iteration

`device::laed4` (`include/batchlas/device/lapack/laed4.hh`) solves for one root: `dlaed4`'s rational
interpolation, as in rocSOLVER, without the three-pole step. It is safeguarded by Newton steps and
bisection. A root that reaches the step cap sets `info`
([why](../perf/stedc.md#stedc-convergence-reporting-through-info)).

## stedc: recomputing z for orthogonal eigenvectors

The computed roots are the exact eigenvalues of a nearby problem whose \f$\tilde z\f$ is known in closed form
[2]. Forming the vectors \f$(D - \lambda_j I)^{-1}\tilde z\f$ from it keeps them orthogonal to working accuracy
however close the roots are.

## stedc: back-transform by GEMM

\f$V = Q W\f$, one `gemm` per merge over the \f$k\f$ columns that were not deflated. For \f$n \ge 512\f$ the product is
narrowed to the batch's largest \f$k\f$ when that is at most \f$0.75 n\f$.

## stedc: recursive and level drivers

- **Recursive**: solve a leaf or tear, recurse and merge, one chain of launches per node.
- **Level-synchronous**: pad to \f$\ell\,2^L\f$, solve all leaves in one `steqr` call, then merge a whole level
  per launch. Padding sorts last and is cut off at the end.

## stedc: routes and merge kernels

| Condition | Path |
| --- | --- |
| `Backend::NETLIB` | `steqr_legacy` |
| no eigenvectors wanted | full solve into a workspace, because merges need the vectors |
| level driver allowed and \f$L > 0\f$ | level-synchronous |
| otherwise | recursive |

On GPUs the merge kernel is `FusedCta` with sizes from `tuning_params.hh`: several lanes per root, with the
poles in local memory. `Fused` and `Baseline` use one work-item per root.

## stedc: references

1. J. J. M. Cuppen, 1981. https://doi.org/10.1007/BF01396757
2. M. Gu, S. C. Eisenstat, 1995. https://doi.org/10.1137/S0895479892241287
3. R.-C. Li, secular equations, LAWN 89, 1993. https://www.netlib.org/lapack/lawnspdf/lawn89.pdf
4. LAPACK `dstedc`, `dlaed2`, `dlaed3`, `dlaed4`. https://github.com/Reference-LAPACK/lapack/tree/master/SRC
