# syev: symmetric and Hermitian eigensolver drivers {#algo_syev}

> **Status:** current · checked 2026-11-01.

`syev` computes \f$A = Z \Lambda Z^H\f$ for batches of dense Hermitian matrices, by tridiagonal
reduction, a real tridiagonal solver and a back-transform, or directly by cyclic Jacobi.
Timings: @ref perf_syev.

## syev: the factorization chain

\f[
A = Q\,T\,Q^H, \qquad T = S\,T'\,S^H, \qquad T' = W \Lambda W^T
\quad\Longrightarrow\quad Z = Q\,S\,W
\f]

\f$Q\f$ comes from the reduction (@ref algo_sytrd) and \f$W\f$ from the tridiagonal solver
(@ref algo_steqr, @ref algo_stedc). \f$S = \operatorname{diag}(\sigma_i)\f$ makes the tridiagonal real:
\f$\sigma_0 = 1\f$, \f$\sigma_{i+1} = \sigma_i e_i/|e_i|\f$. Every factor is unitary, so the result is as
backward stable as the tridiagonal solver [1].

## syev: route selection

| Choice | Pipeline | \f$n\f$ |
| --- | --- | --- |
| `cta` | `sytrd_cta` → `steqr` → `ormqx_cta` | \f$\le 32\f$, not ROCm |
| `cta_fused` | the same stages in one kernel | \f$\le 32\f$, not ROCm |
| `jacobi` | cyclic two-sided Jacobi, one kernel | \f$\le 32\f$ |
| `blocked` | `sytrd_blocked` → `stedc` → `ormqr_blocked` | any |
| `two_stage` | `sy2sb` → `sb2st` → `stedc` → two back-transforms | any |
| `vendor` | the vendor library | any |

Native routes need a GPU and a homogeneous batch. The rules and the race pick among the admitted
routes (@ref design_rules_and_race).

## syev: the blocked and two-stage pipelines

Both reduce in Lower storage; Upper input is mirrored first. With eigenvalues only, `stebz`
bisection (@ref algo_stebz_stein) replaces `stedc`, whose merge needs eigenvectors. `two_stage` goes
through a band of width 32: \f$A = Q_1 B Q_1^H\f$, \f$B = Q_2 T Q_2^H\f$, \f$Z = Q_1(Q_2(SW))\f$.

## syev: the CTA tridiagonal pipelines

One sub-group partition of 4, 8, 16 or 32 lanes owns one matrix, in Upper storage (`cta` mirrors
Lower input, @ref design_known_defects). `cta` runs separate launches. `cta_fused` forms \f$Q\f$ in
place and lets the QL/QR sweeps accumulate onto it, as `DSYEV` does; for complex input the sweeps
accumulate a real \f$W\f$ and the reflectors are applied afterwards.

## syev: cyclic two-sided Jacobi

Rotations \f$A \leftarrow U^H A U\f$, \f$Z \leftarrow Z U\f$ run until \f$A\f$ is diagonal. For a pair
\f$p < q\f$, with \f$\delta = \bar a_{pq}/|a_{pq}|\f$:

\f[
\zeta = \frac{a_{qq} - a_{pp}}{2|a_{pq}|}, \quad
t = \frac{\operatorname{sign}\zeta}{|\zeta| + \sqrt{1 + \zeta^2}}, \quad
c = \frac{1}{\sqrt{1 + t^2}}, \quad s = t c, \quad
U_{pq} = \begin{bmatrix} c & s \\ -\delta s & \delta c \end{bmatrix}.
\f]

The pair rotates only if \f$|a_{pq}| > n\varepsilon\sqrt{|a_{pp}|\,|a_{qq}|}\f$. This relative test keeps
small eigenvalues of a positive definite matrix accurate [2]. Each round rotates \f$n/2\f$ disjoint
pairs, and a sweep meets every pair once [3]. An item that still rotates after 30 sweeps reports
`info = 1`. Convergence of this ordering is assumed, not proved.

## syev_align: the clusterwise Procrustes rotation

Eigenvalues closer than the caller's tolerance form a cluster \f$\mathcal{C}\f$. In each, the
eigenvectors are rotated as close as possible to a reference basis (@ref design_syev_align):

\f[
M = V_{\mathrm{old}}^H V,\quad M_{\mathcal{C}\mathcal{C}} = X \Sigma Y^H, \quad
V_{\mathcal{C}} \leftarrow V_{\mathcal{C}}\, Y X^H .
\f]

The small SVD is one-sided Jacobi (@ref algo_gesvd).

## syev: references

1. G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed., 2013, ch. 8.
2. J. Demmel, K. Veselić, "Jacobi's method is more accurate than QR", 1992. https://doi.org/10.1137/0613074
3. R. P. Brent, F. T. Luk, parallel Jacobi orderings, 1985. https://doi.org/10.1137/0906007
