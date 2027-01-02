# stebz, stein: bisection and inverse iteration on symmetric tridiagonals {#algo_stebz_stein}

> **Status:** current · checked 2026-11-01.

`stebz` finds selected eigenvalues of symmetric tridiagonal matrices by bisection. `stein` turns them into
eigenvectors by inverse iteration. Together they cost \f$O(nk)\f$ per step for \f$k\f$ eigenpairs. Timings:
[syevx Tier 1: stebz and stein](../perf/syevx.md#syevx-tier-1-stebz-and-stein).

## stebz: the Sturm count

With diagonal \f$d\f$ and off-diagonal \f$e\f$:

\f[
q_1 = d_1 - x, \qquad q_i = d_i - x - e_{i-1}^2 / q_{i-1}, \qquad
\nu(x) = \#\{ i : q_i \le 0 \} = \#\{ j : \lambda_j \le x \}.
\f]

A pivot smaller than \f$\pi_{\min}\f$ is replaced by \f$-\pi_{\min}\f$, as `dlaebz` does, so nothing divides by
zero. The computed count never decreases with \f$x\f$, which bisection needs [1].

## stebz: start interval and tolerance

The search starts from the Gershgorin interval, slightly widened. It stops at width `abstol`, or
\f$\varepsilon \max(|g_l|, |g_u|, 1)\f$ when `abstol` is not positive.

## stebz: bisection

For each wanted index \f$j\f$ the interval is halved while \f$\nu(a) \le j < \nu(b)\f$. A value range
\f$(v_l, v_u]\f$ becomes the index range \f$[\nu(v_l), \nu(v_u) - 1]\f$. The result is within half the stopping
width of the eigenvalue, up to \f$O(\varepsilon\|T\|)\f$. Reaching 128 steps is not reported. One work-group
per item; each work-item bisects its own share of the indices.

## stein: inverse iteration

Per eigenvalue \f$w_j\f$: start from a seeded random vector, factor \f$T - \mu_j I\f$ by LU with partial
pivoting, solve, normalise, three times (`max_iterations`), with no convergence test. Eigenvalues that
coincide to rounding get slightly shifted \f$\mu_j\f$, so they give different vectors.

## stein: reorthogonalisation within clusters

Vectors of close eigenvalues do not come out orthogonal. Neighbours closer than
\f$10^{-3}\|T\|_\infty\f$ (`ortho_threshold`) form a cluster, and modified Gram-Schmidt runs inside it. This
needs ascending eigenvalues and costs \f$O(n k_c^2)\f$ for a cluster of \f$k_c\f$ vectors.

## stebz: differences from LAPACK

- The matrix is not split into unreduced blocks.
- The stopping width has no term relative to each eigenvalue.
- `stein` orthogonalises once, after the last step, and reports no failures.

## stebz: where the library calls it

- @ref algo_syevx route `DirectSubset`: `stebz`, then `stein` when vectors are wanted.
- @ref algo_syev routes `blocked` and `two_stage`: `stebz` when only eigenvalues are wanted.

## tridiagonal_solver: explicit shifted QR

A public low-level API that no route uses: QR steps with the Wilkinson shift, one work-group per item. It
throws `convergence_error` after 30 steps on one eigenvalue. Prefer @ref algo_steqr.

## stebz_stein: references

1. J. W. Demmel, I. Dhillon, H. Ren, correctness of bisection, 1995. https://www2.eecs.berkeley.edu/Pubs/TechRpts/1994/5599.html
2. I. C. F. Ipsen, inverse iteration, 1997. https://doi.org/10.1137/S0036144596300773
3. LAPACK `dstebz`, `dlaebz`, `dstein`. https://github.com/Reference-LAPACK/lapack/tree/master/SRC
