# syevx: partial eigensolvers by Rayleigh-Ritz projection {#algo_syevx}

> **Status:** current · checked 2026-11-01.

`syevx` returns \f$k\f$ eigenpairs of batched Hermitian matrices. Its iterative routes (LOBPCG and
Chebyshev-filtered subspace iteration) extract them from a small orthonormal trial space.
Dispatch and traps: @ref design_syevx. Timings: @ref perf_syevx.

## syevx: problem and routes

| Route | Method | Auto picks it when |
|---|---|---|
| `Direct` | full `syev`, then copy the wanted columns | \f$n \le 64\f$, eigenvalues only, complex, or below the next gate |
| `DirectSubset` | `sy2sb`, `sb2st` (@ref algo_sytrd), `stebz`, `stein` (@ref algo_stebz_stein), back-transforms on \f$k\f$ columns | dense real with vectors, \f$n \ge 1024\f$, \f$n \cdot \mathrm{batch} \ge 2^{17}\f$ |
| `LOBPCG` | below | CSR input or explicit request |
| `Filtered` | below | explicit request only |

The iterative routes reach only an end of the spectrum: asking them for an inner range throws.

## syevx: Rayleigh-Ritz on an orthonormal trial space

For \f$S^H S = I\f$, solve \f$G = S^H A S = Z \Theta Z^H\f$ and take \f$X = S Z\f$ [1]. Some eigenvalue
lies within \f$\|A x_j - \theta_j x_j\|\f$ of \f$\theta_j\f$, so the residual certifies the pair.
Both routes carry \f$g = \max(2, \lfloor k/4 \rfloor)\f$ guard columns beyond the \f$k\f$ tested ones.

## syevx: the LOBPCG iteration

LOBPCG [2] uses the trial space \f$\operatorname{span}\{X, P, R\}\f$: Ritz block, previous
directions, residuals. Each iteration (`src/ops/syevx/kernels/syevx_lobpcg.cc`):

1. \f$R = AX - X\Theta\f$, optionally preconditioned by ILU(k) (@ref algo_iluk, smallest pairs only)
   or by the shifted diagonal.
2. Orthonormalise \f$R\f$ against \f$[X\;P]\f$ (@ref algo_ortho), so \f$S = [X\;P\;R]\f$ is orthonormal.
3. One block product \f$AR\f$, then \f$G = S^H(AS)\f$ and its `syev`.
4. \f$X \leftarrow S Z_X\f$ for the columns \f$Z_X\f$ at the wanted end. \f$P \leftarrow S C_P\f$, where
   \f$C_P\f$ is the part of \f$Z_X\f$ outside \f$X\f$, orthonormalised against \f$Z_X\f$ [3]. \f$AX\f$
   and \f$AP\f$ are updated the same way.

A null trial column would add a zero eigenvalue to \f$G\f$; its diagonal entry is moved beyond the
unwanted end. Column \f$j\f$ has converged when
\f$\|r_j\| \le \tau\,(\|A x_j\| + |\theta_j|\,\|x_j\|)\f$ [4]. The best iterate is kept and returned.

## syevx: Chebyshev-filtered subspace iteration

`Filtered` replaces the power step by \f$Y = p_d(A) X\f$, a Chebyshev polynomial that is small on the
unwanted interval \f$[\ell, u]\f$: a Gershgorin bound at one end, the first unwanted Ritz value at the
other. With \f$c = (\ell+u)/2\f$, \f$e = (u-\ell)/2\f$ and \f$\theta_{\mathrm{far}}\f$ the extreme Ritz
value, the scaled recurrence [5] avoids overflow:

\f[
\sigma_1 = \frac{e}{\theta_{\mathrm{far}} - c},\quad Y_1 = \frac{\sigma_1}{e}(A - cI)X,\quad
\sigma_{j+1} = \frac{1}{2/\sigma_1 - \sigma_j},\quad
Y_{j+1} = \frac{2\sigma_{j+1}}{e}(A - cI)Y_j - \sigma_j \sigma_{j+1} Y_{j-1} .
\f]

Then orthonormalise \f$Y\f$ and apply Rayleigh-Ritz. The degree is 10 unless `filter_degree` or
`BATCHLAS_SYEVX_FILTER_DEGREE` says otherwise, capped so that the filter's growth across the wanted
columns stays below \f$\varepsilon^{-1/4}\f$ and CholeskyQR keeps full rank.

## lanczos: full tridiagonalisation by the Lanczos recurrence

> **Deprecated since 2.1, removed in 3.0.** Use `syevx` for part of the spectrum, `syev` for all of it.

`lanczos` runs the three-term recurrence to \f$n\f$ steps, reorthogonalising every second step, and
solves the tridiagonal with `steqr`. It has no breakdown test: \f$A = I\f$ divides by zero.

## ritz_values: per-column Rayleigh quotients

\f$\theta_j = \operatorname{Re}(v_j^H A v_j) / (v_j^H v_j)\f$ for each column. These are Ritz values of
\f$\operatorname{span} V\f$ only when the columns are already Ritz vectors (@ref guide_ritz_values).

## syevx: references

1. Y. Saad, *Numerical Methods for Large Eigenvalue Problems*, 2011. https://doi.org/10.1137/1.9781611970739
2. A. V. Knyazev, LOBPCG, 2001. https://doi.org/10.1137/S1064827500366124
3. U. Hetmaniuk, R. Lehoucq, "Basis selection in LOBPCG", 2006. https://doi.org/10.1016/j.jcp.2006.02.007
4. J. A. Duersch et al., a robust LOBPCG, 2018. https://doi.org/10.1137/17M1129830
5. Y. Zhou, Y. Saad, a Chebyshev-Davidson algorithm, 2007. https://doi.org/10.1137/050630404
