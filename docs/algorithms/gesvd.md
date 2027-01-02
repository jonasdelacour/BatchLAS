# gesvd: singular value decomposition of batched small matrices {#algo_gesvd}

> **Status:** current · checked 2026-11-01.

`gesvd` computes \f$A = U \Sigma V^H\f$ by Householder reduction to a real bidiagonal \f$B\f$ and an SVD of
\f$B\f$, or by one-sided Jacobi on \f$A\f$. For \f$m < n\f$ the native routes factor \f$A^H\f$.
Design: @ref design_gesvd. Timings: @ref perf_gesvd.

## gesvd: problem and routes

| Route | Method | Limits |
|---|---|---|
| `jacobi` | one-sided Jacobi | at most 64, less when local memory is small; not Hermitian |
| `cta` | small bidiagonalisation, then the bidiagonal solver | \f$\max(m,n) \le 32\f$, not thin, real or Hermitian square |
| `blocked` | blocked `gebrd`, the bidiagonal solver, `ormbr` | any |
| `vendor` | solver library | as the library |

`BATCHLAS_GESVD_BIDIAG` names the bidiagonal solver: `bdsdc` (default), `bdsqr` or `normal`.

## gesvd: Householder bidiagonalisation

Alternating left and right reflectors give \f$A = QBP^H\f$ [1]. The reflector scalar \f$\beta\f$ is real
for complex input too (@ref algo_geqrf), so \f$B\f$ is real and one set of solvers serves all types. The
blocked form is LAPACK's `?labrd`: a panel accumulates \f$X\f$ and \f$Y\f$ and ends with
\f$A_{22} \leftarrow A_{22} - L Y^H - X R\f$, two `gemm`s.

## gesvd: the Golub-Kahan tridiagonal (bdsdc)

`bdsdc` here is `stedc` on the \f$2n \times 2n\f$ tridiagonal with zero diagonal and off-diagonal
\f$(d_1, e_1, \dots, e_{n-1}, d_n)\f$ [2]. Its eigenvalues are \f$\pm\sigma_j\f$ and its eigenvectors
interleave \f$v_j\f$ and \f$\pm u_j\f$. Nothing is squared, so the error in \f$\sigma\f$ is
\f$O(\varepsilon\|B\|)\f$.

1. Fold the signs, because `stedc` needs a non-negative off-diagonal.
2. Solve, keep the \f$n\f$ largest eigenvalues, split each vector into its two halves and normalise them.
3. Rebuild the columns with \f$\sigma_j \le 500\,\varepsilon\,\sigma_{\max}\f$ by Gram-Schmidt.

## gesvd: implicit QR on the bidiagonal (bdsqr)

Golub-Kahan-Reinsch sweeps after `dbdsqr` [3], one work-item per matrix. The deflation test is
absolute, \f$|e_i| \le \max(\varepsilon(|d_i| + |d_{i+1}|), \mathrm{tol}\,\max|B|)\f$, so accuracy is normwise
and not relative for tiny singular values. Limit: \f$\max(32, 6n^2)\f$ iterations.

## gesvd: the normal-equations path

`normal` solves \f$B^TB = V\Sigma^2V^T\f$ and sets \f$u_j = Bv_j/\sigma_j\f$. It is kept for comparison only:
any \f$\sigma_j \lesssim \sqrt\varepsilon\,\sigma_1\f$ has no correct digits, and \f$U\f$ loses orthogonality
(defect 18). Complex input and a thin \f$U\f$ never use it.

## gesvd: back-transformation with ormbr

\f$U = Q\,\operatorname{diag}(U_B, I)\f$ and \f$V^H = V_B^T P^H\f$: one-sub-group kernels for square
\f$n \le 32\f$, compact WY blocks (@ref algo_geqrf) otherwise.

## gesvd: the Hermitian shortcut

From `syev`'s \f$A = W\Lambda W^H\f$: \f$\sigma_j = |\lambda_j|\f$ sorted, \f$u_j = w_j\f$,
\f$v_j = \operatorname{sign}(\lambda_j)\,w_j\f$.

## gesvd: one-sided Jacobi

Rotate column pairs until \f$AJ\f$ has orthogonal columns; their norms are \f$\sigma\f$, the normalised
columns \f$U\f$, and \f$V = J\f$. The rotation is the one of @ref algo_syev applied to the Gram entries
\f$a_{pq} = A_{:,p}^H A_{:,q}\f$.

- A pair rotates only if \f$|a_{pq}| > n\varepsilon\sqrt{a_{pp}a_{qq}}\f$. This relative test keeps small
  singular values accurate when the columns are merely badly scaled [4, 5].
- \f$A\f$ is first scaled by a power of two. Column norms are recomputed every sweep.
- It stops after two sweeps in a row without a rotation, or after 30.
- Columns of \f$U\f$ for negligible \f$\sigma\f$, and the extra ones of a full \f$U\f$, are filled by
  Gram-Schmidt on coordinate axes.

## gesvd: references

1. G. Golub, W. Kahan, 1965. https://doi.org/10.1137/0702016
2. O. Marques, J. Demmel, P. B. Vasconcelos, LAWN 295 and LAPACK `dbdsvdx`, 2018.
3. J. Demmel, W. Kahan, 1990, https://doi.org/10.1137/0911052, and LAPACK `dbdsqr`.
4. J. Demmel, K. Veselić, 1992. https://doi.org/10.1137/0613074
5. Z. Drmač, K. Veselić, 2008. https://doi.org/10.1137/050639193
