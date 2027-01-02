# potrf: Cholesky factorization, solve and inverse {#algo_potrf}

> **Status:** current · checked 2026-11-01.

`potrf` factors Hermitian positive definite matrices as \f$A = LL^H\f$ (or \f$U^H U\f$) without pivoting.
`potrs` solves with the factor, `posv` does both, `potri` forms \f$A^{-1}\f$.
Timings: @ref perf_potrf, @ref perf_potrs, @ref perf_potri.

## potrf: the identity and the unblocked recurrence

Take the pivot \f$\lambda = \sqrt{\alpha}\f$, divide the column below it, \f$\ell = a/\lambda\f$, and continue on the
Schur complement \f$A_2 - \ell\ell^H\f$.

- `info` is the first \f$j\f$ (1-based) whose pivot is not greater than zero; NaN counts as a failure. The
  leading minor of order \f$j\f$ is then not positive definite.
- The error is normwise small without pivoting [1, ch. 10].

## potrf: the blocked identity

\f[
L_{11}L_{11}^H = A_{11}, \qquad L_{21} = A_{21}L_{11}^{-H}, \qquad A_{22} \leftarrow A_{22} - L_{21}L_{21}^H .
\f]

Right-looking routes apply this block by block. Left-looking ones subtract all earlier columns from a
block column just before factoring it.

## potrf: routes and predicates

Native routes need a GPU with sub-group size 32 and a homogeneous batch. The rules and the race pick
(@ref design_rules_and_race).

| Route | Schedule | Storage | Limit |
|---|---|---|---|
| `tiny` | unblocked, right-looking | registers, one row per lane | \f$n \le 32\f$ (complex double 16) |
| `cta` | right-looking, blocks of 8 | whole matrix in local memory | what fits |
| `lpanel:8`, `lpanel:16` | left-looking | one panel in local memory | Lower only; `:16` float only |
| `blocked` | right-looking | global memory, `cta` for the diagonal blocks | none |
| `vendor` | library | library | no batch mask |

## potrf: the tiny and CTA kernels

`tiny` runs the recurrence with row \f$r\f$ in lane \f$r\f$. `cta` runs the blocked identity: one sub-group
factors the diagonal block, the rows below are solved independently, and each work-item updates one
register tile of the trailing triangle. Upper input is read as the conjugate transpose.

## potrf: the left-looking panel kernel

`lpanel` keeps only the current \f$n \times b\f$ panel in local memory, so it reaches orders `cta` cannot hold
(`include/batchlas/device/lapack/potrf.hh`).

## potrf: the blocked driver

`cta` factors the diagonal block, the public `trsm` the panel, and the public `gemm` updates the trailing
triangle in column strips. A failed item's diagonal block is replaced by the identity, so later solves
never divide by a bad pivot. `BATCHLAS_POTRF_NB` and `BATCHLAS_POTRF_W` override the sizes.

## potrs: the two triangular solves

\f$LY = B\f$, then \f$L^H X = Y\f$.

- `trsm`: two public `trsm` calls.
- `fused`: both solves in one kernel, for at most 8 right-hand sides that fit local memory.

## posv: factor then solve

| Route | What runs | Limit |
|---|---|---|
| `tiny` | factorization and both solves in registers | \f$n \le 32\f$ (complex double 16), at most 4 right-hand sides |
| `cta` | public `potrf`, fused `potrs` | as `fused` |
| `blocked` | public `potrf`, two `trsm` | none |

When `info > 0`, \f$X\f$ is undefined, as in LAPACK.

## potri: the inverse from trtri and lauum

\f$X = L^{-1}\f$, then \f$A^{-1} = X^H X\f$, as `dpotri`. An exactly zero diagonal entry sets `info` and leaves the
item unchanged. `cta` does it with the whole matrix in local memory. `blocked` inverts all diagonal
blocks in one launch, fills the rest with `trmm`, and multiplies with `trmm`, `gemm` and `herk`.

## potrf: references

1. N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., 2002. https://doi.org/10.1137/1.9780898718027
2. LAPACK `dpotf2`, `dpotrf`, `dpotrs`, `dpotri`, `dlauum`. https://github.com/Reference-LAPACK/lapack/tree/master/SRC
