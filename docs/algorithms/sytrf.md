# sytrf: symmetric indefinite factorization by Bunch-Kaufman pivoting {#algo_sytrf}

> **Status:** current · checked 2026-11-01.

`sytrf` factors a symmetric, possibly indefinite \f$A = M D M^T\f$ with \f$1\times1\f$ and \f$2\times2\f$ blocks in
\f$D\f$, choosing the same pivots as LAPACK `?sytf2`. `sytrs` solves with the factor; `sysv` does both.
Complex matrices are symmetric: transposes are never conjugated. Timings: @ref perf_sytrf.

## sytrf: problem and the block elimination identity

With pivot block \f$E\f$, the columns \f$C\f$ below it and the rest \f$B\f$, one step stores \f$C E^{-1}\f$ and continues
on \f$B - C E^{-1} C^T\f$. Storage is LAPACK's: `ipiv[k] = p+1 > 0` marks a \f$1\times1\f$ step that swapped rows
\f$k, p\f$, and `ipiv[k] = ipiv[k+1] = -(p+1)` a \f$2\times2\f$ step that swapped \f$k+1, p\f$.

## sytrf: Bunch-Kaufman pivot selection

At step \f$k\f$, \f$\omega_1 = |a_{rk}|\f$ is the largest entry below the diagonal in column \f$k\f$,
\f$\omega_r\f$ the largest off-diagonal entry in row \f$r\f$, and \f$\alpha = (1+\sqrt{17})/8\f$ [1]:

| Test, in order | Pivot | Interchange |
| --- | --- | --- |
| the column is zero, or \f$a_{kk}\f$ is NaN | none; a zero column sets `info` | none |
| \f$\lvert a_{kk}\rvert \ge \alpha\,\omega_1\f$, or \f$\lvert a_{kk}\rvert\,\omega_r \ge \alpha\,\omega_1^2\f$ | \f$a_{kk}\f$ | none |
| \f$\lvert a_{rr}\rvert \ge \alpha\,\omega_r\f$ | \f$a_{rr}\f$ | \f$k \leftrightarrow r\f$ |
| otherwise | \f$2\times2\f$ of rows \f$k, r\f$ | \f$k+1 \leftrightarrow r\f$ |

## sytrf: the 1x1 and 2x2 elimination steps

A \f$1\times1\f$ step is \f$B \leftarrow B - c\,c^T/a_{kk}\f$. A \f$2\times2\f$ step forms \f$C E^{-1}\f$ scaled by the
off-diagonal \f$e\f$, as `dsytf2`, so nothing overflows (`src/ops/sytrf/sytrf_device.hh`).

## sytrf: stability

Element growth is at most \f$2.57^{n-1}\f$ [1], and the method is normwise backward stable although
\f$L\f$ is not bounded [2].

## sytrf: upper storage by index reversal

Reversing the index order turns the upper triangle into a lower one, so `Uplo::Upper` runs the same code
through a reversed index map. `ipiv` and `info` hold real indices.

## sytrf: the blocked panel and uniform-rank update

As `?lasyf`, a panel of 31 columns accumulates \f$W = LD\f$ and the trailing matrix is updated once:
\f$B \leftarrow B - L_{21} W_{21}^T\f$. Panels may end one column apart, depending on the last pivot, but the batch
shares one `gemm`: \f$W\f$ always has 32 columns and unused ones are zero. The diagonal blocks (128 wide) are
updated by a native kernel, the rest by the public `gemm`.

## sytrs: the solve in product form

The `wg` route applies the steps one by one, as `dsytrs`.

## sytrs: one permutation and two triangular sweeps

The `cta` and `blocked` routes first move every interchange to the front, as `?syconv`, giving
\f$A = P \tilde L D \tilde L^T P^T\f$, and then solve as `?sytrs2`: permute, `trsm`, \f$D^{-1}\f$, `trsm`, permute
back. `cta` works in local memory; `blocked` uses the routed `trsm`.

## sysv: factor then solve

An item with `info > 0` keeps its \f$B\f$. `cta` fuses both steps in one launch.

## sytrf: routes and kernels

Native routes need a GPU with sub-group size 32 and a homogeneous batch.

| Op | Route | Limit |
| --- | --- | --- |
| sytrf | `cta` | \f$n \le 32\f$ |
| sytrf | `wg`, `blocked` | none |
| sytrf | `vendor` | cuSOLVER (no mask), LAPACKE |
| sytrs | `cta` | \f$n \le 128\f$ and fits local memory |
| sytrs | `wg`, `blocked` | none |
| sytrs | `vendor` | NETLIB only |
| sysv | `cta` | \f$n \le 32\f$ |
| sysv | `compose` | none |

## sytrf: references

1. J. R. Bunch, L. Kaufman, 1977. https://doi.org/10.1090/S0025-5718-1977-0428694-0
2. N. J. Higham, 1997. https://doi.org/10.1137/S0895479895290371
3. LAPACK `dsytf2`, `dlasyf`, `dsytrs`, `dsytrs2`, `dsyconv`. https://github.com/Reference-LAPACK/lapack/tree/master/SRC
