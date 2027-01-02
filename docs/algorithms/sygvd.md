# sygvd: generalized symmetric-definite eigenproblem {#algo_sygvd}

> **Status:** current · checked 2026-11-01.

`sygvd` solves \f$A x = \lambda B x\f$ and its two relatives: factor \f$B\f$, reduce to a standard problem with
`sygst`, solve that with `syev`, and map the eigenvectors back. Routes and timings: @ref perf_sygvd.

## sygvd: problem and reduction

`potrf` gives \f$B = F F^H\f$ with \f$F = L\f$ or \f$F = U^H\f$.

| itype | problem | `sygst` forms | eigenvectors | normalization |
|---|---|---|---|---|
| 1 | \f$A x = \lambda B x\f$ | \f$F^{-1} A F^{-H}\f$ | \f$x = F^{-H} y\f$ | \f$X^H B X = I\f$ |
| 2 | \f$A B x = \lambda x\f$ | \f$F^H A F\f$ | \f$x = F^{-H} y\f$ | \f$X^H B X = I\f$ |
| 3 | \f$B A x = \lambda x\f$ | \f$F^H A F\f$ | \f$x = F y\f$ | \f$X^H B^{-1} X = I\f$ |

The error bound grows with the condition number of \f$B\f$, though the error is often much smaller [1].

## sygvd: the compose pipeline

`potrf`, `sygst`, `syev`, then one `trsm` (itypes 1 and 2) or `trmm` (itype 3), each a routed public call.
`sygvd_factored` skips `potrf`. When \f$B\f$ is not positive definite, `info` is \f$n\f$ plus `potrf`'s, as in LAPACK,
and the item continues with the identity as its factor so that no NaN spreads.

## sygst: the unblocked diagonal kernel

A block of order at most 32 is reduced in local memory, one work-item per column, by applying \f$F^{-1}\f$ (or
\f$F^H\f$) to the columns of \f$A\f$ and again to the conjugate-transposed result.

## sygst: the blocked itype-1 recurrence

Per diagonal block, as `dsygst`, with \f$C_{11} = L_{11}^{-1} A_{11} L_{11}^{-H}\f$ from the kernel above:

\f[
P = A_{21} L_{11}^{-H} - \tfrac12 L_{21} C_{11}, \quad
A_{22} \leftarrow A_{22} - P L_{21}^H - L_{21} P^H, \quad
C_{21} = L_{22}^{-1}\big(P - \tfrac12 L_{21} C_{11}\big).
\f]

Splitting the \f$L_{21} C_{11}\f$ term in two halves makes the trailing update one `her2k`. `Upper` runs the
conjugate-transposed schedule.

## sygst: the blocked itype-2/3 recurrence

The leading block is grown from left to right instead. With \f$W = A_{21} L_{11} + \tfrac12 A_{22} L_{21}\f$:
\f$A_{11} \leftarrow A_{11} + W^H L_{21} + L_{21}^H W\f$,
\f$A_{21} \leftarrow L_{22}^H (W + \tfrac12 A_{22} L_{21})\f$, \f$A_{22} \leftarrow L_{22}^H A_{22} L_{22}\f$.

## sygst: block sizes and batching

The block size is 32, 64, 128 or 256 and part of the route name (`blocked:64`). Diagonal blocks above 32 use
the same recurrence with smaller blocks. Matrices of order at most 32 take one kernel launch.

## sygst: the two-sided alternative

`twosided` applies \f$F\f$ from both sides to the full matrix with two whole-matrix `trsm` or `trmm` calls: about
twice the work, in fewer launches.

## sygvd: routes and predicates

All routes need a homogeneous batch.

| op | route | also needs |
|---|---|---|
| sygst | `blocked:nb` | GPU, work-groups of 128, local memory for the diagonal kernel |
| sygst | `twosided` | nothing |
| sygst | `vendor` | NETLIB |
| sygvd | `compose` | no batch mask on NETLIB |
| sygvd | `vendor` | cuSOLVER or NETLIB; a mask only on NETLIB; not `sygvd_factored` |

## sygvd: references

1. P. I. Davies, N. J. Higham, F. Tisseur, 2001. https://doi.org/10.1137/S0895479800373498
2. LAPACK `dsygvd`, `dsygst`, `dsygs2`. https://github.com/Reference-LAPACK/lapack/tree/master/SRC
