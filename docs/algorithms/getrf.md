# getrf: LU with partial pivoting {#algo_getrf}

> **Status:** current · checked 2026-11-01.

`getrf` factors every matrix of a batch as \f$PA = LU\f$. `getrs`, `gesv`, `getri` and `inv` use the
factors to solve \f$AX = B\f$ or form \f$A^{-1}\f$. Timings: @ref perf_lu.

## getrf: the factorization and the pivot list

- `ipiv` is LAPACK's list of row swaps, not a permutation: 1-based, int64 on every route, item \f$b\f$'s
  entry \f$i\f$ at `pivots[b * min(m, n) + i]`.
- `info` is the first \f$k\f$ with \f$u_{kk} = 0\f$ exactly, or 0. The factorization still completes.
- The pivot is the largest \f$|\operatorname{Re} z| + |\operatorname{Im} z|\f$, as in `izamax`; ties go to the
  smallest row and a NaN is never chosen.

## getrf: the elimination step

\f[
p_k = \arg\max_{i \ge k} |a_{ik}|, \quad a_{k,:} \leftrightarrow a_{p_k,:}, \quad
\ell_{ik} = a_{ik} / a_{kk}, \quad a_{ij} \leftarrow a_{ij} - \ell_{ik} a_{kj} .
\f]

`getf2_panel_device` (`src/ops/getrf/getrf_cta_device.hh`) runs it. It multiplies by \f$1/a_{kk}\f$, or
divides when that reciprocal is zero or not finite. The error is bounded by
\f$|\Delta A| \le \gamma |\hat L||\hat U|\f$ [1]; element growth can reach \f$2^{n-1}\f$ but is small in practice.

## getrf: lazy row relabelling in registers

The `tiny` kernel and the register panel keep row \f$i\f$ in work-item \f$i\f$ and never move it. Each
work-item carries a label: the row of \f$PA\f$ its data belongs to. A swap exchanges two labels, and each
row is stored at its label at the end, so full-width swaps are free.

## getrf: the blocked right-looking form

Width \f$\min(32, m, n)\f$. Each step, as `dgetrf` [2]:

1. Factor the panel \f$\left[\begin{smallmatrix} A_{11} \\ A_{21} \end{smallmatrix}\right]\f$, in registers if it
   fits.
2. Apply its swaps to the columns on the right. The finished columns on the left get theirs after the
   loop, since nothing reads them before.
3. \f$U_{12} = L_{11}^{-1} A_{12}\f$ (routed `trsm`), \f$A_{22} \leftarrow A_{22} - L_{21} U_{12}\f$ (routed `gemm`).

## getrf: kernels and routing

Native routes need a GPU with sub-group size 32 and a homogeneous batch. The rules and the race pick
(@ref design_rules_and_race); `BATCHLAS_GETRF_ROUTE` pins one.

| Route | One matrix per | Limit |
| --- | --- | --- |
| `tiny` | 4 to 32 lanes, in registers | square, \f$n \le 32\f$ (complex double 16) |
| `cta` | work-group, or sub-group for \f$m, n \le 32\f$, in local memory | the matrix fits local memory |
| `blocked` | work-group per panel, in global memory | any shape |
| `vendor` | vendor library | square on CUDA; masks only on NETLIB |

## getrs: solving with the factors

\f$X = U^{-1}L^{-1}(PB)\f$; the transposed solve runs the other way and applies the swaps last, in reverse.

- `blocked`: one row gather and two routed `trsm` calls.
- `cta`: one fused kernel for at most 8 right-hand sides that fit local memory. It solves with one
  diagonal block of 16 rows (32 from \f$n = 1024\f$) at a time and updates the rows below in parallel.

## gesv: factor and solve

- `blocked`: the public `getrf`, then `getrs`.
- `tiny` (\f$n \le 32\f$, complex double 16; at most 4 right-hand sides): eliminates on \f$[A \mid B]\f$ with the
  labels above, then substitutes back. A zero \f$u_{ii}\f$ gives \f$x_i = 0\f$ and `info` reports it.

## getri: the inverse from the factors

\f$A^{-1} = U^{-1}L^{-1}P\f$: write \f$P\f$ into the output, then two triangular solves. Unlike `dgetri` it needs
no workspace, but the output must not alias \f$A\f$. `fused` does it in one kernel for matrices that fit
local memory ([timings](../perf/lu.md#getri-fused)); `blocked` uses routed `trsm`.

## inv: composition

`inv` copies \f$A\f$, factors the copy with `getrf` and calls `getri`. Each routes on its own.

## getrf: references

1. N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2002, ch. 9. https://doi.org/10.1137/1.9780898718027
2. LAPACK `dgetf2`, `dgetrf`, `dgetrs`, `dgetri`. https://github.com/Reference-LAPACK/lapack/tree/master/SRC
