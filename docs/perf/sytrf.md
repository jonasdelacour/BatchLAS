# LDL^T: sytrf, sytrs, sysv {#perf_sytrf}

> **Status:** current · sytrs and sysv timed on the RTX 4090 (sm_89, float and cfloat), sytrf untimed · CUDA 13.2 · 2026-10-26

Batched symmetric indefinite factorization by Bunch-Kaufman pivoting with LAPACK `?sytrf` semantics,
its solve `?sytrs`, and the composed `?sysv`. Consumers: KKT systems \f$\begin{bmatrix} H & A^T \\ A & 0 \end{bmatrix}\f$ (optimize)
and `dsysv` (gfn2). Complex is symmetric, not Hermitian (`csytrf`).

## sytrf: contract

- **Storage.** Only the `uplo` triangle is read and written; it receives \f$D\f$ and the multipliers of \f$L\f$
  (Lower) or \f$U\f$ (Upper) as LAPACK stores them.
- **Pivots.** LAPACK's `ipiv`, 1-based int64, item \f$b\f$ at
  `pivots[b n + k]` (getrf's layout). `ipiv[k] > 0`: \f$1 \times 1\f$ block, \f$k\f$ and `ipiv[k] - 1`
  interchanged. Lower `ipiv[k] = ipiv[k+1] = -p`: \f$2 \times 2\f$ block at \f$(k, k+1)\f$, rows \f$k+1\f$ and \f$p-1\f$
  interchanged. Upper `ipiv[k-1] = ipiv[k] = -p`: \f$2 \times 2\f$ block at \f$(k-1, k)\f$, rows \f$k-1\f$ and \f$p-1\f$.
- **info.** Per item: 0, or \f$i > 0\f$ when \f$D(i,i)\f$ (1-based) is exactly zero, `?sytf2`'s rule (the first
  column in loop order whose `max(|a_kk|, colmax)` is zero: the zero matrix gives 1 for Lower, \f$n\f$ for
  Upper). The factorization still completes.
- **Pivot metric.** `cabs1 = |re| + |im|`, as `csytf2`.

## sysv and sytrs: contract

- `sytrs` reads \f$A\f$, `uplo` and `ipiv` as `sytrf` left them and overwrites \f$B\f$ with \f$X\f$. No singularity
  check (a singular item gives Inf or NaN). Workspace `sytrs_buffer_size()` bytes, nonzero for
  `blocked` only. A pivot list `sytrf` cannot have written (an entry 0 or outside \f$[-n, n]\f$, a \f$2 \times 2\f$
  entry without its partner) gives that item an all-NaN \f$X\f$.
- `sysv` is `sytrf` then `sytrs`. An item with `info > 0` keeps its \f$B\f$ (LAPACK `?sysv`).

## Selection

| op | family | what it is | limits |
|---|---|---|---|
| `sytrf` | `cta` | one sub-group per matrix, in local memory | `n <= 32` |
| `sytrf` | `wg` | one work-group per matrix, unblocked `?sytf2` in global memory | |
| `sytrf` | `blocked` | `?lasyf` panels of 31 + the public `gemm` | |
| `sytrf` | `vendor` | `cusolverDn<t>sytrf` per item, LAPACKE `?sytrf` | no rocSOLVER |
| `sytrs` | `cta` | [converted solve](#sytrs-the-converted-solve) in local memory, a sub-group per rhs | `n <= 128`, fits local memory |
| `sytrs` | `blocked` | converted factor in workspace, two public `trsm` | |
| `sytrs` | `wg` | one work-group per rhs, `?sytrs` step by step | |
| `sytrs` | `vendor` | LAPACKE `?sytrs` per item | NETLIB |
| `sysv` | `cta` | both in one launch | `n <= 32` |
| `sysv` | `compose` | `sytrf`, then `sytrs` | |

## sytrf: the reversal map

The kernels implement `?sytf2` and `?sytrs` once, in lower form (`include/batchlas/device/lapack/sytrf.hh`). Upper runs the
same code on the index-reversed matrix, logical \f$i\f$ = physical \f$n - 1 - i\f$: `?sytf2`'s upper loop becomes its
lower loop step for step, the factor lands in the upper triangle and `ipiv` is written at the physical
index. The one asymmetry is `I?AMAX`'s tie-break: Upper takes the largest logical index on a tie. The argmax reductions run in
fixed order, deterministic and uniform across lanes (NaN magnitude folded to +inf).

## sytrf: the blocked route

LAPACK `?sytrf`'s structure in lower form. Per panel (`sytrf_kernels.cc`):

1. **Step kernel** (one work-group per matrix, `ldl_panel`): the previous panel's `ldl_undo`
   (`?lasyf`'s closing loop), then the panel, each column formed in \f$W\f$ and pivoted as in `?sytf2`.
2. **Trailing kernel**: the lower triangle of each 128-wide diagonal block.
3. **Public `gemm`** (\f$\alpha = -1, \beta = 1\f$, complex not conjugated) for the rest.

**Uniform panels.** A batch shares one set of gemm sub-views, but a Bunch-Kaufman panel ends per
item. Every panel is the range \f$[k_0, k_0 + 31)\f$ and attempts its last column, so an item ends at \f$k_0 + 31\f$
or \f$k_0 + 32\f$ (a \f$2 \times 2\f$ block); \f$W\f$ has 32 columns, uncomputed ones zero, and the gemm's \f$k\f$ is 32. An item
that ended late starts the next panel one column late. Pivots equal `?sytf2`'s in exact arithmetic, so ipiv matches `wg` and
cuSOLVER on data without near ties. `kSytrfBlockedNb` = 31, untimed; the batch is chunked by getrf's L2 rule.

## sytrf: termination

Every device loop is bounded by \f$n\f$. The one way to hang is a barrier some lanes skip: per-lane pivot decisions split a
work-group when lanes read different bits (a NaN compare, or aliased items). The decisions are lane 0's, broadcast
(`Group::bcast`), so the barrier count is uniform whatever the data.

**Known gap:** `NonFiniteAndAliasedItemsTerminate` provokes no lane divergence on the 4090, so removing the broadcast leaves it
green.

## sytrs: the converted solve {#sytrs-the-converted-solve}

`wg` is LAPACK `?sytrs` (interchanges one pivot at a time between eliminations). `cta` and `blocked`
are `?sytrs2` (`include/batchlas/device/lapack/sytrs.hh`): the factor is first **converted** (`?syconv`: each interchange
applied to the rows of the earlier columns of \f$L\f$, \f$2 \times 2\f$ off-diagonals moved out of \f$L\f$), giving
\f$A = P L D L^T P^T\f$ with one permutation \f$P\f$. The solve is gather \f$y = P^T b\f$, \f$L w = y\f$,
\f$w := D^{-1} w\f$, \f$L^T z = w\f$, scatter \f$x = P z\f$, in logical lower form
([reversal map](#sytrf-the-reversal-map)). The pivot list is validated once per item first.

- **`cta`**: one work-group per item; the lower triangle is staged and converted in local memory. Each sub-group owns
  right-hand sides; lane \f$i\f$ holds rows \f$i, i + 32, \dots\f$ in registers (at most 4, so \f$n \le 128\f$); both sweeps are broadcast + axpy
  (no barrier); \f$D^{-1}\f$ reads a \f$2 \times 2\f$ partner across the lane-31 / lane-0 seam.
- **`blocked`**: a prep kernel writes the converted factor and the gathered \f$B\f$ to workspace; then `trsm`, a \f$D^{-1}\f$ kernel, `trsm`
  with `Trans` (not conjugated), and the scatter.
- **sysv `cta`**: sub-group 0 factors, then one sub-group per right-hand side (at most 8) runs `cta`'s solve.

## sytrs: measured {#sytrs-measured}

RTX 4090, 2026-10-26, median ms:

| dtype | n | nrhs | batch | `wg` | `cta` | `blocked` |
|---|---|---|---|---|---|---|
| float | 8 | 16 | 8192 | 0.297 | **0.065** | 0.067 |
| float | 32 | 64 | 8192 | 4.35 | **0.486** | 1.01 |
| float | 64 | 1 | 8192 | **0.243** | 0.602 | 0.726 |
| float | 128 | 1 | 8192 | **0.869** | 10.2 | 3.20 |
| float | 128 | 64 | 8192 | 44.2 | 19.8 | **7.09** |
| cfloat | 64 | 64 | 8192 | 19.8 | **3.16** | 6.91 |
| cfloat | 512 | 16 | 1024 | 25.0 | - | **12.7** |

- `cta` wins \f$n \le 64\f$ at \f$\mathrm{nrhs} \ge 4\f$ and \f$\mathrm{nrhs} = 1\f$ up to \f$n = 32\f$; at \f$n = 128\f$ its staged factor fills an SM.
- `blocked` wins from \f$n = 128\f$ at \f$\mathrm{nrhs} \ge 4\f$, and at every \f$n\f$ for \f$\mathrm{nrhs} \ge 16\f$, \f$\mathrm{batch} \ge 1024\f$.
- `wg` stays for \f$\mathrm{nrhs} = 1\f$ from \f$n = 64\f$ and \f$\mathrm{nrhs} \le 4\f$ from \f$n = 256\f$.

## sytrf: vendor

cuSOLVER 13.2 has no batched sytrf or sytrs. The vendor family is a per-item loop on one stream with one shared work buffer.
`cusolverDnXsytrs` is not wired, so CUDA has no sytrs vendor family.

## sytrf: tests

`tests/sytrf_tests.cc` pins every route with padded `ld` and stride, poisoned pads and orders straddling 31 | 32, 32 | 33, 62 | 63,
128 | 129 and 256 | 257. The pivot threshold \f$\alpha = (1 + \sqrt{17}) / 8\f$ is guarded only by `WgPivotsMatchVendor` and
`BlockedMatchesWgAndVendor`, which check ipiv against cuSOLVER: a residual cannot see it.
