# sygst and sygvd {#perf_sygvd}

> **Status:** current · sygst measured on sm_89 (float, cfloat; 2026-10-27); sygvd routes untimed

`sygvd` solves the generalized Hermitian-definite eigenproblem LAPACK `?sygvd` / `?hegvd` solves, for a
batch. `sygst` is its reduction step, also public. The consumer is gfn2-xTB's SCC loop: every iteration
solves \f$ H C = S C \varepsilon \f$ (itype 1, `jobz = V`, `uplo = U`) per molecule, for \f$n\f$ of about
240 to 1200, with the overlap \f$S\f$ fixed per geometry.

## The API {#sygvd-api}

- **`sygst(A, B, itype, uplo, ws)`**: the `uplo` triangle of `B` holds `potrf`'s factor. itype 1 gives
  \f$ L^{-1} A L^{-H} \f$ (Lower) or \f$ U^{-H} A U^{-1} \f$ (Upper); itypes 2 and 3 give
  \f$ L^H A L \f$ or \f$ U A U^H \f$. Only the `uplo` triangle of the result is defined; `B` is read-only.
  `hegst` is the same call.
- **`sygvd(A, B, W, itype, jobz, uplo, ws, info)`**: LAPACK's three problem types. itype 1 is
  \f$ A x = \lambda B x \f$, itype 2 is \f$ A B x = \lambda x \f$, and itype 3 is \f$ B A x = \lambda x \f$.
  `A` gets the eigenvectors, normalized \f$ X^H B X = I \f$ (itype 3: \f$ X^H B^{-1} X = I \f$).
  `B` gets its Cholesky factor. `hegvd` is the same call.
- **`sygvd_factored(A, F, W, itype, jobz, uplo, ws, info)`**: the S-fixed case. Factor `B` once with `potrf` and call this every
  iteration. `F` is read and never written.
  (`hegvd(ctx, ...)`).
- **`info`** follows LAPACK. 0 is success. \f$1 \le i \le n\f$ means syev did not converge. \f$n + i\f$ means the leading
  minor of order \f$i\f$ of `B` is not positive definite. For that item `A`, `B` and `W` are then unspecified; the other items are
  unaffected. On `compose` the failed item's `B` triangle is replaced by the identity before `sygst`, because a partial factor would
  flow NaN into `syev`. `sygvd_factored` reports only syev's status.

## Routes {#sygvd-routes}

| op | family | what runs |
|---|---|---|
| sygst | `blocked:nb` (32, 64, 128, 256) | LAPACK's blocked `?sygst`/`?hegst` ([the blocked family](#sygst-the-blocked-family)); GPU |
| sygst | `twosided` | `A.hermitize(uplo)`, then two public `trsm` (itype 1) or two public `trmm` through a workspace product |
| sygst | `vendor` | LAPACKE `?sygst` per item; cuSOLVER 13.2 has no public one |
| sygvd | `compose` | `potrf(B)`, the failed-item identity, `sygst`, `syev`, a `trsm` or `trmm` back-transform, then the info merge |
| sygvd | `vendor` | cuSOLVER or LAPACKE `?sygvd` per item; not `sygvd_factored` |

On a CPU queue `sygst` races `twosided` against LAPACK's `?sygst` for orders 3 to 256 (`sygst_cpu` in `src/select/rules.cc`).

Every child of `blocked`, `twosided` and `compose` is a public op, so `BATCHLAS_SYEV_ROUTE`, `BATCHLAS_TRSM_ROUTE` and the rest apply
inside them. rocSOLVER's batched `?sygvd` is not wired, so ROCm runs `compose`.

## sygst: the blocked family {#sygst-the-blocked-family}

`blocked:nb=<32|64|128|256>` is LAPACK's `dsygst` / `zhegst` (`src/ops/sygst/kernels/sygst_blocked.cc`, `blocked_range`).
It works in place on the `uplo` triangle of `A` and never hermitizes it: every read goes through the
named triangles, so the other triangle, `ld` pads and inter-item gaps keep their bits. Per block of
`nb` columns (\f$k_b\f$ the block's order, \f$m\f$ the trailing order):

- **itype 1** (\f$ L^{-1} A L^{-H} \f$; Upper is the transposed schedule): the diagonal kernel reduces
  \f$ A_{11} \f$ and writes the Hermitian \f$ C_{11} \f$ to workspace `H`; `trsm` (Right,
  \f$ L_{11}^{-H} \f$) on \f$ P = A_{21} \f$; `gemm` \f$ P \mathrel{-}= \tfrac12 L_{21} H \f$;
  `her2k` / `syr2k` on \f$ A_{22} \f$; the same `gemm`; `trsm` (Left, \f$ L_{22} \f$) on the panel.
- **itypes 2 and 3** (\f$ L^H A L \f$): a mirror kernel copies \f$ A_{22} \f$ into `H`; `trmm` writes
  \f$ W = A_{21} L_{11} \f$ out of place (\f$n \times \mathrm{nb}\f$ workspace); `gemm` \f$ W \mathrel{+}= \tfrac12 H L_{21} \f$,
  `her2k`, the `gemm` again; `trmm` writes \f$ A_{21} = L_{22}^H W \f$; the diagonal kernel reduces
  \f$ A_{22} \f$.

LAPACK's `hemm` / `symm` became `gemm` against `H`. A diagonal block wider than 32 recurses at a quarter of its order. `nb` is a
family field because the best block grows with \f$n\f$.

**The diagonal kernel** (`sygst_diag.cc`) gives each column of a \f$k_b \le 32\f$ block one work-item with the column in registers; `F` and a
transpose buffer sit in shared memory, read as 16-byte packs. Up to 128 columns share a work-group.

**Chunking:** potrf's L2 chunk, but never fewer than 4 x CU items per pass (`kBlockedMinChunkCus`, [measured](#sygst-measured)).

`twosided` stays as the second native family: it wins about 20% of the itype 1 cells (small n, or batch 128) and more at itypes 2
and 3.

## sygst: measured {#sygst-measured}

Best native family against `twosided`, RTX 4090, 2026-10-27, twosided / best (`ts`: `twosided` is the best):

| dtype | itype | n 64 b 1024 | n 256 b 1024 | n 480 b 1024 | n 1024 b 128 | n 1024 b 1024 |
|---|---|---:|---:|---:|---:|---:|
| float | 1 | 1.00x ts | 1.29-1.33x b64 | 1.62-1.76x b128 | 1.44-1.68x b256 | 2.27-2.87x b256 |
| float | 2, 3 | 1.00x ts | 1.00x ts | 0.91-1.09x b128 | 1.25-1.42x | 2.03-2.30x |
| cfloat | 1 | 1.44-1.49x b32 | 1.63x b64 | 1.58-1.62x b128 | 1.65-1.78x b256 | - (no fit) |
| cfloat | 2, 3 | 1.17-1.22x b32 | 1.08-1.15x | 1.40-1.52x | 1.74-1.87x b256 | - |

**The chunk floor.** potrf's chunk split float n = 256..480 at batch 1024 into parts of 128-256 items: 22.02 ms at n = 480, against
14.04 in parts of 512 and 13.71 in one pass. One pass loses where items are small (cfloat n = 128, batch 4096: 7.03 against 5.73).
Parts of 512 are never more than 7% behind the better of the two, hence the 4 x CU floor. `BATCHLAS_TUNE_L2_CHUNK_ITEMS` forces the
size.

## sygst: the deliberate breaks {#sygst-the-deliberate-breaks}

- Breaking the diagonal kernel's triangle guard is green for complex<double> only: one element per pack cannot reach it.
- Dropping `conj` in the mirror kernel is red for complex only.
- Offsetting B by A's batch stride is seen only by the forced 100-item passes.

## Workspace {#sygvd-workspace}

All sizes come from `BumpAllocator::measuring()`; `*_buffer_size` makes the same choices as the call.
`compose` holds potrf's per-item status and, for itype 3 with vectors, an `n x n` product per item, plus one scratch region of
`max(potrf, sygst, syev)` bytes the children take in turn.

## To time {#sygvd-to-time}

`compose` against `vendor` at the gfn2 shapes (n = 480, batch 1819; n = 1200, batch 76), pinned with `BATCHLAS_SYGVD_ROUTE`, and
`sygvd_factored` against `sygvd`.

## What the tests pin {#sygvd-tests}

`tests/sygvd_tests.cc` checks `sygst` against its definition for every family, itype and triangle at orders straddling each edge, and
`sygvd` residuals and B-normalization on graded B. 1024 identical items must be bit-identical, a non-positive-definite item must
leave the others bit-identical, and A's other triangle and all of B must keep their bits. On GPU backends potrf is pinned
`native`: cuSOLVER's Upper potrf overwrites the lower triangle, which the tests poison.
