# gtsv, pttrf, pttrs: batched tridiagonal solves {#algo_gtsv}

> **Status:** current · timed on an RTX 4090 2026-12-26 (`fe604eb2`), see @ref gtsv-timing.

`gtsv` solves \f$A X = B\f$ for general tridiagonal \f$A\f$ by elimination with partial pivoting. `pttrf` factors a
Hermitian positive definite tridiagonal as \f$L D L^H\f$ and `pttrs` solves with the factor. The semantics are
LAPACK's. There is no kernel selection and no workspace.

## gtsv: elimination with row interchanges

Each step compares the current pivot row with the next row. The one with the larger leading entry becomes the
row of \f$U\f$ and eliminates the other, so \f$U\f$ has two superdiagonals. The right-hand sides take the same
steps, then back substitution runs upwards. `info` is the first \f$i\f$ with \f$U_{ii} = 0\f$.

Cyclic reduction would be parallel inside one system, but it does not pivot, so it is not used.

## pttrf: the positive definite recurrence

\f$\ell_i = e_i / d_i\f$, \f$d_{i+1} \leftarrow d_{i+1} - |e_i|^2 / d_i\f$. `info` is the first \f$i\f$ whose \f$d_i\f$ is not
positive. The same numbers factor \f$U^H D U\f$ when \f$e\f$ was the superdiagonal.

## gtsv: tiled streaming

The recurrence is serial, so the batch is the parallelism: one lane per item
(`src/kernels/common/batch_tile.hh`). Each lane loads a window of rows before it uses the first, because
waiting for memory once per row is slow. There are two ways to hold the window:

- **Registers**, when every operand is interleaved and there is one right-hand side: 16 rows on CUDA for
  real types, else 8 (4 for 16-byte scalars).
- **Tile**, otherwise. A work-group owns 32 items and copies their next rows into local memory together, so
  packed data is read a cache line at a time. The tile has 32, 16 or 8 rows, the most that fit half of the
  local memory.

One item occupies one lane, so a batch of a few hundred leaves most of a large GPU idle. For few, very long
systems cuSPARSE's cyclic reduction, which does not pivot, is over 30 times faster.

## gtsv: timing {#gtsv-timing}

RTX 4090, one right-hand side, \f$n\f$ from 8 to 2048, batch from 128 to 65536 (23 shapes). Ratios are
BatchLAS / cuSPARSE, geometric means, so below 1 is faster.

| Layout | cuSPARSE routine | float | double |
| --- | --- | --- | --- |
| interleaved | `gtsvInterleavedBatch`, with pivoting | 0.99, faster on 14 of 23 | 0.89, 20 of 23 |
| packed | `gtsv2StridedBatch`, no pivoting | 2.18, 6 of 23 | 1.39, 11 of 23 |

- Packed data wins at batch 65536 (0.21 to 1.05) and loses on small batches.
- Almost all the time in packed float goes to the copies through the tile.
- 16-row register windows are 5 to 9% faster than 8 on CUDA, and 1.6 to 3 times slower on Metal.
- Larger tiles and work-groups of 128 or 256 were slower.

## gtsv: tests

`tests/gtsv_tests.cc` covers orders 1 to 70, 130 and 257, both window kinds bit-identical, LAPACK's interchanges,
`info` and batch masks.
