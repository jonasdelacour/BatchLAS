# gtsv, pttrf, pttrs: batched tridiagonal solves {#algo_gtsv}

> **Status:** current · timed on an RTX 4090 2026-12-26 (`fe604eb2`), see @ref gtsv-timing.

`gtsv` solves \f$A X = B\f$ for general tridiagonal \f$A\f$ by Gaussian elimination with partial
pivoting (LAPACK `?gtsv` [1]). `pttrf` factors a Hermitian positive definite tridiagonal as
\f$L D L^H\f$ and `pttrs` solves with the factor (`?pttrf`, `?pttrs` [2, 3]). Each is one recurrence for
every backend, shape and scalar type; only the data layout decides how it reads memory. There is no
kernel selection and no workspace.

## gtsv: elimination with row interchanges

With subdiagonal \f$l\f$, diagonal \f$d\f$ and superdiagonal \f$u\f$, step \f$i\f$ sees two rows, the
current pivot row \f$(\delta, \upsilon, 0)\f$ and row \f$i+1\f$, \f$(l_i, d_{i+1}, u_{i+1})\f$. The one
with the larger leading entry (`cabs1` for complex, a tie keeps the order) becomes row \f$i\f$ of
\f$U\f$ and eliminates the other, so \f$|f| \le 1\f$ (complex: in `cabs1`, up to rounding by
\f$\sqrt 2\f$):

| | Row \f$i\f$ of \f$U\f$ | \f$f\f$ | Next pivot row |
| --- | --- | --- | --- |
| no interchange | \f$(\delta,\ \upsilon,\ 0)\f$ | \f$l_i / \delta\f$ | \f$(d_{i+1} - f\upsilon,\ u_{i+1})\f$ |
| interchange | \f$(l_i,\ d_{i+1},\ u_{i+1})\f$ | \f$\delta / l_i\f$ | \f$(\upsilon - f d_{i+1},\ -f u_{i+1})\f$ |

\f$U\f$ has two superdiagonals and overwrites \f$d\f$, \f$u\f$ and \f$l\f$. The right-hand sides take
the same steps, then \f$x_i = (b_i - u_i x_{i+1} - u^{(2)}_i x_{i+2}) / d_i\f$ runs upwards. `info` is
the first \f$i\f$ with \f$U_{ii} = 0\f$.

Cyclic reduction and its parallel variants expose parallelism inside one system but do not pivot, so
they need diagonal dominance or similar for their accuracy; they are not used here.

## pttrf: the positive definite recurrence

\f$\ell_i = e_i / d_i\f$, \f$d_{i+1} \leftarrow d_{i+1} - |e_i|^2 / d_i\f$, with `info` the first
\f$i\f$ whose \f$d_i\f$ is not positive (NaN included). `pttrs` runs \f$L y = b\f$ down and
\f$L^H x = D^{-1} y\f$ up. The same numbers factor \f$U^H D U\f$ when \f$e\f$ was the superdiagonal;
`uplo` then only moves the conjugate.

## gtsv: tiled streaming

The recurrences are serial in \f$i\f$, so the batch is the parallelism: one lane per item
(`src/kernels/common/batch_tile.hh`). A lane that read one row at a time would wait for global memory
once per row. Each recurrence is therefore written against a window of consecutive rows, whose loads
are all issued before the first is used, and runs on one of two policies:

- **Registers**, when every operand is interleaved (`inc` not 1) and there is one right-hand side.
  Neighbouring lanes already read neighbouring addresses, so each lane loads its own next rows into
  registers: 16 on CUDA for real types, else 8 (4 for 16-byte scalars). No local memory and no barrier.
- **Tile**, otherwise. A lane reading its own packed item would touch one element per cache line, 32
  lines per instruction. Instead a work-group owns 32 items and copies their next rows into a tile of
  local memory together, neighbouring lanes reading neighbouring addresses; each lane then eliminates
  its own item in the tile, and the lanes copy the finished rows back. Row \f$r\f$ of item \f$m\f$ is
  placed in bank \f$(m + 32 r / R) \bmod 32\f$ for \f$R\f$ rows per pass, so neither the copies nor
  the recurrence have two lanes on one bank.

The first right-hand side is eliminated with the matrix. In a tile the others follow through it while
the multipliers are there, which is why no workspace is needed for any \f$n_{\mathrm{rhs}}\f$. With one
right-hand side `gtsv` costs 4 reads and 4 writes per row on the way down, 4 reads and 1 write on the
way up. The way up uses the same windows. In a tile, and in CUDA registers, it starts from
the last one while its rows are still there, so an order that fits one window is read once.

- **Rows per tile pass** is the only size chosen at run time: the largest of 32, 16, 8 whose tiles take
  at most half of the device's local memory, but no more than \f$n\f$ needs. It is a rule, not a table.
- **Copies compute no addresses per cell.** One work-group per compute unit has no other work to hide
  instruction latency, so each lane finds its first cell and its strides once per copy, then only adds.
- **Limit.** One item occupies one lane, so a batch of a few hundred leaves most of a large GPU idle
  however long the systems are. At \f$n = 2048\f$, batch 128, cuSPARSE's cyclic reduction, which does
  not pivot, is 32 to 34 times faster. Small batches of long systems need a method that splits the system
  (partitioning with pivoting inside each part); that is not implemented.

## gtsv: timing {#gtsv-timing}

RTX 4090, one right-hand side, host time, \f$n\f$ from 8 to 2048 and batch from 128 to 65536 (23 shapes),
second of three passes. Ratios are BatchLAS / cuSPARSE, so below 1 is faster.

| Layout | cuSPARSE routine | float: mean, shapes faster | double: mean, shapes faster |
| --- | --- | --- | --- |
| interleaved | `gtsvInterleavedBatch`, LU with pivoting | 0.99, 14 of 23 | 0.89, 20 of 23 |
| packed | `gtsv2StridedBatch`, no pivoting | 2.18, 6 of 23 | 1.39, 11 of 23 |

Means are geometric. The packed kernels were timed at `89af3ec3` and measured within 1% at `fe604eb2`.

- **Interleaved, slowest shapes:** \f$n \le 32\f$ at batch 65536, 1.58 and 1.75 (float), 1.87 and 1.21 (double).
- **Packed** wins at batch 65536 (0.21 to 1.05) and loses on small batches, where cyclic reduction fills the GPU.
- **Window of 16 rows, not 8** (interleaved): 0.91 (float) and 0.95 (double) on average, but up to 1.10 at
  \f$n = 8\f$; `pttrf` with `pttrs` in double is up to 1.28 there.
- **Where packed float time goes** (\f$n = 2048\f$, batch 128): 93% is left with the arithmetic removed, so
  it is the copies through the tile. In double 37% is left.
- **Metal differs** (M5 Max, float, batch 8192): 16-row registers kept for the way up made interleaved data
  1.6 to 3 times slower than 8-row windows reloaded every pass, so only CUDA uses them.
- **Rejected:** a 16-row tile (faster at \f$n = 32\f$, batch 65536, up to 10% slower on longer systems);
  work-groups of 128 or 256 (up to 1.85 times slower).

## gtsv: tests

`tests/gtsv_tests.cc`: every order 1 to 70, 130 and 257; the two policies bit-identical in solutions,
factors and `info`, with a mask; \f$U\f$ against LAPACK's recurrence with every step and with no step
interchanging; `info` at the first, last and pass-boundary rows; batch masks; 2048 identical items
bit-identical.

## gtsv: references

1. LAPACK, `DGTSV`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dgtsv.f
2. LAPACK, `ZPTTRF`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/zpttrf.f
3. LAPACK, `ZPTTRS`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/zpttrs.f
