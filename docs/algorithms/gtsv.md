# gtsv, pttrf, pttrs: batched tridiagonal solves {#algo_gtsv}

> **Status:** current · kernels rewritten 2026-12-26 after a first RTX 4090 timing; the rewrite is checked on a CPU device and not yet timed.

`gtsv` solves \f$A X = B\f$ for general tridiagonal \f$A\f$ by Gaussian elimination with partial
pivoting (LAPACK `?gtsv` [1]). `pttrf` factors a Hermitian positive definite tridiagonal as
\f$L D L^H\f$ and `pttrs` solves with the factor (`?pttrf`, `?pttrs` [2, 3]). Each is one recurrence for
every backend, shape and scalar type; only the data layout decides how it reads memory. There is no
tuned table and no workspace.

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
  Neighbouring lanes already read neighbouring addresses, so each lane loads its own next 8 rows
  (4 for 16-byte scalars) into registers. No local memory and no barrier.
- **Tile**, otherwise. A lane reading its own packed item would touch one element per cache line, 32
  lines per instruction. Instead a work-group owns 32 items and copies their next rows into a tile of
  local memory together, neighbouring lanes reading neighbouring addresses; each lane then eliminates
  its own item in the tile, and the lanes copy the finished rows back. Row \f$r\f$ of item \f$m\f$ is
  placed in bank \f$(m + 32 r / R) \bmod 32\f$ for \f$R\f$ rows per pass, so neither the copies nor
  the recurrence have two lanes on one bank.

The first right-hand side is eliminated with the matrix. In a tile the others follow through it while
the multipliers are there, which is why no workspace is needed for any \f$n_{\mathrm{rhs}}\f$. With one
right-hand side `gtsv` costs 4 reads and 4 writes per row on the way down, 4 reads and 1 write on the
way up. The way up uses the same windows, and starts from the last one while its rows are still there,
so an order that fits one window is read once.

- **Rows per tile pass** is the only size chosen at run time: the largest of 32, 16, 8 whose tiles take
  at most half of the device's local memory, but no more than \f$n\f$ needs. It is a rule, not a table.
- **Copies compute no addresses per cell.** One work-group per compute unit has no other work to hide
  instruction latency, so each lane finds its first cell and its strides once per copy, then only adds.
- **Limit.** One item occupies one lane, so a batch of a few hundred leaves most of a large GPU idle
  however long the systems are. Small batches of long systems need a method that splits the system
  (partitioning with pivoting inside each part); that is not implemented.

## gtsv: tests

`tests/gtsv_tests.cc`: every order 1 to 70, 130 and 257; the two policies bit-identical in solutions,
factors and `info`, with a mask; \f$U\f$ against LAPACK's recurrence with every step and with no step
interchanging; `info` at the first, last and pass-boundary rows; batch masks; 2048 identical items
bit-identical.

## gtsv: references

1. LAPACK, `DGTSV`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dgtsv.f
2. LAPACK, `ZPTTRF`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/zpttrf.f
3. LAPACK, `ZPTTRS`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/zpttrs.f
