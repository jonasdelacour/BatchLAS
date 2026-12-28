# pbtrf, gbtrf and their solves: batched band matrices {#algo_band}

> **Status:** current · tested and timed on an RTX 4090 and an M5 Max (Metal) 2026-12-27, see @ref band-timing.

`pbtrf` factors a Hermitian positive definite band matrix (LAPACK `?pbtrf` [1]) and `gbtrf` a general
one with partial pivoting (`?gbtrf`, square matrices [2]); `pbtrs` and `gbtrs` solve with the factors.
Storage, pivots and `info` are LAPACK's. There is no kernel selection and no workspace. For
\f$k_l = k_u = 1\f$ use `gtsv` or `pttrf` (@ref algo_gtsv): they also read interleaved data.

## Band: the recurrences

Both are the unblocked right-looking algorithms. Column \f$j\f$ of the Cholesky factor updates the next
\f$k_d\f$ columns. LU searches \f$k_l + 1\f$ entries for the pivot, interchanges two rows and updates up
to \f$k_l + k_u\f$ columns, so \f$U\f$ grows to \f$k_l + k_u\f$ superdiagonals; the multipliers are not
interchanged, and `gbtrs` applies the interchanges one column at a time. An upper Cholesky factor held
by rows obeys the same recurrence as the lower one, so one kernel serves both.

## Band: the sliding window {#band-window}

Only the next few columns are live, so the kernels slide a window along the band
(`src/kernels/common/band_window.hh`). One body runs on two teams:

- **One lane per item**, for narrow bands. A work-group owns 32 items and holds their windows in local
  memory. The lanes copy whole blocks of band columns together, neighbouring lanes on neighbouring
  addresses, so packed band storage is read a cache line at a time. The window is circular: a finished
  block is stored and its cells take the next one.
- **32 lanes on one item**, in place, for wide bands and small batches. The lanes share the pivot search
  and the update, and each reads a run of cells before it uses the first.

One lane per item needs two things:

- 32 windows fit in half of the device's local memory. A factorization's window holds the block and the
  \f$w\f$ columns after it, where \f$w\f$ is \f$k_d\f$ or \f$k_l + k_u\f$.
- On a GPU, the batch is at least \f$16 (w + 1) C / s\f$ for \f$C\f$ compute units and \f$s\f$ bytes per
  scalar. A lane's time per column grows with \f$w\f$ and a team's hardly does, so single lanes pay once
  the teams fill the GPU.

The solves sweep the same way, with a block of the factor and the right-hand-side rows it touches in
local memory; several right-hand sides reuse the block.

## Band: timing {#band-timing}

RTX 4090 (128 compute units), \f$n = 128\f$, one right-hand side, factorization plus solve in µs of host
time, 2026-12-27 (kernels of `17fc5762`). Each cell is one lane per item / 32 lanes on one item:

| Routines, \f$k_l = k_u = k_d = k\f$ | batch 1024 | batch 4096 | batch 8192 | batch 32768 |
| --- | --- | --- | --- | --- |
| `gbtrf`, `gbtrs` float, \f$k = 2\f$ | 313 / 177 | 316 / 399 | 324 / 644 | 776 / 2650 |
| `pbtrf`, `pbtrs` float, \f$k = 2\f$ | 175 / 129 | 178 / 303 | 182 / 542 | 244 / 2023 |
| `pbtrf`, `pbtrs` float, \f$k = 8\f$ | 503 / 152 | 507 / 363 | 517 / 662 | 1342 / 2774 |
| `pbtrf`, `pbtrs` double, \f$k = 8\f$ | 836 / 482 | 844 / 1666 | 914 / 3304 | 2864 / 12932 |

- **The batch rule**, applied to these timings at \f$k\f$ from 1 to 16 and batches from 128 to 32768, costs
  0.0 to 0.8% on average over always picking the faster team, and 11% at worst. It was fitted to them, on
  this GPU only; complex types were not timed.
- **Metal** (M5 Max, 32 compute units, float, same shapes): the same rule costs 1.2% (`gbtrf`) and 3.1%
  (`pbtrf`) on average, 42% at worst (`pbtrf`, \f$k = 2\f$, batch 512). With 24 KB of local memory the
  windows fit up to \f$k = 2\f$ and \f$4\f$; there one lane per item is 2.8 to 6.3 times faster at batch 8192.
- **16 cells per run of loads** in the window's copies beat 8 by 2 to 11%; 32 is mixed.
- **Runs in the arithmetic** help only in place: at \f$k = 16\f$ `pbtrf` got 2.1 to 2.6 times faster, while
  in local memory they were slower.
- **Known gap:** cuSPARSE's pentadiagonal QR solver (`gpsvInterleavedBatch`, interleaved data) takes 50 µs
  in float at \f$n = 128\f$ and batch 8192, against 324 here for \f$k = 2\f$; in double it takes 544 against 470.
- For \f$k = 1\f$ `gtsv` is 2 to 3.5 times faster than `gbtrf` with `gbtrs` (first version of the kernels).

## Band: tests {#band-tests}

`tests/band_tests.cc`: nine orders from 1 to 97 with bandwidths 0 to 60, on a GPU also at the
batch that switches the team; both triangles and
all three transposes, judged by residual; pivots against LAPACK's choice; poisoned storage outside the
matrix; `info` at the first, inner and last column; batch masks; 1536 identical items bit-identical.

## Band: references

1. LAPACK, `DPBTRF`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dpbtrf.f
2. LAPACK, `DGBTRF`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dgbtrf.f
