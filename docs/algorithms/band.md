# pbtrf, gbtrf and their solves: batched band matrices {#algo_band}

> **Status:** current · tested and timed on an RTX 4090 and an M5 Max (Metal) 2026-12-27, see @ref band-timing.

`pbtrf` factors a Hermitian positive definite band matrix and `gbtrf` a general square one with partial
pivoting; `pbtrs` and `gbtrs` solve with the factors. Storage, pivots and `info` are LAPACK's
(`?pbtrf`, `?gbtrf`). There is no kernel selection and no workspace. For one sub- and superdiagonal use
`gtsv` or `pttrf` (@ref algo_gtsv).

## Band: the recurrences

Both are the unblocked right-looking algorithms. LU searches \f$k_l + 1\f$ entries for the pivot, and \f$U\f$ grows
to \f$k_l + k_u\f$ superdiagonals.

## Band: the sliding window {#band-window}

Only the next few columns are live, so the kernels slide a window along the band
(`src/kernels/common/band_window.hh`). One body runs on two teams:

- **One lane per item**, for narrow bands. A work-group owns 32 items and holds their windows in local
  memory. The window is circular: a finished block is stored and its cells take the next one.
- **32 lanes on one item**, in place, for wide bands and small batches.

One lane per item runs when 32 windows fit in half of the local memory and, on a GPU, the batch is at least
\f$16 (w + 1) C / s\f$. Here \f$w\f$ is \f$k_d\f$ or \f$k_l + k_u\f$, \f$C\f$ the number of compute units and \f$s\f$ the
bytes per scalar. Single lanes pay once the teams fill the GPU.

## Band: timing {#band-timing}

RTX 4090, \f$n = 128\f$, one right-hand side, factorization plus solve in µs, 2026-12-27. Each cell is one lane per
item / 32 lanes on one item:

| Routines, bandwidth \f$k\f$ | batch 1024 | batch 8192 | batch 32768 |
| --- | --- | --- | --- |
| `gbtrf`, `gbtrs` float, \f$k = 2\f$ | 313 / 177 | 324 / 644 | 776 / 2650 |
| `pbtrf`, `pbtrs` float, \f$k = 2\f$ | 175 / 129 | 182 / 542 | 244 / 2023 |
| `pbtrf`, `pbtrs` float, \f$k = 8\f$ | 503 / 152 | 517 / 662 | 1342 / 2774 |
| `pbtrf`, `pbtrs` double, \f$k = 8\f$ | 836 / 482 | 914 / 3304 | 2864 / 12932 |

- The batch rule was fitted to these timings. It costs at most 0.8% on average over always picking the faster
  team, and 11% at worst; on Metal up to 3.1% and 42%. Complex types were not timed.
- The window's copies read 16 cells at a time, 2 to 11% faster than 8.
- For bandwidth 1, `gtsv` is 2 to 3.5 times faster than `gbtrf` with `gbtrs`.
- Known gap: cuSPARSE's pentadiagonal solver takes 50 µs in float at batch 8192, against 324 here.

## Band: tests {#band-tests}

`tests/band_tests.cc` covers orders 1 to 97, bandwidths 0 to 60, both teams, LAPACK's pivots, `info`, batch
masks and poisoned storage outside the matrix.
