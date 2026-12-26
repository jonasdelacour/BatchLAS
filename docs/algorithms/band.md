# pbtrf, gbtrf and their solves: batched band matrices {#algo_band}

> **Status:** current · checked on a CPU device 2026-12-26; not run on a GPU yet.

`pbtrf` factors a Hermitian positive definite band matrix (LAPACK `?pbtrf` [1]) and `gbtrf` a general
one with partial pivoting (`?gbtrf`, square matrices [2]); `pbtrs` and `gbtrs` solve with the factors.
Storage, pivots and `info` are LAPACK's. There is no tuned table and no workspace. For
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
- **32 lanes on one item**, in place, for wide bands. The lanes share the pivot search and the update.

The rule: one lane per item while 32 windows fit in half of the device's local memory. A factorization's
window holds the block and the \f$k_d\f$ or \f$k_l + k_u\f$ columns after it. The rule is untimed.

The solves sweep the same way, with a block of the factor and the right-hand-side rows it touches in
local memory; several right-hand sides reuse the block.

## Band: tests {#band-tests}

`tests/band_tests.cc`: nine orders from 1 to 97 with bandwidths 0 to 60 on both teams; both triangles and
all three transposes, judged by residual; pivots against LAPACK's choice; poisoned storage outside the
matrix; `info` at the first, inner and last column; batch masks; 1536 identical items bit-identical.

## Band: references

1. LAPACK, `DPBTRF`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dpbtrf.f
2. LAPACK, `DGBTRF`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dgbtrf.f
