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
- **32 lanes on one item**, in place, for wide bands and small batches. The lanes share the pivot search
  and the update, and each reads a run of cells before it uses the first.

One lane per item needs two things. 32 windows must fit in half of the device's local memory, where a
factorization's window holds the block and the \f$k_d\f$ or \f$k_l + k_u\f$ columns after it. And on a GPU
the batch must be large enough: batch \f$\ge 32 (k + 1) C / s\f$ for
\f$C\f$ compute units, \f$s\f$ bytes per scalar and \f$k = \max(k_l, k_u)\f$. A lane alone takes about
\f$k + 1\f$ times as long per column as a team does, so it only pays once the teams fill the GPU.

The solves sweep the same way, with a block of the factor and the right-hand-side rows it touches in
local memory; several right-hand sides reuse the block.

## Band: timing {#band-timing}

RTX 4090 (128 compute units), \f$n = 128\f$, one right-hand side, factorization plus solve, 2026-12-27.
The batch from which one lane per item is faster, measured between neighbouring powers of two:

| Routines | \f$k = 1\f$ | \f$k = 2\f$ | \f$k = 4\f$ | \f$k = 8\f$ |
| --- | --- | --- | --- | --- |
| `gbtrf`, `gbtrs` float | 2048 to 4096 | 4096 | 4096 to 8192 | |
| `pbtrf`, `pbtrs` float | 2048 to 4096 | 2048 to 4096 | 4096 to 8192 | 4096 to 8192 |
| the rule, float | 2048 | 3072 | 5120 | 9216 |

The rule was fitted to float. On this GPU double switches earlier than the rule says for `pbtrf`, because
the team saturates the slow double units first.

- **16 cells per run of loads** in the window's copies beat 8 by 2 to 11%; 32 is mixed.
- **Runs in the arithmetic** help only in place: at \f$k = 16\f$ `pbtrf` got 2.1 to 2.6 times faster, while
  in local memory \f$k = 1\f$ got 15 to 36% slower.

## Band: tests {#band-tests}

`tests/band_tests.cc`: nine orders from 1 to 97 with bandwidths 0 to 60, on a GPU also at the
batch that switches the team; both triangles and
all three transposes, judged by residual; pivots against LAPACK's choice; poisoned storage outside the
matrix; `info` at the first, inner and last column; batch masks; 1536 identical items bit-identical.

## Band: references

1. LAPACK, `DPBTRF`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dpbtrf.f
2. LAPACK, `DGBTRF`. https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dgbtrf.f
