# Small-n factorization baseline {#perf_small_n_baseline}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2, cuSOLVER 12.2.0.11, driver 595.84 · measured 2026-09-10

Native versus vendor timings for potrf, getrf, geqrf, orgqr and getrs at \f$4 \le n \le 512\f$, all four types. Ratios are
`vendor_ms / native_ms`; **> 1 means native wins**. Tables quote the largest batch. `~` marks a cell that moved > 5% on the last
doubling: not saturated. Newer kernels are on the op pages. Raw rows: `benchmarks/results/factor_baseline_<op>_<type>.csv`.

## potrf and getrf

- **potrf:** float wins at \f$n \le 33\f$ and again at 512; all four types lose for \f$96 \le n \le 384\f$.
- **getrf:** float wins at \f$33 \le n \le 64\f$ and \f$n \ge 256\f$, cfloat at \f$33 \le n \le 48\f$ and \f$n \ge 256\f$; double and cdouble never.
- **The \f$2^k\f$ rungs read high**, up to 2.1x. Take boundaries from the `+1` neighbours, never from powers of two.
- **Vendor cliff at 32/33:** cuBLAS float `getrf` b16384 goes 0.316 -> 1.363 ms.

## geqrf

| shape (batch) | float | cfloat | double | cdouble |
|---|---|---|---|---|
| 8 (b32768) | 0.08~ | *dropped* | 0.02~ | 0.04~ |
| 33 (b16384) | 0.76~ | 0.69~ | 0.22 | 0.34 |
| 48 (b16384) | 1.02~ | 1.74~ | 0.32~ | 0.45 |
| 64 (b16384) | 1.71~ | 2.72 | 0.58 | 0.52 |
| 65 (b8192) | 2.46~ | 2.31 | 0.66~ | 0.57 |
| 96 (b8192) | 2.69~ | 2.28 | 1.16~ | 0.49 |
| 128 (b8192) | 3.64~ | 3.79 | 1.76~ | 0.68 |
| 192 (b4096) | 5.38~ | 5.71~ | 2.47 | 1.06 |
| 512 (b1024) | 13.38~ | 10.52~ | 4.96~ | 1.89~ |
| \f$128 \times 32\f$ (b16384) | 2.23~ | 3.79~ | 0.68~ | 0.68 |
| \f$512 \times 32\f$ (b16384) | 2.68 | 3.39~ | 1.58 | 2.16 |
| \f$512 \times 64\f$ (b16384) | 3.18 | 4.10~ | 2.37 | 1.73 |

Crossovers today, with the newer kernels: [qr.md](qr.md#the-geqrf-order-floor-and-the-tall-panel-clause).

## orgqr

The vendor arm is a per-item `cusolverDnXorgqr` loop: every ratio means "beats the per-item loop".

| shape (batch) | float | cfloat | double | cdouble |
|---|---|---|---|---|
| 16 (b32768) | 209.57 | 172.40 | 97.72 | 42.25 |
| 64 (b16384) | 27.10~ | 15.09~ | 27.09 | 11.31 |
| 256 (b4096) | 5.30 | 4.04 | 8.46 | 4.75 |
| 512 (b1024) | 3.64 | 2.54 | 4.61 | 2.77 |
| \f$512 \times 64\f$ (b16384) | 2.71 | 1.95 | 4.93 | *excluded* (2.71 at b8192) |
| \f$1024 \times 128\f$ (b8192) | 1.73 | 1.63 | 2.91 | *excluded* (2.72 at b4096) |

Native (`blocked`) wins every one of 210 kept cells. All discarded cells are native ones that follow a vendor rep whose calls are not
bounded by the harness's `q->wait()`: re-measure single-arm before quoting an orgqr number in a gate.

## getrs

At \f$32 \le n \le 512\f$, `nrhs = 1`, `cta` wins every type (1.25x to 3.99x); below 32 the band is non-monotone. Write-up:
[getrs order floor evidence](lu.md#getrs-order-floor-evidence).

## Saturation

45% of the cells still moved > 5% on the last doubling of the batch. At potrf float \f$n \ge 96\f$ native is linear in batch and cuSOLVER
superlinear, so the ratio has no fixed point inside 24 GB: quote it as a bound.

## Warm-up order and the variance gate

The harness warms up on a time budget (`WARM_S` per arm), discards the warm-up reps, and runs the warm-up in the same arm order as the
timed loop. A cold first run once fabricated a 3.7x result.

## The arms list

`--arms=` splits on commas exactly and rejects an empty list. Each arm name is its own route pin, recorded in the CSV `pin_parsed`
column. An arm whose pin cannot run the shape is flagged `pin refused`; the other arms of the cell still run.
