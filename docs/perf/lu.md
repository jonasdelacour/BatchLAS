# LU: getrf, getrs, getri, gesv {#perf_lu}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2 · measured 2026-09-10 to 2026-10-23

What bounds the native `getrf`, `getrs`, `getri` and `gesv` kernels, and the measurements behind them. How one is
chosen: @ref design_rules_and_race. Ratios are cuBLAS time / native time unless a table says otherwise (above 1 the
native kernel wins).

## Selection

Each op's families are in `src/ops/<op>/choice.hh`, and its limits in one `can_run` (`src/ops/<op>/<op>.cc`), which never
carries a speed term. Every family refuses a batch mask. The panel leaf, the interchange spelling, `nb` and the batch
parts are derived in the launchers, not chosen.

### LU: families and their limits

The common native term is `B != Backend::NETLIB && d.is_gpu && d.has_sg32`, a homogeneous batch, `n, batch >= 1`, and a square A (getrs: a conforming pair; getrf: any \f$m \times n\f$, see [non-square](#getrf-non-square-m-x-n)).

| op | family | driver | `can_run` beyond the common term |
|---|---|---|---|
| `getrf` | `tiny` | `getrf_tiny.cc`, register-resident | square, `n <= getrf_tiny_max_n<T>()` (32; cdouble 16), `max_wg >= 64` |
| `getrf` | `cta` | `getrf_cta.cc`, local-memory ?GETF2 | square: `n <= getrf_cta_max_n_for_slm<T>(budget)`; \f$m \times n\f$: `getrf_cta_fits_rect`; both occupancy-scaled |
| `getrf` | `blocked` | `getrf_blocked.cc`, right-looking, register panel leaf | `getrf_cta_max_n_for_slm<T>(budget, 1) >= 1`; any \f$m \times n\f$ |
| `getrf` | `vendor` | cuBLAS, rocSOLVER, LAPACKE | `d.has_vendor`, homogeneous; on CUDA square only (cuBLAS `getrfBatched`) |
| `getrs` | `cta` | `getrs_fused.cc` | `nrhs <= kGetrsFusedMaxRhs` (8), `n * nrhs <= getrs_fused_max_rhs_elems<T>(budget)`, `max_wg >= 32` |
| `getrs` | `blocked` | `getrs_native.cc`, permutation then two public `trsm` | the native term |
| `getrs` | `vendor` | cuBLAS, rocSOLVER, LAPACKE | `d.has_vendor`, homogeneous A and B |
| `getri` | `blocked` | `getri_blocked.cc`, P into C, two public `trsm`, no workspace | the native term |
| `getri` | `fused` | `getri_fused.cc`, one launch, all in local memory, no workspace ([below](#getri-fused)) | `getri_fused_fits<T>(n, budget, max_wg)`, \f$n \le 256\f$ |
| `getri` | `vendor` | cuBLAS, rocSOLVER, LAPACKE | `factorization_vendor_available<B>`, homogeneous |
| `gesv` | `tiny` | `gesv_tiny.cc`, fused factor and solve | `n <= gesv_tiny_max_n<T>()` (32; cdouble 16), `nrhs <= 4`, `max_wg >= 64` |
| `gesv` | `blocked` | public `getrf` then public `getrs` | homogeneous A and B |

Capacities are asked of the runtime local-memory budget. On this box `can_run(cta)` admits **77 / 54 / 54 / 38** (float / double / cfloat / cdouble), occupancy-scaled from 155 / 109 / 109 / 77 ([occupancy rule](#lu-the-occupancy-rule)). `getrf` uses `nb = 32`.

Without a vendor library, `cta` is faster than `blocked` for `getrf` in every type but double (`blocked` / `cta` time at
\f$n = 64\f$: float 1.74, cfloat 1.39, cdouble 1.37, **double 0.98**, falling to 0.77 at 96). For `getrs`, fused `cta` leads
`blocked` at all 51 cells it admits; the crossover is \f$\mathit{nrhs} = 16\f$.

## Measured boundaries {#lu-measured-boundaries}

Measured against `cublas?getr{f,s,i}Batched`. These edges hold on sm_89.

### `getrf` window evidence

Float \f$n = 256\f$ reads 1.25-1.68 over batch 128-1024, \f$n = 2048\f$ 3.09.

| clause | bracketing non-winner |
|---|---|
| float `n >= 256` | `n >= 128`: 0.825 / 0.773 / 0.872 at batch 256 / 512 / 1024 |
| cfloat `n >= 512` | -- (batch-free; cells at \f$n \ge 512\f$: 1.528-2.754) |
| cfloat `256 <= n < 512 && batch >= 256` | batch 128: 0.922, batch 64: 0.993; batch 192 is the first winner (1.135). \f$n = 192\f$: 0.86-1.10 (`benchmarks/results/p4_cfloat256_batch_ladder.csv`) |
| double, cdouble: none | double `n >= 512` admits 0.7486; best cells anywhere 1.067 / 1.012 |

### `getri` window evidence

Native wins every cell of its window (minimum 1.20, geometric mean 4.2): float \f$n \ge 128\f$ and cfloat \f$n \ge 256\f$. Float
\f$n = 64\f$ loses at 0.85, cfloat \f$n = 128\f$ at 0.71. At batch 1-32 it beats cuBLAS's per-item loop for every type.

### `getri` in one launch {#getri-fused}

`fused` (`getri_fused.cc`) holds the factors and the inverse in local memory, \f$2n^2\f$ elements, and each
work-item solves one column alone. Library calls with the route pinned, RTX 4090, 2027-01-01, 6da54b6a,
in ms as `fused` / `blocked` / cuBLAS:

| type | \f$n\f$ | batch 128 | batch 1024 | batch 4096 |
|---|---:|---:|---:|---:|
| float | 32 | 0.019 / 0.048 / 0.034 | 0.023 / 0.052 / 0.064 | 0.062 / 0.111 / 0.186 |
| float | 96 | 0.055 / 0.146 / 0.201 | **0.451** / 0.347 / 0.660 | 2.093 / 2.376 / 2.394 |
| float | 106 | 0.062 / 0.196 / 0.292 | 0.580 / 0.685 / 0.941 | 2.286 / 5.381 / 3.744 |
| cfloat | 32 | 0.022 / 0.054 / 0.033 | 0.041 / 0.166 / 0.066 | 0.129 / 0.580 / 0.195 |
| cfloat | 64 | 0.050 / 0.143 / 0.099 | **0.350** / 0.612 / 0.275 | **1.675** / 2.679 / 1.003 |

It is the fastest in 87 of 103 shapes over the four types. Past about 50 KB per matrix (float
\f$n \ge 80\f$, cfloat and double \f$n \ge 64\f$) one matrix fills an SM's local memory, and it loses there
at batch 1024 and up: the rules put the winner first. It accepts \f$n\f$ up to 107 / 76 / 75 / 53 (float / double /
cfloat / cdouble); on an M5 Max up to 56 and 40, where it takes 0.49 to 0.84 of `blocked`'s time.

### `getrs` fused window evidence

`cta` wins every cell at `nrhs <= 2` (286 cells, minimum 1.12) and for float at `nrhs = 3..4` (36 cells, minimum 1.13).
Wider: float `nrhs <= 8` falls to 0.69, `nrhs <= 4` for every type to 0.58.

### `getrs` order floor evidence

Below \f$n = 32\f$ it loses at every type somewhere (worst 0.23, cdouble \f$n = 4\f$, batch 32768): one work-group per few-dozen-flop
solve. 32 is the first order where all four types clear and stay clear.

### `getrs` composition window evidence

`blocked` wins for float at \f$\mathit{nrhs} \ge 64\f$ and double at \f$\mathit{nrhs} \ge 128\f$, batch >= 128: 37 cells, minimum 1.29.

| rejected clause | refuting cell | ratio |
|---|---|---:|
| float `nrhs >= 32` | \f$n = 64\f$ \f$\mathit{nrhs} = 32\f$ b=4096 | 0.9069 |
| double `nrhs >= 64` | \f$n = 64\f$ \f$\mathit{nrhs} = 64\f$ b=2048 | 0.9984 |
| cfloat `nrhs >= 128` | \f$n = 64\f$ \f$\mathit{nrhs} = 128\f$ b=1024 | 0.9944 |
| cdouble `nrhs >= 64` | \f$n = 128\f$, 12 losses of 26 cells | 0.69-0.83 |

## The `laswp` gather

The row interchange is the family's largest lever: 74% of float `getrf` at \f$n = 512\f$. The walk moves one 32 B sector per 4 B
element.

### `getrf` deferred left gather

Deferring the left pass out of the block loop makes the staged rows equal the transpositions, so no gate is needed: 1.21x
over the in-loop walk. The three `BATCHLAS_GETRF_LASWP` spellings are bit-identical. A tall A takes the deferred walk.

### `getrs` collapsed permutation

Default at `nrhs >= kGetrsPermGatherMinNrhs = 16`: one work-group per item stages a column tile and the index array, then
writes back in place. Walk / gather: nrhs 8 1.00, **16 1.12**, 128 1.57.

### The fused narrow-RHS `getrs`

`getrs_fused.cc`: one work-group per matrix, one launch for the permutation and both triangular solves, 2.7-8.3x faster
than the composition. `nb = 16` below \f$n = 1024\f$ and 32 above; work-group \f$\sim n/2\f$ clamped to \f$[64, 1024]\f$ and capped by
`resident::sm89_max_work_group`. The step lambdas of its `trsv` are `BATCHLAS_DEVICE_BODY`: as plain lambdas the
transposed body took 42 registers, across the 40-register occupancy step.

## LU: L2 batch chunking {#lu-l2-batch-chunking}

Once `batch x m n x sizeof(T)` exceeds L2, the hand-offs between per-panel kernels go to DRAM. `getrf_blocked_chunk`
therefore factors the batch in parts, each a complete factorisation with its own pivot and `info` offsets.

Part size (`tuning::blocked_chunk_items`): `BLOCKED_L2_CHUNK_PERCENT` = **75**% of `global_mem_cache_size`, rounded up to a
multiple of `max_compute_units`. Below two chunks: one pass. Never split at `n <= nb`. Measured new / old time: 0.93 on
sm_120 (31 cells, worst 1.004), 0.79 on sm_89. Equal parts below one chunk lose (+17%), and a part one item past a
compute-unit multiple pays for the next one.

## LU: negative results

| Alternative | Result | Verdict |
|---|---|---|
| Fuse the blocked driver's \f$5P - 4\f$ launches | 16 launches at \f$n = 128\f$ = 0.12% of the call. | Rejected. |
| Packed sub-group `getrf` (one sub-group per matrix) | float 1.13-1.38 at \f$n = 16 \dots 32\f$, 0.79-0.31 above; fp64 loses. | Refuted. |
| Division-free (row, column) split in the rank-1 update | float 0.936x, cdouble 0.976x. | Reverted. |
| `getrf_leaf_wg` raised to 1024 | geomean 0.974x, worst 0.814x. | Reverted. |
| `sycl::reduce_over_group` for the pivot search | 1.5-4.7x slower for fp64; causes the 48 KB hole. | Rejected. |
| `getri` in \f$1.5 n^2\f$ elements (b91b2ea8) | 1.16-1.66 times slower at 78 of 81 shapes. | Dropped. |

## The shape of the GETRF device code

`getf2_panel_device` (`include/batchlas/device/lapack/getrf.hh`) is ?GETF2 over a device LA `mat_wide` view (64-bit `r + c * ld` addressing) on a run-time-width `RtGroup`, instantiated on local memory (CTA tier) and a global pointer (blocked leaf). Load-bearing spellings: the pivot search is a sub-group butterfly plus a scan over `kLuRedSlots = 32` slots, never `reduce_over_group`; the metric is LAPACK's `cabs1`; `info` is exact-zero, 1-based, global, first-failure-wins, with no epsilon floor; barriers B1..B4 sit at the top of the kernel-uniform `k` loop; `ld` is padded odd so a row exchange does not hit one bank.

## LU: correctness findings

- Every route writes 1-based int64 pivots; the int32 vendor calls run on workspace scratch and convert around it.
- cuBLAS pivots complex on the modulus, LAPACK and this library on `cabs1`; elementwise native-vs-vendor pivot comparison is wrong for complex (`PivotSelectionUsesCabs1AndNotTheModulus`).
- `info` is structural: non-zero exactly when \f$\lvert U_{ii}\rvert\f$ is a binary zero.

### Blind guards and what made them blind

- A diagonally dominant matrix makes every pivot test vacuous: permute the rows of each item randomly.
- An inverse test on a self-inverse permutation is vacuous: use an n-cycle.
- \f$\max \lvert L\rvert \le 1\f$ is wrong for complex: `cabs1` allows \f$\sqrt{2}\f$.

## LU: the 48 KB launch hole

A launch with 49,152 B of local memory fails where 49,024 B passes. Cause: `reduce_over_group` allocates local memory the
accessor accounting cannot see. The shipped kernels use no group collective; the pad in `getrf_cta.cc`, `lu_laswp.hh` and
`getrs_native.cc` is defensive.

## Open debts

- `getrs` with float at batch 32-64 gives up wins at \f$\mathit{nrhs} = 128\f$.
- The right-hand `getrf` interchange is the per-column walk above the gate in [the right-hand gather](#the-right-hand-gather).
- `can_run(cta)` asks the occupancy-scaled ceiling, so float 96-129, cfloat 64-96 and cdouble 48-65 cannot reach CTA although
  it beats blocked there (1.39-1.49x).
- Tall non-square `getrf` that fits the CTA tile runs 1.9-4.6x slower there than blocked at batch 1024.
- `nb = 32` is untuned, and `Backend::NETLIB` on a GPU queue is gated but not exercised.

## Raw evidence

The tag `perf-evidence/vendor-independence`, under `experiments/wp6_lu/`, `wp6_perf/`, `wp8_getrf/`, `wp8_getrs/` and
`wp8_getri/`; later rows in `benchmarks/results/` (`p4_*`, `p2_gesv_*`, `p8_getrf_tiny_window.csv`). To compare leaves, name
both: `blocked/leaf=slm,blocked/leaf=reg`.

## LU: the occupancy rule

`getrf_cta_max_n_for_slm<T>(budget, min_blocks_per_sm)` and `getrf_cta_fits` divide the budget by an occupancy target
(default 4) before testing the footprint: 77 / 54 / 54 / 38 against 155 / 109 / 109 / 77 at target 1.

### One spelling per ceiling

- `getrf_cta_max_n_for_slm` takes the run-time budget; every decision re-reads the device ([potrf budget](potrf.md#the-slm-budget-and-the-fit-ceilings)).
- `getrf_cta_fits` is admission, occupancy-scaled; `getrf_leaf_fits` is residency, at the whole budget.
- `getrf_tiny_max_n<T>()` is the one spelling of the tiny ceiling.
- `getrf_cta_debug_launch` and `getrf_blocked_debug_params` report the launch a test asks about.

### LU: the panel leaf is not the tier ceiling

`getrf_leaf_fits` is not occupancy-scaled: the 65,664 B panel of float \f$n = 512\f$ fits at 97,280 B but not at a quarter of it, and
the \f$n \ge 256\f$ wins run through it.

### Packed resident leaves

Under `Scope::Sub` all barriers are sub-group scope and `getrf_leaf_launch` packs one matrix per sub-group, for
`m, n <= 32` only. Under `Scope::Group` more than one would race, so the launcher derives both together. It takes 0.52-0.80
of the unpacked time.

## LU: the tiny tier

`getrf_tiny.cc`: one matrix per `SubGroupPartition<N>`; lane `r` owns row `r` of `D rA[NC]`. Pad rows and columns carry the
identity, so the unrolled body needs no lane guard. Pivoting is a lazy relabel (`rowid`), and elimination continues past
a zero pivot.

Its window against cuBLAS, batch 8192-131072 (`benchmarks/results/p8_getrf_tiny_window.csv`):

| edge | in | bracketing out |
|---|---|---|
| float low | \f$n = 5\f$: 1.46 | \f$n = 4\f$: 0.888 at batch 131072 |
| float high | \f$n = 32\f$: 1.29 (tier ceiling; 33 refused) | structural |
| cfloat low | \f$n = 5\f$: 1.15, \f$n = 9\f$: 1.99 | \f$n = 4\f$: 0.833 at 65536; \f$n = 8\f$: 1.086 at 131072 |
| cfloat high | \f$n = 24\f$: 1.16 | \f$n = 28\f$: 0.99, \f$n = 32\f$: 0.96 |

fp64 gets no window (double \f$n = 4\f$ 0.72, cdouble 0.68; 1:64 FP64 part).

### The register probe, and the unroll that decides it

`scripts/register_probe.sh out.log '' batchlas_extensions_cta`: worst 143 registers, no stack frame, no spill. Two spellings
silently move `rA` to the stack with zero spill: `if (j >= n) break;` inside `#pragma unroll` (use `continue`), and
`for (k = 0; k < N; ++k) { if (k <= j) continue; }` (start at `k = j + 1`). Check the stack frame, not the spill.

### Pad rows and the argmax, corrected

The pad-row mask in the pivot candidate set is not load-bearing; the tie-break toward the lowest `rowid` is, since `rowid == j` is always live. The argmax carries a (magnitude, key) pair, exact for double. The NaN map is required, or lanes disagree about the winner.

### The pivot key encoding

`tiny_key(order_field, lane)` in `tiny_device.hh` is the only encoding: the ordering field (high bits) breaks ties, lowest wins; the lane (low `kTinyKeyLaneBits = 8` bits) is only the broadcast source. Ordering fields must be distinct within a partition (non-candidates seed at `rowid + N`).

### Armed breaks

Red when broken: `rowid > j` -> `>=`; the store's pad guard (only at `ld = n+5`); the argmax comparison; `tiny_partition_id`
-> group id; `cabs1` -> modulus. Green: `rowid < n` in the candidate mask, and `continue` -> `break`, which only the
register probe sees.

### The work-group A/B

wg = 64 and 128 are within 2% at 26 of 30 cells. 64 ships for half the launch tail and more register slack.

### The pivot-margin gate on elementwise comparisons

Device FMA and host arithmetic can pick different rows among candidates equal within 1 ulp. `host_getf2_with_margins`
records the margin per step, and elementwise pivot assertions stop at the first ambiguous one.

### The host dgetrf oracle is broken on this box

`LAPACKE_dgetrf` is wrong for \f$n \ge 10\f$ on the 4090 machine (residual 0.42), because its OpenBLAS dgemm is bad. Tests use a
BLAS-free `getf2` as the primary oracle, and LAPACKE only where it passes its own residual check.

### Why the tiny-vs-CTA element bound is relative

`TinyPaddingIsInertAgainstTheCtaRoute` compares pivots exactly and elements within \f$4n\f$ ulp of the value held; an absolute bound scaled by the diagonal would license the error a padding defect produces.

### The register probe at wg = 64

Register counts are the same as at 128.

### D3: why cdouble stops at N=16

`rA[32]` of `complex<double>` is 128 registers before the working set (N=16 already uses 138), for a predicted 1.16x. Reopening it means changing `tiny_cap<T>()`.

## The register panel leaf

`getrf_panel_reg.cc`: one work-group per `m x 32` panel, work-item `tid` owns row `tid` of `D rA[32]`, lazy relabel, pivot row
published through local memory. **Default leaf** (`BATCHLAS_GETRF_LEAF=slm` selects the local-memory panel); height cap 512
(cdouble 256).

### Two barriers per column

Against four in `getf2_panel_device`. Removing either breaks a WAR one column later; dropping B2 is red from \f$m = 33\f$.

### The register panel leaf: register probe

Device link: float 64, double 105, cfloat 99, cdouble 176 registers, no frame. The device code needs
`[[gnu::always_inline]]`; plain `inline` left a call and a 200 B frame.

### The register cap that binds is per sub-partition

sm_89's register file is four sub-partitions of 16,384, warps dealt round-robin, so the fit is

```
ceil(warps / 4) * 32 * ((regs + 7) & ~7) <= 16,384
```

i.e. `threads <= 128 * floor(512 / regs_alloc)`, not `regs x wg <= 65,536` (that allowed 288 cdouble lanes and the launch
failed). The one spelling is `resident::sm89_max_work_group(regs)`. Size against the device-link count plus margin.

### LU: the register leaf A/B

Time of the local-memory leaf / register leaf, 2026-09-11 (`benchmarks/results/p4_leaf_getrf_*.csv`):

| n | float | cfloat | double | cdouble |
|---:|---:|---:|---:|---:|
| 32 | 2.13 | 1.48 | **0.93** | 1.82 |
| 64 | 1.31 | 1.16 | 1.47 | 1.34 |
| 256 | 1.11 | 1.08 | 1.29 | 1.14 |
| 1024 | 1.01 | 1.01 | 1.01 | -- |

### Armed breaks (P4)

Each of these turns a `RegPanel*` test red: dropping `rowid >= j`, barrier B2 or `piv_base`; `rowid = p` in both relabel arms;
`info_local = 0`; storing to `a[tid + k*ld]`; the old `regs x wg <= 65536` cap.

## The fused gesv tier

`gesv_tiny.cc`: one launch for \f$AX = B\f$ at \f$n \le 32\f$ (cdouble 16), \f$\mathit{nrhs} \le 4\f$. `getrf_tiny`'s elimination carries `D rB[NR]` with
both substitutions fused. No batched vendor gesv exists, so there is no vendor family. Against `blocked`, float wins at
every \f$n\f$ (weakest 1.15) and cfloat up to 16 (1.83-2.85 there, 0.97-1.19 above); fp64 has no contiguous winning band.

### LU: the gesv register bound {#lu-p2-the-register-bound-is-assumed-not-probed}

`kWorstRegsPerThread = 224` in `gesv_tiny.cc` is headroom; the probe (on `batchlas_extensions_gesv`) reads 182. A non-zero
frame shows as a slowdown, never a wrong answer.

## The right-hand gather

One group per (column tile, item), writing only moved rows. Walk / gather:

| n (batch) | float | cfloat | double | cdouble |
|---:|---:|---:|---:|---:|
| 128 (8192) | 1.91 | 1.97 | 1.52 | 1.20 |
| 1024 (128) | 1.21 | 1.03 | 1.01 | 0.98 |
| 2048 (32) | 0.95 | 0.88 | 0.94 | 0.99 |

The gate is per block step on the trailing height `R = n - j0 <= getrf_right_gather_max_rows<T>()`: float 1024, cfloat and
double 768, cdouble 384. Both spellings are bit-identical.

## The tiny launch bound

At 143 registers the tiny kernel ran at 25% occupancy. `getrf_tiny_min_blocks<T, N, NC>()` holds the swept
`min_work_groups_per_cu` per column bucket; the attribute is refused on a lambda, so the kernel is a functor. Too tight is the
expensive direction (cfloat \f$n = 32\f$: 1.05 ms at 8, 1.30 at 1, 1.38 at 16).

## The column bucket and the local-memory pivot row

### The column bucket

`rA[NC]` takes a compile-time column count while rows stay N lanes, so \f$n = 17\f$ no longer pays for 32 columns (cfloat
2.32x, float 1.40x). LLVM declines `#pragma unroll` above size 16 Ki and `rA[]` silently goes to the stack, so the tiny
files compile with `-mllvm -pragma-unroll-threshold=262144`.

### The local-memory broadcast

The pivot lane stores its row as 16-byte vectors to a per-partition local buffer instead of `N - j - 1` shuffles: float
\f$n = 32\f$ 1.45x, cfloat 1.26x. Double-buffered by step parity; a single buffer passes every test, and the pair is kept
for the memory model.

### The RHS pad-column cost

\f$\mathit{nrhs} = 2\f$ run as NR = 4 paid a complex divide per step on zero pad columns. Partition-uniform branches and an NR = 2
bucket fix it: gesv cfloat \f$n = 9\f$ 0.453 -> 0.080 ms. No functional test sees it.

## getrf non-square (m x n)

An \f$m \times n\f$ `getrf` is LAPACK `?GETRF`: `min(m, n)` 1-based int64 pivots per item at stride `min(m, n)`. cuBLAS is square-only, so CUDA Auto takes the first runnable native.

- **cta**: `?GETF2` runs `min(m, n)` steps over all n columns; admission `getrf_cta_fits_rect<T>(m, n, budget)`.
- **blocked**: `min(m, n)` panels of `m - j0` rows; a wide A's last panel produces `U(:, m:n)`. A tall A takes the deferred left walk, since the gather stages only `n - k0` rows.
- **tiny** is square-only; `getrs` and `getri` remain square.

Tests need continuous random entries: an integer lattice ties magnitudes and the pivot oracle fails a correct kernel.
