# SYEV {#perf_syev}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2 · checked 2026-10-29

Routing, constants and the measurements behind them for the dense symmetric/Hermitian eigensolver `syev`. How a kernel is
chosen: @ref design_rules_and_race. Times are µs per matrix on a saturated batch, 2026-08, unless a line says otherwise.

## syev: what ships today

| part | rule |
|---|---|
| \f$n \le 32\f$ | the sub-group solvers `cta`, `cta_fused` and `jacobi`; `cta` and `cta_fused` are refused on ROCm (wrong eigenvalues on gfx1200) |
| \f$n > 32\f$ | `blocked`, `two_stage` or the vendor |
| Upper | [mirrored into Lower](#syev-the-upper-to-lower-mirror-for-lower-only-providers) |
| batch parts | [L2 chunking](#syev-l2-batch-chunking) and the scratch-budget cap |
| values-only blocked | `stebz` bisection off the tridiagonal, no `stedc` |
| complex panel width | 32 at \f$256 < n \le 512\f$ |
| trailing update | float and complex<float> (CUDA + cuBLAS) use rank-2k; double and complex<double> the GEMM pair |
| block sizes | ORMQR 16/16/24/48/56, SYTRD 8/8/16/8/48 (\f$n \le 64/128/256/512\f$/else); two-stage band width kd = 32 |
| stedc | [current tuning values](stedc.md#stedc-current-tuning-values) |

### syev: the blocked-over-cuSOLVER headline measurement

Float, eigenvectors:

| n | batch | blocked | two_stage | vendor | winner |
|---|---|---|---|---|---|
| 320 | 819 | **67.84** | 113.39 | 203.00 | blocked (3.0× over vendor) |
| 448 | 585 | **195.27** | 262.79 | 400.59 | blocked (2.1×) |
| 512 | 512 | 326.71 | 332.55 | 504.40 | tie |
| 1024 | 128 | 3296.80 | 2614.70 | 2552.10 | tie (vendor/two-stage) |

Two-stage wins 449..1024 by at most 1.06×. Against the vendor, blocked wins complex<float> to 448 (512 is a tie), double to 384 and
complex<double> to 256. Two-stage never wins complex eigenvectors. The complex<double> boundary is an artifact of the 4090's 1:64
FP64 rate.

### syev: eigenvalues-only routing

Float: blocked wins \f$64 \le n \le 320\f$, two-stage from 512 (\f$n = 1024\f$: 908 against vendor 2494, 2.75×), and two-stage is also the
complex winner above 320.

### syev: the Upper-to-Lower mirror for Lower-only providers

Blocked and two-stage are Lower-only and take Upper by mirroring: 1.003×–1.020× of the Lower time, so a native Upper reduction was
rejected. `mirror_upper_to_lower` (`src/ops/syev/uplo_mirror.hh`) writes \f$A_{ji} := \overline{A_{ij}}\f$ in place. Testing trap:
`Matrix::Random(..., symmetric=true)` makes Upper and Lower interchangeable, so the test poisons the strictly-lower triangle
and asserts a Lower-read solve differs.

## syev: small-n kernel choice

### syev: the 2026-08-03 small-n bake-off

Median of 5; a margin below 1.10× is neutral.

| type | n | mode | winner | runner-up | ratio | vs cuSOLVER |
|---|---|---|---|---|---|---|
| double | 4 | vectors | jacobi | cta_fused | 3.05× | 15.17× |
| double | 32 | vectors | jacobi | vendor | 1.37× | 1.37× |
| float | 8 | vectors | jacobi | cta_fused | 1.37× | 8.42× |
| float | 16 | vectors | cta_fused | jacobi | 1.22× | 4.10× |
| float | 32 | vectors | cta_fused | tridiag_ref | 1.11× | 1.79× |

Jacobi wins every double cell (1.37×–3.59×). Fused beats Jacobi for float from \f$n = 7\f$, but Jacobi stays to 8 for its relative
accuracy on graded input. complex<float>: fused wins \f$n \le 8\f$, `cta` from 9. complex<double>: fused and `cta` are within 1.08×, and the
vendor wins with vectors from \f$n = 26\f$, an FP64 artifact ([steqr small-n](steqr.md#small-n-syev-routing-measured-not-shipped)).

### syev: the fused CTA kernel design

`syev_cta` runs `sytrd_cta`, `steqr_cta` and `ormqx_cta`, each round-tripping global memory; `syev_cta_fused` keeps one problem in one
sub-group partition from load to store. Its body is the public `device::syev<J, UL, tier::Cta<N>>`, the kernel a thin launcher.
The reduction always runs Upper; eigenvalues are placed by rank, so no sort kernel. Hermitian input becomes real
tridiagonal by \f$T' = S^H T S\f$, \f$S_{i+1} = S_i\,\bar e_i / |e_i|\f$. The tile ld is P + 1 (bank conflicts).

### syev: the Jacobi kernel design and its accuracy argument

`syev_jacobi_cta` is cyclic two-sided Jacobi, one `SubGroupPartition<P>` per problem, A and Z in local memory. It rotates only when
\f$|a_{pq}| > \mathrm{tol}\cdot\sqrt{|a_{pp}|\,|a_{qq}|}\f$ (Demmel and Veselić; LAWN 169), so graded input keeps small relative error;
an absolute test would forfeit that. Round-robin pairing is cyclic-by-rows (Hari and Begović Kovač, ETNA 46, 2017).

### syev: the LOBPCG projected-solve knob

Retired: `BATCHLAS_SYEV_CTA_MAX_N` sent LOBPCG's projected solves to the vendor (1.03×–1.15×) but flips a near-tie in
`ILUKTests.SyevxInstrumentationAndPreconditioner`.

## syev: tuning constants and the shadowed header

### syev: the shadowed tuning header

The committed `include/batchlas/tuning_params.hh` is the only copy; CMake generates none. Every accessor reads `BATCHLAS_TUNE_*` on
every call, buffer-size queries included, so never change one between a query and its call.

### syev: the 2026-08-03 block-size sweep in the syev context

ORMQR 16 is optimal at \f$32 \le n \le 128\f$; 128 costs 2.1×–3.1×.

### syev: the 2026-08-07 constant retune

The shipped block sizes, set end to end at the consumers: syev \f$n = 64\f$ 1.087×, \f$n = 512\f$ 1.106×; gesvd \f$n = 128\f$ 1.146×.

- `SY2SB_ORMQR_NB_LARGE = 32` shadows `ORMQR_BLOCK_SIZE_*` on syev's hot path: the shape gate in `sytrd_sy2sb.cc` fires only at
  \f$n \ge 1024\f$ and batch \f$\ge 32\f$.
- `SB2ST_BACK_*` stay 0: the heuristic is within 0.6% of the tuned pair, and any pair outside tile {1,2,4,8} × subs {4,8,16}
  silently falls through to the slower tiled kernel.

Tuning is float-only, so per-type corrections live at the consumer.

### syev: complex panel width in the 256 to 512 bucket

A complex panel column moves twice the bytes and four times the flops, so it needs a wider panel. complex<float>, vectors,
blocked:

| n / batch | nb=8 | nb=16 | nb=24 | nb=32 | nb=48 |
| --- | --- | --- | --- | --- | --- |
| 320 / 819 | 197.25 | 173.24 | **166.27** | 168.55 | 175.92 |
| 512 / 512 | 942.68 | 838.73 | 815.30 | **802.74** | 811.89 |

float spreads only 1.04×, so it keeps the tuned value.

### syev: the two-stage band width kd

kd = 32 is optimal at every \f$n \ge 256\f$. Total ms, vectors:

| n / batch | kd=16 | kd=32 | kd=64 | kd=128 | blocked |
|---|---|---|---|---|---|
| 256 / 1024 | 69.5 | **61.3** | 65.7 | 75.7 | **40.9** |
| 1024 / 128 | 445.3 | **369.9** | 433.2 | 715.3 | 475.5 |

Both modes share `choose_two_stage_kd` (see
[sytrd: the Householder chase](sytrd.md#sytrd-the-householder-chase-against-the-givens-chase)).

### syev: latrd grid gate confirmed in eigenvector mode

`latrd_grid_min_n = 768` holds in vector mode too: legacy/grid at batch 1 / 8 / 64 is 1.012 / 1.018 / 0.956 at \f$n = 512\f$ and
1.379 / 1.375 / 1.090 at 768.

### syev: stebz values-only in the blocked solver (WP1)

Values mode used to run a full eigenvector divide-and-conquer and discard Z. `stebz` bisection off the real tridiagonal is 1.36-1.87×
faster for float and 1.16-1.44× for cfloat at \f$64 \le n \le 320\f$.

### syev: per-type sb2st back-transform geometry (WP4)

Two-stage, vectors, \f$n = 512\f$, batch 512: forced tile 2 / subs 4 is 1.139× faster for cfloat and 1.15× slower for float, so the
rule is per type and for `n == 512` exactly, the only size measured.

### syev: her2k trailing update for complex float (WP3)

`her2k` (one batched GEMM into scratch plus a Hermitian fold) is 1.33× on the primitive and 1.043× end to end (cfloat, blocked,
\f$n = 256\f$). When the expansion does not fit `GLOBAL_MEM_SIZE / 4` (`src/expansion_budget.hh`), `her2k_vendor` silently drops to a
per-item host loop, slower than the GEMM pair; `BATCHLAS_EXPAND_MAX_BYTES=1` forces it.

## syev: the stedc merge-variant and leaf-cliff regression

Two traps that once cost syev up to 3.25×, both now guarded:

- **Merge variant.** FusedCta (2) is 11–35% faster than Fused (1) on `stedc`
  ([stedc tuning](stedc.md#stedc-current-tuning-values)).
- **Leaf cliff.** `steqr` takes `steqr_cta` only for \f$n \le\f$ the sub-group width: alone, \f$n = 32\f$ is 0.262 µs, \f$n = 36\f$ 3.761. The leaf
  is capped at 32, an invariant. `StedcLevelPlan.*` asserts the plan shape, because a bad leaf still gives correct
  eigenvalues.

## syev: L2 batch chunking {#syev-l2-batch-chunking}

`syev_cta` and `syev_blocked` run the batch in parts of `tuning::blocked_chunk_items` items, an item counted as three \f$n \times n\f$
matrices, not the part workspace. Every part is also capped at `max_groups_yz / 2` items
([defect 21](../design/known-defects.md#defect-21-range-rounded-past-the-grid)).

**Rule:** `SYEV_CTA_L2_CHUNK_PERCENT = 150`, `SYEV_BLOCKED_L2_CHUNK_PERCENT = 0` (only the grid cap splits). Blocked loses at every percent
(1.06-1.67 of the unsplit time, because the parts under-fill sytrd and stedc). stedc and two-stage have no L2 rule.

## syev: the vendor-free double band, n = 449 to 1600 {#syev-vendor-free-double-band}

Without a vendor library, the double fullerene workloads (C120 is \f$n = 480\f$ at batch about 1819, C300 \f$n = 1200\f$ at about 76) run on
the native families. Checked for correctness, not timed.

**CPU.** The NETLIB queue has only `blocked` there (@ref design_vendor_independence, "The host-native gate"): `two_stage` and the
sub-group solvers stay GPU-only.

**Workspace.** Each driver chunks its own batch and sizes workspace for one part: its own rule first, then `budget_capped_chunk`
(`src/ops/syev/kernels/chunk_budget.hh`) when the largest part passes `Device::scratch_budget` (min(`MAX_MEM_ALLOC_SIZE`,
`GLOBAL_MEM_SIZE` / 4), 6 GB on the 4090). C120 blocked would need 22.8 GB unsplit. The buffer-size query and the launch share the
chunk function; the test seam `ops::syev::detail::ScopedChunkBudget` forces the cap.

A `batch_range` view has no pointer array, but `two_stage`'s panel `geqrf` reads one on the vendor, so a split two-stage call
reserves one array after the part workspace.

## syev: plain ranges at prime sizes {#syev-prime-ranges}

A kernel launched over a plain `sycl::range` leaves the work-group to the runtime. DPC++'s CUDA adapter takes a divisor of the
range, and **one work-item per group** when the best divisor is prime: 1 of 32 lanes. `blocked` walks \f$m = n - 8k\f$, so most odd
\f$n\f$ met it. `impl::parallel_for` (`src/sycl/impl.hh`) therefore launches every 2- and 3-D range as an `nd_range` of up to 256
items with a guarded, rounded-up global size:

| call | shape | before ms | after ms | ratio |
|---|---|---|---|---|
| `syev` V cfloat | \f$n = 105\f$, batch 760 | 9.84 | 4.68 | 0.48 |
| `syev` V float | \f$n = 105\f$, batch 1024 | 6.35 | 3.76 | 0.59 |
| `getri` float | \f$n = 47\f$, batch 1024 | 0.146 | 0.086 | 0.59 |

Shapes that had a good divisor are unchanged.

## syev: the reduction in local memory {#syev-resident-reduction}

Where the whole matrix fits in local memory, `sytrd_blocked` runs one kernel, one matrix per 256-item work-group
(`detail::sytrd_resident_run` in `device/lapack/sytrd.hh`), instead of about 70 launches. Each step spreads the trailing block
over \f$2^k\f$ rows times \f$256 / 2^k\f$ column classes and sums through local memory, because a group reduction costs more than the
step's arithmetic.

It fits to \f$n\f$ = 106 (float), 74 (cfloat and double) and 50 (cdouble) at 46 KB, above which sm_89 refuses some
launches. AdaptiveCpp takes 28 KB, for Metal's 32. `BATCHLAS_SYTRD_FORCE_LOCAL_SMALL` = 0 or 1 pins it off or on.

Time of `syev` with it over without, `blocked`, \f$n\f$ = 33 to the limit:

| device, call | batch 128 | 512 | 2048 | 8192 |
|---|---|---|---|---|
| RTX 4090, float V | 0.68-0.72 | 0.78-0.82 | 0.87-0.94 | 0.85-0.91 |
| RTX 4090, float N | 0.45-0.50 | 0.50-0.62 | 0.71-0.83 | 0.62-0.79 |
| RTX 4090, cfloat V | 0.63-0.68 | 0.76-0.83 | 0.89-1.00 | 0.89-0.98 |
| RTX 4090, cfloat N | 0.43-0.49 | 0.58-0.69 | 0.79-1.01 | 0.76-0.96 |
| M5 Max, float and cfloat V | 0.61-0.86 | 0.56-0.91 | 0.90-0.94 | |
| M5 Max, float and cfloat N | 0.45-0.61 | 0.71-0.79 | 0.76-0.85 | |

It updates both triangles, twice the blocked path's arithmetic, so fp64 on the 4090 gains at batch 128 (0.85-0.94) and loses at
512 (up to 1.26): past batch 128 double and cdouble keep the blocked path.

## syev: open debts and unmeasured items

**Workspace footprint (open defect).** `syev_cta` \f$n = 32\f$ with vectors needs 1.5–2.2 MiB per matrix, about 500× the data, mostly
`steqr_wg`'s rotation store the CTA path never uses. It caps the usable batch near 4096 on 24 GB.

### syev: open debt, the single-read panel symv

The `latrd` panel is 35–71% of every blocked solve and reads each element twice (row walk and column walk). Proposed: stage
\f$32 \times 32\f$ tiles once and form \f$y_R \mathrel{+}= A_{RC} v_C\f$ and \f$y_C \mathrel{+}= A_{RC}^H v_R\f$ from that copy. The DRAM floor caps the
gain at 2.7× on the panel.

### syev: open debt, complex stage-2 occupancy

At \f$n = 512\f$, batch 512 the float back-transform is saturated (SM 93.7%) and the complex one is not (35.3%), which signals
register pressure. Next: retile `unmqr_hb2st_wave` per type. About 1.49× on the complex two-stage solve is possible.

### syev: open debt, stebz reports no convergence status

The values-mode paths use `stebz`, whose three exits (tolerance met, budget exhausted, midpoint stalled) look alike, so both
clear `info` to 0 for every item (see also [stedc: open debts](stedc.md#stedc-open-debts)).

### syev: remaining unmeasured items

The \f$n = 2048\f$ eigenvector row (unsaturated), SYTRD 8 against 24 at \f$n = 512\f$, double above 512, and rocSOLVER.

## syev: rejected ideas

| idea | result | verdict |
|---|---|---|
| ORMQR = 128 | 1.50× slower at \f$n = 512\f$, 2.1×–3.1× at \f$64 \le n \le 128\f$ | rejected |
| `cta` above \f$n = 32\f$ | 85× (\f$n = 33\f$) to 211× (\f$n = 64\f$) slower than blocked | rejected |
| block Jacobi as a speed path | 2–11× slower; accuracy-only | rejected |

## syev: raw data and provenance

`benchmarks/results/syev_retune_phaseA.jsonl` (small-n and per-type grids) and `syev_retune_phaseB_float.jsonl` (block sizes).
`BATCHLAS_KERNEL_TRACE` does not see cuBLAS; use `nsys profile -t cuda -s none`.
