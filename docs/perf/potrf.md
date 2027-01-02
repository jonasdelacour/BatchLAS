# POTRF and POSV {#perf_potrf}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2

What bounds the native batched Cholesky (`potrf`) and positive-definite solve (`posv`), and the measurements behind each
ceiling and constant. How a kernel is chosen: @ref design_rules_and_race.

## Selection {#selection-since-flat-kernel-selection-phase-2}

Candidates (`src/ops/potrf/choice.hh`): `tiny`, `cta`, `lpanel:panel=8`, `lpanel:panel=16` (float only), `blocked`, `tiled`, `vendor`. `can_run()` is
correctness only: every native family needs no batch mask, a GPU with 32-wide sub-groups and a homogeneous batch;
`lpanel` and `tiled` are Lower only. Upper on `tiny` and `cta` is a load/store transform (\f$S_{ic} = \overline{A_{ci}}\f$).

`BATCHLAS_POTRF_NB` and `BATCHLAS_POTRF_W` tune the blocked driver; selection never reads them.

## posv selection {#posv-selection-since-flat-kernel-selection-phase-3}

Three families, no vendor family: `tiny`, the [fused factor-and-solve kernel](#the-fused-posv-tier) (`nrhs <= 4`); `cta`, the public
`potrf` then [one fused solve kernel](#the-fused-potrs-solve) (`nrhs <= 8`); `blocked`, the public `potrf` then two public `trsm`. Each
child selects its own kernel, so `cta` or `blocked` can run cuSOLVER `potrf` underneath. A heterogeneous batch throws
before the choice.

## Families and constants {#potrf-what-ships}

| | float | double | cfloat | cdouble |
|---|---|---|---|---|
| `tiny` max `n` | 32 | 32 | 32 | 16 |
| `cta` advertised / resident `n` | **77** / 155 | **54** / 109 | **54** / 109 | **38** / 77 |
| `lpanel` advertised `n` | **744** | **368** | **368** | **180** |
| CTA `NB`/`TS` (`PotrfCtaConst`) | 8/4 | 8/4 | 8/4 | 8/2 |
| blocked `nb` / `W` (`PotrfBlockedConst`) | 128 / 128 | 96 / 32 | 96 / 32 | 64 / 16 |

## The SLM budget and the fit ceilings {#the-slm-budget-and-the-fit-ceilings}

The budget is `local_mem_size - 4096` = **97,280 B** (`select::Device::slm_budget`).

Ceilings, pinned by `MeasuredFitCeilings`:

| budget (B) | blocks/SM | float | double | cfloat | cdouble |
|---|---|---|---|---|---|
| 24,320 (advertised) | 4 | 77 | 54 | 54 | 38 |
| **97,280 (resident)** | **1** | **155** (96,540 B; 156 → 98,408) | **109** (110 → 98,108) | **109** (110 → 98,076) | **77** (78 → 99,056) |

## potrf: the 48 KB launch hole {#potrf-the-48-kb-launch-hole}

A dynamic local-memory request in `(49152 - static_shared, 49152]` fails cold with `CUDA_ERROR_INVALID_VALUE` at
`enqueueKernelLaunch`: the UR CUDA adapter raises `MaxDynamicSharedMemorySize` only when the dynamic request alone
exceeds 49,152. A kernel with zero static shared has no hole.

> **Warning:** the attribute is sticky per CUfunction, so the outcome depends on order: any earlier launch above 48 KB in the
> process masks the hole, and no test can cover it.

`src/ops/potrf/potrf_slm_hole.hh` pads `(47104, 49664]` to 49,920 B. It is inert today (no `smem` in any potrf instantiation) but
stays: one `reduce_over_group` reintroduces the hole. geqr2 uses the same band (@ref perf_qr).

## Register gate {#register-gate}

Gate for the CTA kernel: **stack frame == 0 AND spill == 0 AND \f$\mathrm{regs} \times \mathrm{WG} \le 65536\f$.** Registers per work-item: float 64,
double 94, cfloat 102, cdouble 128; worst `regs x WG` 27,904. A `break` in the panel loop makes the trip count
data-dependent, defeats `#pragma unroll` and puts `d[NB]` in a stack frame: the kernel predicates instead.

### The L ladder {#the-l-ladder}

`L` (work-items per matrix) is \f$\texttt{Ntiles\_0} \cdot \mathrm{TS}^2 / 24\f$, capped at 256: the elements the first trailing update
touches, at 24 per work-item. The rule is within 1% of the best `L` at 19 of 21 cells. **24 is a fitted constant**:
re-measure it if `NB`, `TS` or the inner loop changes.

## The blocked driver {#the-blocked-driver}

Right-looking, `j = 0, nb, 2nb, ...` (Lower shown; Upper in [the blocked Upper driver](#the-blocked-upper-driver)):

- **leaf** `A(j:j+ib, j:j+ib)` by the CTA kernel on a sub-view;
- **fixup**: one kernel that merges local `info` into global and quenches failed items;
- **panel** \f$L_{21} = A_{21} L_{11}^{-H}\f$ through the injected public `trsm`;
- **trailing** \f$A_{22} \leftarrow A_{22} - L_{21} L_{21}^{H}\f$ through the injected public `gemm`, in `W`-wide column panels (a \f$W \times W\f$ diagonal block
  into scratch with a triangular fold, then a rectangle gemm).

An empty seam (`PotrfTrailingGemm`, `PotrfPanelSolve`) throws. The trailing update is 65-95% of a vendor-free factorisation. The
fold exists because a square gemm would write the triangle `potrf` must not touch.

### `nb` and `W` {#nb-and-w}

Whole driver at batch 128: float `nb = 128` (n=1024 9.18 ms, 17.70 at 96, because float's transposed register gemm needs
`k >= 128`), double 96, cfloat 96, cdouble 64. `W`: float **128**, cfloat and double **32**; the curve is non-monotone, so do not
interpolate.

- **Reproduction trap:** `potrf_blocked_params` rounds `nb` down to a multiple of `trsm_cta_max_n<T>()` = 32, including
  a `BATCHLAS_POTRF_NB` value: 48/80/109/155 collapse onto 32/64/96/128.
- **Trans versus ConjTrans:** real types pass `Trans` (`ConjTrans` selects a 1.8x slower kernel). Complex must pass
  `ConjTrans`: `Trans` takes the residual from 4.0e-07 to 1.9e-02.

### Blocked driver measured against cuSOLVER {#blocked-driver-measured-against-cusolver}

`cuSOLVER / potrf` at \f$n = 1024\f$, vendor-free: float 1.108, double 1.014, cfloat 0.436, cdouble 0.311. With the vendor's gemm and
trsm available: 1.646, 1.012, 1.040, 0.767. `n <= 256` loses for every type.

### potrf: L2 batch chunking {#potrf-l2-batch-chunking}

The blocked driver factors the batch in parts by the rule of [LU: L2 batch chunking](lu.md#lu-l2-batch-chunking): 75% of L2, rounded
up to a compute-unit multiple, one pass below two chunks. An item is its lower triangle, and a single block
(`n <= nb`) never splits.

- New / old time: geometric mean 0.948 over 21 float cells on sm_120, down to 0.853; 0.88-0.97 on sm_89.
- **The shared `info`.** Without a caller `info`, every part reuses `ws.info`, so it is zeroed per part; else a late
  `info[b] != 0` silently quenches the next part's item `b`. Guard: `BlockedChunksRezeroSharedInfoPerPart`.

## Negative results {#potrf-negative-results}

| Alternative | Result | Verdict |
|---|---|---|
| CTA `NB = 16` | slower in 18 of 20 cells (float n=96 1162 → 2374 µs); 156-206 regs | rejected; a dual instantiation doubles device link cost |
| fold-free trailing update (product straight into `A`) | 11% cheaper | wrong: clobbers the other triangle |
| fusing launches, fewer panels | GPU 97-99.7% busy | at most 3% |

## potrf: correctness findings {#potrf-correctness-findings}

1. **The panel trsm raced on multi-sub-group work-groups**: it staged its triangle and read the diagonal back with no
   barrier. Every earlier test ran at `wg = 32`, where the race cannot show.
   Guard: `TrsmNativeBlocked.MultiSubGroupWorkGroupStagesItsTriangleCorrectly`.
2. **`beta = 0` must not read C**: a native epilogue that reads `prior` turns `0 * NaN` into NaN
   ([known-defects #11](../design/known-defects.md#defect-11-native-gemm-reads-c-at-beta-zero)).
3. **Test oracles:** poison the other triangle, check the first and last item at non-natural `ld`/stride, plant NaN
   pivots, and normalise the original diagonal to `+1` so a stale-pivot read goes red.
4. **Scope:** `group_barrier(sg)` where several sub-groups own one matrix races silently, so `potrf_cta_launch_params` derives
   `Scope`, and `WorkGroup` with `G != 1` throws.
5. **`info`:** the driver merges the leaf's local index as `j + leaf[b]` if none is set yet; the quench writes an identity
   diagonal as well as a zero panel, because a zero `L11` diagonal gives `0/0`.

## Open debts {#potrf-open-debts}

1. **Complex vendor-free is 0.31-0.51x cuSOLVER**, from the complex trailing gemm.
2. **`n <= 256` loses for every type** in the blocked driver.
3. **Out-of-order queues are untested:** five edges rely on `if (!ctx.in_order()) ctx.wait()`.
4. **B6 is unfalsifiable on this hardware** ([LPanel armed breaks](#armed-breaks-r9--lpanel)).
5. **The cdouble posv tier spills** ([register bound](#the-posv-tiny-tier-is-not-register-resident-for-cdouble)).

## The blocked Upper driver {#the-blocked-upper-driver}

`blocked` serves `Uplo::Upper` with the same schedule on transposed block rows, no copies. The lower triangle is neither read nor
written (unlike cuSOLVER). cuSOLVER's Upper is much slower than its Lower from batch 512, so blocked Upper wins float
\f$n = 384\f$ and \f$512\f$ there (2.540 vs 2.901 ms, 4.691 vs 6.293) and loses at batch 128 and for cfloat (0.35-0.94x).
`lpanel` stays Lower-only: its left-looking update reads the factored lower triangle.

## Raw evidence

Tag `perf-evidence/vendor-independence`, `experiments/wp4_potrf/`; later rows in `benchmarks/results/` (`p2_posv_*`, `p3_*`, `p9_potrf_*`).

## potrf: the occupancy rule {#potrf-the-occupancy-rule}

`potrf_cta_max_n_for_slm<T>(budget, min_blocks_per_sm)` divides the budget by an occupancy target before walking the
footprint. The default target is 4 (`resident::kMinBlocksPerSm`, rule R1), so the tier advertises what fits in a quarter
of the budget; "can one work-group hold this at all" uses 1. Figures: [the shipped ceilings](#the-shipped-ceilings-pinned-in-both-scales).

### The occupancy clamp on nb {#the-occupancy-clamp-on-nb}

`potrf_blocked_params` clamps `nb` to the advertised ceiling while `n <= kPotrfOccupancyNbMaxOrder` (256), and to the resident
ceiling above. Halving `nb` buys leaf occupancy and pays in the gemm: after / before is 0.67-0.93 at \f$n \le 256\f$, and 1.10-1.38
at \f$n = 512\f$ without the threshold.

### The shared helper: budget, slice, walk and pack {#the-shared-helper-budget-slice-walk-and-pack}

`src/util/resident_capacity.hh` (`constexpr`, no SYCL headers) holds the capacity rule for potrf, getrf and geqrf:
`device_slm_budget` (local memory less a 4096 B reserve), `kMinBlocksPerSm = 4` (geqrf uses 2), `occupancy_budget`
(the slice one work-group may own), `resident_max_n` (the largest `n` that fits with every smaller `n` fitting) and
`pack_matrices_per_wg` (matrices per work-group when one sub-group serves a matrix, capped by `max_pack = 4`).

- `resident_max_n` stops at the first miss: the 48 KB pad makes `bytes(n)` non-monotone, and a `continue` would advertise a range
  with a hole in it.
- Products are `std::size_t` or `int64_t`: `(m|1)*n` overflows `int` at \f$m \approx 46{,}341\f$.
- `G > 1` is correct only where every barrier is a sub-group barrier, unless the kernel is built for it
  ([LPanel](#why-lpanel-may-pack-on-work-group-barriers)).

### The contiguity rule and the synthetic table {#the-contiguity-rule-and-the-synthetic-table}

No budget on the 4090 reaches the non-monotone case, so `tests/resident_capacity_tests.cc` arms the `break` with a synthetic
footprint: the walk must answer **368**; one that skips the hole answers 389 and advertises orders that cannot launch.

### The G-packing helper and its three limits {#the-g-packing-helper-and-its-three-limits}

`pack_matrices_per_wg` is bounded by local memory, the work-group width and the cap; the test has one row where each binds
alone. The 8-lane rows are load-bearing: at 32 lanes a helper that ignored `max_pack` would pass.

### The shipped ceilings, pinned in both scales {#the-shipped-ceilings-pinned-in-both-scales}

At 97,280 B (`tests/resident_capacity_tests.cc`). Advertised is what `can_run` admits; resident is what a blocked driver's leaf can
hold.

| type | potrf adv / res | getrf adv / res | geqrf adv / res (elements) |
|---|---|---|---|
| float | **77** / 155 | **77** / 155 | **11,776** / 24,320 |
| double | **54** / 109 | **54** / 109 | **5,888** / 12,160 |
| complex\<float\> | **54** / 109 | **54** / 109 | **5,888** / 12,160 |
| complex\<double\> | **38** / 77 | **38** / 77 | **2,944** / 6,080 |

## potrf: the tiny tier {#potrf-the-tiny-tier}

`potrf_tiny.cc`: one matrix per `SubGroupPartition<N>`, \f$N \in \{8, 16, 32\}\f$. Lane `r` owns row `r` in a compile-time `D rA[N]`; every
cross-lane value is a sub-group shuffle. Zero local memory, zero barriers, zero static shared.
`potrf_tiny_max_n<T>()` is 32 (16 for cdouble).

### The tiny potrf window {#the-tiny-potrf-window}

`t_vendor / t_tiny`, batch 65536 (fp64: 32768):

| n | 1 | 2 | 8 | 9 | 12 | 16 | 17 | 32 |
|---|---|---|---|---|---|---|---|---|
| float L | 3.92 | 5.02 | **10.64** | 3.02 | 3.74 | 3.07 | 2.06 | 2.91 |
| cfloat L | 3.43 | 4.34 | **7.43** | 2.10 | 1.57 | 1.62 | 1.23 | 1.30 |
| double L | 0.715 | 1.158 | **3.956** | 0.865 | 1.145 | 1.505 | 0.548 | 0.768 |
| cdouble L | 0.709 | 1.291 | **4.892** | 0.882 | 1.167 | 1.545 | — | — |

float and cfloat win at every order the tier holds; the \f$N = 32\f$ bucket collapses double from 17. Upper wins every cell,
because cuSOLVER's Upper is about 2x its Lower.

### Register probe (tiny tier) {#register-probe-tiny-tier}

Every cell has frame 0 and spill 0; registers at \f$N = 8 / 16 / 32\f$: float 54 / 64 / 78, double 70 / 82 / 104, cfloat 64 / 112 / **166**,
cdouble 84 / 128. `kTinyWorstProbedRegs = 176` with a `static_assert` makes widening the work-group a compile error.

### The shared tiny-tier invariants {#the-shared-tiny-tier-invariants}

`src/kernels/common/tiny_device.hh` is shared by the potrf, getrf and geqrf tiny tiers. Each invariant breaks silently.

1. **`rA[]` is never dynamically indexed or passed by reference**; helpers touch it only under `#pragma unroll` with
   compile-time bounds. A data-dependent `break` moves `rA` to a stack frame; predicate instead (`col_live`). Writes under a
   failure predicate are selects; `complex<double>` needs the component-wise `tiny_native::tiny_select`. Only the register
   probe sees a violation: the gate is frame 0 AND spill 0, never a green suite.
2. **`N` must divide the sub-group**: `SubGroupPartition<P>` bases a chunk at `(lane / P) * P`, hence `{8, 16, 32}`.
3. **Every lane of a partition reaches every partition collective.** Dead partitions load the identity and suppress their
   store; no tiny kernel uses `if (prob_id >= nb) return;`. On sm_89 this is guarded by source text only.

Also: a lane guard belongs inside a collective; complex values shuffle as two reals; `c <= lane` keeps the other
triangle untouched; `tiny_partition_id`'s `sg_id *` term is load-bearing (`TinyPackedBatchMatchesSolo`).

### The CTA comparison is elementwise, not bit-exact {#the-cta-comparison-is-elementwise-not-bit-exact}

The compiler contracts `a - b*conj(c)` into an FMA on one side only, so the test asserts an elementwise \f$8\varepsilon\f$ bound. The bit-exact
oracles are tiny-versus-tiny (`TinyPaddingIsInert`, `TinyPackedBatchMatchesSolo`).

### What the geometry test can and cannot check {#what-the-geometry-test-can-and-cannot-check}

`TinyLaunchGeometryIsReported` checks the work-group width and that the bucket is the tightest of 8/16/32 that holds `n`. It
cannot check a pinned `S`: hook and launcher share one helper, so such a check cannot fail.

## The LPanel tier {#the-lpanel-tier}

`src/ops/potrf/kernels/potrf_lpanel.cc` launching `device::detail::potrf_blocked_run<alg::LeftLooking>`: a left-looking, thread-per-row panel kernel. One
work-group holds an \f$n \times \mathrm{NB}\f$ panel in local memory, factors it in place, and re-reads factored columns from global
memory. `NB = 8` for every type, `NB = 16` float only. Upper is refused by `can_run`.

```
slm_per_matrix(n, NB, sizeof(T)) = (n*NB + NB*NB) * sizeof(T) + 256
```

The 48 KB band applies to the total request. The ceiling is the smaller of the local-memory slice and `MAX_WORK_GROUP_SIZE`;
an order above the work-group size is a silent race, because lane `row` carries registers across the `k` loop.

| | float | double | cfloat | cdouble |
|---|---|---|---|---|
| advertised (4 blocks/SM) | **744** | **368** | **368** | **180** |
| resident (1 block/SM) | 1024 (wg) | 1024 (wg) | 1024 (wg) | 750 |
| `NB = 16` advertised | 360 | — | — | — |

### Why LPanel may pack on work-group barriers {#why-lpanel-may-pack-on-work-group-barriers}

`potrf_cta.cc` packs `G > 1` only at `L == 32`, where its barriers are sub-group barriers. LPanel packs on work-group
barriers deliberately: every barrier in `alg::LeftLooking` (`BlockedLeft`) is a top-level `group_barrier(it.get_group())`, and a failed
item is a predicated skip. Hence:

- **No early return and no shortened `n`.** A dead slot runs the whole body with stores suppressed (`store`); `n = 0`
  would skip barriers and hang the group.
- **B6 is required:** the panel-end store writes columns the next panel's staging reads from other work-items
  ([open debt 4](#potrf-open-debts)).

### LPanel register gate {#lpanel-register-gate}

Per lane, \f$3\,\mathrm{NB}\f$ scalars: 24 for real types, 48 for cfloat, 96 for cdouble. A source count; not probed.

### The measured LPanel window {#the-measured-lpanel-window}

`vendor_ms / arm_ms`: LPanel led float 37..256 (\f$n = 64\f$ 1.89-2.23, minimum 1.28) and cfloat 33..256 (\f$n = 64\f$ 1.60-1.87). Measured
on an earlier kernel version.

### The pivot-cell WAR race {#the-pivot-cell-war-race}

Every lane reads the pivot at the top of column `i`; the lane owning that row then overwrites it with \f$\sqrt{d}\f$. A warp that
runs ahead publishes the root before a slower warp reads the pivot. **Fix:** `B3b`, a work-group barrier between the read and
the scale. Guard: `PanelStoresArePublishedAtSaturatingBatch` (batch 1024; 512 is not enough).

### Armed breaks (R9) — LPanel {#armed-breaks-r9--lpanel}

Red: deleting `B3`, dropping `dev_conj` when staging `sB` (complex only), dropping `ok &&` from the failure test. Green: deleting `B6`
([open debt 4](#potrf-open-debts)), and giving a dead packed slot `n = 0` instead of `store = false`. A NaN poison cannot see a
write computed from the NaN it read: use a finite sentinel and bit-equality.

## The tiled tier {#potrf-the-tiled-tier}

`src/ops/potrf/kernels/potrf_tiled.cc`, for one or a few large matrices, where `blocked` spends its time launching: two launches per
32 columns, each over many work-groups. *Solve* takes 32 rows of the panel to a group; *update* takes one 32 x 32 tile of the
trailing triangle to a group, and the first tile's group then factors it. Inside a group every item factors the 8 x 8 corner for
itself instead of waiting for each pivot. After a failed pivot the item's later launches return at once.

Measured on an RTX 4090 (ms, one matrix, lower triangle, 2027-01-02):

| n | float `tiled` | other native | cuSOLVER | cfloat `tiled` | other native | cuSOLVER |
|---|---|---|---|---|---|---|
| 64 | 0.026 | 0.036 | 0.022 | 0.028 | 0.049 | 0.023 |
| 128 | 0.053 | 0.069 | 0.033 | 0.061 | 0.144 | 0.038 |
| 256 | 0.110 | 0.208 | 0.058 | 0.127 | 0.486 | 0.068 |
| 512 | 0.223 | 0.565 | 0.109 | 0.261 | 1.02 | 0.130 |
| 1024 | 0.455 | 1.40 | 0.246 | 0.555 | 2.93 | 0.295 |
| 2048 | 1.11 | 3.73 | 0.514 | 1.53 | 9.60 | 0.706 |
| 4096 | 4.35 | 12.0 | 1.46 | 7.11 | 35.0 | 2.64 |

With 4 matrices it takes 0.56 to 0.93 of cuSOLVER's time from \f$n = 64\f$ to 2048. It stops paying when the batch alone fills the GPU:
with 256 float matrices `lpanel` or `blocked` is faster from \f$n = 100\f$, up to 1.9 times. Blocks of 64 columns were slower from
\f$n = 100\f$ on, up to 1.5 times.

## The fused potrs solve {#the-fused-potrs-solve}

posv's `cta` family runs the public `potrf`, then **one** kernel for both triangular solves (`potrs_fused_dispatch` in
`getrs_fused.cc`), sharing getrs's resident-RHS capacity. Against the vendor at \f$\mathrm{nrhs} = 1\f$, \f$n = 64\f$ it took float from
0.59 to **2.07** and cfloat from 1.18 to **4.56**. `FusedSolveArmSolvesOnBothTriangles` pins potrf to `native`: cuSOLVER's Upper
overwrites the other triangle and would hide a wrong-triangle read.

## The posv tiny launch bound {#the-posv-tiny-launch-bound}

`posv_tiny_min_blocks` holds the swept minimum of blocks per SM: float 16, cfloat 8 (16 is 2.3x slower at \f$N = 32\f$). fp64 is
uncapped and unmeasured.

## The posv local-memory transpose {#the-posv-local-memory-transpose}

`posv_tiny` uses finer column buckets (`{12, 16}`, `{20, 24, 28, 32}`) and local memory for the two cross-lane reads that scale with
`n`: the Cholesky column and the backward-solve transpose (local memory may be indexed dynamically; registers may not).
The factor is bit-identical to `potrf_tiny`. cfloat above \f$n = 24\f$ at nrhs 1-2 is better on `cta` (n=32: 2.78 vs 3.12 over vendor);
float tiny is 1.3-3.5x CTA everywhere.

### posv: the backward solve costs a transpose {#posv-the-backward-solve-costs-a-transpose}

Lane `r` holds row `r` of \f$L\f$; the backward solve \f$L^{H} x = y\f$ needs the column \f$L_{ir}\f$, which no lane holds. A
shuffle transpose costs \f$N(N-1)/2\f$ shuffles (496 at \f$N = 32\f$), so it goes through [local memory](#the-posv-local-memory-transpose).

## The fused posv tier {#the-fused-posv-tier}

`src/ops/posv/kernels/posv_tiny.cc`: one launch for \f$AX = B\f$, Hermitian positive-definite \f$A\f$, `n <= 32` (16 for
cdouble), `nrhs <= 4`. It runs `potrf_tiny`'s recurrence, then both solves with `L` in registers; zero barriers apart from
the sub-group ones above. `can_run` drops it at `nrhs > 4`; those rows run `cta`.

### The measured posv window {#the-measured-posv-window}

`t_blocked / t_tiny`, batch 8192-32768: float 3.76-21.84, cfloat 1.29-11.94, double 3.69-10.76, cdouble 3.08-7.24. Measure a flip
against the arm it replaces: against a vendor-pinned composition cfloat \f$n = 9\f$ looks like a loss (0.79).

### posv tiny-tier register bound: assumed, then measured {#the-posv-tiny-tier-is-not-register-resident-for-cdouble}

`posv_tiny.cc` declares `kWorstRegsPerThread = 255`, the ISA ceiling. Two instantiations are not register-resident:
`PosvTinyKernel<complex<double>, 16, 4>` (255 registers, 96 B frame, 184 B spill) and `<complex<float>, 32, 4>` (149, 256 B frame). It
is not a launch abort, only spill traffic, never timed.
