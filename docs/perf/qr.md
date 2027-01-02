# QR: geqrf, orgqr and ormqr {#perf_qr}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2 · measured 2026-09-10 to 2026-10-24

What bounds the native `geqrf` (`tiny`, `cta`, `blocked`), `orgqr` and `ormqr` (`blocked`) kernels, and the measurements
behind them. How one is chosen: @ref design_rules_and_race. Ratios are `t_vendor / t_native` (above 1 the native kernel
wins) unless stated.

## QR: route arms

| op | `can_run` (correctness only) |
|---|---|
| `geqrf` | Native: no batch mask, GPU with 32-wide sub-groups, homogeneous. `tiny` is square, up to `geqrf_tiny_max_n_for_slm<T>(budget)`; `cta` is `geqrf_cta_fits<T>(m, n, budget)`. |
| `orgqr` | `blocked`: GPU, homogeneous, `n <= m`. |
| `ormqr` | Not complex `Trans`; homogeneous A and C; no batch term ([defect 16](../design/known-defects.md#defect-16-blocked-qr-past-the-grid)). |

`geqrf_cta_dispatch`, `geqrf_blocked_dispatch` and `orgqr_blocked_dispatch` bypass selection. `d.has_sg32` enumerates
`sub_group_sizes`, never `MAX_SUB_GROUP_SIZE`, which accepts a `{64}` device.

### CTA capacity

`cta` holds the whole `m x n` panel in a `local_accessor`. The ceiling is an area, `m*n <= cta_max_elems` (int64), tested by
`geqrf_cta_fits`. The tier divides the 97,280 B budget by `kGeqrfMinBlocksPerSm = 2`
([QR: the occupancy rule](#qr-the-occupancy-rule)):

| type | tier capacity (elems) | square n | residency, whole budget (elems) | square n |
|---|---|---|---|---|
| float | 11,776 | 108 | 24,320 | 155 |
| double, cfloat | 5,888 | 76 | 12,160 | 110 |
| cdouble | 2,944 | 54 | 6,080 | 77 |

Above the tier's area `blocked` serves the shape.

### Block-width evidence

`geqrf` and `orgqr` compute their own block width, clamped to `k = min(m,n)`: **16 for double, 32 otherwise**; multiples of 16,
never below 32 for complex, whose GEMM needs it. `ormqr` on an identity, vendor-free, \f$n = 1024\f$ batch 64, median ms:

| nb | float | double | cfloat | cdouble |
|---|---|---|---|---|
| 16 | 45.36 | **123.65** | 101.53 | 1547.54 |
| 32 | **36.82** | 135.65 | **81.54** | **1061.24** |
| 128 | 83.04 | 303.45 | 296.93 | 1936.75 |

### CTA vs blocked crossover

Vendor-free, the crossover is between \f$n = 96\f$ (1.29) and 112 (0.82) for float and near 48 for double; for the complex types
CTA wins wherever it fits. Above about 50 KB the tile allows one work-group per SM, and the barrier chain has nothing
to overlap.

### QR: the vendor baseline

cuBLAS `geqrfBatched` is latency-bound, so native pulls away with \f$n\f$ (\f$n = 1024\f$ batch 128: float 41x, cdouble 4.3x; grid
in [small-n-baseline.md](small-n-baseline.md#geqrf)).

cuSOLVER `orgqr` is not batched: it loops per item with batch-linear workspace (4.6 GB at cdouble \f$n = 64\f$ batch 8192).

### `ormqr` WY `trmm` gate

`wy_trmm_applicable` takes the trmm tile kernel for the WY apply for real types at `ib <= 64` (`BATCHLAS_ORMQR_WY=gemm|trmm` pins
it). gemm / trmm: float 1.006-1.046x, double 1.004-1.016x, cfloat 0.944-0.995x.

## QR: negative results

| Alternative | Result | Verdict |
|---|---|---|
| Optimise the panel factorisation | panel is 2.5-10.6% of GPU time at \f$n \ge 256\f$; trailing GEMMs about 71% (transposed Tiled16 GEMM 47-70%) | refuted; panel is 100% only in the FP64 CTA tier |
| Specialise `orgqr` for the identity | fill and copy-back are about 11% at float \f$n = 1024\f$ | at most 1.5x |
| Close the complex deficit in `blocked` | the cost is G1, the transposed GEMM (4.81x / 4.99x / 3.12x for float / cfloat / cdouble vendor-free) | needs a transposed wide-scalar or register GEMM |

## Correctness findings

### The 48 KiB launch hole

A resident-leaf launch asking for exactly 49,152 B of local memory fails in the CUDA backend (`CUDA_ERROR_INVALID_VALUE`)
whenever the body contains a group algorithm. The attribute is sticky per `CUfunction`, so an earlier larger launch hides
it: `GeqrfTest.ResidentLeafLaunchHoleAt48KiB` must be the first test in its file. `geqrf_cta.cc` pads the band 47,104-49,664 B
to 49,920 B. Kernels that must avoid static shared use hand-rolled butterflies, never `reduce_over_group`.

### A residual test cannot guard a convention

A phase-preserving `larfg` sign in place of LAPACK's real beta leaves every residual green: still a valid QR, not the one
`ormqr`, `orgqr` and cuSOLVER expect. `ConventionMatchesReferenceLapackWithoutAVendor` (an independent host `xGEQR2`) and
`NativeFactorMatchesTheVendorElementwise` guard it. `zgeqr2` applies `conj(tau)`, invisible on real types.

### tau is checked by backward error, not elementwise

`tau`'s forward error follows the reduction order, not the reflector's quality: the worst over 96 seeds is 257 eps on one
correct body and 527 eps on another. So the test judges the backward error and orthogonality, and keeps only an
elementwise sanity bound of 1024 eps on `tau`; a convention break moves `tau` by O(1) and stays red.

### The `orgqr_buffer_size` latent defect

A zero native workspace is a legitimate answer (the CTA tier reports it), so the size query must not read 0 as "no native
tier". It returns exactly the chosen family's need.

### ormqr: one route resolution for the call and its size query

`ormqr` and `ormqr_buffer_size` make one choice from the same inputs, so the queried bytes are the bytes the call checks.
`block_size_hint` exists because `ormqr_block_size_for_n` is keyed on `A.rows()`, wrong for a tall skinny panel; it is
clamped to `[1, k]`.

### Break sweeps

- Dropping `conj(tau)` in the panel apply is red for complex only; `T^H` to `T` in the WY update is red in `blocked` only.
- Breaks in the batch stride or `ld` leave item 0 right: check every item.
- `std::max(0.0, NaN)` returns 0: a checker built on it passed `tau = -12345`.
- Dropping the last reflector is green on square real matrices (LAPACK's \f$1 \times 1\f$ `tau` is 0): a short-final-panel test needs
  `m > n`, a middle panel or complex.
- The barrier between reads of `A(j,j)` and the beta write stays red on nothing; the SYCL memory model requires it.
- `tests/orgqr_tests.cc` pins no route, so it discriminates kernel breaks only vendor-free.

## QR: L2 batch chunking {#qr-l2-batch-chunking}

The blocked geqrf, orgqr and ormqr drivers can run the batch in parts of `tuning::blocked_chunk_items` items. Callers that
size once at their largest operands (sytrd, band_reduction) make each driver halve its chunk until a part fits, so the
ormqr facade skips its workspace check for `blocked`.

**Rule:** `GEQRF_`, `ORGQR_` and `ORMQR_BLOCKED_L2_CHUNK_PERCENT` = 0 (no L2 chunking). Every part is capped at `max_groups_yz / 2` items
(`src/select/grid_chunk.hh`); without the cap a batch past the grid left items unfactored
([defect 16](../design/known-defects.md#defect-16-blocked-qr-past-the-grid)).

geqrf and orgqr lose at every percent (1.08-1.87x). ormqr alone wins at 150% (0.85), but its callers then lose 1.02-1.48x.

## Open debts

1. **The CTA/blocked crossover is one occupancy target, not a per-type area**: it lands 4-28% below the measured crossover
   (worst: cfloat \f$128 \times 48\f$, where CTA is 1.9x faster).
2. **`geqrf_panel_wg(n, max_wg)` never looks at `m`**: at double \f$n = 64\f$ most work-items idle through a 256-wide reduction.
3. **`ormqr`'s width ladder is float-only and keyed on `A.rows()`**, costing 1.11-1.55x for the other types.
4. **The `!dev_is_zero(r)` half of the reciprocal guard is untested** (needs input about \f$10^{308}\f$).
5. **`geqrf_buffer_size_bound`** reserves the blocked layout even where `cta` runs.

## Raw evidence

Git tag `perf-evidence/vendor-independence`, `experiments/wp5_qr/`; later rows in `benchmarks/results/` (`p5_*`, `p7_occupancy_geqrf_tall.csv`).

## The shipped `orgqr` ceiling

Native wins every measured cell up to \f$m = 512\f$ (minimum 2.54x). Above it, at \f$n = 1024\f$, cfloat is 0.82x and cdouble 0.78x, and
at \f$n = 2048\f$ every type but double loses. Grid: [small-n-baseline.md](small-n-baseline.md#orgqr).

## The `geqrf` order floor and the tall-panel clause

Native overtakes the vendor on square shapes at 64 for float (1.71), 48 for cfloat (1.74), 76 for double (1.26) and 256 for
cdouble (1.50). Tall panels cross earlier: \f$128 \times 32\f$ reads 2.23 / 3.79 / 0.68 / 0.68 (float / cfloat / double / cdouble), and
\f$512 \times 64\f$ 3.18 / 4.10 / 2.37 / 1.73.

## QR: the occupancy rule

`geqrf_cta_max_elems_for_slm<T>(budget, min_blocks_per_sm)` divides the budget by an occupancy target before converting to
elements. `geqrf` uses 2, not `resident::kMinBlocksPerSm = 4`: its alternative is the multi-launch blocked driver. At target
4, cfloat \f$64 \times 64\f$ is 1.83x slower and float \f$96 \times 96\f$ 1.14x.

### Settling the target on the tall panels

At target 2, CTA wins no cell that the clamp moves to `blocked`, except a few early ones (cfloat \f$128 \times 48\f$); target 1 costs
float \f$224 \times 64\f$ to \f$160 \times 96\f$ 1.42-1.49x. `GeqrfTest.OccupancyTargetIsPinned` fails if the value moves.

`geqrf_blocked_debug_params<T>(ctx, m, n)` packs nb in the low 16 bits and the leading panel's leaf in the high 16
(`1` resident, `2` global), like `getrf` ([lu.md](lu.md#one-spelling-per-ceiling)).

### QR: the panel leaf is not the tier ceiling

`geqrf_cta_fits` is the tier's predicate (occupancy-scaled); `geqrf_leaf_fits`, used by the blocked driver, is residency at the
whole budget. Only the resident leaf can reach the 48 KB hole.

`geqr2_panel_device` is templated on `device::Scope`; under `Scope::Sub` (packed panels, `m <= 32 && n <= 32`) barriers and reductions are sub-group butterflies (`geqrf_sg_max`, `geqrf_sg_sum`), 1.2-5.0x faster.

## The tiny tier (WP6 / P1): square n <= 32 in registers {#the-tiny-tier-wp6--p1-square-n--32-in-registers}

`geqrf_tiny.cc`: one matrix per `SubGroupPartition<N>`, \f$N \in \{8, 16, 32\}\f$; lane `r` owns row `r` in `D rA[N]`; a work-group is two
sub-groups. One reduction per column, Householder scalars recomputed in every lane, trailing update through one local
tile.

### The tiny ceiling predicate

`geqrf_tiny_max_n_for_slm<T>(budget)` is the one ceiling predicate: 32, and 16 for `complex<double>`; 0 when no bucket fits. It
walks buckets with a `break`, so the range stays contiguous.

### The tiny tier register table

`scripts/register_probe.sh out.log '' batchlas_extensions_cta`; **the third argument is load-bearing** (the default target
contains none of these kernels and reports clean).

| T | N | C | registers | blocks/SM |
|---|---|---|---|---|
| float | 8 / 16 / 32 | 8 / 16 / 32 | 64 / 91 / 142 | 16 / 10 / 7 |
| double | 8 / 16 / 32 | 8 / 16 / 16 | 84 / 124 / 193 | 11 / 8 / 5 |
| cfloat | 8 / 16 / 32 | 8 / 16 / 16 | 72 / 128 / 168 | 14 / 8 / 6 |
| cdouble | 8 / 16 | 8 / 8 | 110 / 162 | 9 / 6 |

Zero spill, zero stack frame, at least four blocks/SM. The table is `GeqrfTinyRegs<D>` in `geqrf_tiny_device.hh`, the single
source: the chunk rule reads it and a `static_assert` gates each cell. ptxas allocates in banks of eight, so round first.

### The launch shape: 64 work-items, not 128

The `local_accessor` is linear in matrices per group, so a wider group amortises nothing.

### The chunk width, and the one cell that is pinned

C is the largest of {N, N/2, N/4} that registers, not local memory, bound; the odd leading dimension `C + 1` avoids bank
conflicts. **double N = 32 is pinned to C = 16**: C = 32 would need 218 registers.

### The stack frame is the gate for this kernel, not the spill counter

`#pragma unroll` is a hint: with 0 spill, double and cfloat N = 32 first showed a 256 B frame because `rA[j]` became a dynamic
index. Every loop indexing `rA` uses `#pragma clang loop unroll(full)`; the compile-time signal is
`-Wpass-failed=transform-warning`.

### The cdouble N=32 cell

Not instantiated, to keep build time down. It is the largest unclaimed cell: cuBLAS takes 5,758 us at batch 8192 against a
283 us DRAM roof.

### Why bit-identity against the CTA route is not the padding test

CTA reduces over 32 lanes, tiny over N, so the last ulp differs. The guard poisons the `ld` pad, stride pad and everything beyond `n` with NaN and checks a finite factor and an unchanged pad.

### Why the elementwise scan is the m x n window only

A whole-buffer scan takes its scale from the poisoned padding (`mk<T>(-9.75e3, 4.5e3)`), is about 1000x looser, and admitted a float disagreement of 0.07.

### The fixture's tolerance floor, and why it is new

`residual_tol` and `orth_tol` are \f$0.5\,(m + k)\,\varepsilon\f$ with a floor of \f$8\varepsilon\f$, because below \f$m + k = 16\f$ the linear term no longer
covers the backward error. `TinyIsNoWorseThanTheCtaRouteAtTinyOrders` requires tiny within **2x** of CTA.

### Break sweeps: the tiny tier

Red: store guard `k < N` for `k < n`; dropping `lane < j` from the `vr` select; dropping `sg_id *` from `tiny_partition_id` (packed item differs from its solo run).

#### The synthesis pass: four more breaks {#the-synthesis-pass-four-more-breaks}

- Deleting one of two sub-group barriers in the chunk body is numerically green on sm_89, and so was an early `return` for
  dead partitions: both rules are guarded by source text (`GeqrfTinySource`).
- Storing `2v` and `tau/4` is red on `tau` against LAPACKE, the only independent `tau` oracle.

### The two partition butterflies

`geqrf_tiny_reduce_fmax` and `geqrf_tiny_reduce_sum` are hand-rolled XOR all-reduces: no `reduce_over_group` exists for
`SubGroupPartition`, and a work-group one emits static shared (the 48 KB hole). Being order-symmetric, every lane can
recompute the Householder scalars without a broadcast.

## The register panel leaf (WP6 / P5) {#the-register-panel-leaf-wp6--p5}

`geqr2_panel_reg_device<D, N>` keeps one panel row per work-item in registers. Shipped for `double` only (\f$N = 16\f$), reached
from the blocked driver inside the height window.

### The register panel leaf width and height table

| scalar | N | registers | max work-group | ptxas | shipped |
|---|---|---|---|---|---|
| `float` | 32 | 168 | 384 | 39.6 s | no |
| `double` | 16 | 136 | 480 | 6.3 s | **yes** |
| `complex<float>` | 32 | 180 | 352 | 46.0 s | no |
| `complex<double>` | 32 | 255 (ceiling) | 256 | 60.5 s | no |

Only double ships because of device-link time: it adds 3.4%, the others 22-33%. Turning a scalar on is `cols = 0` to
non-zero in `GeqrfPanelRegPlan`, which also requires a measured `launch_max_rows`.

### The height ceiling the AOT probe got wrong

The shipped kernel uses more than the standalone 136 registers, so the derived 448-row ceiling aborted the launch.
`GeqrfPanelRegPlan<double>::launch_max_rows = 384` is measured; `RegisterPanelLeafRunsAtItsOwnHeightCeiling` guards it.

### The panel height window

Double, a single \f$m \times 16\f$ panel, `t_blocked / t_reg` at saturated batch:

| panel rows | 16 | 32 | 64 | 128 | 144 | 192 | 256 | 384 |
|---|---|---|---|---|---|---|---|---|
| `t_blocked / t_reg` | 0.98 | 1.09 | **2.17** | **1.10** | 0.89 | 0.74 | 0.48 | 0.38 |

`kGeqrfPanelRegPolicyRows = 128` is the crossover; `geqrf_panel_reg_preferred` is the policy, `geqrf_panel_reg_fits` the capability.
Through the driver: \f$n = 64\f$ 1.40, 128 1.18, 192 1.07, 512 1.01.

### The double order floor moves to 76 {#the-double-order-floor-moves-to-76}

With the register leaf, square double beats the vendor from \f$n = 76\f$ (1.24-1.26; \f$n = 72\f$ 1.09-1.11) instead of 96, and reads
2.23 at 128 and 5.01 at 512.

### QR: the register leaf A/B

`BATCHLAS_GEQRF_LEAF = auto | reg` selects the panel leaf per call. A null A/B is what a dead pin looks like: confirm the
kernel name before reading a ratio.

## The tiny `geqrf` window {#the-tiny-geqrf-window}

Against the vendor at batch 32768, a win being at least 1.11:

```
float             4 <= n <= 16,  21 <= n <= 32
complex<float>    5 <= n <=  8,  11 <= n <= 16,  24 <= n <= 32
double, cdouble   loses
```

The holes are the bucket fill penalty: every order in a bucket runs the bucket's trip count, so 17..20 and the bucket
bottoms lose (float 16 / 17: 3.711 / 0.812). Do not tidy them away. double is 0.33-0.95x at \f$8 \le n \le 28\f$.

### A measurement caveat that is part of the result

`rel_sd` does not detect a foreign process on the GPU: one contaminated cell read 0.148x instead of 1.067x and passed the
10% gate. Only `benchmarks/gpu_guard.sh` does.

### The native tiny tie-break

Without a vendor, `tiny` also fills the window's gaps (float 3: 1.61 against 0.54 for CTA); cfloat 17..21 is better on `cta`.

## QR: the shared WY machinery in larft_wy.hh

`src/kernels/common/larft_wy.hh` holds `larft` (the \f$i_b \times i_b\f$ T factor, Forward/Columnwise) and `pack_v` (the unit-lower V panel), shared by `ormqr_blocked.cc`, `geqrf_blocked.cc`, `ormbr.cc` and `sytrd_sy2sb.cc`.

### larft_wy.hh: why the WY helpers are shared

`larft` is the device LA `device::larft`. It needs 32-wide sub-groups; elsewhere `larft_forward_columnwise_batched` throws
`batchlas::unsupported`.

### larft_wy.hh: pack_v indexes the row fastest

`sycl::id<3>` makes dim 2 fastest and the operands are column-major, so the row goes in dim 2; worth 1.06-1.20x on `orgqr`.

## geqrf wide shapes, m less than n {#geqrf-wide-shapes-m-less-than-n}

A wide `geqrf` writes the \f$k = m\f$ reflectors below the diagonal and applies \f$Q^H\f$ to every column, so \f$R\f$ is upper trapezoidal
\f$m \times n\f$; tau holds `min(m, n)` per item. `cta` and `blocked` take any \f$m \times n\f$; `tiny` is square-only. `orgqr` and `ormqr` consume
the leading \f$m \times m\f$ reflector block.

Native beats cuSOLVER in nearly every measured cell (2.2x at \f$48 \times 64\f$ batch 1024 to 132x at \f$128 \times 8192\f$ batch 128). Stopping
the trailing update at column m turns only the wide tests red (`GeqrfTest.WideFactorsTheWholeMatrix`).
