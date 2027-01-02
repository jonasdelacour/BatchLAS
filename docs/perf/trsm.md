# TRSM {#perf_trsm}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2 · measured 2026-08-19/20

The native batched `trsm` kernels on the GPU and the numbers behind them. How one is chosen: @ref design_rules_and_race.

> **Warning:** the grids below were measured before the [group barrier](#the-missing-group-barrier) was added on 2026-08-21.

## Choices

| spelling | what it is | limits |
|---|---|---|
| `cta` (V1) | one work-group per matrix, one work-item per right-hand side | order up to 32 |
| `sg_left` | [the sub-group Left kernel](blackwell.md#trsm-sub-group-left-kernel) | `Side::Left`, order up to 32 |
| `blocked` (V2) | V1 on the diagonal blocks, the public `gemm` for the rest | none |
| `vendor` | `backend::trsm_vendor` | |

`q` is `B.cols()` for `Side::Left` and `B.rows()` for `Side::Right`. A masked batch is refused. trsm takes no workspace. The sm_120
result is on the [Blackwell page](blackwell.md#trsm-on-sm_120-result).

### Tuning knobs and environment {#tuning-knobs-and-environment}

`BATCHLAS_TRSM_OUTER_NB` is V2's outer block width: default 128 for `Side::Left` and 32 for `Side::Right`, rounded down to whole CTA
blocks. It is read per call, never latched, so an A/B harness measures both arms.

## Design: V1, V2 and the canonical fold {#design-v1-v2-and-the-canonical-fold}

**V1** (`cta`): one work-group per matrix and rhs slice, one work-item per independent solve. The
solution lives in registers as `T x[N]`; the canonical triangle is staged once into SLM and broadcast.
The 24 `(side, uplo, transA, diag)` cases fold into one recurrence through `canonicalise()`
(`src/ops/trsm/trsm_canonical.hh`, shared with `sg_left`), index map `rho(s) = fwd ? s : order-1-s`.
Buckets are \f$N \in \{8, 16, 32\}\f$.

**V2** (`blocked`): a host-side two-level driver. The outer level blocks at `OUTER_NB` and issues a trailing GEMM; each outer panel
is solved by an inner `nb = 32` loop of V1 calls. The crossover at 32 is a capacity limit, not a tuned choice.

V1's work-group ladder takes the first of `{256,128,64,32}` with enough groups to fill the device, skipping a width that leaves
over half its lanes idle ([ladder cap](blackwell.md#trsm-v1-ladder-cap)).

### The register gate and the CTA capacity {#the-register-gate-and-the-cta-capacity}

The gate: stack frame == 0, 0 spill bytes, and the per-sub-partition bound `ceil(warps/4)*32*regs <= 16384`
([LU page](lu.md#the-register-cap-that-binds-is-per-sub-partition)). Measure with
`scripts/register_probe.sh out.log '' batchlas_extensions_level3`; a per-file `-Xcuda-ptxas -v` log reports no spill whatever the
kernel does.

| type | \f$N=8\f$ | \f$N=16\f$ | \f$N=32\f$ | regs \f$\times 256\f$ at \f$N=32\f$ |
|---|---|---|---|---|
| float | 44 | 76 | 114 | 29,184 |
| double | 59 | 101 | 153 | 39,168 |
| complex\<float\> | 50 | 86 | 148 | 37,888 |
| complex\<double\> | 74 | 138 | 226 | **57,856** |

**Read the frame column, not the spill column:** \f$N=64\f$ has zero spill but a 256 B (float) / 512 B (double) frame, i.e. `x[]` in
local memory ([rejected](#rejected-the-n64-cta-bucket)).

### The `Side::Left` staging tile {#the-sideleft-staging-tile}

For `Side::Left`, thread `u` owns column `u`, so a warp's reads at step `s` are `ldb` apart: 31 sectors per load. Staging a tile in
local memory takes float \f$n=32\f$, \f$q=1024\f$, batch 512 from 0.517 to 0.145 ms. It is gated to the real types
(`trsm_stage_left`): for complex it moves `x[]` into local memory and gains nothing. Row stride `NB_STAGE + 1` keeps the read-out
conflict-free.

### The two-level blocked driver {#the-two-level-blocked-driver}

With a single `nb = 32` level every trailing GEMM has one dimension pinned at 32, too little arithmetic per byte.
`OUTER_NB = 128, nb = 32` cuts B traffic at \f$n=512\f$ from 5.7x to 4.0x of ideal. Float, worst cell per order, vendor / native:

| order | Left nb32 | nb64 | nb128 | nb256 | Right nb32 | nb64 | nb128 | nb256 |
|---|---|---|---|---|---|---|---|---|
| 128 | 1.18 | 1.10 | 1.20 | 1.17 | 1.00 | 0.96 | 1.00 | 0.98 |
| 256 | 0.75 | 0.78 | **0.87** | 0.75 | **1.01** | 0.94 | 0.83 | 1.01 |
| 512 | 0.58 | 0.74 | **0.76** | 0.75 | **1.07** | 0.92 | 0.82 | 0.91 |

Shipped: 128 for Left, 32 for Right. Float evidence applied to all four types; `double` and `complex<double>` were never swept.

## The measured grid {#the-measured-grid}

Ratios are `vendor_ms / native_ms`; **>1 means native is faster**. Over orders 8-256 and `q` 256-4096, native won every saturated
`double` (1.39-9.62x), `complex<double>` (1.20-4.66x), `complex<float>` and float/Right (1.54-4.59x) cell. At batch 1 it loses for
both real types at order \f$\ge 32\f$ (0.229-0.852x).

### The final grid after the routed trailing GEMM {#the-final-grid-after-the-routed-trailing-gemm}

Worst clean cell per order:

| | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|
| float Left | 1.60 | 1.72 | 1.69 | 1.65 | 1.42 | 1.25 | 1.21 |
| float Right | 1.62 | 2.37 | 2.23 | 2.01 | 1.60 | 1.23 | **1.00** |
| complex\<float\> Left | 1.05 | 1.41 | 2.64 | 4.69 | 11.21 | 16.62 | 51.70 |
| complex\<float\> Right | 1.01 | 1.03 | 1.35 | 1.90 | 8.49 | 15.31 | 19.64 |

223 of 224 clean pairs win. V2's trailing update must go through the public `gemm` (`TrsmTrailingGemm<T>` is mandatory): a direct
kernel call bypassed gemm's choice and lost up to 1.7x at \f$n=512\f$. Its operands are sub-views carrying the parent's `ld`
([the strided-ld defect](gemm.md#the-strided-ld-defect-and-the-routing-fix)).

## Negative results {#trsm-negative-results}

| Alternative | Result | Verdict |
|---|---|---|
| Cooperative CTA solve (several lanes per right-hand side) | Float Left worst cell at order 64 1.48 -> 0.39x, order 128 1.18 -> 0.80x | Rejected |
| Diagonal-block inversion | Any residual constant above ~2 flips Chol2 from recovering to not | Rejected before building |

### Rejected: the N=64 CTA bucket {#rejected-the-n64-cta-bucket}

Float \f$N=64\f$ has a 256-456 B frame with zero spill. There is deliberately no \f$N=64\f$ bucket; `smallest_bucket_ge` returns 0 above 32.

### Rejected: `OUTER_NB` of 128 for `Side::Right` {#rejected-outer_nb-of-128-for-sideright}

It regresses orders 256 and 512 from 1.01 and 1.07 to 0.83 and 0.82 ([sweep](#the-two-level-blocked-driver)).

## Correctness findings

### The missing group barrier {#the-missing-group-barrier}

V1 staged the triangle into SLM, then lane `s` read a value written by another lane with no barrier. Without the barrier 127 of 128
items are wrong. It hid because every trsm test ran \f$\mathrm{wg} = 32\f$, a single sub-group in lock step. Guard:
`TrsmNativeBlocked.MultiSubGroupWorkGroupStagesItsTriangleCorrectly`.

### The bucket ladder that truncated {#the-bucket-ladder-that-truncated}

`smallest_bucket_ge` once mapped an order-33 solve onto \f$N=32\f$ and left B's last row untouched. It now returns 0 and V1 throws
(`TrsmNativeCta.OverCapacityThrowsRatherThanTruncating`).

### Testing traps

- Blocked tests must exceed `OUTER_NB = 128` or the outer level never runs (`TwoLevelPanelStructure`
  uses 129, 256, 300, 384).
- Alpha is applied once: for blocks `i > 0` it arrives through the trailing GEMM's beta. The natural
  `beta = 1` is invisible to any `alpha == 1` test.

## Open debts {#trsm-open-debts}

1. **Every grid predates the barrier.** The only later timings are on the [Blackwell page](blackwell.md#trsm-on-sm_120-result).
2. **`double` and `complex<double>`** were last measured before the staging tile and two-level blocking.
3. **Every complex "vendor" ratio is native against another BatchLAS kernel**: `trsm_vendor` diverts both complex types to a
   sequential per-RHS SYCL substitution, citing unreproduced cuBLAS NaNs.
4. **`MatrixView::operator()(Slice,Slice)` passes the parent pointer array.** V2 passes the parent's `ld` and `stride` at every
   sub-view.
5. **The composed `posv` fallback is 1.5-5.6x slower under Auto than vendor-pinned** (float, n 4-32). Suspect: native trsm at order
   17 costs a fixed amount per batch item independent of q.

## Raw evidence {#trsm-raw-evidence}

Git tag `perf-evidence/vendor-independence`, `experiments/wp3_s9/` to `wp3_s16/`. Sweep CSV GFLOPS uses `n^2 q` for all types; compare
`avg_ms`.
