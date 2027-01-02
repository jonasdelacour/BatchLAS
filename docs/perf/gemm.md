# GEMM {#perf_gemm}

> **Status:** current · RTX 4090 (sm_89) and RTX PRO 6000 Blackwell Max-Q (sm_120, threadripper02), CUDA 13.2, /opt/dpcpp-cuda

Which gemm kernels exist, why each one looks the way it does, and the measurements behind it. How one is
chosen for a call: @ref design_rules_and_race.

On sm_120, over every shape timed on 2026-10-21, the best native kernel took 0.84 (float) and 0.86
(complex<float>) times cuBLAS's time (geometric mean) and lost by over 5% on 4% of the cells: skinny strided float
shapes, and complex<float> NT and NC at middle sizes. Ratios on this page are native time / cuBLAS time in the same
run where below 1 is a win, unless written with ×, where above 1 is a win. FP64 is not tuned on these 1:64 cards.

## GEMM: what ships

### Choices (flat selection, P3.4)

The vocabulary is `src/ops/gemm/choice.hh`, in tie-break order. `src/ops/gemm/gemm.cc` validates the views, calls
`select::run` and launches one kernel from `src/ops/gemm/kernels/gemm_kernels.cc`. `can_run` is correctness only:
every register and wide tile hard-wires its transpose form, so a form it does not instantiate is refused there (a
silent wrong answer otherwise).

| spelling | launcher | scalars | `can_run` beyond the common term |
|---|---|---|---|
| `direct` | `gemm_direct`, one work-item per C element | all | `max_wg >= 64` |
| `tiled` | `gemm_tiled`, 16×16 shared tile | all | `max_wg >= 256` |
| `small` | `gemm_small`, `small_batched.hh` | all | `small_fits`: `max(m,n,k) <= small_max_dim<T>()` (64; 32 for 16-byte scalars), `max_wg >= small_wg` (128; 144 or 196 for float NN 33..56), sub-group 32 except on the float NN tiled leg, `small_slm_bytes` within `slm_budget_for(wg)` |
| `reg:m=..:n=..:k=..:u=..` | `gemm_reg`, register-tiled | float | a `reg_configs` entry, `reg_form` (the form is instantiated), `max_wg >= threads()`, `slm_bytes()` within `slm_budget_for(threads)` |
| `wide:m=..:n=..:k=..` | `gemm_wide`, 16-byte-granule tiles | all (`wide:m=128:n=128:k=8` complex<float> only) | a `wide_configs` entry, `wide_serves<T>` (a complex form listed exactly; a real `T` served by the C build), `max_wg >= threads()`, `wide_slm_bytes<T>` within `slm_budget_for(threads)` |
| `splitk:m=..:n=..:k=..:s=..` | `gemm_splitk`, a wide host tile over s k-slices plus a reduction ([WP-L](#gemm-wp-l-global-split-k-over-the-transposed-wide-tiles)) | all | \f$s \in \{2, 4, 8\}\f$, `s <= max_groups_yz`, a `splitk_host` row serving the form, the host's work-group and local-memory terms, \f$\mathrm{ldw} \times n \le \mathrm{INT\_MAX}\f$, partials \f$\le\f$ `scratch_budget / batch` |
| `vendor` | `backend::gemm_vendor` | all | `has_vendor` and no batch mask |

The common native term: the device is a GPU or has no vendor (`natives_run_on`: a CPU queue keeps the host BLAS,
maintainer decision), `native_serves_precision`, \f$m, n, k \gt 0\f$, \f$\mathrm{batch} \ge 1\f$, no heterogeneous operand. Every native
honours a batch mask. Candidate counts (`candidates<T>()`): float 43, double 30, complex<float> 31, complex<double>
30, each with 18 `splitk` (six hosts × three s).

#### Batch above the grid-z cap {#gemm-batch-chunking}

`direct`, `tiled`, `reg` and `wide` put the batch in SYCL dimension 0 = CUDA grid z (65535, `kMaxGridBatch`).
`launch()` runs them on consecutive chunks of at most `max_groups_yz` items, and `splitk` on chunks of
`max_groups_yz / s` (its grid is batch × s); `small` is 1-D. Chunks are disjoint strided sub-batches, and an
out-of-order Queue is drained before the last Event returns.

**Precision** (`native_serves_precision<T>`). `Default` and the scalar's own precision (F32 for float and
complex<float>, F64 for the double scalars) are exact on every native. F16, BF16 and TF32 on a single-precision
scalar only permit a less accurate product: a vendor build sends them to the vendor, a vendor-free build answers at
full precision. Any other pair is refused everywhere.

**Forms**, after the real-scalar C→T fold:

| choice | forms instantiated |
|---|---|
| `direct`, `tiled`, `small` | any |
| `reg:m=32:n=32:k=8:u=1`, `reg:m=64:n=64:k=8:u=1`, `reg:m=128:n=64:k=32:u={2,4}` | NN |
| `reg:m=64:n=64:k=16:u=1`, `reg:m=128:n=32:k={16,32}:u=1`, `reg:m=128:n=128:k=8:u={1,4}`, `reg:m=256:n=128:k=8:u=4`, `reg:m=128:n=256:k=8:u=4` | NN NT TN TT |
| `reg:m=128:n=64:k=16:u=1` | NT TN TT |
| `reg:m=32:n=128:k=16:u=1` | NN TN TT |
| `wide:m=64:n=64:k={8,16}`, `wide:m=32:n=32:k=16`, `wide:m=16:n=16:k=16` | all nine complex; real NN NT TN TT |
| `wide:m=128:n=128:k=8` | complex<float> only, all nine |
| `wide:m=128:n=32:k=16`, `wide:m=32:n=128:k=16` | complex NC NT TN CN; real NT TN TT |
| `wide:m=64:n=32:k=16`, `wide:m=32:n=64:k=16` | complex NN NT NC TN CN CT; real NN NT TN TT |

Split-k hosts inherit their row's forms. The transpose instance, the aligned or predicated leg, the `small` bucket and
the copy-async legs are derived inside the launcher, never a field. A launcher throws on a form it does not
instantiate. gemm takes no caller workspace. A heterogeneous batch is split into homogeneous items before selection.

`BATCHLAS_GEMM_ROUTE` pins a spelling. `BATCHLAS_GEMM_WIDE_STAGES` (`2` register prefetch, `3` copy-async from
sm_80) is a test switch. `BATCHLAS_KERNEL_TRACE=1` is the only place the derived leg shows.

## GEMM: evidence for each boundary

RTX 4090, 2026-09 ([raw evidence](#gemm-raw-evidence)).
### Double, the only fully native window

Square NN, batch 512 (4096 for \f$n \le 32\f$), times cuBLAS's speed: \f$n = 4\text{-}24\f$ `direct` 2.5-4.5×; \f$n = 32\text{-}200\f$
`tiled` 1.04-1.90×; \f$n = 256\text{-}512\f$ `wide` 64×64 1.13×. Transposed squares 1.01-1.12×; non-square shapes win 36 of 36.

| \f$k\f$ (\f$512 \times 512 \times k\f$) | 1 | 2 | 3 | 8 | 16 |
|---|---|---|---|---|---|
| native / cuBLAS | **0.49×** | 1.64× | 1.62× | 1.49× | 1.09× |

\f$k = 1\f$ is the only losing shape. `direct` against `tiled`: \f$n = 24\f$ 1.64×, 25 a wash, 28 `tiled` 1.04×, 32 1.29×.

### Float NN at max_dim 32

Square NN, batch 512: \f$n = 32\f$ 1.03-1.08× (the last win), **33 0.92-0.96×**, 127 0.36-0.44×. The small tiled kernel
later took 33..48 to 1.15-2.3×. NN 128..512 measured 0.39-0.98× and every transposed cell 0.23-0.55×.

### Complex is refused

On sm_89 the native complex kernels were 3.2-7.1× slower than cuBLAS when this was set; the transposed wide tiles do
not beat it on the drivers' ragged shapes.

### The CTA count gate for complex

`wide:m=64:n=64:k=16` beats `tiled` from a work-group count, not a batch: `ctas = ceil(m/64)·ceil(n/64)·batch` of at
least 64 (complex<float>) or 128 (complex<double>), with \f$\min(m,n,k) \ge 32\f$. Just below: 32 groups 0.75×, 64 groups
0.93×, \f$16^3\f$ 0.71× and 0.28×.

### The strided ld defect and the routing fix

`trsm`, `getrf` and `geqrf` hand gemm sub-views with the parent's leading dimension. At order 512 (float, batch 512) the
old native path ran 0.43-0.62× of cuBLAS at the real `ld` and 0.86-0.98× at `ld == rows`; cuBLAS barely moves. Cause:
the 128×128 kernel's aligned-leg predicate had doubled as a routing gate. Routing on shape alone gives 1.75× and
native 0.93× of cuBLAS strided. `RegCfg::aligned_leg` names the unpredicated configs, and the launcher picks the leg per
call. Callers pack where they can (geqrf packs V at `ld = mp`). Benchmark with a padded `ld`.

## GEMM: register-tiled float kernels (`reg`)

### The 128x128 float kernel

`register_128x128.hh`: 128×128×8 tile, 8×8 accumulators, 256 threads, as fast as the same body compiled by nvcc. What
holds it there:

1. Prefetch registers are `ext_vector_type(4)`, not a 16-byte struct: 0.91× → 1.04× of cuBLAS.
2. Lane swizzle (m on lane bit 0, n on bit 1): a third fewer shared-load wavefronts.
3. `L2::128B` on the k-contiguous loads: \f$256^3\f$ 0.80× → 1.00×.
4. [The staged epilogue](#the-staged-epilogue).

Two groups per CU (128-register cap): three spill 1.4 KB and run 8.8× slower.

### GEMM: the 128x128 kernel in every real transpose form

Only the loaders differ by form. Two details hold the 128-register cap on the Bᵀ loader: its pointer advances by
`TileK·ldb` (64-bit) per slab, because `k0·ldb` overflows `int` or spills, and its predicated bound is one live `int`.

### GEMM: WP-G transpose-aware scalar staging

With an odd `ld` or base each operand is staged one element per lane, lane-fastest along its contiguous index. `b_slot`
XORs the k row with the column's 32-column group, because no stride pad separates the columns that share a bank.

### GEMM: WP-I, an unpredicated interior loop on the 128x128 predicated leg

A work-group whose tile lies inside C runs a second copy of the mainloop with no row or column predicates; edge groups
and the k tail keep the bounds. Every single-loop variant spilled at the 128 cap, so it launches through
`Gemm128x128Inlined` (call-site `always_inline`) with the test written edge-first. Re-probe with
`scripts/register_probe.sh` after any edit. An interior test that admits an edge group only over-reads, so no numeric
test sees it.

### GEMM: WP-N2, the u4 stack frame and zero-filled predicated copies

`reg:m=128:n=128:k=8:u=4`: the predicated leg stages 4 slabs by zero-filled 4-byte `cp.async`, 3 in flight; the aligned
leg is u1's kernel.

- The body must be inlined: out of line, each `asm volatile(... : "memory")` reloads every member (23-33× slower).
- The register cap needs `reqd_work_group_size(1, 1, 256)`; the launch bound alone left 155-159 registers.
- The pointer is bumped per slab (`ptr + k0·ld` per copy spilled 52-72 B), and staged NN takes the direct epilogue.
- It wins 4-8% over u1 on some `ld = m + 1` shapes and ties elsewhere.

### GEMM: WP-F, float mid-size parity on sm_120

Two fixes for strided float cells at \f$m, n \ge 128\f$ on sm_120:

- The predicated leg stages C at every k, with the 16 priors of a pass all in flight (store sectors fell 3.7×; DRAM use
  59% → 92%). The aligned leg keeps `kStagedEpilogueMaxK = 64`.
- u4's k-contiguous operand is staged k fastest, with the shared stride padded by 4 (132) against bank conflicts.

Over 28 losing cells the median went from 1.110 to 0.954. \f$\beta = 0\f$ stores `alpha · acc` alone. On sm_89 `issue` rebuilds the
copy stride behind an empty `asm volatile`, because hoisted it spilled.

### GEMM: WP-W, a 256x128 float tile with four copy-async stages

`reg:m=256:n=128:k=8:u=4` and `reg:m=128:n=256:k=8:u=4` (`register_256x128.hh`), one group per SM, 255 registers (the
limit), 50,176 B of local memory, 3 of 4 slabs in flight, epilogue staged at every k.

| cell, batch 128 | best before / vendor | new / vendor |
|---|---|---|
| TT strided \f$1024 \times 1024 \times 362\f$ | u4 1.159 | 128×256 1.035 |
| TN packed \f$1024 \times 1024 \times 362\f$ | u4 1.089 | 256×128 0.947 |
| NN packed \f$1024 \times 2048 \times 96\f$ (aligned) | u1 0.704 | 256×128 0.720 (u1 stays) |

- The stage stride is TileM + 16: at + 4 two columns of a 16-byte store overlap in 12 banks.
- **Accepted assumption:** a `cp.async` with `src-size` 0 never translates its address, so a slab past k is issued anyway.

### The staged epilogue

At \f$k \le 64\f$ the 128×128 kernel is store-bound. The staged epilogue routes C through local memory, 4 passes of 32
columns, so each warp stores whole columns. On sm_89 it gains 2% at \f$k = 32\f$, ties at 64 and 128 and loses 5% at 256, hence
`kStagedEpilogueMaxK = 64` on the aligned leg. The predicated leg stages at every k.

### GEMM: the register-tiled launcher table

`launch_reg<T, RegTile{...}>` serves every `reg_configs` row. **Trap:** `launch_register_tiled<>` defaults
`ThreadTileCols` to `ThreadTileRows`, but `RegTile`'s `TR` and `TC` default independently to 4: every row states both.

## GEMM: wide kernels (`wide`, `splitk`)

### The wide scalar kernel

`register_64x64_k16_wide.hh`: 64×64×16 tile, 4×4 thread tile. It holds the NN kernel (double only) and
[wide v2](#gemm-wide-v2-one-double-buffered-64x64-kernel-for-every-form). On sm_89 at \f$256^3\text{-}1024^3\f$ it reached
0.98-1.08× of cuBLAS's speed for complex<float>, 1.12× for complex<double>, 1.07-1.15× for double and 0.85-0.93× for
float. Load-bearing: the 16-byte access granule, `may_alias` on the punning types, a native vector type for staging,
the POD complex scalar, m fastest in the epilogue.

### Wide-scalar transposed tiles

`register_wide_transposed.hh`: the non-64×64 wide tiles in every form, and double's 64×64 tile in every form but NN at
\f$k = 16\f$. A tile is matched to a panel width: potrf's trailing update is NC at \f$(\mathrm{nb}, W)\f$, geqrf's `V^H A22` is CN at
nb = 32. Conjugation is applied once per element. On exact tile multiples complex<double> NC runs at 1.12-1.14× of
cuBLAS, but on the drivers' ragged sizes that collapses (CN \f$32 \times 136 \times 256\f$ 0.64×). **A macro-tiled kernel must be
swept at sizes that are not multiples of its tile.**

### GEMM: wide instantiations in every transpose form

`WideCfg::forms` is a \f$3 \times 3\f$ bit mask over \f$(\mathrm{op}(A), \mathrm{op}(B)) \in \{N, T, C\}^2\f$ (`wide_bit(a, b) = 1 << (3a + b)`).
`wide_serves<T>` is the one rule: complex exact; real folds T to C and compiles only N/C builds. A form a row does not
list is a `static_assert` in `launch_wide_cfg`, so `can_run`, the launcher and the trace name cannot drift.

### GEMM: WP-B coalesced C epilogue on the predicated legs

At small k a cell is one pass over C. A work-group whose tile lies inside C, with `ldc` in whole granules and a 16-byte
base, stores whole 16-byte bands. Every other group stages C through the mainloop's local memory and stores one
contiguous run per warp (`wide_scalar::staged_c_store`; generic `reg` inline, column stride TileM + 1). Each chunk needs
a barrier between the stage writes and the read-back, and one before the next chunk. complex<double> skips staging.

### GEMM: wide v2, one double-buffered 64x64 kernel for every form

`GemmWide64Body` runs `wide:m=64:n=64` for float and both complex types in all nine forms; double keeps the old kernels.

- Staging is a pure copy; conjugation is folded into compile-time FMA signs (`wide_v2::fma_signed`).
- Both operands share one layout, `s[kk][i]` in 16-byte granules, with the granule index XORed by
  `swz(kk) = ((kk / VecN) & 3) << 1` on store and read, so the transposing store is conflict-free.
- Two buffers, one barrier per slab. An odd slab count ends with no barrier, so the staged epilogue adds one.
- Groups per CU: 3 float, 2 complex<float> (3 spills 76-240 B), 1 complex<double> and 128×128. The bound must be on
  `operator()`, which is `always_inline`: out of line it spilled 64-104 B unreported.
- complex<float> needs 32 KiB (16-byte leg) or 33,792 B of local memory, more than an Apple GPU has; `can_run` refuses.

### GEMM: WP-F, a k8 slab for the 64x64 wide tile

`wide:m=64:n=64:k=8`: at \f$k \le 8\f$ the 16-deep slab was half zero-fill. Warps 0-3 stage A and 4-7 B. Correctness never
depends on the swizzle: store and read apply the same bijection.

### GEMM: WP-K, pipelined staging for the transposed wide tiles

`og::wide_stages<T>` gives 2 stages when \f$2 \cdot k \cdot (m+n) \cdot \mathrm{sizeof}(T) \le 40\f$ KiB, else 1. The next slab is fetched into
registers before the current FMAs, except on the 64×64 double tile and every complex<double> tile, where it spilled.
complex<double> uses a conflict-free sector-pair map instead of the XOR swizzle, whose fragment addresses were hoisted
one register each.

### GEMM: WP-L, global split-k over the transposed wide tiles

For few tiles with a large k (\f$\mathrm{tiles} \times \mathrm{batch} \lesssim 2 \times \mathrm{SMs}\f$, \f$k \ge 256\f$), where each group walks k serially: float NT
\f$32 \times 64 \times 1024\f$ b128 takes 0.710 with `splitk 32x64 s4` against 1.115 on the plain tile.

- Hosts: the six non-64×64 tiles, \f$s \in \{2, 4, 8\}\f$. Each of the s groups of an item writes its k slice into partials
  `[batch][s][ldw × n]` leased from the Queue's arena, which keeps its peak
  ([workspace](../design/workspace.md#workspace-the-arena-keeps-its-peak)).
- `gemm_splitk_reduce` sums the slices in order, so the result is deterministic; \f$\beta = 0\f$ never reads C.
- `can_run` holds the partials to `scratch_budget`: past it the lease throws `std::bad_alloc`. That term has no test.

### GEMM: WP-J, complex double on wide v2

One element per granule. The k-contiguous lane map puts 16 lanes down one column, with the swizzle `kk & 7`. Fragments are
`__builtin_bit_cast`, not a `memcpy` through a private array, which acpp leaves on the stack. One group per CU: 134-224
registers. Local memory is 64 KiB at \f$k = 16\f$, so a smaller budget refuses that tile; \f$k = 8\f$ takes 32 KiB. Only an 8-byte
base reaches the element leg.

### GEMM: WP-Q, a one-round staged epilogue for wide v2

On the element leg the loss was mostly C. `staged_c_store` now takes a whole chunk (`EpiBatch`: 16 at \f$k = 16\f$, 8 at
\f$k = 8\f$) with all priors in flight, read only at \f$\beta \ne 0\f$: the epilogue takes 0.70-0.85 of its old time (float TN strided
\f$2048 \times 1024 \times 32\f$: 1.51 → 1.16 of cuBLAS).

#### GEMM: WP-Q, the launch bound was ignored

`intel::max_work_group_size(1, 1, N)` emits no `.maxntid` on these functors, so ptxas ignored `BATCHLAS_LAUNCH_BOUNDS`
and never capped a register count. Every gemm functor therefore declares `reqd_work_group_size(1, 1, 256)`; the tiny
solvers do not
([known defect 20](../design/known-defects.md#defect-20-batchlas_launch_bounds-emits-no-maxntid-so-ptxas-ignores-the-bound)).

### GEMM: WP-O, a 128x128 complex float tile on wide v2

`wide:m=128:n=128:k=8`, complex<float> only: 8×8 thread tile, each operand staged as two 64-wide halves with the 64×64
lane map, one group per CU, 254-255 registers. The halves unroll through `static_for`: a one-trip loop let LICM hoist
edge tests and spilled. Against 64×64×16 it takes 0.90-0.94 on the large cells; 64×64 stays best at \f$m = 64\f$ and \f$192^3\f$.

### GEMM: WP-V, three copy-async stages for the 128x128 complex float tile

A second leg of `wide:m=128:n=128:k=8`: 3 slabs by 8- and 16-byte `cp.async`, 2 in flight, 48 KiB, trace `…_s3`; 2-7%
faster on all 21 cells. Gate: DPC++, sm_120 or later (the only architecture timed), a 48 KiB budget, and both bases
8-byte aligned (a 4-byte base faults with `CUDA_ERROR_MISALIGNED_ADDRESS`). All eight warps issue copies; four stages
issued by four warps were slower.

### GEMM: WP-X, copy-async stages for the transposed wide tiles

For strided skinny cells on sm_120, which were 1.08-1.25 of cuBLAS; every target cell gains 5.6-19%.

- Epilogue (float, complex<float>): `staged_c_store` in one pass and one round trip.
- Copy leg (complex<float> only): 2 stages, gated as above plus \f$\mathrm{ld} \le \mathrm{INT\_MAX} / 128\f$ (int offsets). Three or four
  stages cut groups per SM and lost 3-10%; float's 4-byte copies cost 16-45 registers and ran slower.

### GEMM: WP-X review, beta zero keeps negative zero

Every epilogue returns `alpha · acc` exactly at \f$\beta = 0\f$: `alpha · acc + 0 · 0` stored −0 as +0. Callers pass prior = +0 and
the helper takes beta as −0 (complex: beta.re → −0, beta.im → +0 in the real part and −0 in the imaginary one), a
loop-invariant select; a per-element select cost 2-3%.

### GEMM: WP-T, TT, TC and CC on the small transposed tiles

`WideCfg::real` lists the N/C forms a real scalar compiles: real CC (so its TT, TC, CT) on all six transposed tiles;
complex TT, TC and CC on 32×32 and 16×16 only. Examples: complex<double> TT \f$32^3\f$ 1.69 → 0.75 of cuBLAS, float TT
\f$32 \times 91 \times 1024\f$ 1.45 → 0.74 (`splitk`). Every form on the panel tiles would cost 28% more device link.

### GEMM: WP-Y, coalesced element-leg lane maps

Wide v2's element leg (odd ld, unaligned base) moved 4.4× the 16-byte leg's sectors at large k. For a k-contiguous
operand, lane `st` now takes row `st % TileK` of columns `st / TileK + j · OpThreads / TileK` (`wide_v2::eload`), and that
operand's shared row is padded by 4 floats and unswizzled. Forms with both operands k-contiguous gain 1.6-7.4%. The
column step is 64-bit and rebuilt per call behind an empty `asm volatile` (hoisted, it spilled). The pad is bank
layout only, invisible to value tests.

## GEMM: small kernels (`small`)

### The small batched kernel

`small_batched.hh`: a 128-lane group takes \f$128 / (2 \cdot \mathrm{NB})\f$ matrices, \f$\mathrm{NB} \in \{8, 16, 32, 64\}\f$ from \f$\max(m,n,k)\f$. op(B) is
staged in local memory; each lane holds one row of op(A) and \f$\mathrm{NB}/2\f$ columns of C. sm_89, batch 32768, square NN, vs
cuBLAS: \f$n = 8\f$ 8.5×, 16 2.69×, 32 1.91×, 40 0.86×.

### The small tiled kernel

Float NN with \f$32 \lt \max(m,n,k) \le 56\f$: one matrix per group of \f$(\mathrm{NB}/4)^2\f$ lanes (\f$\mathrm{NB} = 48\f$ or 56), A staged `[k][m]`, a 4×4
register tile of C per lane. At \f$\beta \ne 0\f$ each lane reads its C tile before the barrier (0.91× → 1.09×); at \f$\beta = 0\f$ that
prefetch is compiled out. sm_89, batch 32768, vs cuBLAS (\f$\beta = 0\f$ / 1): 33 2.30 / 1.94; 48 1.36 / 1.15; 56 1.23 / 1.08.
\f$57\ldots64\f$ keeps \f$\mathrm{NB} = 64\f$ (a tiled one measured 0.89-0.91×).

### GEMM: complex small and the staged transposed-A row

`small` compiles for both complex scalars on the POD `Cx`. complex<double> stops at 32: its 64 bucket would need 66.5 KB
of local memory. A transposed A goes through the slot's `sB` region in storage order (`sB[r + l·(NB+1)]`, conflict-free
since \f$\mathrm{NB} + 1\f$ is odd). complex<float> 64 writes its inner product as four 16-iteration loops: as one loop the row went to a
512 B stack frame.

## GEMM: shared device code

### GEMM: the POD device scalar

`src/sycl/device_scalar.hh`. `std::complex` must not reach device code: its `operator*` is Annex-G (an `isnan` branch
and a `__mulsc3`/`__muldc3` call). Launchers re-type operands and scalars to the layout-compatible aggregate `Cx<R>`
at the pointer boundary. Division is Smith's algorithm: \f$(c-di)/(c^2+d^2)\f$ overflows above about \f$10^{19}\f$ (float). POTRF
uses real-component helpers. The division/reciprocal asymmetry is deliberate: reference `?trsm` divides, `?potf2`
multiplies by a reciprocal.

### GEMM: the heterogeneous-batch loop

`src/backends/gemm_heterogeneous.hh`, shared by the cuBLAS, rocBLAS and vendor-free paths: one single-matrix GEMM per
member, so a vendor-free heterogeneous gemm runs at about 7 GFLOP/s. `m == 0` or `n == 0` members are skipped, a `k == 0`
member is `C := beta·C`.

## GEMM: negative results

| Alternative | Result | Verdict |
|---|---|---|
| Wide-scalar tile for float (sm_89) | 0.85-0.93× of cuBLAS SGEMM | Dead on sm_89 (wide v2 serves float on sm_120) |
| Wide v2 element leg via `cp.async` (WP-Q) | complex<float> 110 → 185 registers, 1.26× slower; with the old map 0.98-1.04 | Dead |
| Wide v2 element leg, register staging of 32 consecutive floats | 1.02-1.28× slower | Dead |
| Wide v2 128×64 complex<float> tile | 0.95-0.99 of 64×64, first in none of 15 cells | Not built |
| Funnel loads (two aligned 16-byte loads + select) | requests 49M → 26M, same time | Dead |
| 256×128: copies spread over the 8 k steps; priors one pass ahead; clamped zero-size copies | 0.1-1.7% slower | Rejected |

## GEMM: correctness findings

- **Hard-wired forms.** A launcher that does not instantiate a form would compute another one, so `can_run` lists the
  forms per config (`reg_form`, `wide_serves`).
- **Measure both betas**: \f$\beta = 0\f$ is blind to epilogue defects. Use \f$A = 0\f$, \f$\alpha = -1\f$ for the −0 rule.
- **Event-profiling sums over queued submissions do not measure kernel time.**
- **An unbounded over-read is invisible to value tests**: rows past m or n feed only discarded accumulators.

## GEMM: open debts

- On sm_89, wide v2, the copy-async legs and the large tiles were probed, not timed.
- \f$k = 768\f$ and 1024 at \f$512 \times 512\f$ b128 run u1 at 1.01-1.06 of cuBLAS on sm_120.
- `gemm_direct`'s batch offsets are `int`: they overflow at large batch × stride, and no `can_run` term says so.
- AdaptiveCpp drops `reqd_work_group_size`, so its CUDA build presumably runs u4 at one group per SM (not probed).

## GEMM: raw evidence

sm_89 windows: the git tag `perf-evidence/vendor-independence`, under `experiments/wp2_e3/`, `wp2_e4/`, `wp2_e5/`,
`wide_scalar_gemm/`, `sycl_vs_cuda/`, `wp4_gemm_ld/`, `wp4_complex/` and `wp3_s16/`. Transposed tiles:
`benchmarks/results/p6_gemm_*.csv`. sm_120: `benchmarks/results/tuning/ledger/gemm.sm_120.jsonl`.
