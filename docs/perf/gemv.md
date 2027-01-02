# GEMV {#perf_gemv}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2 · measured 2026-08/09

Native batched `gemv`: the kernel bodies, the gates that pick one, and the measurements behind them. Ratios are
`vendor_ms / native_ms` (above 1: native faster), except body-5 ratios, which are `body3_ms / body5_ms`.

## Families and kernel bodies

`cta` (bodies 3 and 5: transposed, GPU, 32-wide sub-groups), `direct` (bodies 1, 2 and 4: any device), `split` (body 6:
`NoTrans`, GPU) and `vendor`. How one is
chosen: @ref design_rules_and_race. `has_sg32` comes from `sub_group_sizes`: a `reqd_sub_group_size(32)` launch on a device without 32
aborts.

### The six kernel bodies {#the-five-kernel-bodies}

| body | kernel | family | shape | decomposition |
|---|---|---|---|---|
| 1 | `GemvDirectNKernel<T>` | `direct` | `NoTrans` | one work-item per output row |
| 2 | `GemvDirectTKernel<T>` | `direct` | `Trans`/`ConjTrans` | one work-item per output column (portable arm) |
| 3 | `GemvCtaTKernel<T>` | `cta` | transposed, GPU, sg 32 | one 32-lane sub-group per output, `shift_group_left` ladder |
| 4 | `GemvSegNKernel<T,W>` | `direct` | `NoTrans`, `out_len <= 16`, sg 32 | `W = 32/out_len` lanes per output |
| 5 | `GemvSegTKernel<T,W>` | `cta` | transposed, short reduction, sg 32 | `W` outputs per sub-group, `L = 32/W` lanes each |
| 6 | `GemvSplitNKernel<T>` | `split` | `NoTrans`, few long rows | 32 rows by up to 32 blocks of columns per work-group |

The body is derived in the driver, so trace and coverage carry only the spelling. Bodies 1 to 5 use no local memory, body 6 one
scalar per work-item for its partial sums; the
hand-rolled shuffle ladder beats `sycl::reduce_over_group` by 1.5–4.7× for `double` and `complex<double>`.

### The sub-route gates

Kernel-internal (`src/ops/gemv/kernels/gemv_native.cc`).

**Body 4** (`gemv_seg_width`): `W` is the largest power of two with `W*out_len <= 32`; `W == 1` means body 1.

**Body 5** (`gemv_seg_trans_width`), three gates on `red_len()`:

| gate | float | `complex<float>` | double | `complex<double>` |
|---|---|---|---|---|
| 1: body 5 runs at `red_len <=` | 32 | 16 | 48 | 64 |
| 2: `W = 8` up to `red_len <=`, then `W = 4` | 24 | 16 | 32 | 32 |
| 3: floor on `out_len*batch` | `16*CU` (`W = 8`), `64*CU` (`W = 4`) | | | |

`BATCHLAS_GEMV_SEGT` (`off` / `auto` / `2|4|8`) forces the body-5 width and bypasses all three gates.

## Evidence for each boundary

### The vendor baseline

cuBLAS `gemvStridedBatched` runs at 94–105% of the memory roof on 90 of 92 cells: parity is the achievable result. The exception is
`complex<double>` transposed, where cuBLAS falls to a third of the roof and native wins 2.2-2.9× at `64 <= red_len <= 352`,
`out_len >= 256`, `batch >= 320`.

### The body-5 gates

**Gate 1** is where body 3 stops being short of the roof (GB/s, `out_len 2048, batch 512, Trans`;
bold is the last admitted rung):

| `red_len` | 16 | 24 | 32 | 48 | 64 | 128 |
|---|---|---|---|---|---|---|
| float | 485.5 | 655.9 | **832.6** | 912.9 | 922.7 | 931.0 |
| cfloat | **779.8** | 911.1 | 921.7 | 929.4 | 925.2 | 932.7 |
| double | 281.9 | 415.9 | 548.1 | **817.0** | 928.7 | 932.2 |
| cdouble | 224.2 | 329.2 | 434.3 | 456.2 | **707.9** | 932.5 |

Forcing `W ∈ {4,8}` past each gate measures 0.983–0.996. Admitted cells gain 3.3× (`Trans`) and 2.7× (`ConjTrans`) on average.
**Gate 3** is needed: without it 16 cells at `out_len*batch <= 4096` lose.

### Where split wins {#gemv-where-split-wins}

Body 1 walks a row on one work-item, so one wide matrix takes time proportional to its columns however idle the GPU is. `split` puts
the columns on several items. RTX 4090, `NoTrans`, one matrix, microseconds for the whole call (2027-01-02):

| m x n | float `direct` | `split` | cuBLAS | cfloat `direct` | `split` | cuBLAS |
|---|---|---|---|---|---|---|
| 64 x 64 | 6.7 | 6.4 | 8.4 | 8.0 | 6.5 | 10.2 |
| 64 x 1024 | 23.0 | 8.2 | 10.1 | 42.5 | 9.7 | 11.3 |
| 32 x 4096 | 72.1 | 12.7 | 14.9 | 149 | 18.8 | 12.1 |
| 1024 x 1024 | 23.5 | 8.3 | 11.4 | 43.4 | 9.8 | 14.6 |
| 4096 x 4096 | 76.7 | 21.4 | 25.4 | 336 | 148 | 150 |

It stops paying when the rows alone fill the GPU: at 1024 x 256 it takes 0.75 of `direct`'s time at batch 4 and 1.25 at batch 16. Hence
the rule `out*batch<=8192`.

### The body-4 gate

Without body 4, NoTrans at `out_len < 32` is 0.08–0.38× of cuBLAS: every lane of a warp loads its own sector. With it: 24 cells, min
0.60, median 1.16. **`17 <= out_len <= 31` is unmeasured.**

## Negative results

### Kernel hypotheses refuted

| Alternative | Result | Verdict |
|---|---|---|
| Runtime `W` | Up to 2× slower than compile-time `W` for `out_len >= 8` | Refuted |
| Only FP64 types need body 5 | float/cfloat at `red_len 8`: body 5 worth 5.91× / 3.98× | Refuted |

## GEMV: the shape builder contract

- The public entry throws `invalid_argument` unless \f$x\f$ and \f$y\f$ match \f$\mathrm{op}(A)\f$ in length and batch. `can_run` reads metadata only,
  never `data_ptr()`.
- **Lengths swap with `transA`**: `red_len` and `out_len` are the lengths of \f$x\f$ and \f$y\f$.
- **Only `A` can be heterogeneous**, and the native kernels refuse that.

## GEMV: correctness findings

**Quick return:** `m == 0 || n == 0 || (alpha == 0 && beta == 1)` leaves `y` untouched, and `A` is never read when `alpha == 0`.
**No `__restrict__`**: `ortho.cc` passes views into one allocation.

### Blind guards found and closed

The test fixture covers non-natural `ld`, `inc` and batch stride, `ConjTrans`, complex data and 64 poisoned guard elements past `y`
(body 5's tail). `gemv_seg_trans_width_debug` uses the launcher's gate function.

## Raw evidence

Git tag `perf-evidence/vendor-independence`, `experiments/wp7_gemv/` and `experiments/wp8_gemv/`.
