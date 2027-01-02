# Blackwell (sm_120) retune {#perf_blackwell}

> **Status:** current · RTX PRO 6000 Blackwell Max-Q (sm_120), threadripper02, icpx 2026.0, CUDA 13.2 · measured 2026-09-30 to 2026-10-05

The sm_120-specific facts that still drive code. The card has 188 SMs, 128 MB L2, ~1.8 TB/s GDDR7 and a 300 W cap; cuBLAS SGEMM
reaches 43.9-45.8 TFLOP/s. Routing has no architecture predicates.

## icpx fast fp-model

icpx 2026.0 defaults to `-fp-model=fast`. Device functions then carry a denormal mode the IEEE libspirv builtins do not, LLVM does not
inline across that mismatch, and every `sycl::fma` and barrier becomes an out-of-line call. Fix: `-ffp-model=precise` for
IntelLLVM builds (`cmake/BatchLASOptions.cmake`). Fast -> precise: cfloat wide gemm \f$128^3\f$ b8192 29.0 -> 3.75 ms; potrf cfloat
LPanel \f$n = 256\f$ 13.87 -> 2.49 ms.

### cfloat spmm under the precise fp model

Precise slowed one kernel, the native CSR gather for cfloat: it issues the two 4-byte halves of every complex element at once,
so both miss in L1. Fix: load and store a complex element as one `sycl::vec<R, 2>` (6.49 -> 5.23 ms; cuSPARSE 5.74). That needs
`2*sizeof(R)` alignment, which `std::complex<R>` does not promise, so the launcher checks A's values, B and C and falls back to
the scalar kernel.

## Device-call guard

`scripts/check_device_calls.py` (ctest `device_calls_tests`) guards the fp-model fix; a regression changes only timings, so this check
is the only signal. It reads the PTX of every CUDA image in `build/src/libbatchlas_*.so` and fails if a kernel calls a
`__spirv_*` or `__clc_*` function, or if one of `GemmRegister64x64K16WideKernel<complex<float>,true>`, `PotrfLpanelKernel` or
`TrsmCtaKernel` is missing. It exits 77 (ctest skip) without an NVPTX image or `cuobjdump`. SASS `CALL.REL` in a precise build is
normal: ptxas's IEEE division and sqrt.

## Compute-capability key

`Device::cuda_compute_capability()` returns `major*10+minor`, parsed from the SYCL version string and memoized per device; 0 means "not
CUDA". `is_sm120_family` (\f$120 \le \mathrm{cc} < 130\f$) is not a routing predicate: its one use is the register charge of the
[fused getrs launch](#lu-getrs-fused). `tests/util_device_queue_tests.cc` checks the value against the CUDA runtime.

## potrf LPanel vector sB

`alg::LeftLooking`'s update reads each sB column as 16-byte `sycl::vec<float,4>` loads through a local-space pointer. Vendor /
LPanel before -> after: float n256 0.95 -> 1.15; cfloat n256 0.78 -> 0.99.

> **Warning:** sB is stored as the scalar type and read back as `sycl::vec<float,4>`. This type punning
> is correct only because barrier B1 sits between the stores and the loads. A double-buffered sB that
> drops or moves B1 must store through the vector type too.

## LU getrs fused

`getrs_fused.cc` deals the \f$n_b \times n_b\f$ block-solve columns round-robin over the sub-groups (float n64 b16384 nrhs 8: 1.04 -> 0.77
ms).

> **Warning:** At NR == 1 the kernels keep the sub-group-0 form, guard `c_active = (NR != 1) || sgid == 0`. The suite does not cover
> it: without the guard every sub-group solves column 0 at once and the race writes identical values.

The launch cap charges registers per architecture: `GetrsFusedRegs120<T>` on the sm_120 family and `GetrsFusedRegs<T>` elsewhere.

### LU getrs fused sm89 rows

The sm_89 rows come from standalone ptxas counts, with a margin of 8. Under icpx 2026.0 some counts exceed the rows (double
potrs nrhs 5-8 88 vs 72 + 8): an icpx build for a 4090 needs its own probe.

## trsm

### trsm V1 ladder cap

The V1 CTA kernel gives each lane one right-hand-side column, but lanes without a column still run the whole recurrence.
`trsm_v1_ladder_wg` therefore skips a work-group width more than half of whose lanes would have no column. Batch 32768: float n32
q8 Left 0.994 -> 0.284 ms. Measured on sm_120 only.

### trsm sub-group Left kernel

The trsm family `sg_left` (`trsm_sg_left.cc`): Side::Left, orders 1..32, sub-group 32. Each lane is a (matrix, canonical row \f$r\f$)
pair, so a sub-group holds \f$32/N\f$ matrices for \f$N \in \{4, 8, 16, 32\}\f$, and each lane carries 4, 8 or 16 right-hand sides. Step \f$s\f$
broadcasts \f$x_s\f$ from lane \f$s\f$. No local memory, no barrier. The 24 cases use V1's canonical fold (`trsm_canonical.hh`); the
non-finite-reciprocal fallback to division is per matrix.

For complex \f$N \ge 16\f$ and for \f$N = 32\f$ with 16 right-hand sides the step loop is rolled (`#pragma unroll 1` with `break`), which
drops cfloat N=32 from 168 to 77 registers; elsewhere it is fully unrolled with `continue`. The file is built with
`-pragma-unroll-threshold=262144`; without it the unrolled variants put x[] on the stack.

V1-capped time over sub-group time at batch 32768 (above 1: sub-group faster):

| n \ q | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| float 4 | 3.18 | 2.67 | 2.15 | 1.89 | 1.81 |
| float 8 | 2.29 | 1.84 | 1.45 | 1.09 | 0.97 |
| float 32 | 2.49 | 1.43 | 1.15 | 0.81 | 0.76 |
| cfloat 12 | 1.31 | 0.87 | 0.64 | 0.73 | 0.79 |
| cfloat 16 | 1.26 | 1.08 | 1.61 | 1.79 | 1.66 |
| cfloat 32 | 1.32 | 1.36 | 1.32 | 1.37 | 1.12 |

### trsm on sm_120: result

Before the ladder cap and `sg_left` / after / cuBLAS, ms, batch 32768 unless given:

| type | n | q | BASE | new | cuBLAS |
|---|---|---|---|---|---|
| float | 8 | 8 | 0.128 | 0.015 | 0.043 |
| float | 32 | 64 | 1.083 | 0.575 | 1.238 |
| float | 512 | 512 (b1024) | 7.594 | 7.603 | 12.780 |
| cfloat | 32 | 8 | 1.551 | 0.333 | 1.391 |
| cfloat | 128 | 64 (b16384) | 8.613 | 5.921 | 140.6 |

Over the 62-cell grid the float geometric mean time/cuBLAS went 1.44 -> 0.57 (cells above 1: 21 -> 0), cfloat 0.18 -> 0.09.

Open: Side::Right has no sub-group kernel and loses to cuBLAS when a solve has few rows (float n32 q8 b32768 0.305 vs 0.164
ms).

## gemm (native register-tiled selector)

The \f$16 \times 16\f$ and \f$32 \times 32\f$ wide tiles came from this campaign: the \f$64 \times 64\f$ tile computes \f$3/4\f$ padding at \f$m = n = 32\f$. Splitting
k (2-4 slices with a local-memory reduction) never beat the unsplit tiles. Open: large cfloat squares
(\f$m = n = 128, \dots, 1024\f$) stay 1.10-1.18x behind cuBLAS. Measurements: [gemm.md](gemm.md).
