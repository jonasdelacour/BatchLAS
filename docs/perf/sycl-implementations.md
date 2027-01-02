# DPC++ vs AdaptiveCpp: performance and accuracy A/B {#perf_sycl_implementations}

> **Status:** current · RTX PRO 6000 Blackwell Max-Q (sm_120), threadripper02, DPC++ 7.2.0
> (intel/llvm `b87b3566`), AdaptiveCpp 25.10.0 generic SSCP (LLVM 20), CUDA 13.2 · measured 2026-10-09

The same source tree built with DPC++ and with AdaptiveCpp (acpp), measured interleaved on one GPU. Both pick the same kernels.
Vendor calls and double gemm match DPC++; float native kernels are slower on acpp, up to 1.70x; the fused small-n syev
kernel is faster on acpp. Every eigenvalue is bit-identical. Decisions: @ref design_sycl_implementations.

## sycl-impl A/B: headline {#sycl-impl-ab-headline}

acpp / DPC++ time per call, geometric mean over the grid's cells. *Auto* is the shipped route,
*native* the pinned BatchLAS families, *vendor* cuBLAS/cuSOLVER.

| op | dtype | Auto | native families (min-max) | vendor |
| --- | --- | --- | --- | --- |
| gemm | float | 1.026 | 1.053 (0.87-1.33) | 1.025 |
| gemm | double | 1.026 | 1.003 (0.97-1.04) | 1.001 |
| potrf | float | 1.076 | 1.175 (0.88-2.30) | 1.028 |
| potrf | double | 1.016 | 1.071 (0.98-1.23) | 1.006 |
| getrf | float | 1.124 | 1.052 (0.61-1.52) | 1.015 |
| getrf | double | 1.017 | 0.935 (0.36-2.47) | 1.018 |
| geqrf | float | 1.263 | 1.188 (0.97-1.68) | 1.036 |
| geqrf | double | 1.052 | 1.076 (0.84-2.66) | 1.012 |
| syev (Auto) | float | 0.950 (0.54-1.37) | | |
| syev (Auto) | double | 1.018 (1.00-1.06) | | |
| steqr_cta | float / double | | 1.217 (1.07-1.41) / 1.113 (1.00-1.21) | |
| syev_cta | float / double | | 1.230 (1.04-1.53) / 1.113 (1.00-1.20) | |
| syev_cta_fused | float / double | | 0.661 (0.54-0.81) / 1.089 (0.98-1.19) | |
| stedc | float / double | | 1.096 (1.05-1.14) / 1.013 (1.00-1.03) | |

The ratios of 2.30-2.66 are the [48 KiB budget](#sycl-impl-ab-the-48-kib-budget-and-the-opt-in-variant); the float losses are code
generation, not the [launch bounds](#sycl-impl-ab-launch-bounds-r10).

acpp runs at `ACPP_ADAPTIVITY_LEVEL=1`, `ACPP_RT_SCHEDULER=direct`, with `-ffp-contract=on` and FTZ off as in DPC++. Each ratio is a
median over 6-10 reps with the order rotated per cell. The largest losses by kernel: geqrf float `blocked` 1.35-1.70, getrf float
`tiny` 1.16-1.49, potrf float `lpanel:panel=8` 1.36, gemm float `tiled` 1.17-1.19.

## sycl-impl A/B: the sub-group CTA eigensolvers {#sycl-impl-ab-sub-group-cta-kernels}

Eigenvectors, batch 16384, each kernel called directly:

| kernel | dtype | n = 5 | 16 | 32 |
| --- | --- | --- | --- | --- |
| `steqr_cta` | float | 1.41 | 1.23 | 1.07 |
| `steqr_cta` | double | 1.15 | 1.21 | 1.00 |
| `syev_cta` | float | 1.52 | 1.21 | 1.04 |
| `syev_cta_fused` | float | 0.81 | 0.65 | 0.54 |
| `syev_cta_fused` | double | 1.10 | 1.19 | 0.99 |

For `SyevCtaFusedKernel<float, 32, vectors>` ptxas gives DPC++ 84 registers and a 64 B stack frame, acpp 94 and no stack
([the JIT-ed PTX check](../design/sycl-implementations.md#sycl-impl-jit-ptx-check)).

## sycl-impl A/B: launch bounds (A10) {#sycl-impl-ab-launch-bounds-r10}

acpp drops `[[intel::max_work_group_size, min_work_groups_per_cu]]`. DPC++ built without them is 0-3% slower on sm_120 (they were tuned
on sm_89, [LU](lu.md#the-column-bucket)), while acpp is up to 1.56x slower on the same tiny kernels, so **the acpp loss is code
generation**: `GetrfTiny<float, 32, 32>` has 8,422 PTX instructions against 6,028 and branches where DPC++ emits selects.

## sycl-impl A/B: the 48 KiB budget and the opt-in variant {#sycl-impl-ab-the-48-kib-budget-and-the-opt-in-variant}

acpp 25.10 caps a launch at 48 KiB of local memory ([design: the local-memory budget](../design/sycl-implementations.md#sycl-impl-slm-budget)),
so blocked drivers derive smaller blocks. The opt-in tree (`-DBATCHLAS_ACPP_SLM_OPTIN=ON`) restores 97,280 B.

| cell | family | acpp / DPC++ | opt-in / DPC++ |
| --- | --- | --- | --- |
| potrf float n = 64 / 128 / 256 / 1024 | `blocked` | 2.30 / 1.45 / 1.61 / 1.22 | 1.03 / 1.20 / 1.07 / 1.06 |
| getrf double n = 32, geqrf double n = 32 | `cta` | 2.47, 2.66 | 1.02, 0.99 |

The opt-in costs 4-7% on short launches, because its interposer wraps every `cuLaunchKernel`. That is why it is not the default
([decisions](../design/sycl-implementations.md#sycl-impl-decisions)).

## sycl-impl A/B: vendor calls through run_native {#sycl-impl-ab-vendor-calls-through-run-native}

Same cuBLAS/cuSOLVER call in both trees; only the submission differs. From about 1 ms per call the ratio is 1.00; short calls
cost acpp 3-17 us more.

## sycl-impl A/B: per-implementation tables {#sycl-impl-ab-per-implementation-tables}

Of 78 cell groups with two or more runnable families, the fastest differs in three, each a near-tie. **The data does not support
ranking kernels per implementation.**

## sycl-impl A/B: accuracy {#sycl-impl-ab-accuracy}

`scripts/impl_diff.py run` runs one accuracy harness in both trees on the same graded inputs (\f$\log_{10}\mathrm{cond} \in [0, 10]\f$) and pairs
rows per sample: about 3.6 M samples, \f$n = 8, \dots, 256\f$.

| Family (shared inputs) | dtype | Bit-identical | Paired geo-mean B/A | Max paired rel. diff |
| --- | --- | --- | --- | --- |
| eigenvalues: steqr, steqr_cta, stedc, syev_cta, syev_blocked, syevx, syev Auto, cuSOLVER, NETLIB | float, double | 100% | 1 | 0 |
| eigensolver residual R, orthogonality O (eigenvectors of steqr, steqr_cta, stedc, syev); ortho Chol2, Cholesky, ShiftChol3, Householder | double | 100% | 1 | 6.4e-12 |
| same | float | 81-83% | 1 | 2.2e-7 (\f$\le 2\f$ ulp) |
| ortho SVQB, SVQB2 | float, double | 39-50% | 0.89-1.05 | 6.7e3 (past \f$\mathrm{cond} \sim 1/\sqrt{\varepsilon}\f$, chaotic in both) |
| ortho CGS2 | float, double | < 1% | 0.98-1.04 | 2.1 |

- **No accuracy regression on acpp.** No median or paired geo-mean ratio leaves [0.87, 1.09].
- Float R and O differ because the work-group sum differs
  ([design: the group-algorithm wrappers](../design/sycl-implementations.md#sycl-impl-group-algorithms)).

## sycl-impl A/B: traps {#sycl-impl-ab-traps}

**`BATCHLAS_KERNEL_TRACE` durations are not device times under acpp 25.10** (25-1,700x DPC++'s). Use Nsight Systems.

## sycl-impl A/B: open debts {#sycl-impl-ab-open-debts}

- **Float code generation on acpp.** Untested next steps: a newer LLVM, `-O3`-level flags to the SSCP JIT.
- **Upstream opt-in.** An upstream `cuFuncSetAttribute` in acpp's CUDA backend would remove both the 48 KiB losses and the
  interposer's cost.
- **Not measured:** most complex types, sm_89, and acpp multipass CUDA
  ([design](../design/sycl-implementations.md#sycl-impl-cuda-aot)).
