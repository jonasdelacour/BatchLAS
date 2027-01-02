# SPMM: batched CSR kernel and routing {#perf_spmm}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2, /opt/dpcpp-cuda

Batched CSR `spmm` has two families: the native `direct` kernel and the cuSPARSE `vendor` call. How one is chosen:
@ref design_rules_and_race. This page gives the measurements, the kernel contract and the vendor defects the suite found.

`direct` has three bodies in `spmm_native.cc`: the `NoTrans` gather, and a scale plus atomic scatter pair for `Trans` and `ConjTrans`.
cuSPARSE refuses complex `transB = ConjTrans` with one row of B
([known-defects #17](../design/known-defects.md#defect-17-cusparse-spmm-shapes-refused-in-can_run-and-the-alignment-waiver)); netlib refuses any
transpose.

## supports(), and what is deliberately not in it

The `direct` terms in `src/ops/spmm/spmm.cc` are correctness gates. Per-item `nnz` variation is handled through the row offsets, so a
CSR view is never heterogeneous.

- **No `is_gpu` gate.** No body uses local memory or collectives; the vendor-free build runs `direct` on the host.
- **No transpose refusal.** All nine `(transA, transB)` spellings are served.
- **No `nnz` key.** `MatrixView::nnz()` is the batch-maximum capacity; the per-item count is in device memory, which selection must not
  read.

## Measurement harness and hygiene

`benchmarks/spmm_benchmark.cc` times K back-to-back calls on one in-order queue, closed by one `wait`, on the host clock.

- **No event timing**: it costs about 0.36 ms per call.
- **Warm-up is wall-clock** (400 ms per row): the SM clock idles at 210 MHz, and a call count cannot price the ramp.
- **Check the route** from `BATCHLAS_COVERAGE_OUT` in every run.
- **Admission rule.** A row counts when its rel_sd is \f$\le 0.02\f$ or two independent passes agree within 5 %. An rel_sd-only filter
  deleted a reproducible loss.

## The gather window

The native gather wins: `t_native/t_vendor` has median 0.445 and worst 0.968 over 176 saturated rows, leaving out cfloat with
`transB != NoTrans`. It runs at 0.90-0.92 of the DRAM roof; cuSPARSE reaches 0.12-0.36.

### The cfloat transB exclusion

`complex<float>`, `transB = Trans`, banded, \f$m = 2048\f$, 16 nnz/row, batch 512: 0.63-0.71 at `nrhs` 8-12 but 1.09-1.73 at `nrhs` 16-50.

### The transposed refusal

The scatter loses 169 of 458 saturated cells (worst 3.011, cdouble on a scattered pattern). Its boundary moves with type and
`nnz/row`, which the shape cannot show. `BATCHLAS_SPMM_ROUTE=direct` reaches it, and a vendor-free build runs it.

## SpMM: the kernel contract

\f$C := \alpha\,\mathrm{op}(A)\,\mathrm{op}(B) + \beta C\f$, with `A` batched CSR (one strided slab per item) and
`B`, `C` dense column-major.

- **CSR indexing** (`src/matrix.cc`): row offsets are indexed `b*offset_stride()`, values and column indices
  `b*matrix_stride()`. `A.nnz()` is a capacity, so the only legal bound on the nonzero loop is
  `row_offsets[ro+i+1]`; slots above an item's nnz are uninitialised.
- **`beta == 0` must not read `C`.** Callers pass never-zeroed `BumpAllocator` memory. `alpha == 0` leaves `A` and
  `B` unread but still computes `C = beta*C`.
- **No `__restrict__`, no pointer arrays.** LOBPCG passes element-disjoint slices of one buffer.
- **The transposed arm scatters through global atomics.** Summation order varies, so no test compares two runs
  bitwise. Its FP64 instantiations require the `atomic64` aspect.
- **`B` and `C` carry their own `ld` and batch stride.**

## SpMM: correctness findings

### Three vendor defects, found here and fixed {#three-vendor-defects-found-here-and-fixed}

1. **netlib `spmm` read `A` at `alpha == 0` and `C` at `beta == 0`.** The host arm now skips the alpha term and substitutes `T(0)`.
2. **`cusparse.cc` mapped `ConjTrans` to `CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE` for real scalars**, giving wrong results. The rocSPARSE
   analogue is open ([known-defects 4 and 5](../design/known-defects.md)).
3. **Heterogeneous `nnz` over-read.** `cusparseCreateCsr` was given the per-item capacity. `nnz` now comes from each item's row offsets; a
   non-uniform batch issues one `cusparseSpMM` per item.

### The eleventh blind guard

A test for reading padding was green with the bug planted: it poisoned the padding at an out-of-range column, which the
scatter's range guard skips before multiplying. Rules:

- A poison must reach the assertion; a defensive predicate in between makes the case vacuous.
- Coverage rows prove that some shape resolved to a route, not that this shape ran that body. Break the body.
- A break must be as narrow as the contract it denies.

## Open debts

- **The `cfloat` gather margin is about 3 %**: a 5 % kernel regression turns wins into losses, and no test notices.
- **FP64 scatter needs `atomic64`.** Without it the launch fails. Untested.
- **Coverage cannot distinguish scale from scatter.**

## Raw evidence

Git tag `perf-evidence/vendor-independence`, `experiments/sparse_spmm/` (`verdict.txt`, `run_all.sh`).
