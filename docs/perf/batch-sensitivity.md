# Batch-size sensitivity {#perf_batch_sensitivity}

> **Status:** current · RTX PRO 6000 Blackwell (sm_120) and RTX 4090 (sm_89), CUDA 13.2, 2026-10-20 to 2026-10-23

Why per-item time depends on batch. Most of the "degrades past saturation" signal is timing with a warm L2, not the kernels; the
small-batch half is a real one-work-group-per-item property.

## Batch sensitivity: the culprits ranked

| Culprit | Regime | Status |
| --- | --- | --- |
| timing with a warm L2 | past saturation | fixed in the harness ([cold protocol](#batch-sensitivity-the-cold-protocol)) |
| one work-group per item: too few groups to fill the device | small batch | real; families swap winners as the batch fills it |
| ~6-8 us host floor per synchronous call | small batch | open |
| power-cap throttling (sm_120 Max-Q) | long large-batch cells | 1.07-1.25x |
| L2 hand-off loss between the kernels of a blocked driver | past L2 | fixed ([chunk rules](#batch-sensitivity-per-op-chunk-rules)) |
| 65535 grid cap | \f$\text{batch} > 65535\f$ | fixed by batch slicing ([gemm batch chunking](gemm.md#gemm-batch-chunking)) |

## Batch sensitivity: C5, co-tenant contamination of sm_120 cells {#batch-sensitivity-c5-co-tenant}

Another process with a context on the GPU adds a fixed ~0.2 ms or ~2.3 ms per synchronising call: getrf float \f$n = 32\f$ read 0.214 ms
instead of 21.8 us. Time only on a GPU nobody else uses.

## Batch sensitivity: per-op chunk rules {#batch-sensitivity-per-op-chunk-rules}

`tuning::blocked_chunk_items` splits a blocked driver's batch into parts of the op's percent of L2 (`*_L2_CHUNK_PERCENT` in
`tuning_params.hh`, rounded up to a CU multiple; 0 = no chunking); `BATCHLAS_TUNE_L2_CHUNK_PERCENT` and `_ITEMS` override every op. Parts
are capped at `max_groups_yz / 2`. RTX 4090, cold, chunked / unchunked time:

| driver | percent | best cell | worst cell at the shipped rule | page |
|---|---:|---|---|---|
| getrf blocked | 75 | float \f$n = 128\f$ b16384 0.787 | \f$n = 64\f$ b16384 0.907 | [LU](lu.md#lu-l2-batch-chunking) |
| potrf blocked | 75 | cfloat \f$n = 128\f$ b4096 0.876 | float \f$n = 64\f$ b16384 1.000 | [potrf](potrf.md#potrf-l2-batch-chunking) |
| syev cta | 150 | float \f$n = 16\f$ b16384 0.911 | float \f$n = 16\f$ b65536 1.026 | [syev](syev.md#syev-l2-batch-chunking) |
| gesvd blocked (real) | 150 | \f$n = 256\f$ b1024 0.712 | \f$n = 128\f$ values b16384 1.021 | [gesvd](gesvd.md#gesvd-l2-batch-chunking) |
| syev blocked | 0 | (75 %: up to 1.70x slower) | | [syev](syev.md#syev-l2-batch-chunking) |
| geqrf, orgqr blocked | 0 | (75 %: up to 1.87x slower) | | [QR](qr.md#qr-l2-batch-chunking) |
| ormqr blocked | 0 | (150 % alone: 0.83; inside orgqr: 1.48x) | | [QR](qr.md#qr-l2-batch-chunking) |

## Batch sensitivity: measured dead ends

- **Persistent grid-stride work-groups:** within 3% of one group per item at \f$B \le 2048\f$, 15% slower at 65536. Rejected.
- **Splitting k for potrf `lpanel` at small batch:** at best 1.18x at b128, and it loses from \f$B \ge 752\f$. Rejected; the column barrier
  chain is the lever at every batch.

## Batch sensitivity: the cold protocol

A timed run restores the operands, runs `bench::scrub_l2` (`include/batchlas/util/bench_structured.hh`: a read-only scan of
\f$\min(4 \cdot \text{L2}, \text{memory} / 16)\f$ bytes), then starts the clock. `minibench.hh` structured mode and `factor_bench` time one
synchronous cold run per sample; legacy-mode benchmarks (no `SetKernel`) are not scrubbed.

Why: warm timing is fastest while \f$\text{batch} \times \text{footprint}\f$ fits L2 and "degrades" past it. gemm \f$32^3\f$ float, ns per item, warm ->
cold: b4096 10.7 -> 16.7, b65536 14.1 -> 13.8. Factorizations are nearly immune (\f$\le 7\%\f$).

## Batch sensitivity: open debts

- **Chunk rules are sm_89 measurements** (sm_120 only for getrf/potrf).
- **Range rounding past the grid** ([defect 21](../design/known-defects.md#defect-21-range-rounded-past-the-grid)): syev two_stage,
  band_reduction and `transpose` are not capped.
- **syev two_stage and stedc chunking** is not measured.
- **Host floor:** the vendor pointer-array wait (+5-11 us per batched vendor call) and ~3.5 us of per-call host path.
