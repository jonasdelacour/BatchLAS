# syevd: the in-kernel divide-and-conquer eigensolver {#algo_syevd}

> **Status:** current · checked 2026-12-10 against `include/batchlas/device/lapack/syevd.hh`.

`device::syevd<J, UL, tier::Blocked<32>>` is xSYEVD inside a user kernel: one symmetric or Hermitian matrix
per `WorkGroup<256>`, eigenvalues ascending, eigenvectors over A on request. `device::syev` runs the same kernel for eigenvectors
above order 32. Timings: @ref perf_stedc.

## syevd: the pipeline

1. `sytrd` reduces A to a tridiagonal T; Upper input is mirrored first, and a complex T is made real.
2. `stedc` solves T.
3. `ormqr` applies the reflectors, and the pairs are sorted.

Without vectors, `stedc` still forms them in its own workspace
([why](../perf/stedc.md#stedc-eigenvalues-only-still-builds-eigenvectors)): a serial QL sweep in one
work-group was mostly slower ([complex](../perf/stedc.md#stedc-complex-syevd)). The eigenvalues are bit for bit
those of the run with vectors. The tile sizes are in
[timings](../perf/stedc.md#stedc-syevd-after-the-sytrd-and-merge-rework). `syev_blocked_run` drives both `syev`
and `syevd`; only the tridiagonal step differs.

## syevd: the in-group stedc

The method is that of @ref algo_stedc, run level by level in one work-group:

- **Scale.** T is scaled by a power of two, which is exact. The host `stedc` does not scale, so the two do
  not agree bit for bit.
- **Leaves** of at most 32 are solved by `steqr`, one per sub-group.
- **Merges.** Roots and vectors of a whole level are dealt out to the work-items together; only the
  deflation and the two `gemm`s run merge by merge.
- **Deflation** uses xLAED2's pair test, without which repeated eigenvalues stalled a root
  ([evidence](../perf/stedc.md#stedc-the-pair-deflation-test)).
- `info` is 1 when a root or a leaf does not converge. `bdsdc` runs this same `stedc`.

## syevd: workspace

About \f$3n^2\f$ elements per matrix, against \f$1.2n^2\f$ for `syev`'s values-only blocked tier; a complex matrix adds a real
\f$n^2\f$. Local memory: at most 16 KB for a real matrix, 24 KB for a complex one.

## syevd: not provided

- No host route uses it until it beats the host `syev` by 1.10x at batch 128 to 4096.
- No `sygvd`: compose `potrf`, `sygst` and `syevd` in one kernel.
- Only `WorkGroup<256>`.
