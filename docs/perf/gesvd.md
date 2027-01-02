# GESVD {#perf_gesvd}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2 · checked 2026-10-29

Measurements behind the batched SVD's kernels and constants, 2x RTX 4090, 2026-08-06 to 2026-10-23. Design: @ref design_gesvd. Raw
grid: `benchmarks/results/gesvd_vs_gesvdj_rtx4090.csv` (Git LFS).

## gesvd: what routes today {#gesvd-what-routes-today}

How a family is chosen: @ref design_rules_and_race.

| family | kernel | limits |
|---|---|---|
| `jacobi` | `gesvdj_cta` | GPU, not Hermitian, \f$\max(m,n) \le\f$ 64 (32 for `complex<double>` with vectors) |
| `cta` | `gesvd_cta` | GPU, \f$\max(m,n) \le 32\f$, no thin request, real general or square Hermitian |
| `blocked` | `gebrd` + `bdsdc` + `ormbr` | GPU; any general input, or square Hermitian |
| `vendor` | `gesvdjBatched` (CUDA) / LAPACKE loop | CUDA only inside cuSOLVER's envelope (\f$\max(m,n) \le 32\f$, packed A and U, not thin); never ROCm |

## gesvd README headline: Jacobi vs gesvdjBatched per matrix {#gesvd-readme-headline-jacobi-vs-gesvdjbatched-per-matrix}

Float, all vectors, batch 16384, 2026-08-07, µs per matrix: \f$n = 8\f$ 0.00636 vs 0.339 (53x); \f$n = 32\f$ 0.468 vs 0.768 (1.64x). Double at
\f$n = 8\f$ / \f$16\f$ / \f$32\f$: 41x / 15x / 7.4x.

## gesvd: promoting Jacobi to the default at n up to 32 {#gesvd-promoting-jacobi-to-the-default-at-n-up-to-32}

Float, \f$n = 32\f$, `max_relerr` at \f$\kappa = 10^3 / 10^4 / 10^6\f$: CTA 3.1e-3 / 0.235 / 1.86, Jacobi 1.2e-5 / 7.1e-5 / 5.6e-3, cuSOLVER
1.1e-5 / 8.3e-5 / 8.7e-3. Jacobi is 23x faster than CTA at \f$n = 8\f$ and tied at \f$n = 32\f$. Test with a dense matrix: a diagonal one is
solved exactly by every path.

## gesvd: the wide band 33 to 64 {#gesvd-the-wide-band-33-to-64}

Float, batch 4096, full vectors, µs per matrix: Jacobi 3.18 / 4.86 / 7.25, Blocked 1.85 / 2.93 / 4.86 at \f$n = 33\f$ / \f$48\f$ / \f$64\f$. Blocked is
faster and more accurate below \f$\kappa \approx 10^4\f$; `BATCHLAS_GESVD_ROUTE=jacobi` reaches Jacobi, which is better above.

## gesvd defect A: the normal equations square kappa {#gesvd-defect-a-the-normal-equations-square-kappa}

Singular values taken from the eigenvalues of \f$B^T B\f$ have
\f$\lvert\delta\sigma_i\rvert/\sigma_i \sim \tfrac{\varepsilon}{2}(\sigma_{\max}/\sigma_i)^2\f$: in float, \f$\kappa = 10^3\f$ leaves no correct digit in
\f$\sigma_{\min}\f$. Hence Jacobi to 32 and `bdsdc` above; the normal-equations branch remains behind
`BATCHLAS_GESVD_BIDIAG=normal` for A/B only.

## gesvd defect C: an accuracy harness that could not see relative error {#gesvd-defect-c-an-accuracy-harness-that-could-not-see-relative-error}

`benchmarks/gesvd_relacc.cc` reports `max_relerr` against the exact constructed spectrum, the residual and the unitarity over
\f$\kappa = 10^1..10^7\f$ (float) and \f$10^1..10^{14}\f$ (double). The generator uses CGS2, because Chol2 squares \f$\kappa\f$.

## gesvd defect D: perf sweeps that stopped at batch 64 {#gesvd-defect-d-perf-sweeps-that-stopped-at-batch-64}

At \f$n = 32\f$, \f$\mathrm{batch} \le 64\f$ measures launch overhead: `benchmarks/gesvd_vendor_benchmark.cc` sweeps from batch 4096. Match
`gesvdjInfo_t` tolerance, `max_sweeps` and sort order.

## gesvd Tier 0: the cuSOLVER gesvdjBatched binding {#gesvd-tier-0-the-cusolver-gesvdjbatched-binding}

`gesvd_vendor` on CUDA calls `cusolverDnXgesvdjBatched` for \f$m, n \le 32\f$ and throws outside it: a looped or approximate solver under the
same name would corrupt the comparison. \f$V\f$ is transposed into \f$V^H\f$ last, out of place; views must be tightly packed.

## gesvdj_cta Tier 2: preconditioning, tested and rejected {#gesvdj_cta-tier-2-preconditioning-tested-and-rejected}

| Alternative | Result | Verdict |
|---|---|---|
| QR preconditioning | sweeps unchanged; relerr 2x better at \f$\kappa = 10^6\f$ | rejected; the lever for an accuracy-only option |
| de Rijk pre-ordering | 8.91 / 15.53 sweeps | removed |
| untaken pre-ordering branch in the kernel | 13% slower, register pressure | deleted |
| `cta_wg_size_multiplier` 2 / 4 | 8.85 / 9.01 ms vs 7.67 at 1 | default 1 kept |

## gesvd Tier 3: bdsdc as the bidiagonal solver {#gesvd-tier-3-bdsdc-as-the-bidiagonal-solver}

Above 32 the blocked path runs `gebrd`, a bidiagonal SVD, then `ormbr`. `bdsdc`, the default, solves the order-\f$2n\f$ Golub–Kahan
tridiagonal with `stedc`. Float, batch 512, full vectors, \f$n = 128\f$ / \f$256\f$: normal equations 8.4 / 66.3 ms, `bdsdc` 10.0 / 76.4,
`bdsqr` 3255 / 24388. `max_relerr` at \f$\kappa = 10^3/10^4/10^6\f$: normal equations 9.4e-2 / 0.41 / 0.85, `bdsdc` 9.7e-6 / 9.4e-5 / 0.50.
`bdsdc` needs a \f$2n \times 2n\f$ eigenvector matrix per item. `BATCHLAS_GESVD_BIDIAG=normal|bdsqr` switches solver. The 0.5 floor at
\f$10^6\f$ is gebrd's backward stability; only Jacobi gets past it.

### gesvd bdsdc: null-space repair criteria that failed {#gesvd-bdsdc-null-space-repair-criteria-that-failed}

With zero singular values the Golub–Kahan null space is degenerate and the selected columns' halves need not be
orthogonal. Columns with small \f$\sigma\f$ are rebuilt by Gram–Schmidt against the final columns.

| Alternative | Result | Verdict |
|---|---|---|
| Repair from the partner (\f$-\sigma\f$) column | a flipped sign: 1.18 relative reconstruction error | rejected |
| Detect damage by a vanishing half-norm | two zero \f$\sigma\f$: norms 1.000 yet \f$U_{14}\cdot U_{15} = 1.0\f$ | rejected |
| Tolerance \f$8n\varepsilon\f$ | fired on ordinary random matrices at \f$n = 256\f$ | rejected: no factor of \f$n\f$ |
| Search the candidate axis | 251 attempts for \f$U\f$ | rejected: rank axes by \f$1 - \sum_t Q_{ct}^2\f$ in one pass |

### gesvd bdsdc: the repair threshold from the resolution limit {#gesvd-bdsdc-the-repair-threshold-from-the-resolution-limit}

Column \f$i\f$ contributes orthogonality error \f$\sim \varepsilon\sigma_{\max}/(2\sigma_i)\f$, so for target \f$\tau\f$ the
repair must cover \f$\sigma_i \ge \varepsilon\sigma_{\max}/(2\tau)\f$; \f$\tau = 10^{-3}\f$ (`kOrthTarget`) gives multiplier
500. Float \f$n = 64\f$: orthogonality at \f$\kappa = 10^6\f$ goes 0.143 → 1.1e-4; 3000 gives worse reconstruction.

### gesvd bdsqr: the missing zero-shift chase {#gesvd-bdsqr-the-missing-zero-shift-chase}

A negligible diagonal entry needs LAPACK's zero-shift chase in both directions (right inside the block, left at the
bottom); one direction never converges. The test needs mixed-sign \f$d, e\f$, exact zeros and six decades of
conditioning.

## gesvd: L2 batch chunking {#gesvd-l2-batch-chunking}

The general blocked path runs the batch in parts: `GESVD_BLOCKED_L2_CHUNK_PERCENT` = 150 for real scalars (float \f$n = 256\f$ vectors b1024:
0.712 of the unsplit time; worst case 1.021). Complex is not L2-chunked (unmeasured). Every part is capped at `max_groups_yz / 2`
([defect 21](../design/known-defects.md#defect-21-range-rounded-past-the-grid)).

## gesvd: the unblocked-gebrd cliff {#gesvd-the-unblocked-gebrd-cliff}

The blocked gebrd threshold is 1: blocked wins at every \f$n\f$ (float, batch 256: 10.3x at \f$n = 33\f$, 104x at 127). The override
`BATCHLAS_GESVD_BLOCKED_GEBRD_MIN` is parsed with bare `atoi` on purpose: an unparseable value yields 0, which still selects blocked.

## gesvd: the gebrd panel-width split from ORMQR {#gesvd-the-gebrd-panel-width-split-from-ormqr}

`gebrd_blocked`'s panel width is `GEBRD_BLOCK_SIZE_*` (16, 8, 8, 16, 16), separate from `ORMQR_BLOCK_SIZE_*`: gebrd is flat where ormqr varies
2.16x. The solve and its buffer-size twin must move together.

## gesvd: complex general on the blocked path {#gesvd-complex-general-on-the-blocked-path}

`gebrd` reduces complex \f$A\f$ to a *real* bidiagonal (real-beta `zlarfg`), the real `bdsdc` solves it, its vectors are widened into \f$U\f$ and
\f$V^H\f$, and the complex `unmbr` runs unchanged; \f$m < n\f$ solves \f$A^H\f$. complex\<float\>, ms per call, `blocked` vs `jacobi`: \f$n = 33\f$ b2048
without vectors 3.43 vs 39.7; \f$n = 64\f$ b2048 with vectors 13.76 vs 464.6. Jacobi keeps better relative accuracy at \f$\kappa \gtrsim 10^4\f$.
`bdsdc` vectors lose orthogonality as \f$\sim \varepsilon\kappa\f$.

## gesvd: open debts

- **gesvdjBatched tunables.** Only `SetSortEig` is applied; its \f$32 \times 32\f$ limit is from the guide, unprobed above.
- **No `gesvdaStridedBatched` route.** It is approximate and must not share a benchmark name with the exact route.
- **32 → 33 cliff for real input.** A \f$C = 48\f$ rung needs \f$P = 16\f$ (three rows per lane).
- **Rescale headroom at \f$C = 64\f$.** The global rescale ignores columns 32..63. Observed, not measured.
- **`complex<double>` with vectors stops at 32** (local memory).
