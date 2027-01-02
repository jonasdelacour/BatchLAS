# SYEVX {#perf_syevx}

> **Status:** current · RTX 4090 (sm_89), CUDA backend, float unless a row says otherwise

Measurements behind `syevx`. Design is in @ref design_syevx; range selection in @ref design_syevx_range. LOBPCG iteration counts are CPU
(NETLIB) builds with `BATCHLAS_SYEVX_CHECK_EVERY=1`.

## syevx: routing thresholds as they stand

`syevx_select_algorithm` (`src/ops/syevx/syevx.cc`, constants at the top of the file):

| condition | route |
|---|---|
| `n <= kSyevxSmallN` (64) | `Direct` |
| eigenvalues only (`jobz != EigenVectors`) | `Direct` |
| eigenvectors, real `T`, `n >= kSyevxSubsetMinN` (1024) **and** `n * batch >= kSyevxSubsetMinWork` (128*1024) | `DirectSubset` |
| everything else dense | `Direct` |
| sparse (`MatrixFormat::CSR`) | `LOBPCG`, or `Filtered` only when explicitly requested |

`k` does not enter the rule. `Auto` never picks `Filtered`. An explicit `DirectSubset` on complex input
degrades to `Direct`. `BATCHLAS_SYEVX_ALGORITHM` overrides `SyevxParams::method`.

## syevx: the Direct baseline was never cuSOLVER

Every dense `Direct` solve goes through the public `syev`, so it follows @ref perf_syev and may run the vendor.

## syevx: DirectSubset batch crossover with eigenvectors

`BM_SYEVX_CrossoverVectors`, float, eigenvectors. Cells are Direct time / DirectSubset time (above 1:
DirectSubset wins).

| shape | b=1 | b=4 | b=16 | b=64 | b=256 |
|---|---|---|---|---|---|
| `n=1024, k=8` | 0.09 | 0.34 | 0.36 | 1.00 | 2.40 |
| `n=2048, k=8` | 0.06 | 0.28 | 0.43 | 1.12 | 1.98 |

- The batch-parallel reduction starves at small batch. Above `n = 2048` the rule is extrapolated.
- `k` does not matter: at `n = 1024, batch = 128` the ratio is 1.38 to 1.57 for `k = 8..102`.
- Eigenvalues only, Direct wins every shape by 3x to 5x.

## syevx: the first GPU crossover measurement (superseded baseline)

Filtered's dense niche is narrow (`n >= 1024`, `k/n` about 1 %, small batch, under 2x) and it has a convergence failure mode, so it stays
opt-in; LOBPCG on dense input was 10x to 100x behind Direct.

## syevx: Filtered vs LOBPCG on CSR

Float, eigenvectors, 16 nonzeros/row, `k` about 1 % of `n`, tol 1e-6, 2026-08-06. LOBPCG time / Filtered time (above 1: Filtered wins):

| n | batch | largest end | smallest end |
|---|---|---|---|
| 1024 | 1  | **8.8**  | **2.7** |
| 2048 | 64 | **1.4**  | 0.73 |
| 4096 | 64 | 0.88     | 0.51 |

Filtered wins 15 of 18 (shape, end) cells and is 5x to 10x more accurate, but loses at batch 64 for `n >= 2048`. `Auto` stays on LOBPCG for
CSR: a sparse rule needs a batch term and more than one operator family.

### syevx: the diagonal boost gap sweep and LOBPCG stagnation

Scaling a random diagonal does not close the extremal gap, so `diagonal_boost` is not a difficulty knob. LOBPCG runs the full
200-iteration budget every time; Filtered is more accurate in 2.4x less time through cheaper iterations. A stencil family would test
[the Chebyshev-Davidson verdict](../design/syevx.md#chebyshev-davidson-consider-as-the-lobpcg-replacement-for-unpreconditioned-problems).

### syevx: automatic Chebyshev filter degree

`kDefaultFilterDegree = 10` (untuned) unless pinned (`BATCHLAS_SYEVX_FILTER_DEGREE` or `params.filter_degree`). The derived degree behind
`BATCHLAS_SYEVX_FILTER_DEGREE_AUTO=1` stays off: derived / fixed time was 2.18x at batch 1 and 0.48x at 16, because every item runs at the
most demanding item's degree. Derivation: @ref design_syevx.

## syevx Tier 1: stebz and stein

`stebz` (batched bisection) clamps \f$|q|\f$ below `pivmin` in the Sturm recurrence, as `dlaebz` does; without it the count is not monotone.
`stein` is inverse iteration, then MGS within clusters. **Testing trap:** doubled eigenvalues of a block-diagonal matrix are
orthogonal for free; use the Wilkinson matrix \f$W^+_{2m+1}\f$.

## syevx Tier 2: DirectSubset

`sytrd_sy2sb` → band-to-tridiagonal → `stebz` → `stein` → back-transforms on the `k` columns (\f$Q_2\f$ via
`unmqr_hb2st`, then \f$Q_1\f$ via `ormqr`). Real types, dense only. **Trap:** `apply_phase_rows` must take its column count from `cols()`; `rows()`
writes out of bounds on the \f$n \times k\f$ block.

## syevx Tier 3: Filtered

Bounds → Chebyshev filter → `ortho` → Rayleigh-Ritz; dense and CSR, real and complex, no preconditioner,
reachable only explicitly. Its two NaN rules are in
[the Filtered design notes](../design/syevx.md#syevx-filtered-the-scaled-chebyshev-filter). Tests assert eigenvalues against a reference `syev`:
a self-consistent pair need not be a *wanted* pair.

### syevx: the parallel Gershgorin bounds kernel

One work-item per row, then a second kernel reduces the partials. The inner `j` loop stays serial and ascending, so the result is
bit-identical to the serial one; keep that order.

## LOBPCG: host synchronization only at convergence checks

The loop drains to the host only at the convergence check (every `BATCHLAS_SYEVX_CHECK_EVERY`, default 4): overshooting by a few iterations
costs less than the drains. The criterion is the backward-stable \f$\|r\| / (\|Ax\| + |\lambda|\,\|x\|)\f$;
\f$\|r\|/(\|x\|\,|\lambda|)\f$ never converges for \f$\lambda \to 0\f$.

## LOBPCG: device-staged instrumentation

The residual kernel writes a pool staging buffer; one host pass after the loop scatters into the caller's spans, which are not
guaranteed device-accessible. If instrumentation is set after `syevx_buffer_size` there is no staging room and the host-read path
runs.

## LOBPCG: soft locking by column masking

Off by default; `BATCHLAS_SYEVX_SOFT_LOCK=1` enables it. A column locks when `residual_j <= BATCHLAS_SYEVX_LOCK_FACTOR * tol` (0.1); locking at
exactly `tol` oscillates. Because `ortho` mixes columns, both sides are masked: before `ortho` a locked column gets a deterministic
pseudo-random vector (else \f$R^TR\f$ is singular), after it the column is zeroed and its `StAS` diagonal gets a sentinel
\f$\pm(\|StAS\|_F + 1)\f$ so the spurious 0 eigenvalue sorts to the unwanted end. No measured win.

## LOBPCG: guard vectors by default

`extra_directions == 0` means `max(2, neigs/4)`; an explicit width wins. Over eight shapes it cut iterations by 34 % to 50 %.

## LOBPCG: column-reversal kernels removed

X stays in `syev`'s ascending order: column \f$j\f$ pairs with `lambda[eig_offset + j]`, and the `X_best` snapshot supplies largest-first order.
`SyevxLobpcgVectorsTest` checks per-pair residuals; `NoEigenVectors` tests cannot catch a column-to-eigenvalue mismatch.

## LOBPCG: X-only fill and power-iteration start

The random fill covers only X. For `find_largest`, \f$X \leftarrow \mathrm{ortho}(AX)\f$ runs `init_power_iterations` times first (default 4):
12 % to 44 % fewer iterations. With 8, rank-deficient blocks make the Cholesky `ortho` return NaN.

## LOBPCG: Jacobi preconditioners

`SyevxParams::preconditioner_type`; neither form is picked by `Auto`.

- **`Jacobi`** (\f$\mathrm{diag}(A)^{-1}\f$): rejected for `find_largest`. On a dominant positive diagonal it takes 2.1x to 7.3x fewer
  iterations; a per-item test disables it where `diag(A)` is not positive definite.
- **`JacobiShifted`** (\f$(\mathrm{diag}(A) - \lambda I)^{-1}\f$): legal at both ends but degenerates where `Jacobi` wins. On a constant
  diagonal it is a per-column scalar, to which LOBPCG is invariant
  (`SyevxJacobiIterations.ShiftedIsANoOpOnConstantDiagonal`).

## LOBPCG: the accuracy pin on the projected syev

Kernels are ranked by time only, and cuSOLVER's eigenvalues at float \f$n = 16\f$ are about 1.9e-5 off against 2.7e-6 for CTA, enough to stall
LOBPCG. `projected_syev_pin` therefore pins every projected solve to `cta_fused` when CTA can take the shape (\f$n \le 32\f$); the buffer-size
query uses the same pin, and an explicit `BATCHLAS_SYEV_ROUTE` still wins. `BATCHLAS_SYEVX_PROJECTED_VENDOR` changes workspace size; do not
change it between query and call.

## syevx: open measurement debts

- **Soft locking under Chol2 on GPU** is unmeasured.
- **Filtered's large-batch collapse is unprofiled** (`n = 1024`: 6.7x behind per matrix at batch 64).
- **Sparse routing** needs a mesh/stencil family and a gap-closing experiment.
- **Not done in LOBPCG:** warm starts, a Chebyshev preconditioner.
