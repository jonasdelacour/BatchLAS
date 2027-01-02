# syevx: design of the partial symmetric eigensolver {#design_syevx}

> **Status:** current · checked 2026-10-29

`syevx` returns \f$k\f$ eigenpairs of a symmetric or Hermitian matrix, by extreme end or by an
index or value range. It dispatches to one of four algorithms by a hand-written rule in
`syevx_select_algorithm`. Measured crossovers are on @ref perf_syevx.

## syevx algorithms

| Algorithm | Input | Method | Chosen by Auto when |
|---|---|---|---|
| `Direct` | dense; all types, ranges and `jobz` | the public `syev`, then select | \f$n \le 64\f$, eigenvalues only, complex, or below the `DirectSubset` gates |
| `DirectSubset` | dense, real only (`syevx_direct_subset_supported`); in-order Queue; 32-wide sub-groups (`sy2sb`'s larft) | `sy2sb`, `sb2st`, `stebz`, `stein`, back-transforms on \f$k\f$ columns | eigenvectors at large \f$n\f$ and batch |
| `LOBPCG` | CSR (dense on explicit request) | batched LOBPCG, optional ILU(k) or Jacobi preconditioner | sparse input, extremal ranges only |
| `Filtered` | CSR or dense | scaled Chebyshev filter with Rayleigh-Ritz | never; explicit request only |

On dense real input with eigenvectors, Auto picks `DirectSubset` when \f$n \ge 1024\f$ and \f$n \cdot \mathrm{batch} \ge 128 \cdot 1024\f$, and
`Direct` otherwise; the rule has no \f$k/n\f$ term, because the advantage is flat in \f$k\f$. An explicit `DirectSubset` request on complex input
runs `Direct`; on a device without 32-wide sub-groups it throws `batchlas::unsupported`. No vendor routine is a batched subset
eigensolver.

## syevx: the flop-count cost model

Leading-order flops, real \f$n \times n\f$, \f$k\f$ wanted pairs: full one-stage \f$\approx 4.7n^3\f$, full two-stage \f$\approx 6.7n^3\f$, `DirectSubset`
\f$\approx \tfrac43 n^3 + 4n^2k\f$, a Chebyshev filter of degree \f$d\f$ \f$4dn^2k\f$ per pass. The subset ceiling is about 3x as \f$k/n \to 0\f$
(measured best 2.40x). Iterative methods on dense input break even only at \f$k < n/(3d)\f$.

## syevx small n: why Direct is the answer

For \f$n \le 64\f$ a CTA-resident solver is bound by occupancy, shared-memory traffic and sweep count, not flops, so a subset kernel would
land within noise of `syev_cta`.

## syevx for batches of medium matrices

`DirectSubset` stages: `sytrd_sy2sb` (dense to band), `sytrd_sb2st_hh` (band to tridiagonal, keeps Q2),
`stebz` (subset eigenvalues), `stein` (subset eigenvectors), `unmqr_hb2st` (through Q2) and
`ormqr_blocked` (through Q1; host LAPACKE `ormqr` on `Backend::NETLIB`), both on \f$k\f$ columns.

- The tridiagonal subset stage is off the critical path, so it must be correct and batched, not fast: bisection with inverse iteration
  over MRRR.
- Per-matrix adaptivity (filter degree, block width) breaks the uniform shapes batched GEMM needs: take the max or min over the batch.
- LOBPCG allocates four \f$n \times 3k \times \mathrm{batch}\f$ buffers; `DirectSubset` needs about an order of magnitude less.

## syevx algorithm verdicts

### Bisection and inverse iteration, stebz and stein: build

Each eigenvalue maps to one lane with no communication. Inverse iteration's loss of orthogonality in tight clusters costs \f$O(nk^2)\f$ to
repair, which does not bind at \f$k \ll n\f$.

### Chebyshev-Davidson: consider as the LOBPCG replacement for unpreconditioned problems

Not built. The polynomial filter is the expansion operator, so no preconditioner is needed. Unpreconditioned LOBPCG stagnates, and that
is the default configuration; `Filtered` covers much of the same ground.

## syevx dispatcher rules

### syevx dispatcher: problem arguments are validated before dispatch

The preconditioner and range checks run before `syevx_select_algorithm`, so an illegal combination cannot reach `Direct` or
`DirectSubset` (which ignore preconditioners) unseen. A short `m` span is rejected on the host.

### syevx dispatcher: which preconditioner is legal at which end

- An ILU(k) factor comes from the caller (`SyevxParams::preconditioner`) or is built from the workspace
  (`build_preconditioner`, CSR only). Both at once throw.
- ILU(k) and `Jacobi` approximate \f$A^{-1}\f$ and help only the smallest pairs: either with
  `find_largest` throws ([measured](../perf/syevx.md#lobpcg-jacobi-preconditioners)).
- `JacobiShifted`, \f$(\mathrm{diag}(A) - \lambda I)^{-1}\f$ at the current Ritz value, is legal at either
  end.
- An explicit `preconditioner_type` must agree with the ILU(k) fields, else it throws.

### syevx dispatcher: environment override versus explicit request

An environment default degrades where an explicit request throws, so a whole suite can run on one algorithm. Trap:
`BATCHLAS_SYEVX_ALGORITHM` wins whenever it is set, and an unrecognised value parses to `Auto`. `BATCHLAS_SYEVX_PRECONDITIONER` supplies only
the default: a configured ILU(k) factor always wins, and `Jacobi` is dropped for `find_largest`.

### syevx: why the preconditioner environment variable is only a default

An algorithm can be substituted because only performance changes. Silently ignoring an ILU(k) factor the caller built would be a
correctness surprise. `Auto` never picks a Jacobi form.

### syevx dispatcher: sparse input and an explicit Filtered request

On CSR, `Direct` and `DirectSubset` degrade to LOBPCG, an explicit `Filtered` is honoured, and `Auto` lands on LOBPCG. Trap: the CSR branch
must stay below the non-extremal range check, or an interior range would return extremal pairs instead of throwing.

## syevx path details

### syevx Direct: the range is checked at its own entry point

`syevx_direct` and `syevx_direct_subset` are public, so they re-check Index and Value ranges. `syevx_direct_subset` also throws on an
out-of-order Queue and on complex or CSR input, before the \f$O(n^3)\f$ reduction. `neigs` above \f$n\f$ is clamped.

### syevx DirectSubset: reported as converged, with a caveat

`info` is 0 for every item. That is not a check: `stebz` gives no exit status and `stein` runs a fixed number of inverse iterations. A real
flag needs a residual check (not implemented).

### syevx Filtered: the scaled Chebyshev filter

One outer iteration: \f$Y = p_m(A)X\f$ (\f$m\f$ matvecs), orthonormalize, \f$H = Y^HAY\f$, `syev` of
\f$H\f$, Ritz vectors \f$X = YZ\f$. \f$p_m\f$ maps the unwanted interval into \f$[-1, 1]\f$, where
\f$|T_m| \le 1\f$; the wanted end grows like \f$\cosh(m\,\mathrm{acosh}\,x)\f$. The cut is the first
unwanted Ritz value. The recurrence is the scaled Zhou/Saad form

\f[
Y_1 = \frac{\sigma_1}{e}(A - cI)X, \qquad
Y_{j+1} = \frac{2\sigma'}{e}(A - cI)Y_j - \sigma\sigma' Y_{j-1},
\f]

because unscaled \f$T_{25}(3) \approx 10^{38}\f$ is float infinity. Guard directions (`extra_directions`; 0 means `max(2, k/4)`) keep the last
wanted pair from converging slowly.

### syevx Filtered: normalising the filter and capping its degree

**Normalise at the extreme Ritz value**, not the Gershgorin bound, which overestimates the spectral radius until the block underflows.
**Cap the degree by precision:** past what the working precision holds, the block is rank-deficient and the Cholesky-based `ortho`
returns NaN. The cap is a ratio budget of \f$\epsilon^{-1/4}\f$, reduced by **min** across the batch.

### syevx Filtered: the problem-derived degree

Behind `BATCHLAS_SYEVX_FILTER_DEGREE_AUTO=1`, off by default ([measured](../perf/syevx.md#syevx-automatic-chebyshev-filter-degree)). Each
item's \f$d_{need} = \log(\text{worst residual} / \text{target}) / \mathrm{acosh}\,y_{edge}\f$ is clamped to \f$[10, 40]\f$ and reduced by **max** across the
batch. Precedence: `BATCHLAS_SYEVX_FILTER_DEGREE` > `params.filter_degree` > derived > `kDefaultFilterDegree`.

## syevx: range selection {#design_syevx_range}

`SyevxSelect::Index` selects pairs `il..iu` of the ascending spectrum (LAPACK `range = 'I'`); `Value`
selects \f$v_l < \lambda \le v_u\f$ (`range = 'V'`). Both work from C++ and Python on `Direct` and `DirectSubset`.

### syevx range: the m output and what neigs means

For a Value range the count is known only after the reduction and differs per item. As in LAPACK, the
caller declares a capacity, the library writes \f$\min(m[b], \mathrm{neigs})\f$ pairs, lowest first, and
reports the true \f$m[b]\f$; \f$m[b] > \mathrm{neigs}\f$ is the overflow signal, never a silent truncation.

| `select` | `neigs` means | `m[b]` is |
|---|---|---|
| `Extremal` | number wanted | always `neigs` |
| `Index` | must equal `iu - il + 1` | always `neigs` |
| `Value` | capacity of `W` and `V` per item | the true count; may exceed `neigs` |

`W` past `m[b]` is untouched; `V` past `m[b]` is exactly zero. Explicit ranges return ascending order unless `SyevxParams::order` says
otherwise; `Extremal` keeps descending under `find_largest`.

### syevx range: SyevxSelect rather than EigenRangeType

`SyevxSelect { Extremal, Index, Value }` defaults to `Extremal`. `EigenRangeType` is not reused because its default `All` means every
eigenvalue. Overloads without `m` throw on `Value`, and are inline forwarders. In Python `bl.syevx` returns `m` only when a range is requested;
`bl.syevx_range` returns per-item lists plus `counts`, `truncated` and `capacity`.

### syevx range: normalization and validation

`syevx_resolve_range` is the single normalization point for every solve and every `buffer_size`. The work count is clamped to \f$n\f$; the
caller's `neigs` stays the output stride. `validate_syevx_range_params` throws for Index with \f$il < 0\f$, \f$iu \ge n\f$, \f$il > iu\f$ or
`neigs != iu - il + 1`, for Value with \f$v_l \ge v_u\f$, and for Value without `m`.

### syevx range: throw, do not degrade

Only `Direct` and `DirectSubset` answer a non-extremal range. LOBPCG and `Filtered` would not fail but answer a different question, so sparse
input with such a range throws, and so does an explicit `LOBPCG` or `Filtered`. `BATCHLAS_SYEVX_ALGORITHM=lobpcg|filtered` degrades to `Direct`
with a warning.

### syevx range: why the thresholds carry over unchanged

The crossovers depend on \f$(n, \mathrm{batch}, \mathrm{jobz})\f$, not on \f$k\f$, and spectrum position cannot change the cost of either dense
path. For a Value range the selector sees the capacity.

### syevx range: stein's per-item count bound

`stein` takes one uniform \f$k\f$; with a Value range item \f$b\f$ has \f$m[b] \le k\f$ valid eigenvalues and a stale tail, so it needs the per-item
bound, or inverse iteration runs on garbage shifts. It zeroes columns at or beyond \f$m[b]\f$, and the back-transforms keep the capacity
column count. `SteinTest.PerItemCountsIgnorePoisonedTail` discriminates through its second assertion: unused columns, pre-poisoned, must
come back exactly zero.

### syevx range: stein workspace scaling

`stein` allocates \f$21\,nk \cdot \mathrm{batch}\f$ bytes in float, about 2.8 GB at \f$n = 1024\f$, batch 128, `neigs = n`. Callers must pass a
realistic capacity.

### syevx range: the host reference oracle

A full host `syev`, then selection by index or by \f$(v_l, v_u]\f$. Value cases use `Matrix::TriDiagToeplitz` (closed-form eigenvalues) with
boundaries in spectral gaps. An Index block touching either end must be bit-identical to the `Extremal` call.

### syevx range: Direct and DirectSubset may disagree on m by one

`Direct` counts by a sorted search, `DirectSubset` by a Sturm count, so a boundary within rounding distance of an eigenvalue can make them
differ by one. This is the documented tolerance.

## syevx validation

Every returned pair is checked by residual \f$\|Ax_i - \lambda_i x_i\| / (\|A\|\,\|x_i\|)\f$ and
orthogonality \f$\|V^TV - I\|\f$ (the binding constraint on clusters; the Wilkinson-matrix `stein` test is
the gate), through `EXPECT_VERIFY` (@ref design_verification). fp64 CPU failures on the primary machine
are usually the broken OpenBLAS Cooperlake `dgemm`; check a known-good BLAS first.

## syevx open debts

- `DirectSubset` reports `info = 0` without a residual check.
- `BM_SYEVX_RangePosition` not run ([measurement debts](../perf/syevx.md#syevx-open-measurement-debts)).
- `stein` scratch scales with \f$nk \cdot \mathrm{batch}\f$.
- LOBPCG: staircase locking, warm start, a Chebyshev preconditioner.
- Fused filtered CTA solver for small \f$n\f$: not built.

## syevx sources

- [Dhillon, Parlett and Voemel: MRRR (TOMS)](https://dl.acm.org/doi/10.1145/1186785.1186788)
- [ChASE: Chebyshev Accelerated Subspace iteration Eigensolver](https://arxiv.org/pdf/1805.10121)
- [Zhou and Saad: a Chebyshev-Davidson algorithm (SIMAX)](https://dx.doi.org/10.1137/050630404)
- [Knyazev: LOBPCG (SISC)](https://epubs.siam.org/doi/10.1137/S1064827500366124)
- [Duersch, Shao, Yang and Gu: a robust and efficient implementation of LOBPCG](https://arxiv.org/pdf/1704.07458)
