# gesvd design {#design_gesvd}

> **Status:** current · checked 2026-10-29

Batched SVD has four families (@ref design_rules_and_race picks one): one-sided Jacobi (`jacobi`, \f$\max(m,n) \le 64\f$), the normal-equations
`cta` path (\f$\le 32\f$), the bidiagonal `blocked` path (`gebrd`, `bdsdc` on the batched `stedc`, `ormbr`), and the vendor. Complex general
input takes `blocked`: `gebrd` leaves a real bidiagonal, which the real `bdsdc` solves. Measurements: @ref perf_gesvd. Source:
`src/ops/gesvd/`.

## gesvd design: why one-sided Jacobi

The accuracy target is cuSOLVER `gesvdjBatched`: relative accuracy
\f$|\delta\sigma_i|/\sigma_i \le O(\varepsilon)\,\kappa(A_c)\f$ with \f$A_c\f$ column-equilibrated
(Demmel–Veselić 1992). Paths through the tridiagonal of \f$B^T B\f$ square \f$\kappa\f$
([defect A](../perf/gesvd.md#gesvd-defect-a-the-normal-equations-square-kappa)).

Hestenes one-sided Jacobi rotates column pairs until the columns are orthogonal; then
\f$\sigma_i = \|A_i\|\f$, \f$U_i = A_i/\sigma_i\f$, and \f$V\f$ is the accumulated rotation. The
rotation test is relative, on the Gram of the current columns:
\f$|a_{pq}| > t\,n\,\varepsilon\sqrt{|a_{pp}|\,|a_{qq}|}\f$. An absolute test against
\f$\max|a_{kl}|\f$ loses the accuracy (LAWN 169, Remark 2.2). Jacobi also needs no back-transform and runs as one kernel. It uses neither column
equilibration ([scaling](#gesvdj_cta-global-power-of-two-scaling)) nor de Rijk ordering
([rejected](../perf/gesvd.md#gesvdj_cta-tier-2-preconditioning-tested-and-rejected)).

## gesvd design: why bdsdc goes through Golub-Kahan

`bdsdc` is not a port of `dlasd*`. For upper bidiagonal \f$B\f$ the matrix
\f$T = \begin{pmatrix} 0 & B^T \\ B & 0 \end{pmatrix}\f$ has eigenvalues \f$\pm\sigma_i\f$; under
the perfect shuffle it is a zero-diagonal tridiagonal of order \f$2n\f$ with off-diagonal
\f$(d_0, e_0, d_1, \dots, d_{n-1})\f$, which the batched `stedc` solves without squaring anything.
That reuses existing device code and is far faster than the sequential `bdsqr`
([table](../perf/gesvd.md#gesvd-tier-3-bdsdc-as-the-bidiagonal-solver)).

- **Extraction is exact:** the \f$+\sigma\f$ eigenvector is \f$(v; u)/\sqrt{2}\f$ interleaved. A
  sign flip on \f$u\f$ when the \f$\pm\sigma\f$ vectors mix costs at most \f$2\sigma\f$ in the residual.
- **Null space:** repeated zero or unresolvable \f$\sigma\f$ collapse eigenvectors.
  `bdsdc_repair_degenerate` rebuilds every column with \f$\sigma_i < 500\,\varepsilon\,\sigma_{\max}\f$
  by Gram–Schmidt (no factor of \f$n\f$;
  [rejected criteria](../perf/gesvd.md#gesvd-bdsdc-null-space-repair-criteria-that-failed)).
- `BATCHLAS_GESVD_BIDIAG`: unset is `bdsdc`; `bdsqr` keeps relative accuracy for tiny \f$\sigma\f$ at 300-400x the cost; `normal` squares
  \f$\kappa\f$.

## gesvdj_cta: the lane-equals-row mapping decision

Lane \f$r\f$ owns row \f$r\f$ of \f$A\f$ and \f$V\f$, so both operands of a rotation sit in one lane: no partner
shuffles, no cross-lane hazard in the update, and the converged-pair skip (`if (sk == 0)
continue;`) is warp-uniform. Keeping
\f$G = A^H A\f$ resident by congruence was rejected: its error is normwise
(\f$\varepsilon\sigma_{\max}^2\f$), which turns the relative test into an absolute one.

## gesvdj_cta: local-memory budget formula

Partition width \f$P = \min(C, 32)\f$ lanes; tile capacity \f$C\f$ is keyed on \f$\max(m,n)\f$: 4, 8, 16,
32, 64 (the 64 rung has 2 rows per lane). `gesvdj_slm_bytes<T>(C, want_vectors)` in `gesvd_native.hh` is the formula, and
`gesvd_jacobi_max_dim` the widest \f$C\f$ whose smallest work-group fits the device budget; both `can_run` and the kernel read it. On the
RTX 4090 `complex<double>` with vectors is capped at 32.

- The pair table packs `p | (q << 8)`; it breaks at \f$C \ge 128\f$.
- \f$U\f$ is never held in local memory.
- \f$\mathrm{LD} = C + 1\f$ is odd: with \f$\mathrm{LD} = 32\f$ the \f$V^H\f$ writeback serialises 32 ways.

## gesvdj_cta: the reduce-scatter G3 trap

The Gram phase scatters \f$V = P/2\f$ dot products over \f$L = P\f$ lanes (pair \f$k\f$ to lanes \f$2k, 2k+1\f$). That is
\f$\log_2 V\f$ scatter steps plus \f$\log_2(L/V)\f$ all-reduce steps: \f$4 + 1\f$ at \f$P = 32\f$, not five
halving steps. Written as five halvings, each dot product sums 16 of 32 rows. The exact-norm reduction (32 values over 32 lanes) is
\f$5 + 0\f$. The tree sum keeps the error at \f$\log_2(m)\,\varepsilon\f$; a lane-sequential sum churns the threshold.

## gesvdj_cta: global power-of-two scaling

Per-column equilibration computes the SVD of \f$AD\f$, which does not factor \f$A\f$. The kernel applies
one power-of-two rescale \f$\beta = 2^{-e}\f$ centred on the geometric mean,
\f$e = \operatorname{round}(\tfrac14(\log_2 \max_c\|A_c\|^2 + \log_2 \min_{\|A_c\|>0}\|A_c\|^2))\f$:
exact round trip, and for float a tolerated column-norm ratio of \f$1.7\times10^{38}\f$ against
\f$9.2\times10^{18}\f$ when centred on the maximum. Zero input keeps \f$\beta = 1\f$. The norm
epilogue uses a scaled sum of squares; otherwise an underflowing norm gives \f$\sigma = 0\f$ and a
fabricated \f$U\f$ column. Only the first 32 columns feed the max/min
([unverified candidate](known-defects.md#unverified-candidates)).

## gesvdj_cta: sweep, convergence and extraction rules

- `tol = tol_multiplier * CC * eps`. A rotation with \f$s = 0\f$ is inactive, or every problem runs all sweeps (30x).
- The norm recurrence clamps both sides at zero, and exact norms are recomputed every sweep.
- Termination needs two consecutive zero-rotation sweeps; `info` tests exactly that predicate.
- \f$\sigma_i\f$ is a final exact column norm times \f$1/\beta\f$; reading `Nrm_local` reintroduces the normal-equations defect.
- Sort descending with a rank sort that breaks ties on index; do not also reverse.
- In the \f$V^H\f$ writeback the lane is the output row, so the Thin bound applies to `lane`, not to the inner loop.

## gesvdj_cta: rank deficiency, Thin and m < n

The zero threshold is \f$\mathtt{zero\_sigma\_multiplier}\cdot\varepsilon\cdot\sigma_{\max}\f$;
\f$\varepsilon\max(1, \sigma_{\max})\f$ zeroes everything at \f$\sigma_{\max} = 10^{-10}\f$. Columns
\f$\mathrm{CC}, \dots, \mathrm{RR}-1\f$ of a full \f$U\f$, and columns below the threshold, are completed in-kernel by two passes of classical
Gram–Schmidt with a trial cursor across output columns. `SvdVectors::Thin` skips completion but still repairs deficient columns.
\f$m < n\f$ solves \f$A^H\f$ transposed at load.

## gesvdj_cta: traps and dead ends

- `gesvdj_cta.cc` must stay in `EXTENSIONS_CTA_SOURCES`; elsewhere it silently gets a CPU AOT image.
- Index `pk`, `qk`, `g`, `ap`, `aq` only at compile time, or the array spills. Do not fully unroll the round loop.
- The pair-table stride is `kRotSlots`, not `pairs_per_round` (they differ when \f$\mathrm{CC} < P\f$), and its fill ends in a barrier, so it precedes
  the `prob_id >= nb` early return.
- `[[sycl::reqd_sub_group_size(32)]]` is required: off NVPTX correctness rests on sub-group lockstep.
- \f$A\f$ is destroyed.

## gesvd design: why SvdVectors::Thin exists

`SvdVectors` follows LAPACK `jobu`/`jobvt`: `None`, `All` ('A'), `Thin` ('S'). For tall-skinny input
All is unusable (a \f$10000 \times 32\f$ float problem needs a 400 MB \f$U\f$). Thin equals All for \f$U\f$ when
\f$m \le n\f$ and for \f$V^H\f$ when \f$m \ge n\f$; entry points canonicalise with `canonical_jobu` /
`canonical_jobvh`, and a `*_buffer_size` must canonicalise exactly as its run path does. LAPACK 'O'
is absent; if added, append the enumerator so ordinals stay stable.

## gesvd design: vendor binding and dispatch

- `include/batchlas/blas/functions/gesvd.hh` declares `backend::gesvd_vendor` only; each backend TU
  (`cusolver.cc`, `rocsolver.cc`, `netlib_lapack.cc`) defines it. A header definition would collide.
- `launch` and `workspace` in `gesvd.cc` are `std::visit`s over `GesvdChoice`.
- `can_run` (correctness only) requires a homogeneous, unmasked batch and, for natives, a GPU.
  `jacobi`: not Hermitian, sub-group 32, \f$\max(m,n) \le\f$ `gesvd_jacobi_max_dim`. `cta`:
  sub-group 32, \f$\max(m,n) \le 32\f$, not thin, real general or square Hermitian. `blocked`: general
  or square Hermitian. `vendor`: on CUDA \f$\max(m,n) \le 32\f$, packed, not thin, vectors or square;
  never on ROCm.
- A pin `can_run` refuses throws (`BATCHLAS_GESVD_ROUTE=jacobi` at \f$128 \times 128\f$); only `native` and
  `vendor` fall back to auto.
- Order lives in the tables; Jacobi ranks ahead of `cta` on accuracy
  ([evidence](../perf/gesvd.md#gesvd-promoting-jacobi-to-the-default-at-n-up-to-32)) and stays
  admissible to 64 so a pin reaches 33..64
  ([evidence](../perf/gesvd.md#gesvd-what-routes-today)). Where a table ranks `cta` first for real
  input with vectors,
  [known defect 18](known-defects.md#defect-18-gesvd_cta-left-vectors-lose-orthogonality-as-eps-times-kappa-squared)
  applies.

## gesvd design: test and benchmark traps

- A test binary needs both `TEST_TARGETS` and `BATCHLAS_TEST_LABELS_eig` in `tests/CMakeLists.txt`,
  or `ctest -L eig` drops it silently.
- Fill host-written test matrices with `Matrix<T,F>(n, n, batch)`; `Matrix::Zeros` and
  `Matrix::Diagonal` race with the host writes.
- Pin or assert the route (`BATCHLAS_GESVD_ROUTE`, `select::ScopedPin`) on an observable only that
  path produces, e.g. \f$\|U^H U - I\|\f$ at \f$\kappa = 10^5\f$, and check with `EXPECT_VERIFY`
  (@ref design_verification).
- minibench positional arguments replace the whole sweep and missing ones read as 0: pass all four
  (`32 16384 1 1`).
