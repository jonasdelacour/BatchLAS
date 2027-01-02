# Small-n factorizations {#design_small_n_plan}

> **Status:** current · checked 2026-10-29

Design rules and open debts for the native batched factorizations (potrf, getrf, geqrf, gesv, posv,
orgqr) at \f$n = 4, \dots, 512\f$. Baseline grids: @ref perf_small_n_baseline; per-op evidence: @ref perf_potrf,
@ref perf_lu, @ref perf_qr.

## Small-n: design rules

The baseline kernels held the whole matrix in local memory, one work-group per matrix: above ~48 KB
that allows 1-2 resident work-groups per SM, and below \f$n \approx 32\f$ it wastes most of a warp. The rules:

- **R1** Registers are the store; local memory is the mailbox (\f$O(N)\f$ or \f$O(N \cdot \mathrm{NB})\f$ per matrix). Target
  \f$\ge 4\f$ resident work-groups per SM (`kMinBlocksPerSm`, `src/util/resident_capacity.hh`).
- **R2** Compile-time column ladder \f$N \in \{8, 16, 32\}\f$; rows stay runtime. \f$N = 24\f$ is impossible:
  `SubGroupPartition<P>` needs \f$P\f$ to divide 32.
- **R3** For \f$n \le 32\f$ the sub-group is the synchronisation unit: no work-group barrier.
- **R4** No `reduce_over_group` over a work-group (the 48 KB launch hole; 1.5-4.7x slower in FP64).
- **R5** Lazy swap: `rowid` relabelling, pivot row through a 32-element scratch, permutation at store.

## Small-n: decisions

- **D1** Tiers are separate families, so `route_diff` sees a tier swap: potrf `tiny`, `cta`, `lpanel`,
  `blocked`, `vendor`; getrf and geqrf `tiny`, `cta`, `blocked`, `vendor`; gesv `tiny`, `blocked`; posv
  `tiny`, `cta`, `blocked` (`src/ops/<op>/choice.hh`).
- **D2** `linalg::solve_spd` calls `posv`; `linalg::solve` calls `gesv` only for `Transpose::NoTrans`
  (`gesv` has no transpose), else `getrf` then `getrs` (`include/batchlas/blas/linalg-ops.hh`).
- **D3** cdouble tops out at \f$N = 16\f$ in the tiny tier ([why](../perf/lu.md#d3-why-cdouble-stops-at-n16)).

## Small-n: open items and dead ends

- `lpanel` is Lower only. `orgqr_fused` and `ormqr_fused` are not built, nor is the recursive \f$\mathit{nb} = 128\f$ getrf panel.
- Dead: potrf NB=16 in the local-memory kernel (2x slower, 156-206 registers), packed sub-group getrf with the matrix in local memory, fusing
  launches alone (\f$\le 3\%\f$), geqrf \f$\mathit{nb} = 128\f$.

## Comment-density gate and its waivers {#small-n-comment-density-burn-down}

`.github/ci/check_comment_density.py` fails any file over 18% comment lines (rules: @ref dev_agent_guide
§12, exemptions: @ref documentation_conventions). The 2026-09-11 block in
`.github/ci/comment_density_waivers.txt` lists files that predated the gate; never add to it, and delete
a line when its file comes into band (a waiver that matches no file is an error).
