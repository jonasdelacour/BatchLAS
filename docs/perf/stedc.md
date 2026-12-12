# STEDC: the divide-and-conquer merge {#perf_stedc}

> **Status:** current · RTX 4090 (sm_89), CUDA · measured 2026-08-01; `syev` tuning 2026-08-07;
> device `syevd` 2026-12-10

The `stedc` merge is serialization- and latency-bound (Nsight: 8.8% SM, 4% achieved occupancy before
this work). This page records why the merge, drivers and tuning constants are shaped as they are. The
leaf solver is in @ref algo_steqr; live values are in `include/batchlas/tuning_params.hh`.

## stedc: partition-parallel rescale and normalize

`maybe_rescale_vectors` and `normalize_vectors` (`src/ops/syev/stedc/stedc_merge_cta.cc`) run one
index per sub-group partition, concurrently, with one `group_barrier(wg)` between phases, instead of a
whole-work-group reduction and a barrier per index. The WG variant (executor `device::RtGroup`) keeps the old,
bit-identical code as the A/B reference. Alone this gains about 5.5%; with the multiplier change it
enabled, 15-20% end to end (batch 256, float, \f$n = 64\f$ 0.930 -> 0.782 ms, \f$n = 512\f$ 13.144 -> 11.162 ms).

> **Warning:** Narrow groups make each serial Löwner product longer (8x from width 32 to 4); the naive
> product under/overflowed at \f$n = 64\f$. It is accumulated as a (mantissa, exponent) pair with `frexp`.

> **Warning:** Wide groups are the opposite hazard: a group-wide product of mantissas in \f$[0.5, 1)\f$ over
> \f$W = 256\f$ lanes is zero in float (eigen_residual 0.56 at \f$n = 512\f$,
> `StedcTest.StedcFusedWideWorkgroupRescale`). The reduction runs in rounds of 32 lanes and renormalizes.

> **Warning:** `dd` is rarely a multiple of `parts_per_wg`, and the sub-group shuffles need every lane:
> both loops run a uniform trip count and mask the work.

| Alternative | Result | Verdict |
| --- | --- | --- |
| Recompute rescale denominators from shared memory | 8-17% slower (\f$64 \le n \le 512\f$); a control with 2 unused shared arrays regressed the same | Rejected: any revisit must add no shared memory |

## stedc: the dd == 1 secular-solve fault

When a subproblem deflates to `dd == 1`, `solve_root_ext_generic` dereferenced `d_prob(dd - 2)`, out
of the shared window (`CUDA_ERROR_ILLEGAL_ADDRESS`). `device::laed4` (`detail::solve_last`), the one
solver of every merge, now returns the closed form \f$x = d_0 + \rho z_0^2\f$ first.
`StedcTest.FusedCtaConditionedHeavyDeflation` (log10 condition 1, 3, 5, all four widths) reproduces
the fault when the fix is reverted.

`compute-sanitizer` cannot attach (SYCL initializes CUDA first). Find such faults with device asserts:
configure with `-DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O1 -g -UNDEBUG"`
(`-UNDEBUG` overrides the `-DNDEBUG` in `$DEFINES`).

## stedc: the work-group multiplier after the barriers went

`STEDC_WG_MULTIPLIER_*` is 8 for every size class (was 1 / 1 / 2 / 2 / 4). The width pays only because
the partition-parallel loops removed the barriers: \f$n = 64\f$, batch 256, float, multiplier 1 / 8 gave
0.880 / 0.729 ms with them and 0.919 / 0.877 ms without.

> **Warning:** At about 80 registers per work-item, 1024 work-items do not launch. `choose_wg_size`
> also clamps to the kernel's own limit (`kernel_max_work_group_size`, 768 on sm_89).

`stedc_benchmark` argument 3 selects the merge variant: `-1` Auto, `0` Baseline (3-kernel path), `1`
Fused, `2` FusedCta; non-positive arguments resolve from the tuning tables.

## stedc: deflation-aware back-transform GEMM

`Qprime` is identity beyond its first `dd` columns, so \f$A [W \mid I] = [AW \mid A_{:,dd:}]\f$ and only
the first \f$dd_{\max}\f$ columns need a GEMM. One uniform cuBLAS call at the batch-wide
\f$dd_{\max}\f$ stays exact (extra columns are identity) and needs no workspace (\f$A\f$ goes into
`temp_Q`). Random tridiagonals keep 17% of the columns at merge size 256 and 91% at 32.

### stedc: the deflation GEMM threshold

Learning \f$dd_{\max}\f$ costs a host sync, so the path is gated at \f$n \ge 512\f$
(`stedc_deflation_gemm_min_n`) and skipped unless deflation removed at least 25% of the columns
(`stedc_deflation_gemm_max_kept_fraction = 0.75`). Off vs on, batch 256, float, ms:

| n | off | on | gain |
| --- | --- | --- | --- |
| 256 | 3.998 | 4.020 | noise (a gate at 128 regressed \f$n = 256\f$ by ~5%) |
| 512 | 11.166 | 10.525 | +5.8% |
| 1024 | 39.388 | 29.937 | +24.0% |

LAPACK's `dlaed2`/`dlaed3` `CTOT` split could gain ~2x more but breaks the uniform vendor GEMM into
ragged calls; not done.

## stedc: eigenvalues-only still builds eigenvectors

Open as a cost. `syev` avoids it (values only through `stebz`); `device::syevd` without vectors
pays it, and is still faster than the QL sweep ([below](#stedc-complex-syevd)). Each merge builds its secular vector from the last row of the left
child's eigenvectors and the first row of the right child's. The recursive driver used to forward
`NoEigenVectors` to the leaf `steqr_dispatch`, which then wrote no vectors, so every merge read the
zeroed matrix: all of z deflated and the "eigenvalues" were the sorted torn diagonal, finite and
plausible (values error \f$3.6 \times 10^{-3}\f$ against a bound of \f$3.4 \times 10^{-4}\f$ at \f$n = 180\f$, float, Metal). With no
eigenvector matrix the call threw instead. Fixed 2026-10-30: `stedc_dispatch` turns
`NoEigenVectors` into a vector solve into a workspace Z (`stedc_buffer_size` adds \f$n^2\f$ reals
per item) and never touches the caller's matrix. Guards: `NoEigenVectorsMatchesReferenceOnPoisonedWorkspace`
and `NoEigenVectorsWithoutAnEigenvectorMatrix` in `tests/stedc_tests.cc`. The cost is still a full
vector solve; boundary-row D&C (Zhan & Zhang, arXiv:2605.26599), which carries only the two rows
the merge reads, is the matching algorithm.

## stedc: the level-synchronous driver

`src/ops/syev/stedc/stedc.cc` has two drivers over one size-uniform merge of P subproblems pairwise.
The recursive driver merges one node at a time (\f$O(2^L)\f$ launches, `batch` work-groups each). The
level-synchronous driver merges a whole level in one launch over `nodes * batch` work-groups
(\f$O(L)\f$ launches); \f$n\f$ is padded to \f$\text{leaf}\cdot 2^L\f$ with a diagonal tail above the
Gershgorin bound (padded eigenvalues sort last), and the planner picks the tree that pads least, since
padding costs \f$(N/n)^3\f$ in the top GEMM. Merges write into the parent's sub-blocks (up to 5% faster
than copying); leaves are copied, because doubling the leaf leading dimension slowed CTA STEQR 10% at
\f$n = 64\f$.

## stedc: the leaf cap at the sub-group width

`plan_stedc_levels` (`stedc_levels_plan.hh`) never lets a leaf exceed the sub-group width:
`steqr_cta` stops there and `steqr_wg` is about 14x slower one step past it (\f$n = 32\f$ 0.26 us,
\f$n = 36\f$ 3.76 us, batch 10,416). Trading leaf width against padding regressed `syev` 3.25x at \f$n = 320\f$; see
[syev: the stedc merge-variant and leaf-cliff regression](syev.md#syev-the-stedc-merge-variant-and-leaf-cliff-regression).

## stedc: the absolute deflation tolerance

Deflation uses LAPACK's absolute \f$\mathrm{tol} = 8\varepsilon\max(\lVert D\rVert_\infty, \lVert z\rVert_\infty)\f$
for both small-\f$|z|\f$ and close-pole deflation. The earlier relative tolerance under-deflated
clustered small eigenvalues: good residuals, bimodal orthogonality.

## stedc: the pair deflation test

`laed2` merges a pole into the last kept one when xLAED2's \f$|t c s| \le \mathrm{tol}\f$ holds (t the
gap, c and s the rotation that zeroes the earlier weight) and moves both to their Rayleigh
quotients. Until 2026-12 it rotated adjacent poles only when \f$|t| \le \mathrm{tol}\f$. On an
exactly repeated spectrum the copies of one eigenvalue reach a merge from different leaves a few
ulps apart, with weights orders of magnitude apart. One fp64 \f$n = 160\f$ merge had poles
\f$-1.12500000000000178\f$ and \f$-1.12499999999999756\f$ (19 ulps), weights \f$2 \cdot 10^{-10}\f$
and \f$6 \cdot 10^{-8}\f$, \f$\mathrm{tol} \approx 4 \cdot 10^{-15}\f$ and \f$|t c s| \approx 10^{-17}\f$.
The gap test kept both poles. `laed4`'s root between them never met its stopping test
(`max_sec_iter` 1000 failed the same items) and the merge returned `info` 1.

Probe: 512 matrices per n, \f$H_2 H_1 D H_1 H_2\f$ with \f$n/8\f$ integers of multiplicity 8 and each
item's own reflectors, their LAPACKE `?sytrd` tridiagonals solved by every arm; RTX 4090,
2026-12-03. Items with `info` 1:

| arm | fp64 128 | 160 | 240 | 320 | fp32 128 | 160 | 240 | 320 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| host `stedc` route, gap test (main) | 6 | 12 | 13 | 6 | 2 | 1 | 2 | 3 |
| `device::stedc` on main (1 x 1 leaves), gap test | 2 | 1 | 2 | 0 | 0 | 0 | 0 | 0 |
| `device::stedc`, 32-wide leaves, gap test | 6 | 12 | 13 | 8 | 2 | 1 | 2 | 3 |
| LAPACKE `?stedc` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| host route and `device::stedc`, pair test | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- The failed items had tridiagonal residuals of \f$4 \cdot 10^{-15}\f$ to \f$6 \cdot 10^{-12}\f$ (fp64;
  LAPACKE \f$10^{-17}\f$ on the same items). The host route and the 32-wide device leaves failed the
  same items, so the defect predates `device::syevd`; its wider leaves only meet more such pairs.
- fp64 glued Wilkinson \f$W_{21}^+\f$ (glue \f$10^{-7}\f$), 4 items: the gap test gave `info` 1 on the host
  route at \f$n = 511, 512\f$, on main's device op at both, and on the 32-wide device op at 512.
  LAPACKE gives 0. With the pair test the device op gives 0 at both; the host route still stalled
  at \f$n = 512\f$, until the [origin fix](#stedc-convergence-reporting-through-info).

## stedc: the rejected private-pole fast path

The fused merge once ran its own secular solver in place in `Q_bid`; keeping the poles in a private
`T d_priv[128]` array gave bimodal orthogonality for float \f$n \le 64\f$. It now runs `device::laed4`
on the poles in global memory ([below](#stedc-one-secular-solver)).

## stedc: one secular solver

Every merge (`FusedCta`, `Fused`, `Baseline`, and the CPU device) solves its roots with
`device::laed4`; the per-thread rocSOLVER copy (`sec_solve_roc`, `sec_solve_ext_roc`) and the
original `Legacy` solver (`StedcSecularSolver`) are gone. `Legacy` was 3.4-4.5x slower than
`FusedCta` (float, \f$n = 64, 128\f$) and 3.7x in double at \f$n = 64\f$. Two changes made `laed4` the
faster body on one work-item per root:

- `s += w * ratio` as one expression (an FMA; two statements were a DMUL and a DADD).
- FP64 keeps \f$d - o\f$ in the root's `Q(:, k)` scratch, one subtraction per term less; float ignores
  the scratch, whose strided reads cost it 4-6% (`Baseline` float \f$n = 64\f$: 0.876 with, 0.825
  without).

`stedc` jobz = V, batch 1024 / 512 / 256 / 128 at \f$n\f$ = 64 / 128 / 256 / 512, RTX 4090, 16
alternating reps, new / old:

| merge | float | double |
| --- | --- | --- |
| `Baseline` | 0.823-0.932 | 0.987-1.013 (\f$n = 64\f$: 1.013) |
| `Fused` | 0.875-0.941 | 0.936-0.980 |
| `FusedCta` (default) | 0.997-1.000 | 0.991-0.995 |

`Baseline` double at \f$n = 64\f$ was 1.030 with neither change and 1.021 with the FMA alone; before the
FMA its solve kernel ran 16% more FP64 instructions than the old solver (ncu).

## stedc: convergence reporting through info

`device::laed4` reports whether each root met tolerance (its returned info, 1 when not); a root that hit
`max_sec_iter` is a failure, not a silently wrong eigenvalue.

- Reports from several threads of one item merge through an atomic `fetch_max`.
- The public `stedc` clears `info` once; callers running `stedc` twice on the same items (`gesvd`)
  must use the no-clear entry point.

Until 2026-12-10 the report was false for some roots. The origin pole came from the sign of the
secular function at \f$(d_j + d_{j+1})/2\f$, which rounds to one ulp of \f$d_j\f$. Between poles a
few ulps apart that sign could select the half of the gap without the root; \f$\tau\f$ then stuck at
the bracket's end, its step 0, for any `max_sec_iter`, and the merge returned 1. The sign is now taken
at \f$d_j + \Delta/2\f$, formed relative to the pole. In an AdaptiveCpp consumer's C60 GFN2 run (1024
isomers, \f$n = 240\f$, fp32 `device::syevd`) 5 items had `info` 1 before, with eigenpairs at the
rounding floor, and none after; the host route on fp64 glued Wilkinson at \f$n = 512\f$, every item
before and none after.

## stedc: the in-group device stedc and syevd

`device::stedc` runs xLAED0's tree inside one work-group (@ref algo_syevd); `device::syevd` is
`syev` Blocked with it in place of `steqr`. `benchmarks/device_syevd_benchmark.cc` times the stages
as separate kernels on the same random matrices and on their `sytrd` tridiagonals. RTX 4090 (GPU
1), batch 512, ms per matrix, median of 3 reps (spread under 2%), 2026-12-03, branch
`device-syevd` at 5e94ed79. "d&c" is the divide and conquer of the GFN2 integration on its own
matrices (`bench_sycl_linalg_words`), so that column is a target, not an A/B.

| fp64 n | sytrd | syev without steqr | steqr Blocked | stedc (P = 32) | stedc (P = 8) | syev | syevd | d&c |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 160 | 0.041 | 0.053 | 0.200 | 0.057 | 0.048 | 0.377 | 0.121 | 0.157 |
| 240 | 0.073 | 0.114 | 0.545 | 0.114 | 0.101 | 0.849 | 0.251 | 0.252 |
| 280 | 0.098 | 0.160 | 0.916 | 0.167 | 0.146 | 1.307 | 0.357 | 0.372 |
| 320 | 0.132 | 0.218 | 1.146 | 0.198 | 0.174 | 1.806 | 0.454 | 0.462 |

| fp32 n | sytrd | syev without steqr | steqr Blocked | stedc (P = 32) | stedc (P = 8) | syev | syevd | d&c |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 160 | 0.011 | 0.013 | 0.023 | 0.005 | 0.007 | 0.053 | 0.030 | 0.049 |
| 240 | 0.021 | 0.029 | 0.147 | 0.012 | 0.015 | 0.129 | 0.064 | 0.077 |
| 280 | 0.028 | 0.041 | 0.301 | 0.018 | 0.024 | 0.247 | 0.090 | 0.095 |
| 320 | 0.037 | 0.056 | 0.297 | 0.024 | 0.032 | 0.355 | 0.120 | 0.116 |

- `steqr` is 63% of `syev` at fp64 \f$n = 320\f$ (its \f$O(n^3)\f$ rotations over a \f$Z\f$ outside
  L2); everything else costs 0.47x of the d&c time or less, so swapping the tridiagonal solver
  could close the gap.
- `syevd` costs 3.1-4.0x less than `syev` at fp64 (1.8-3.0x at fp32), and 0.61-1.03x the d&c time.
- In one kernel `syevd` costs about 10% (fp64) to 66% (fp32 \f$n = 160\f$) more than its two stage
  kernels added up.
- The secular partition width was precision-dependent (\f$P = 8\f$ 12% faster at fp64,
  \f$P = 32\f$ 25-31% faster at fp32). Since 2026-12-09 each root has one work-item and there is no
  width: fp64 `syevd` 5-8% faster, fp32 within 2%. The table's timings predate that, and the changes
  below.

### stedc: syevd after the sytrd and merge rework

2026-12-10: `device::syevd` with vectors, ms per launch of 512 random matrices, `main` at `9ed3b682`
-> the rework with the correctness fixes of the same pull request. RTX 4090 (GPU 1), DPC++, both
binaries alternating under the box's measure lock, 4 passes of 16 launches (first pass and first
launch dropped); every pass median is within 0.5% of the shown one.

| type | n = 160 | n = 240 | n = 320 | time, against main |
| --- | --- | --- | --- | --- |
| `float` | 15.2 -> 8.2 | 31.7 -> 16.0 | 59.9 -> 28.6 | 0.54, 0.50, 0.48 |
| `double` | 66.0 -> 40.7 | 134.3 -> 86.6 | 242.7 -> 156.3 | 0.62, 0.65, 0.64 |
| `complex<float>` | 24.7 -> 12.5 | 49.5 -> 27.7 | 93.6 -> 54.2 | 0.51, 0.56, 0.58 |
| `complex<double>` | 143.2 -> 96.5 | 327.0 -> 242.7 | 604.5 -> 481.2 | 0.67, 0.74, 0.80 |

The GFN2 integration's benchmark (AdaptiveCpp, `bench_sycl_linalg_words`, same GPU and batch, 14
alternating runs) shows the same: `float` 16.4 -> 9.9, 32.9 -> 19.4, 61.9 -> 34.3 ms, against 22.7,
36.1, 58.5 for its own divide and conquer; `double` 63.2 -> 42.2, 131.0 -> 91.1, 237.8 -> 164.3,
against 75.0, 129.3, 236.9.

`sytrd` alone takes 0.46-0.59 of its time in real types and 0.50-0.68 in complex ones. The gain of
each step is in its commit; in `float` (`syevd`, \f$n\f$ = 160, 240, 320):

| step | time saved |
| --- | --- |
| `sytrd`'s panel forms its \f$2i\f$ dot products at once in local memory, with no collective | 32, 24, 17% |
| `sytrd` and `ormqr` run level 3 on `stedc`'s 64 x 64 x 16 tile (real types) | 5, 11, 11% |
| a level-3 tile loads its next slab while it multiplies the current one | 10, 14, 18% |
| merges leave the eigenvalues unsorted; `syevd` sorts once, after `ormqr` | 7, 7, 9% |
| `sytrd` reads the triangle once for \f$Av\f$ (256 items, accumulators within 16 KB of local memory, 24 KB complex) | 3, 7, 13% |

One secular root per work-item and the merge gemm's structural zeros pay in `double` only (5-8% and
6-9%).

| Alternative | Result | Verdict |
| --- | --- | --- |
| `sytrd` on full symmetric storage | `float` -5% at 240, +3.5% at 320; `double` +3% at 320 | Rejected |
| the read-once \f$Av\f$ with one load per statement | `float` 9-11% slower at 240 and 320 | Rejected: the eight loads of a row go out together |
| `hemv` and panel loops unrolled 8x, 16x | -1 to +3%; +8 to +11% (`float`) | Rejected |
| four leaves at a time in local memory | `float` -4, -2.5, +1% | Rejected, under the 5% bar; eight lose |
| 64 x 64 x 16 tile for complex types | `complex<float>` 2x slower on a 4 x 4 register tile | Rejected |

## stedc: complex syevd

A Hermitian matrix runs the same kernel: `sytrd` on complex A, the phase similarity, the real
`stedc` into a real \f$Z\f$, the lift \f$Z := SZ\f$, and `ormqr` with complex reflectors. Only
`sytrd` and `ormqr` do complex arithmetic, so the ideal time ratio against the real run of the same
precision is below the 4x of their flops. RTX 4090 (GPU 0), batch 512, 2026-12-04,
`device_syevd_benchmark` at 6ecb723b: complex launch time / real launch time, median of the paired
per-rep ratios (15 reps; 3 at \f$n = 512\f$), type and arm order alternating, under the box's
measure lock. Batch 2048 at \f$n\f$ = 64 and 160 gives the same ratios within 0.03. These times
predate [the rework](#stedc-syevd-after-the-sytrd-and-merge-rework), after which `complex<float>`
takes 1.52-1.90x of `float` and `complex<double>` 2.37-3.08x of `double` (random,
\f$160 \le n \le 320\f$): the real types gained more.

| complex / real | 64 | 128 | 160 | 200 | 240 | 280 | 320 | 512 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp64, vectors, random | 1.98 | 2.13 | 2.17 | 2.34 | 2.44 | 2.39 | 2.49 | 2.55 |
| fp64, vectors, graded | 2.16 | 2.30 | 2.40 | 2.64 | 2.70 | 2.71 | 2.80 | 2.84 |
| fp64, vectors, clustered | 2.26 | 2.43 | 2.62 | 2.87 | 2.93 | 2.98 | 3.06 | 3.07 |
| fp64, values (QL sweep), random | 2.41 | 2.37 | 2.39 | 2.42 | 2.43 | 2.45 | 2.47 | 2.32 |
| fp64, values (QL sweep), graded | 2.54 | 2.48 | 2.49 | 2.53 | 2.55 | 2.57 | 2.58 | 2.40 |
| fp64, values (QL sweep), clustered | 2.63 | 2.59 | 2.59 | 2.64 | 2.67 | 2.69 | 2.72 | 2.44 |
| fp32, vectors, random | 1.69 | 1.63 | 1.61 | 1.57 | 1.56 | 1.54 | 1.56 | 1.81 |
| fp32, vectors, graded | 1.73 | 1.69 | 1.70 | 1.66 | 1.64 | 1.65 | 1.67 | 1.96 |
| fp32, vectors, clustered | 1.72 | 1.67 | 1.69 | 1.64 | 1.63 | 1.63 | 1.65 | 1.94 |
| fp32, values (QL sweep), random | 2.66 | 2.44 | 2.39 | 2.33 | 2.30 | 2.29 | 2.29 | 2.16 |
| fp32, values (QL sweep), graded | 2.84 | 2.60 | 2.50 | 2.52 | 2.45 | 2.44 | 2.47 | 2.20 |
| fp32, values (QL sweep), clustered | 2.82 | 2.57 | 2.48 | 2.41 | 2.36 | 2.36 | 2.33 | 2.15 |

Every per-rep spread is within 0.10 of its median. Complex `syevd` with vectors costs 0.27-0.74x of
complex `syev` (real: 0.25-1.07x).

Where the complex time goes, random input, ms per launch (median of 5 reps). "back" is the lift,
`ormqr` and the copy-out (syevd's driver with \f$Z = I\f$ minus `sytrd`), "d&c" is `syevd` minus
that driver. "rate" is the complex stage's real-flop rate against the real stage's,
\f$4 t_{real} / t_{complex}\f$:

| n | `sytrd` z / d (rate) | back z / d (rate) | d&c z / d | lift z |
| --- | --- | --- | --- | --- |
| 64 | 22.0 / 6.8 (1.23) | 4.1 / 0.75 (0.73) | 7.5 / 9.4 | 0.08 |
| 160 | 75.2 / 20.8 (1.10) | 34.6 / 6.6 (0.76) | 33.2 / 38.5 | 0.42 |
| 320 | 272.2 / 67.7 (0.99) | 219.7 / 44.2 (0.81) | 112.2 / 130.8 | 1.81 |
| 512 | 798.8 / 273.2 (1.37) | 817.1 / 168.6 (0.83) | 284.9 / 303.5 | 4.66 |

| n | `sytrd` c / s (rate) | back c / s (rate) | d&c c / s | lift c |
| --- | --- | --- | --- | --- |
| 64 | 3.28 / 1.66 (2.02) | 3.10 / 0.34 (0.44) | 0.68 / 2.18 | 0.02 |
| 160 | 10.9 / 5.4 (2.00) | 9.8 / 3.9 (1.59) | 4.1 / 6.1 | 0.24 |
| 320 | 41.8 / 19.1 (1.82) | 34.2 / 22.3 (2.61) | 17.8 / 18.9 | 1.10 |

- **With vectors complex is not behind per flop.** `sytrd` runs at 0.98-1.37x of the real rate in
  fp64 and 1.6-2.1x in fp32; `ormqr` with the lift at 0.72-0.83x in fp64 and 1.3-2.6x in fp32 at
  \f$n\f$ = 128-320. The real d&c of the complex matrix's tridiagonal costs 0.80-0.94x of the real
  run's in fp64, and the lift 0.3% (fp64) to 1.2% (fp32) of `syevd`. Complex `syevd` costs
  1.54-1.81x of `float` and 1.98-2.55x of `double` on random input.
- **The one exception with vectors is fp32 \f$n = 64\f$:** back costs 3.1 ms against 0.34 ms
  (0.44 of the real rate), 44% of that `syevd` launch.
- **Without vectors complex was behind** (the "values (QL sweep)" rows): `syevd` values-only was
  syev's path, bit for bit, and cost 2.2-2.8x the real run and more than complex `syevd` with
  vectors (1.32-1.75x at \f$n \le 320\f$; real: 0.93-1.35x). The same real QL sweep ran twice as
  slow (138 ms against 68 ms at fp64 \f$n = 160\f$): it is latency-bound, and the complex kernel
  held one work-group per SM where the real one held two (221 and 154 registers a thread for
  `complex<double>` and `complex<float>` against 126 and 122; two work-groups of 256 need at most
  128). ncu at \f$n = 160\f$: 16.7% of the warps active against 33%.
- **Ruled out:** `ormqr` panel width 16 for complex scalars (fp64 uses 16): 1.07-1.17x slower at
  \f$n \ge 160\f$ in `complex<double>`, 1.02-1.12x in `complex<float>` (5 alternating reps).
- **Values only now runs `stedc<NoEigenVectors>`** (2026-12-04, departing from LAPACK's xSTERF,
  @ref algo_syevd). Same conditions, benchmark at 8cf4b2aa, 9 alternating reps (3 at \f$n = 512\f$); `syev`'s
  values-only launch is the old path:

| stedc values / QL values | 64 | 128 | 160 | 200 | 240 | 280 | 320 | 512 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `complex<double>`, random | 0.65 | 0.53 | 0.51 | 0.50 | 0.48 | 0.50 | 0.49 | 0.52 |
| `complex<double>`, graded | 0.69 | 0.57 | 0.54 | 0.52 | 0.50 | 0.49 | 0.49 | 0.51 |
| `complex<double>`, clustered | 0.77 | 0.66 | 0.62 | 0.60 | 0.58 | 0.57 | 0.57 | 0.59 |
| `complex<float>`, random | 0.63 | 0.51 | 0.49 | 0.46 | 0.45 | 0.46 | 0.46 | 0.57 |
| `complex<float>`, graded | 0.73 | 0.62 | 0.61 | 0.59 | 0.58 | 0.59 | 0.60 | 0.73 |
| `complex<float>`, clustered | 0.74 | 0.62 | 0.59 | 0.56 | 0.53 | 0.54 | 0.54 | 0.64 |
| `double`, random | 0.85 | 0.66 | 0.65 | 0.63 | 0.58 | 0.61 | 0.57 | 0.57 |
| `double`, graded | 0.87 | 0.69 | 0.64 | 0.59 | 0.56 | 0.55 | 0.52 | 0.51 |
| `double`, clustered | 0.96 | 0.79 | 0.69 | 0.65 | 0.62 | 0.59 | 0.57 | 0.54 |
| `float`, random | 0.93 | 0.72 | 0.69 | 0.65 | 0.63 | 0.66 | 0.66 | 0.59 |
| `float`, graded | 1.12 | 0.90 | 0.83 | 0.82 | 0.81 | 0.83 | 0.83 | 0.67 |
| `float`, clustered | 1.14 | 0.89 | 0.81 | 0.76 | 0.72 | 0.74 | 0.72 | 0.57 |

Complex against real with the new path: 1.85-2.73x in fp64 and 1.58-2.42x in fp32 (QL sweep:
2.32-2.72x and 2.15-2.84x). The one loss is `float` at \f$n = 64\f$ on graded and clustered input
(1.12-1.14x). The values-only kernel now takes 168, 180, 202 and 227 registers a thread
(`float`, `double`, `complex<float>`, `complex<double>`): one work-group per SM for every type,
16.7% of the warps active (ncu, \f$n = 160\f$), so complex and real no longer differ in
occupancy. Its W is bit for bit that of `syevd` with vectors.

## stedc: open debts

- **Direct eigenvalues-only calls** still build eigenvectors
  ([above](#stedc-eigenvalues-only-still-builds-eigenvectors)).

## stedc: current tuning values

- **`STEDC_MERGE_VARIANT_*` = 2 (FusedCta)** everywhere: 11-35% faster than Fused (1) on `stedc` for
  \f$64 \le n \le 640\f$ on both drivers; Fused cost `syev` 1.24-1.37x at power-of-two \f$n\f$. An earlier NaN under
  FusedCta was a since-fixed deadlock.
- **`STEDC_THREADS_PER_ROOT_*` = 8, `STEDC_WG_MULTIPLIER_*` = 8**, chosen through `syev`, not the
  `stedc` benchmark (whose own sweep picked multiplier 2-4). Adopting `stedc`'s winners would cost
  `syev` 2.7% at \f$n = 256\f$ and up to 7.6% at \f$n = 64\f$; at \f$n \ge 512\f$ all values are within noise. `syev`, ms:

| syev n | wgm=2 | wgm=4 | wgm=8 | tpr=4 | tpr=8 | tpr=16 |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 0.9987 | 0.9225 | 0.9227 | 0.9937 | 0.9229 | 0.9422 |
| 256 | 23.067 | 22.110 | 21.383 | 21.557 | 21.332 | 21.330 |

- **`STEDC_RECURSION_THRESHOLD_*` = 32** is the CTA leaf-size invariant, not a tuning constant.

## stedc: validation protocol for merge changes

Check **orthogonality**, not just residuals: the private-pole path and the relative deflation
tolerance both passed residual checks with bimodal float orthogonality at \f$n \le 64\f$.

- `tests/stedc_tests.cc` is the gate (it checks eigenvalues against LAPACKE, orthogonality and
  residual).
- `benchmarks/orthogonality_accuracy.cc`, `benchmarks/eigensolver_accuracy.cc`: compare the
  *distribution* against the bit-identical reference (`StedcFusedWgMerge` or the Baseline path).
- `benchmarks/stedc_benchmark.cc` for timing; the `ncu` recipe is
  `.github/skills/nvidia-kernel-profiling/references/batchlas-stedc.md`.

## stedc: literature on the merge

The secular solver (`device::laed4`) is the rocSOLVER middle-way / fixed-weight hybrid with
bound-clamped steps; it follows the recommended scheme, leave it alone. Untried leads: relative-accuracy
Löwner vectors (Jakovčević Stor, Slapničar & Barlow, arXiv:1405.7537; could remove `enable_rescale`),
HSS-compressed eigenvectors for large n (arXiv:1510.04591), and boundary-row D&C for values-only
(arXiv:2605.26599). Eigenvector formula: Gu & Eisenstat, SIMAX 1994.
