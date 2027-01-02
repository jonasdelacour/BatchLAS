# STEDC: the divide-and-conquer merge {#perf_stedc}

> **Status:** current · RTX 4090 (sm_89), CUDA · measured 2026-08-01; `syev` tuning 2026-08-07;
> device `syevd` 2026-12-10

Why the `stedc` merge, its drivers and its tuning constants are shaped as they are. The merge is bound by serialization and
latency, not by arithmetic. The leaf solver is in @ref algo_steqr; live values are in `include/batchlas/tuning_params.hh`.

## stedc: partition-parallel rescale and normalize

`maybe_rescale_vectors` and `normalize_vectors` (`stedc_merge_cta.cc`) run one index per sub-group partition, concurrently, with
one `group_barrier(wg)` between phases, instead of a whole-work-group reduction and a barrier per index. With the multiplier
change it enabled: 15-20% end to end.

- Narrow groups make each serial Löwner product longer, and the naive product under/overflowed at \f$n = 64\f$. It is
  accumulated as a (mantissa, exponent) pair with `frexp`.
- In wide groups a product of 256 mantissas in \f$[0.5, 1)\f$ is zero in float, so the reduction runs in rounds of 32 lanes and
  renormalizes (`StedcTest.StedcFusedWideWorkgroupRescale`).
- `dd` is rarely a multiple of `parts_per_wg`, and the sub-group shuffles need every lane: both loops run a uniform trip count
  and mask the work.
- Recomputing the rescale denominators from shared memory was 8-17% slower: a revisit must add no shared memory.

## stedc: the dd == 1 secular-solve fault

When a subproblem deflates to `dd == 1`, the old solver read `d_prob(dd - 2)`, out of the shared window
(`CUDA_ERROR_ILLEGAL_ADDRESS`). `device::laed4` returns the closed form \f$x = d_0 + \rho z_0^2\f$ first. Guard:
`StedcTest.FusedCtaConditionedHeavyDeflation`.

`compute-sanitizer` cannot attach (SYCL initializes CUDA first). Find such faults with device asserts: configure with
`-DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O1 -g -UNDEBUG"`.

## stedc: the work-group multiplier after the barriers went

`STEDC_WG_MULTIPLIER_*` is 8 for every size class. The width pays only because the partition-parallel loops removed the
barriers. At about 80 registers per work-item, 1024 work-items do not launch, so `choose_wg_size` also clamps to the kernel's
own limit (`kernel_max_work_group_size`, 768 on sm_89).

`stedc_benchmark` argument 3 selects the merge variant: `-1` Auto, `0` Baseline, `1` Fused, `2` FusedCta.

## stedc: deflation-aware back-transform GEMM

`Qprime` is identity beyond its first `dd` columns, so \f$A [W \mid I] = [AW \mid A_{:,dd:}]\f$ and only the first \f$dd_{\max}\f$ columns need a
GEMM. One uniform call at the batch-wide \f$dd_{\max}\f$ stays exact and needs no workspace.

### stedc: the deflation GEMM threshold

Learning \f$dd_{\max}\f$ costs a host sync, so the path is gated at \f$n \ge 512\f$ (`stedc_deflation_gemm_min_n`) and skipped unless
deflation removed at least 25% of the columns (`stedc_deflation_gemm_max_kept_fraction = 0.75`). Gain, batch 256, float: 5.8%
at 512, 24% at 1024; a gate at 128 lost 5% at 256.

## stedc: eigenvalues-only still builds eigenvectors

Each merge builds its secular vector from the last row of the left child's eigenvectors and the first row of the right
child's, so a leaf that writes no vectors gives finite, plausible and wrong eigenvalues. `stedc_dispatch` therefore turns
`NoEigenVectors` into a vector solve into a workspace Z and never touches the caller's matrix. The cost is a full vector solve;
boundary-row D&C (arXiv:2605.26599), which carries only the two rows the merge reads, would avoid it. `syev` does, through
`stebz`. Guards: the two `NoEigenVectors*` tests in `tests/stedc_tests.cc`.

## stedc: the level-synchronous driver

`stedc.cc` has two drivers over one size-uniform merge. The recursive driver merges one node at a time (\f$O(2^L)\f$ launches); the
level-synchronous driver merges a whole level in one launch over `nodes * batch` work-groups (\f$O(L)\f$ launches). \f$n\f$ is padded to
\f$\text{leaf}\cdot 2^L\f$ with a diagonal tail above the Gershgorin bound, so padded eigenvalues sort last; the planner picks the
tree that pads least, since padding costs \f$(N/n)^3\f$ in the top GEMM. Merges write into the parent's sub-blocks; leaves are
copied.

## stedc: the leaf cap at the sub-group width

`plan_stedc_levels` never lets a leaf exceed the sub-group width: `steqr_cta` stops there and `steqr_wg` is about 14x slower one
step past it. See [syev: the leaf cliff](syev.md#syev-the-stedc-merge-variant-and-leaf-cliff-regression).

## stedc: the absolute deflation tolerance

Deflation uses LAPACK's absolute \f$\mathrm{tol} = 8\varepsilon\max(\lVert D\rVert_\infty, \lVert z\rVert_\infty)\f$
for both small-\f$|z|\f$ and close-pole deflation. A relative tolerance under-deflates clustered small eigenvalues: good
residuals, bimodal orthogonality.

## stedc: the pair deflation test

`laed2` merges a pole into the last kept one when xLAED2's \f$|t c s| \le \mathrm{tol}\f$ holds (t the gap, c and s the rotation that
zeroes the earlier weight) and moves both to their Rayleigh quotients. A test on the gap \f$|t|\f$ alone is not enough: on an
exactly repeated spectrum the copies of one eigenvalue reach a merge a few ulps apart with weights orders of magnitude
apart, the root between them never meets its stopping test, and the merge returns `info` 1. Over 512 matrices per size with
eigenvalues of multiplicity 8, the gap test failed 1 to 13 items; the pair test and LAPACKE fail none.

## stedc: the rejected private-pole fast path

Keeping the poles in a private `T d_priv[128]` array gave bimodal orthogonality for float \f$n \le 64\f$.

## stedc: one secular solver

Every merge (`FusedCta`, `Fused`, `Baseline`, and the CPU device) solves its roots with `device::laed4`, which is as fast as or
faster than the solvers it replaced (`FusedCta` 0.991-1.000 of the old time, the others 0.82-1.01). Two details make it so:

- `s += w * ratio` is one expression, an FMA.
- FP64 keeps \f$d - o\f$ in the root's `Q(:, k)` scratch; float ignores the scratch, whose strided reads cost it 4-6%.

## stedc: convergence reporting through info

`device::laed4` returns 1 for a root that hit `max_sec_iter`: a failure, not a silently wrong eigenvalue.

- Reports from several threads of one item merge through an atomic `fetch_max`.
- The public `stedc` clears `info` once; callers running `stedc` twice on the same items (`gesvd`) use the no-clear entry point.
- The sign of the secular function that picks the origin pole is taken at \f$d_j + \Delta/2\f$, formed relative to the pole.
  \f$(d_j + d_{j+1})/2\f$ rounds to one ulp of \f$d_j\f$ and could select the half of the gap without the root.

## stedc: the in-group device stedc and syevd

`device::stedc` runs xLAED0's tree inside one work-group (@ref algo_syevd); `device::syevd` is `syev` Blocked with it in place of
`steqr`, whose \f$O(n^3)\f$ rotations are 63% of `syev` at fp64 \f$n = 320\f$. `syevd` costs 3.1-4.0x less than `syev` at fp64 and
1.8-3.0x less at fp32 for \f$160 \le n \le 320\f$.

### stedc: syevd after the sytrd and merge rework

`device::syevd` with vectors, ms per launch of 512 random matrices, before -> after (RTX 4090, 2026-12-10):

| type | n = 160 | n = 240 | n = 320 | time, against main |
| --- | --- | --- | --- | --- |
| `float` | 15.2 -> 8.2 | 31.7 -> 16.0 | 59.9 -> 28.6 | 0.54, 0.50, 0.48 |
| `double` | 66.0 -> 40.7 | 134.3 -> 86.6 | 242.7 -> 156.3 | 0.62, 0.65, 0.64 |
| `complex<float>` | 24.7 -> 12.5 | 49.5 -> 27.7 | 93.6 -> 54.2 | 0.51, 0.56, 0.58 |
| `complex<double>` | 143.2 -> 96.5 | 327.0 -> 242.7 | 604.5 -> 481.2 | 0.67, 0.74, 0.80 |

What gained: `sytrd`'s panel forms its \f$2i\f$ dot products at once in local memory (17-32%), a level-3 tile loads its next slab while
it multiplies the current one (10-18%), and real `sytrd` and `ormqr` run level 3 on `stedc`'s 64 x 64 x 16 tile (5-11%).

| Alternative | Result | Verdict |
| --- | --- | --- |
| `sytrd` on full symmetric storage | `float` -5% at 240, +3.5% at 320; `double` +3% at 320 | Rejected |
| the read-once \f$Av\f$ with one load per statement | `float` 9-11% slower | Rejected: the eight loads of a row go out together |
| `hemv` and panel loops unrolled 8x, 16x | -1 to +11% (`float`) | Rejected |
| 64 x 64 x 16 tile for complex types | `complex<float>` 2x slower on a 4 x 4 register tile | Rejected |

## stedc: complex syevd

A Hermitian matrix runs the same kernel: `sytrd` on complex A, the phase similarity, the real `stedc` into a real \f$Z\f$, the lift
\f$Z := SZ\f$, and `ormqr` with complex reflectors. Only `sytrd` and `ormqr` do complex arithmetic: with vectors `complex<float>` takes
1.52-1.90x of `float` and `complex<double>` 2.37-3.08x of `double` (random input, \f$160 \le n \le 320\f$).

Values only runs `stedc<NoEigenVectors>`, departing from LAPACK's xSTERF. Time against the QL sweep it replaced, batch 512, random
input:

| stedc values / QL values | 64 | 160 | 320 | 512 |
| --- | --- | --- | --- | --- |
| `complex<double>` | 0.65 | 0.51 | 0.49 | 0.52 |
| `complex<float>` | 0.63 | 0.49 | 0.46 | 0.57 |
| `double` | 0.85 | 0.65 | 0.57 | 0.57 |
| `float` | 0.93 | 0.69 | 0.66 | 0.59 |

The one loss is `float` at \f$n = 64\f$ on graded and clustered input (1.12-1.14x). Its W is bit for bit that of `syevd` with vectors.
`ormqr` panel width 16 for complex scalars is 1.02-1.17x slower.

## stedc: open debts

- **Direct eigenvalues-only calls** still build eigenvectors
  ([above](#stedc-eigenvalues-only-still-builds-eigenvectors)).

## stedc: current tuning values

- **`STEDC_MERGE_VARIANT_*` = 2 (FusedCta)** everywhere: 11-35% faster than Fused (1) for \f$64 \le n \le 640\f$.
- **`STEDC_THREADS_PER_ROOT_*` = 8, `STEDC_WG_MULTIPLIER_*` = 8**, chosen through `syev`, not the `stedc` benchmark, whose own winners
  would cost `syev` 2.7% at \f$n = 256\f$ and up to 7.6% at \f$n = 64\f$.

- **`STEDC_RECURSION_THRESHOLD_*` = 32** is the CTA leaf-size invariant, not a tuning constant.

## stedc: validation protocol for merge changes

Check **orthogonality**, not just residuals: the private-pole path and a relative deflation tolerance both passed residual
checks. `tests/stedc_tests.cc` is the gate; `benchmarks/orthogonality_accuracy.cc` and `benchmarks/eigensolver_accuracy.cc` compare the
*distribution* against the reference path.

## stedc: literature on the merge

The secular solver is the rocSOLVER middle-way / fixed-weight hybrid with bound-clamped steps; leave it alone. Untried:
relative-accuracy Löwner vectors (arXiv:1405.7537; could remove `enable_rescale`) and HSS-compressed eigenvectors for large n
(arXiv:1510.04591). Eigenvector formula: Gu & Eisenstat, SIMAX 1994.
