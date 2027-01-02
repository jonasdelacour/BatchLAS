# Known defects {#design_known_defects}

> **Status:** current · checked 2026-11-21

Open defects located to a line. A fixed defect keeps a short entry only while code, tests or other pages cite it.

## Defect 1: `ortho`'s transposed arm builds a view that does not describe the memory

Fixed. Under `transA = Trans`/`ConjTrans` the CGS arm built a view with `ld = m` and took columns where the arm's vectors are rows. Guard:
`tests/ortho_tests.cc` runs every algorithm under all three.

## Defect 3: `lanczos` issues a two-column multiply and consumes one column

Open: right answer, twice the level-3 work. `padded_vector` and `padded_output` are two columns wide so the sparse arm does not fall back
to SpMV, and the kernel reads only column 0.

## Defect 4: rocSPARSE conjugates a real transpose

Open, inferred (no AMD device here). `src/backends/rocsparse.cc` maps `ConjTrans` to `rocsparse_operation_conjugate_transpose` for every
scalar type, which gave wrong results on real scalars in cuSPARSE. **Fix needs:** a `rocsparse_op<T>` like `cusparse_op<T>`.

## Defect 5: netlib `trsm` reads `B` when `alpha == 0`

Fixed 2026-10-30 for every route of the public `trsm`: the driver answers `alpha == 0` before selection with one masked `fill_zeros` of `B`, so
neither operand is read. The kernels still read `B` when called directly (`backend::trsm_vendor`, `ops::trsm::*`). Guards:
`TrsmNetlib.AlphaZeroIgnoresNanB*`, `TrsmOperationsTest.AlphaZeroIgnoresNanUnderEveryRoute`.

## Defect 11: native gemm reads C at beta zero

Fixed 2026-10-11: `LinearEpilogue::store` skips the load at `beta == 0`. Guard: `GemmCandidates.BetaZeroDoesNotReadC`.

## Defect 12: vendor families accepted a heterogeneous batch

Fixed. Vendor arms pass the top-level extents to the library, so a heterogeneous batch silently ran on the padded storage. Every vendor
family now refuses `is_heterogeneous()` operands; only `gemm` serves them. Guard:
`BatchPolicy.HeterogeneousBatchNeverRunsAFamilyThatIgnoresIt`.

## Defect 13: complex<double> cuBLAS calls segfault inside cuBLASLt

Fixed in 9f551ab0: cuBLASLt vector-loads `alpha`/`beta` at 16 bytes, so every cuBLAS call copies them into `alignas(16)` locals
(`src/backends/cublas.cc`).

## Defect 14: the Hermitian drivers read the unreferenced triangle

Fixed 2026-10-26: `sytrd_cta`'s tile load reads only the named triangle, `sytrd_sy2sb` uses LAPACK's lower-only update, and the remaining
paths mirror the named triangle. Guards: `SyevTest.AutoIgnoresUnreferencedTriangle`, `SyevCandidates.OtherTriangleIsNeverRead`,
`GesvdCandidates.HermitianFamiliesIgnoreTheUnreferencedTriangle`.

## Defect 15: cuSOLVER `gesvdjBatched` faults on values-only non-square input

Fixed 2026-10-22: on CUDA `can_run(vendor)` is the binding's envelope (`max(m, n) <= 32`, packed \f$A\f$ and \f$U\f$, no thin factor, not
values-only non-square).

## Defect 16: `ormqr` blocked throws at batch > 65535 {#defect-16-blocked-qr-past-the-grid}

Fixed. Blocked geqrf/ormqr past 65535 items returned silent wrong answers for items past the grid. The blocked part loops cap every part
at `max_groups_yz / 2` (`select::grid_capped_chunk`; half because of [defect 21](#defect-21-range-rounded-past-the-grid)).

## Defect 17: cuSPARSE spmm: shapes refused in `can_run`, and the alignment waiver

Open (vendor behaviour). Complex `transB == ConjTrans` with one row of \f$B\f$ returns an unchecked error status and leaves `C` unwritten, so the
CUDA vendor `can_run` refuses it. cuSPARSE also mishandles operands off their natural alignment; `spmm_tests` skips those cases unless
the route is pinned `native`.

## Defect 18: `gesvd_cta` left vectors lose orthogonality as eps times kappa squared

Fixed 2026-11-20 (61d8703e). CTA always took the normal-equations branch, and \f$u_i = B v_i / \sigma_i\f$ scales the error of \f$v_i\f$ by
\f$\sigma_{\max}/\sigma_i\f$ ([the same root](../perf/gesvd.md#gesvd-defect-a-the-normal-equations-square-kappa)). CTA and blocked now both default
to a direct bidiagonal solve, and a thin tall U always takes it. `BATCHLAS_GESVD_BIDIAG=normal` still reaches the normal equations for real
types. Guards: `GesvdTest.CtaProviderCoversAllJobCombinations`, `GesvdTest.CtaThinTallUnderNormalEquationsIsRefused`.

## Defect 19: Upper potrf beyond the CTA ceiling has no vendor-free route

Fixed: the blocked driver has an Upper schedule (`potrf_blocked.cc`). Tests: `PotrfBlockedTest.BlockedUpper*`.

## Defect 20: `BATCHLAS_LAUNCH_BOUNDS` emits no `.maxntid`, so ptxas ignores the bound

Open, performance only. `intel::max_work_group_size(1, 1, N)` in the macro lowers to no `.maxntid` on NVPTX with the `/opt/dpcpp-cuda` DPC++,
and `.minnctapersm` alone is dropped, so register counts are uncapped in `getrf_tiny.cc`, `gesv_tiny.cc` and `posv_tiny.cc`. The gemm functors
declare `reqd_work_group_size` instead ([gemm.md](../perf/gemm.md#gemm-wp-q-the-launch-bound-was-ignored)), which the configure probe
`BATCHLAS_NVPTX_REQD_WG_OK` keeps only where it lowers correctly.

## Defect 21: a plain range launch is range-rounded past the grid {#defect-21-range-rounded-past-the-grid}

Open outside the capped part loops. DPC++ rounds up a `parallel_for` over a plain `sycl::range<3>` with the batch in dimension 0, here to
65536, past CUDA's 65535 grid. Sites: `ormbr.cc`, `larft_wy.hh`, `orgqr_blocked.cc`, `uplo_mirror.cc`, `band_reduction.cc`, `sytrd_sy2sb.cc`.
**Workaround:** the blocked geqrf, orgqr, ormqr, gesvd and syev part loops keep every part at `max_groups_yz / 2`; syev two_stage has no part
loop. **Fix needs:** `nd_range` with an explicit local size, or the batch out of dimension 0.

## Defect 22: acpp multipass drops an over-ceiling launch silently {#getrf-register-panel-unlaunched-on-acpp-multipass}

Worked around; the silent drop is open. acpp multipass kernels allocate more registers than DPC++'s, so a 512-thread double or cfloat
panel exceeds the register ceiling and the acpp CUDA queue drops the launch without an error. **Workaround:** on acpp the cap is 256 rows
(`kPanelRegImplMaxRows`), and `RegPanelCapacityIsOneSpelling` checks the pivots at the cap.

## Defect 25: `cublasStrmm` fails for 2 to 4 million columns {#defect-25-cublas-strmm-column-window}

Left-side `cublasStrmm` with order 64 or more returns `CUBLAS_STATUS_EXECUTION_FAILED` for \f$2^{21} \le n < 2^{22}\f$ columns (RTX 4090, cuBLAS
13.4). trmm's `can_run` refuses the vendor there. Guard: `TrmmCandidates.CublasColumnWindowIsRefused`.

## Fixed, cited by number

| # | defect | fix |
|---|---|---|
| 2 | `cond` and `norm` called `syev_vendor_or_throw` directly and threw in a vendor-free build | both call the public `syev` and `syev_buffer_size` |
| 23 | `gebrd_cta`, `ormqx_cta` and `syev_jacobi_cta` returned per partition before work-group barriers on a batch tail | fixed 2026-10-28: dead partitions run a zero tile with every store guarded by `live`; `*BatchTailStoresNothingAndKeepsItemsBitwise` |

## Metal sygst: a partly live sub-group passed each barrier twice {#known-defects-metal-sygst-barrier}

Fixed (b733fbab). `sygs2_group` wrapped work in a per-item `if (active)` beside its barriers, and AdaptiveCpp's Metal code repeats such a
branch's barriers on both sides ([the trap](#known-defects-toolchain-traps)), so the first block of a partly live sub-group came out wrong.
Every item now runs both passes. Guards: `SygvdTest.SaturatingSygstBlockedIsBitIdenticalToItemZero`,
`DeviceApiSygstTest.BitIdenticalToPinnedHostRoute*`.

## Toolchain traps {#known-defects-toolchain-traps}

Compiler and runtime behaviour that broke BatchLAS kernels. Each is worked around in the code;
none is fixed in the toolchain.

- **AdaptiveCpp Metal duplicates barriers around a per-item branch.** A partly live sub-group passes a barrier next to an
  `if (item_is_live)` twice. Keep every item on the same path through a barrier and mask the stores instead.
- **Metal flushes subnormals to zero, also inside a sum of squares.** An unscaled \f$\sum x_i^2\f$ loses every
  \f$\lvert x_i\rvert < 2^{-63}\f$ in float. Scale by a power of two first. Tests probe the device with `flushes_subnormals<R>()`.
- **AdaptiveCpp Metal needs patch 0014** to type pointers through PHI and select cycles. A true private-vs-device select still fails:
  write a branch.
- **AdaptiveCpp Metal needs patch 0015** to pass a null pointer kernel argument as null; without it the kernel reads an earlier kernel's
  buffer binding. A wait between the launches, or `BATCHLAS_METAL_FLUSH_EACH_OP=1`, hides it.
- **DPC++ OpenCL CPU, `reqd_sub_group_size(32)`:** a work-group `sycl::group_broadcast` reaches lanes 0..15 only, and
  `joint_exclusive_scan` carries a wrong value between chunks. Use the `portable::` versions.
- **DPC++ OpenCL CPU runs a work-group's sub-groups one after another between barriers,** so a value published in local memory and
  rewritten before the next barrier is read stale or early.
- **DPC++ OpenCL CPU miscompiles** the unrolled guarded `device::load` of a `complex<double>` column at a run-time order, and the unrolled
  float `gesv` tiny kernels at column bucket 32, which read sub-group id 0 in both sub-groups.
- **ptxas 12.8 spills a convergence barrier on diverged lanes** (ptxas 13.3 does not): NaN or an illegal address far from the fp64 division
  that caused it. Seen in one very large AdaptiveCpp kernel
  ([evidence](../perf/steqr.md#the-sub-group-wide-form-steqr_cta_solve_lockstep)).

## LOBPCG picked a spurious zero Ritz value from a null P column

Fixed 2026-10-09. `syevx` Smallest returned 0 for some eigenvalues. It looked like a vendor `ld > n` bug; the cause was null \f$P\f$ columns
adding a 0 eigenvalue to \f$S^T A S\f$. The deflation kernel now puts the sentinel on them.

## linalg::qr returns a wrong QR after an earlier call in the process

Not reproduced; the wrapper ships again (2026-10-30). In August, composing `geqrf`, `triangular_mask_into` and `orgqr` returned \f$QR \ne A\f$
in 2-4 of 4 *concurrent* runs of the test binary, never alone. Several hundred concurrent runs on CPU and GPU have passed since. Guards:
`LinalgTyped.ComposedQrRepeatsAcrossCallsAndQueues` and `LinalgTyped.QrRepeatsAcrossCallsAndQueues`. If it returns, suspect vendor work run
inline on `get_native`'s stream or a missing dependency in the blocked drivers' chunk loops.

## Known defects: the CTA SYTRD Lower path

Worked around, not reproduced. `syev_cta.cc` says the CTA pipeline is wrong for `Uplo::Lower`, so Lower input is mirrored into Upper first.
No test or failure is recorded. To settle it, pin the Lower reduction on graded complex input with a poisoned upper triangle.

## lanczos returned a spectrum about three times too wide

Fixed 2026-10-30. `lanczos_iteration` re-orthogonalized the pair \f$[v_{it-1}, v_{it}]\f$ after their alphas and betas were recorded, and
`ortho` returns an orthonormal basis of the span, not the input vectors, so the recorded \f$T\f$ was not \f$V^T A V\f$. Now only \f$v_{it}\f$ is
re-orthogonalized, and \f$\beta_{it-1}\f$ takes the sign of \f$v_{it-1}^T A v_{it}\f$. Guard:
`Lanczos/LanczosOrtho.EigenpairsMatchClosedForm/*`.

## Unverified candidates

Located to a line, not confirmed by a test.

- **`gesvdj_cta` global rescale ignores columns 32..63 on the C=64 rung**
  (`include/batchlas/device/lapack/gesvdj.hh:119`): overflow headroom is narrower than designed; see
  [global power-of-two scaling](gesvd.md#gesvdj_cta-global-power-of-two-scaling).
- **Unscaled sums of squares left after 1.0.0** (the flush-to-zero trap in
  [toolchain traps](#known-defects-toolchain-traps)): `ortho`'s normalisation (`ortho.hh:80`),
  `lanczos`' beta (`lanczos.cc:152`), `ritz_values.hh:50`, `syevx` LOBPCG
  (`syevx_lobpcg.cc:730-732`, `:931`, `:1118`), `house2` (`scalar.hh:463`, tridiagonal solver) and
  `lange` Frobenius (`src/util/lange_norm.cc`). Each loses accuracy only when every entry of the vector is
  below about \f$2^{-63}\f$ on a device that flushes subnormals; each needs its own graded test,
  scheduled for 1.x. The reflector norms (`larfg_lanes`, `latrd`, `sb2st`, `gebrd`, legacy `sytrd`)
  are scaled.
- **Sub-group-32 routes without a capability check.** `ormqr`, `syev` and `gesvd` Blocked and `syev`
  TwoStage reach `larft`/`sy2sb`, which need 32-wide sub-groups, with no `supports_sub_group_size(32)`
  term in `can_run`; the public `ormbr<NETLIB>` throws a message opening with `larft` on AdaptiveCpp's
  OpenMP host. None is reachable in the 1.0.0 release configurations' tests (every DPC++ and Metal
  device there has 32-wide sub-groups, and those routes stay behind `natives_run_on` on that host);
  a vendor-free AdaptiveCpp host or a GPU without size 32 would expose them. `syevx` DirectSubset
  has the check (757348c6); the others are 1.x work.
- Matrix containers and the environment parser are tracked on their pages:
  [matrix model](matrix-model.md#matrix-model-open-debts),
  [environment](environment.md#environment-parser-defects-recorded-not-fixed).
