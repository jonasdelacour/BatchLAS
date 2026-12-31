# Known defects {#design_known_defects}

> **Status:** current · checked 2026-11-21

Open defects located to a line, with symptom, cause and what a fix needs. A fixed defect keeps a
short entry only while code, tests or other pages cite its heading or number. Performance debt is
listed per op under [../perf/](../perf/README.md).

## Defect 1: `ortho`'s transposed arm builds a view that does not describe the memory

Fixed (WP8). Under `transA = Trans`/`ConjTrans` the CGS arm built a view with `ld = m` and took
column `i` where the arm's vectors are rows; gemv's `can_run` refused the mismatched vector length,
so the call went to the vendor. Fix: `src/ops/ortho/ortho.cc:227-230`. Guard: `tests/ortho_tests.cc`
runs every algorithm under `NoTrans`, `Trans` and `ConjTrans`.

## Defect 3: `lanczos` issues a two-column multiply and consumes one column

Open: right answer, twice the level-3 work. `padded_vector` and `padded_output` are two columns
wide (`src/ops/lanczos/lanczos.cc:68-69`) so the sparse arm does not fall back to SpMV; the spmm/gemm
at `:130-132` fills both, and the kernel reads only column 0 (`local_v_next`, `:148`). The formerly
red `lanczos_tests` cases were a different defect:
[the spectrum](#lanczos-returned-a-spectrum-about-three-times-too-wide).

## Defect 4: rocSPARSE conjugates a real transpose

Open, inferred (no AMD device here). `src/backends/rocsparse.cc:40-41` and `:73-74` pass
`enum_convert` straight through, and `src/linalg-impl.hh:272` maps `ConjTrans` to
`rocsparse_operation_conjugate_transpose` for every scalar type, which gave wrong results on real
scalars in cuSPARSE. **Fix needs:** a `rocsparse_op<T>` like `cusparse_op<T>`
(`src/backends/cusparse.cc`) on both operands, then `tests/spmm_tests.cc` on AMD hardware.

## Defect 5: netlib `trsm` reads `B` when `alpha == 0`

Fixed 2026-10-30 for NETLIB. The host solve computed `alpha * Bb.at(i, j, 0) - sum` with no
`alpha == 0` quick return, so unzeroed `BumpAllocator` memory gave `0 * NaN = NaN`; the batch loop in
`trsm_vendor` (`src/backends/netlib_lapack.cc`) now stores `B := 0` without reading `A` or `B`, as
BLAS does. Guard: `TrsmNetlib.AlphaZeroIgnoresNanB*` (every side, uplo, trans and diag, real and
complex, NaN `A` and `B`, padded `ld`).

Fixed 2026-10-30 for every route of the public `trsm`. The device routes read `B` at `alpha == 0`:
the CTA kernel (`src/ops/trsm/kernels/trsm_native.cc:263-268`, `dev_mul(alpha_d, B)`), the sub-group
left kernel (`trsm_sg_left.cc:156`), the blocked route through its first diagonal block
(`trsm_native.cc:458-459`), and the CUDA complex substitute kernel in `src/backends/cublas.cc`
`trsm_vendor`. The driver (`src/ops/trsm/trsm.cc`) now answers `alpha == 0` before selection with
one masked `fill_zeros` of `B`, so no route runs and neither operand is read; a mask off the GPU
still refuses. Guard: `TrsmOperationsTest.AlphaZeroIgnoresNanUnderEveryRoute` pins each route a
strict pin admits (both sides, orders 5 and 40, every uplo, trans and diag, NaN `A` and `B`, padded
`ld` and stride, batch 3). The kernels themselves still read `B` when called directly
(`backend::trsm_vendor`, `ops::trsm::*`); only the driver calls them.

## Defect 11: native gemm reads C at beta zero

Fixed 2026-10-11. `LinearEpilogue` and `launch_direct` computed `alpha * acc + beta * prior` even at
`beta == 0`, so a dirty workspace gave NaN; `LinearEpilogue::store`
(now `include/batchlas/device/level3/epilogue.hh`) now skips the load, and the geqrf/potrf zero fills that
hid it are deleted. Guard: `GemmCandidates.BetaZeroDoesNotReadC` (every pinned family, NaN `C`).

## Defect 12: vendor families accepted a heterogeneous batch

Fixed (WP3). Vendor arms pass the top-level extents to the library, so a heterogeneous batch
silently ran on the padded storage. Every family of `potrf`, `trsm`, `getrf`, `getrs`, `getri`,
`geqrf`, `orgqr`, `ormqr`, `syev`, `gesvd`, `gemv` and `spmm`'s vendor now refuses
`is_heterogeneous()` operands; `hemm`, `herk`, `her2k` throw `invalid_argument`. Only `gemm`
serves a heterogeneous batch (its per-item loop). Guard:
`BatchPolicy.HeterogeneousBatchNeverRunsAFamilyThatIgnoresIt` (`tests/select_tests.cc`).

## Defect 13: complex<double> cuBLAS calls segfault inside cuBLASLt

Fixed in 9f551ab0: cuBLASLt vector-loads `alpha`/`beta` at 16 bytes, so every cuBLAS call copies
them into `alignas(16)` locals (`src/backends/cublas.cc`). The gemv and spmm complex<double>
refusals are deleted (guard `GemvVendorRefusalTest.ComplexDoubleVendorRunsOnCuda`,
`tests/gemv_tests.cc`). **Open debt:** the now-redundant `m == 1 || n == 1` branch to
`cublasZgemmStridedBatched` (`cublas.cc:65-68`) can go, with its own route diff.

## Defect 14: the Hermitian drivers read the unreferenced triangle

Fixed 2026-10-26 in the drivers: `sytrd_cta`'s tile load reads only the named triangle (serving
`syev_cta` Upper, `syev_blocked` Lower at \f$n \le 32\f$ and `gesvd_cta` Upper), and `sytrd_sy2sb` uses
LAPACK's lower-only two-sided update. The remaining Upper-on-`blocked`/`two_stage` and
Lower-on-`syev_cta` paths go through an \f$O(n^2)\f$ mirror that reads only the named triangle. Guards:
`SyevTest.AutoIgnoresUnreferencedTriangle` (+ heavy `AutoReadsOnlyTheNamedTriangleAtLargeN`),
`SyevCandidates.OtherTriangleIsNeverRead`,
`GesvdCandidates.HermitianFamiliesIgnoreTheUnreferencedTriangle`. Gap: `OtherTriangleIsNeverRead`
stops at \f$n = 40\f$, one short sy2sb panel. The double two-stage cost (1.34x at \f$n = 480\f$, untuned FP64
symm rows) was accepted.

## Defect 15: cuSOLVER `gesvdjBatched` faults on values-only non-square input

Fixed 2026-10-22: on CUDA `can_run(vendor)` is the binding's envelope (`max(m, n) <= 32`, packed \f$A\f$
and \f$U\f$, no thin factor, not values-only non-square); false on ROCm. Guard:
`GesvdCandidates.VendorPinRunsInsideItsEnvelope`.

## Defect 16: `ormqr` blocked throws at batch > 65535 {#defect-16-blocked-qr-past-the-grid}

Fixed. Blocked geqrf/ormqr past 65535 items returned silent wrong answers for items past the grid
(2x4090, sm_89). The blocked geqrf, orgqr, ormqr, gesvd and syev part loops cap every part at
`max_groups_yz / 2` (`select::grid_capped_chunk`, `src/select/grid_chunk.hh`; half because of
[defect 21](#defect-21-range-rounded-past-the-grid)); `can_run(Blocked)` has no batch term. Guards:
`*BlockedPastTheGridLimitIsBitIdentical` in `geqrf_tests` and `ormqr_blocked_tests`.

## Defect 17: cuSPARSE spmm: shapes refused in `can_run`, and the alignment waiver

Open (vendor behaviour). Complex `transB == ConjTrans` with one row of \f$B\f$ returns an unchecked error
status and leaves `C` unwritten, so the CUDA vendor `can_run` refuses it (`src/ops/spmm/spmm.cc`).
cuSPARSE also mishandles operands off their natural alignment; alignment is a pointer property, not
a selection key, so `spmm_tests` skips misaligned cases unless the route is pinned `native`.

## Defect 18: `gesvd_cta` left vectors lose orthogonality as eps times kappa squared

Fixed 2026-11-20 (61d8703e). CTA mode always took the normal-equations branch, and
`build_bidiag_vectors` formed \f$u_i = B v_i / \sigma_i\f$, scaling the error of \f$v_i\f$ by
\f$\sigma_{\max}/\sigma_i\f$: \f$\max|U^T U - I|\f$ reached \f$\varepsilon\kappa^2\f$ (float
\f$1.7 \times 10^{-3}\f$, double \f$8.4 \times 10^{-12}\f$ at \f$n = 16\f$). Same root as
[gesvd defect A](../perf/gesvd.md#gesvd-defect-a-the-normal-equations-square-kappa).
Only the default changed: `gesvd_direct_bidiag()` (`src/ops/gesvd/kernels/gesvd_blocked.cc`) no
longer depends on the mode, so CTA and blocked both default to a direct bidiagonal solve, and its
one-argument overload `gesvd_direct_bidiag(thin_tall_u)` forces the direct solve for a thin tall U in
either mode (CTA's entries refuse a thin job anyway). CTA keeps `gebrd_cta` and `ormqx_cta` and
solves \f$B\f$ with `bdsdc`/`bdsqr` like blocked. `BATCHLAS_GESVD_BIDIAG=normal` still reaches the
normal equations for real types without a thin tall U; complex types never do (the run path and
`buffer_size` compute `kComplex || gesvd_direct_bidiag(thin_tall_u)`). Guards:
`GesvdTest.CtaProviderCoversAllJobCombinations`, float and double;
`GesvdTest.CtaThinTallUnderNormalEquationsIsRefused`.

## Defect 19: Upper potrf beyond the CTA ceiling has no vendor-free route

Fixed: the blocked driver has an Upper schedule (`potrf_blocked.cc`) and `can_run(blocked)` no longer
reads `uplo`; `lpanel` stays Lower-only. Tests: `PotrfBlockedTest.BlockedUpper*`. The Metal ledger
entry `PosvTest/5.PublicPosvSolvesOnBothTriangles` (`tests/known-failures-acpp-metal.txt`) needs a
re-run to confirm.

## Defect 20: `BATCHLAS_LAUNCH_BOUNDS` emits no `.maxntid`, so ptxas ignores the bound

Open, performance only. `intel::max_work_group_size(1, 1, N)` in the macro
(`include/batchlas/device/detail/kernel_attrs.hh:18-19`) lowers to no `.maxntid` on NVPTX with the `/opt/dpcpp-cuda`
DPC++, and `.minnctapersm` alone is dropped, so register counts are uncapped. Still affected:
`getrf_tiny.cc:89`, `gesv_tiny.cc:99`, `posv_tiny.cc:94`. Every gemm functor that uses the macro
also declares `reqd_work_group_size` (`.reqntid`;
[gemm.md](../perf/gemm.md#gemm-wp-q-the-launch-bound-was-ignored)). The intel/llvm build on the
2x4090 box behaves the other way round; the configure probe `BATCHLAS_NVPTX_REQD_WG_OK`
(`cmake/BatchLASDetectSYCL.cmake`) keeps `reqd_work_group_size` only where it lowers correctly.
**Fix needs:** the macro fixed or `reqd_work_group_size` per functor, then an A/B and register probe
per kernel (the tiny-solver tables were tuned unbounded) and re-pinned kernel hashes.

## Defect 21: a plain range launch is range-rounded past the grid {#defect-21-range-rounded-past-the-grid}

Open outside the capped part loops. A `parallel_for` over a plain `sycl::range<3>` with the batch in
dimension 0 is rounded up by DPC++ (`__pf_kernel_wrapper`), here to 65536, past CUDA's 65535 grid:
pinned blocked gesvd (float, \f$n = 40\f$) aborts from batch 65505. Sites: `src/ops/gesvd/ormbr/ormbr.cc:171`,
`src/kernels/common/larft_wy.hh:116`, `src/ops/orgqr/kernels/orgqr_blocked.cc:226,256`,
`src/ops/syev/kernels/uplo_mirror.cc:28`, `src/ops/syev/sytrd/band_reduction.cc` (nine launches),
`src/ops/syev/sytrd/sytrd_sy2sb.cc:125`. Two `range<2>` launches, native getri's zeroing and
sygvd's `sygvd_identity_failed`, failed from batch 65536 at \f$n = 32\f$ and now run in parts (tests
`*BatchPastTheGridLimitIsBitIdentical`). **Workaround:** the blocked geqrf, orgqr, ormqr, gesvd and
syev (cta, blocked) part loops keep every part at `max_groups_yz / 2`; test
`Gesvd*.BlockedPastTheGridIsBitIdentical`. syev two_stage (band_reduction, sy2sb) has no part loop.
**Fix needs:** `nd_range` with an explicit local size, or the batch out of dimension 0.

## Defect 22: acpp multipass drops an over-ceiling launch silently {#getrf-register-panel-unlaunched-on-acpp-multipass}

Worked around; the silent drop is open. The register-panel leaf's row cap comes from DPC++ ptxas
register counts, but acpp multipass cubins allocate more (110/150/144/222 vs 64/104/96/176 for
float, double, cfloat, cdouble), so a 512-thread double or cfloat panel exceeds the register ceiling
and the acpp CUDA queue drops the launch without an error; garbage pivots then fault getrs and the
lost context fails the rest of the process. **Workaround:** on acpp the cap is 256 rows
(`kPanelRegImplMaxRows`, `src/ops/getrf/kernels/getrf_panel_reg.cc:81`), and
`RegPanelCapacityIsOneSpelling` checks the pivots at the advertised cap. **Fix needs:** a launch error
from acpp's CUDA backend or a per-kernel register query; any other compile-time register gate is
exposed the same way.

## Defect 25: `cublasStrmm` fails for 2 to 4 million columns {#defect-25-cublas-strmm-column-window}

Left-side `cublasStrmm` with order 64 or more returns status 13 (`CUBLAS_STATUS_EXECUTION_FAILED`) for
\f$2^{21} \le n < 2^{22}\f$ columns, and works on both sides of that window. Measured on an RTX 4090 with
cuBLAS 13.4, out of place, at orders 64 to 476. Orders up to 63, the right side, double and cfloat did not
fail within device memory; cdouble was not tried. trmm's `can_run` refuses the vendor there, so the call
takes a native kernel. Guard: `TrmmCandidates.CublasColumnWindowIsRefused`.

## Fixed, cited by number

| # | defect | fix |
|---|---|---|
| 2 | `cond` and `norm` called `syev_vendor_or_throw` directly and threw in a vendor-free build | both call the public `syev` and `syev_buffer_size` |
| 23 | `gebrd_cta`, `ormqx_cta` and `syev_jacobi_cta` returned per partition before work-group barriers on a batch tail | fixed 2026-10-28: dead partitions run a zero tile with every store guarded by `live`; `*BatchTailStoresNothingAndKeepsItemsBitwise` |

## Metal sygst: a partly live sub-group passed each barrier twice {#known-defects-metal-sygst-barrier}

Fixed (b733fbab). `sygs2_group` (`include/batchlas/device/lapack/sygst.hh`) wrapped work in a
per-item `if (active)` beside its barriers, and AdaptiveCpp's Metal code repeats such a branch's
barriers on both sides ([the trap](#known-defects-toolchain-traps)): a partly live sub-group reached
each barrier twice and released the others a phase early, so the first block of that sub-group
came out wrong. Seen as blocked `sygst`/`sygvd` residuals near 0.3 to 7 (float `blocked:nb=32`)
and as bit-identity failures at batch 1024 (items 20 at \f$n = 5\f$ and 8 at \f$n = 12\f$). The
`device_lapack_sygst_tests` device-vs-host bit mismatches on Metal
(`BitIdenticalToPinnedHostRouteItype*`), triaged at first as cross-instantiation rounding (RC7 of the
Metal triage), were the same bug (RC15). Every item now runs both passes: a dead block's items on
their own unloaded slot, items past `ipw * kb` repeating item `t % (ipw * kb)`. The diagonal
group's local-memory target is the device budget at its own work-group size, so `complex<float>`
`blocked:nb=32` runs on Apple (55903879). Guards:
`SygvdTest.SaturatingSygstBlockedIsBitIdenticalToItemZero`, `SygvdTest.SygvdSolvesEveryItypeOnEveryFamily`,
`DeviceApiSygstTest.BitIdenticalToPinnedHostRoute*`.

## Fixed in the 1.0.0 release work {#known-defects-fixed-for-1-0-0}

| defect | cause | fix | guard |
|---|---|---|---|
| `syev_cta` wrong on Metal: \f$\lambda_{\max}\f$ 1.19 for 1 on graded SPD input | `larfg_lanes`' unscaled sum of squares under flush-to-zero dropped every \f$\lvert x\rvert < 2^{-63}\f$, so `sytrd_cta`'s reflector was not orthogonal | 53fcac77: \f$\lVert x\rVert\f$ scaled by a power of two (exact) | `syev_jacobi_cta_tests` asserts `Check::values` |
| Jacobi rotation cosine 252 eps on Metal (bound 180) | the AdaptiveCpp path skipped the FMA Newton step after `1/sqrt` that the NVPTX path takes | 53fcac77: the same step on AdaptiveCpp | `RotationCosineKeepsEigenvectorsOrthonormal` |
| `potri` on the host device admitted orders 125-176 that then threw | `can_run` read `d.max_wg`, the launch the kernel's own limit | 7e5d7baa: both read `cta_ceiling(q)` | `potri_tests` pins derived from the ceiling |
| blocked `sytrs` items 672 on lost bit identity at batch 1024 | the remainder-last split ran the children at two batch sizes, so they selected different kernels | 9693cc0a: near-equal parts | `SytrsSaturatingBatchIsBitIdenticalToItemZero`; forced chunk 7 over 24 items |
| `ormqx_cta` item-dependent garbage on the OpenCL CPU | packed partitions assume 32-wide sub-groups; the kernels did not require them | 265915cb: `reqd_sub_group_size(32)` on both kernels | `OrmqrMask.SaturatingOrmqxCta` |
| blocked device `syev` wrong from \f$n = 18\f$ on the OpenCL CPU | `sycl::group_broadcast` reached lanes 0..15 only ([trap](#known-defects-toolchain-traps)) | 34eb2e99, 1066d690: `portable::group_broadcast` ORs the bits on SPIR | `group_collectives_tests` |
| device `stedc` SIGSEGV on the OpenCL CPU | `joint_exclusive_scan` carried a wrong value between chunks, so `laed2` gathered out of bounds | ed2c6148: chunked scan on SPIR | `device_lapack_stedc_tests` |
| `sytrd_sb2st` work-group kernel: \f$d\f$, \f$e\f$ off by \f$6 \times 10^{4}\f$ of the band norm on the OpenCL CPU | an `nr == 0` step has no barrier between the read of the published counters and the next publish | ef5757dc: two alternating slots | `DeviceApiSb2stTest.WideBandMatchesTheWorkGroupRoute` |
| masked float `steqr_wg` on Metal: \f$Z\f$ not orthonormal (\f$\lvert Z \rvert \approx 400\f$) | `MatrixView::fill`'s null mask read an earlier kernel's buffer binding ([trap](#known-defects-toolchain-traps)), so a fifth of the 2.9 MB rotation fill was skipped | AdaptiveCpp patch 0015; 2dea7e5a also drops that fill | `QueueTest.NullPointerArgumentReadsNullAfterAKernelThatBoundItsSlot`, `BatchMaskUtilities.UnmaskedUtilityAfterAKernelThatBoundItsSlotsWritesEveryItem` |
| `steqr_wg` NaN on an all-subnormal block (CUDA too); `stedc` graded float leaves info 2 | `ssfmin / anorm` overflowed to inf | 84782e3e: `block_scale` capped at `1 / min` | `SteqrTest.SubnormalBlockConverges`, `StedcTest.GradedSubnormalLeavesConverge` |
| `syev` blocked, `syevx` Direct: "only 16 remaining" at \f$n = 4\f$ on the OpenCL CPU | slices sized as if the workspace began on the device's 128-byte alignment | 09d24192: one alignment quantum counted | `syev`, `syev_mask` and `syevx` on opencl:cpu; `BatchPartsUnderAScratchBudget` |
| `linalg_layer_tests` SIGSEGV when a wrapped call threw | the wrapper freed its buffers while its enqueued copy ran | 81b11727: every multi-launch wrapper waits before rethrowing | `LinalgWrappers.QrDrainsItsCopyWhenGeqrfThrows` |
| CTA kernels failed with "No kernel named" on a CPU queue | the CTA cluster has no CPU image, and the OpenCL CPU reports sub-group size 32 | 4a73d559: sub-group-32 sites also require a GPU; CTA entry points throw `unsupported` | vendor-free and full gate trees |

## Toolchain traps {#known-defects-toolchain-traps}

Compiler and runtime behaviour that broke BatchLAS kernels. Each is worked around in the code;
none is fixed in the toolchain.

- **AdaptiveCpp Metal duplicates barriers around a per-item branch.** A barrier next to an
  `if (item_is_live)` is emitted on both sides of the branch, so a partly live sub-group passes it
  twice and releases the others a phase early. Keep every item on the same path through a barrier
  and mask the stores instead. Hit by [sygst](#known-defects-metal-sygst-barrier).
- **Metal flushes subnormals to zero, also inside a sum of squares.** An unscaled
  \f$\sum x_i^2\f$ loses every \f$\lvert x_i\rvert < 2^{-63}\f$ in float. Scale by a power of two
  first, as LAPACK's `nrm2` does (`larfg_lanes`, 53fcac77). Tests that need subnormals probe the
  device with the device-core fixtures' `flushes_subnormals<R>()` (`tests/device_core_common.hh`).
- **AdaptiveCpp Metal needs patch 0014** to type pointers through PHI and select cycles; without
  it the `complex<float>` shaders of `potrf`, `posv`, `potrs`, `potri`, `sygvd` and `ortho` fail
  to compile ("incompatible operand types"). A true private-vs-device select still fails: write a
  branch, not a select (`scripts/macos/adaptivecpp-patches/0014-upstream.txt`).
- **AdaptiveCpp Metal needs patch 0015** to pass a null pointer kernel argument as null. Without
  it, a kernel with at most six parameters, batched into a command buffer after another kernel,
  reads that kernel's buffer binding instead of the null pointer. An unmasked utility's null mask
  then skips every item whose stale byte is zero. A wait between the two launches, or
  `BATCHLAS_METAL_FLUSH_EACH_OP=1`, hides it (`scripts/macos/adaptivecpp-patches/0015-upstream.txt`).
- **DPC++ OpenCL CPU, `reqd_sub_group_size(32)`:** a work-group `sycl::group_broadcast` reaches
  lanes 0..15 of each sub-group only, and `joint_exclusive_scan` over a work-group carries a wrong
  value between chunks once \f$n\f$ exceeds the group. Use `portable::group_broadcast` and
  `portable::joint_exclusive_scan` (`include/batchlas/util/group-collectives.hh`).
- **DPC++ OpenCL CPU runs a work-group's sub-groups one after another between barriers,** so a
  value published in local memory and rewritten before the next barrier is read stale or early
  (`sytrd_sb2st`, ef5757dc). On the GPU the same code happens to work.
- **DPC++ OpenCL CPU miscompiles:** the unrolled guarded `device::load` of a `complex<double>`
  column at a run-time order (`sygs2_group` loads through a rolled loop under `__SPIR__`, 85e71a45),
  and the fully unrolled float `gesv` tiny kernels at column bucket 32, which read sub-group id 0 in
  both sub-groups (the partition comes from the work-item id on SPIR, b9f9a8f0; a vendor-free build
  keeps the sub-group broadcast arm, 4fe69005). Other bodies using `device::load` at a run-time
  live count were not audited.

- **ptxas 12.8 spills a convergence barrier on diverged lanes** (CUDA; ptxas 13.3 does not). Where
  all 12 barrier registers of a kernel are live at a fp64 division, the shared
  `__cuda_sm20_div_rn_f64_full` routine saves one after its lanes have split and restores the wrong
  mask: NaN, or an illegal address, in code far from the division. Seen in one very large
  AdaptiveCpp kernel (2026-12-10). `device::stedc` no longer reaches it there, with one barrier to
  spare; `device::syev<tier::Cta<32>>` and `device::steqr<tier::Cta<32>>` on a masked partition still run
  the nested solver that does ([evidence](../perf/steqr.md#the-sub-group-wide-form-steqr_cta_solve_lockstep)).

## LOBPCG picked a spurious zero Ritz value from a null P column

Fixed 2026-10-09; kept because the symptom points at the wrong component. `syevx` Smallest returned
0 for some eigenvalues when the projected solve ran `jacobi` or `vendor`, which suggested a vendor
`ld > n` bug; the real cause was null \f$P\f$ columns (exact-zero coefficients) adding a 0 eigenvalue to
\f$S^T A S\f$. The deflation kernel (`src/ops/syevx/kernels/syevx_lobpcg.cc`) now puts the sentinel on
every column at or after `block_vectors` with \f$\lVert s_c\rVert^2 \le (n\varepsilon)^2\f$. Guards:
`Pinned/SyevxProjectedSyevRouteTest.SmallestDenseMatchesReferenceSyev/*` (`tests/syevx_tests.cc`).

## linalg::qr returns a wrong QR after an earlier call in the process

Not reproduced; the wrapper ships again (2026-10-30). In August, composing `geqrf`,
`triangular_mask_into` and `orgqr` returned \f$QR \ne A\f$ by four orders of magnitude, the same
value each time, after an earlier `linalg::qr` test in the same process, in 2-4 of 4 *concurrent*
runs of the test binary; never alone or serially (commit `ae08b7ea`, 2026-08-12, on the code of that
date). The cause was never located and may have gone with later changes to the drivers or the arena.

- **Repro and guards:** `LinalgTyped.ComposedQrRepeatsAcrossCallsAndQueues` (the composition) and
  `LinalgTyped.QrRepeatsAcrossCallsAndQueues` (the wrapper; adds an out-of-order queue and checks \f$A\f$
  is untouched), `tests/linalg_layer_tests.cc`: four shapes and batch counts (one at batch 1030, the
  first repeated) on the fixture, a fresh, a NETLIB queue and the fixture again; float, double,
  complex; padded ld and stride. Under a `BATCHLAS_GEQRF_ROUTE`/`ORGQR_ROUTE` pin the NETLIB leg is
  skipped (a native pin cannot run there).
- **CPU** (2026-10-30, threadripper02, OpenCL CPU): 180/180 over 5 rounds of 4 concurrent binaries.
- **GPU** (2026-10-30, JRHNBR, RTX 4090, DPC++ CUDA, one GPU shared by all copies), every process
  `--gtest_repeat=3`: 4 concurrent copies \f$\times\f$ 10 rounds of the composed test on the default routes,
  geqrf/orgqr pinned `blocked`/`blocked`, `cta`/`blocked` and `vendor`/`vendor`: 160/160 pass;
  8 concurrent \f$\times\f$ 15 rounds, default and `blocked`/`blocked`: 240/240; 4 concurrent whole
  `linalg_layer_tests` binaries \f$\times\f$ 10 rounds: 40/40. With the wrapper and both tests, the same four
  route settings \f$\times\f$ 4 concurrent \f$\times\f$ 10 rounds: 160/160; 8 concurrent \f$\times\f$ 10: 80/80; 4 whole binaries
  \f$\times\f$ 10: 40/40.
- **If it returns:** the 2026-08 notes ruled out freed pages, uninitialised \f$Q\f$/\f$R\f$ and scratch
  lifetime; suspect vendor work run inline on `get_native`'s stream (`src/sycl/impl.hh` `run_native`)
  or a missing dependency in the blocked drivers' chunk loops.

## Known defects: the CTA SYTRD Lower path

Worked around, not reproduced. `src/ops/syev/kernels/syev_cta.cc:129-131` says the CTA SYTRD/SYEV
pipeline is wrong for `Uplo::Lower`, so Lower input is mirrored into Upper first; the fused kernel
(`syev_cta_fused.cc`) also always runs Upper. No test or failure is recorded. To settle it, pin the
Lower reduction on graded complex input with a poisoned upper triangle and compare against Upper;
then fix the kernel and drop the mirror, or record the failure here.

## lanczos returned a spectrum about three times too wide

Fixed 2026-10-30 on the CPU device (acpp OpenMP); GPU confirmation pending. Toeplitz
\f$\mathrm{tridiag}(-5, 2, -5)\f$, \f$n = 64\f$, float, returned eigenvalues over about \f$[-28, 32]\f$ for the exact \f$[-8, 12]\f$,
at batch 1 too, while \f$V\f$ stayed orthonormal: the recorded \f$T\f$ was not \f$V^T A V\f$.
`lanczos_iteration` re-orthogonalized the pair \f$[v_{it-1}, v_{it}]\f$ after their alphas and
betas were recorded, and `ortho` returns an orthonormal basis of the span, not the input vectors:
SVQB rotates the pair by the eigenvectors of its near-identity Gram matrix, and Householder (forced
on non-GPU devices) can flip a column's sign. Now only \f$v_{it}\f$ is re-orthogonalized, against
\f$v_0 \ldots v_{it-1}\f$, and the kernel gives \f$\beta_{it-1}\f$ the sign of
\f$v_{it-1}^T A v_{it}\f$ (`src/ops/lanczos/lanczos.cc:113-123`, `:157-166`). The `LanczosTest`
fixture also read an uninitialized dense reference on the host. Guards:
`Lanczos/LanczosOrtho.EigenpairsMatchClosedForm/*` (every ortho algorithm, CSR and dense,
`tests/lanczos_tests.cc`) and the three formerly ledgered cases.

## Unverified candidates

Located to a line, not confirmed by a test.

- **`gesvdj_cta` global rescale ignores columns 32..63 on the C=64 rung**
  (`src/ops/gesvd/kernels/gesvdj_cta.cc:356`): overflow headroom is narrower than designed; see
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
