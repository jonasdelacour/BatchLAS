# Two SYCL implementations: DPC++ and AdaptiveCpp {#design_sycl_implementations}

> **Status:** current · checked 2026-10-29 · Linux acpp: AdaptiveCpp 25.10.0, threadripper02
> (sm_120, CUDA 13.2), 2026-10-09; Metal: Apple M5 Max, 2026-10-13.

One source tree builds with intel/llvm DPC++ or AdaptiveCpp (`acpp`, generic SSCP target, kernels
JIT-compiled at first launch); a third configuration is acpp with its Metal backend on macOS
([AdaptiveCpp Metal](#sycl-impl-metal)). Options and presets: @ref guide_build. Measurements:
@ref perf_sycl_implementations.

## Design {#sycl-impl-design}

### Build: one cache variable, two detect modules {#sycl-impl-build}

- `BATCHLAS_SYCL_IMPL = AUTO | DPCPP | ACPP`. AUTO picks ACPP when the compiler is AdaptiveCpp's. The result is cached as
  `BATCHLAS_SYCL_IMPL_RESOLVED`.
- `cmake/BatchLASSyclAcpp.cmake` sets up ACPP, `cmake/BatchLASDetectSYCL.cmake` DPC++. On acpp every TU gets
  `-include src/sycl/annexg_complex.hh` (A1) and `-ffp-contract` (A11), and `BATCHLAS_CPU_TARGET` takes only `auto` or `none`.
- A consumer must use the same implementation (`BatchLASConfig.cmake` records `BatchLAS_SYCL_IMPL`).

### Runtime: one interop seam {#sycl-impl-runtime-interop-seam}

`src/sycl/impl.hh` (`batchlas::impl`) holds every implementation difference above the kernel level; on DPC++ each helper is the plain
DPC++ call.

| Helper | acpp |
| --- | --- |
| `kCudaBackend`, `backend_v<N>`, `is_cuda`, `is_hip`, `is_metal` | `backend::cuda` / `hip` / `metal` |
| `backend_of(queue)` | `q.get_device().get_backend()` |
| `cuda_cc(device)` | parses `"sm_89"` (DPC++: `"8.9"`) |
| `native_stream`, `query_stream<N>` | the in-order executor's stream, possibly `nullptr` |
| `run_native<N>(q, f)` | `f` inside `AdaptiveCpp_enqueue_custom_operation`, submitted untraced |
| `submit_barrier(q[, wait_list])` | last event (in-order) or a wait-list barrier |
| `kernel_max_wg_size<K>` | `min(max_work_group_size, 256)`: the device limit aborts a register-heavy kernel |
| `parallel_for(handler, nd_range, ...)` | a no-op custom operation for an empty range |
| `on_async_errors`, `throw_async_errors`, `throw_launch_errors`, `wait_and_throw` | the error sink ([asynchronous errors](#sycl-impl-asynchronous-errors)) |
| `check_group_count`, `check_global_range` | CUDA grid-limit check; on Metal the \f$2^{32} - 1\f$ global-range check |

Every vendor call runs as `impl::run_native<impl::Native::Cuda>(*ctx, [=](auto s){ handle.setStream(s); ... })`.

### Device: target dispatch at JIT time {#sycl-impl-device-target-dispatch}

- `sycl_impl::on_ptx()`, `on_metal()`, `target_arch()` are `constexpr` on DPC++. On acpp, which compiles one IR for every target, they are
  JIT-reflection queries and the JIT deletes the dead branch.
- **Trap:** a target intrinsic or inline `asm` must also sit inside `__acpp_if_target_sscp(...)`; `on_ptx()` alone does not keep it out of the
  x86 host object.
- On acpp `BATCHLAS_REQD_SG_SIZE` and `BATCHLAS_LAUNCH_BOUNDS` are empty. `Device::supports_sub_group_size(n)` is true only for the device's
  single sub-group size, so `can_run`s that need sg 32 refuse other devices.

### Multipass CUDA: --acpp-targets=cuda:sm_XX {#sycl-impl-cuda-aot}

acpp's ahead-of-time CUDA flow: a host pass plus an NVPTX device pass by acpp's clang (LLVM 20), no JIT.

- **Toolkit.** Clang 20 rejects CUDA 13 headers: the flow needs CUDA 12.x (`BATCHLAS_ACPP_CUDA_PATH`), and configure fails when
  FindCUDAToolkit's toolkit is not the one acpp compiles against.
- **No GPU at configure:** an explicit `cuda:sm_XX` builds the CUDA backend from `librt-backend-cuda`.
- **No `SYCL_EXTERNAL`:** device code may not name a `__host__`-only function.
- **Work-group reduce.** `portable::reduce_over_group` takes `detail::wg_reduce_floating` here too, because acpp's multipass reduce reads as
  racy.
- **Tests:** failures are ledgered by cause in `tests/known-failures-acpp-cuda.txt`. The getrf register-panel leaf is capped at 256 rows
  ([Defect 22](known-defects.md#getrf-register-panel-unlaunched-on-acpp-multipass)).

### Local memory: the launch budget {#sycl-impl-slm-budget}

| | DPC++ (CUDA) | acpp 25.10 (CUDA) | acpp + `BATCHLAS_ACPP_SLM_OPTIN` |
| --- | --- | --- | --- |
| `info::device::local_mem_size` | 101,376 B (opt-in maximum) | 49,152 B | 49,152 B |
| Launches above 48 KiB | opted in by the runtime | fail, `CU:1` | opted in by the interposer |
| Budget (less the 4 KiB reserve) | 97,280 B | 45,056 B | 97,280 B |

- **One seam.** `impl::local_mem_bytes` (`src/sycl/local_mem.hh`) is the only reader of `local_mem_size`.
- **Every `can_run` that can exceed 48 KiB reads the budget.** Above 48 KiB: gemm `reg:m=128:n=64:k=32`, herk `gram`, gesvd `jacobi`
  \f$C = 64\f$, `syev_cta_fused` with an explicit multiplier.
- **The CTA multiplier clamp counts whole steps** (`resident::cta_fit_wg_multiplier`): one step is \f$\mathrm{lcm}(P, 32)\f$ lanes. A clamp by
  problem count aborted on DPC++ ("Excessive allocation of local memory").
- **Opt-in variant.** `-DBATCHLAS_ACPP_SLM_OPTIN=ON` (acpp + CUDA only) interposes `cuLaunchKernel` to ask for more. Not the default.

### Asynchronous errors and launch failures {#sycl-impl-asynchronous-errors}

| | DPC++ | acpp 25.10 |
| --- | --- | --- |
| Failed launch (grid over 65,535 in y/z, unservable local memory) | `sycl::exception` from the submit | registered in one process-wide error list; the submit returns |
| `queue::wait()` after a device fault | reports nothing | registers the fault in that list |
| `~queue()` | no handler call | `throw_asynchronous()` over the whole list |
| Empty `nd_range` | libsycl asserts (`adjustNDRangePerKernel`) | a 0-block grid, `CU:1` |

So a rethrowing handler on acpp turns any unconsumed error into `std::terminate` at the next
`sycl::queue` destructor, copies included.

- **Handler (acpp).** `impl::on_async_errors` parks errors in a leaked process-wide sink and never throws; `impl::throw_async_errors(q)`
  rethrows the first. DPC++ keeps the rethrowing handler.
- **Where errors surface.** `QueueImpl::submit_and_record` calls `impl::throw_launch_errors` after the submit, so a failed launch throws from
  the launching call as on DPC++; `Queue::wait()` and `wait_and_throw()` throw what a wait registered.
- **Multipass CUDA/HIP.** acpp never reads `cudaGetLastError`, so `impl::take_native_launch_error` peeks it after every submit.
- **Grid limit.** `impl::check_group_count` refuses an over-limit `nd_range` before launch.
- **Empty `nd_range`.** Every launch goes through `impl::parallel_for(handler, ...)` or `QueueImpl::parallel_for`, which skip an empty one and
  keep its event ordered after earlier work.
- **Vendor calls** submit untraced, so they never appear in `BATCHLAS_KERNEL_TRACE`.

### Group algorithms: the portable wrappers {#sycl-impl-group-algorithms}

`include/batchlas/util/group-collectives.hh` (`batchlas::portable::`): under DPC++ each name is the `sycl::` function; under acpp it
replaces a broken one. One DPC++ exception: `group_broadcast` ORs the source's bits over the group on SPIR, because DPC++'s CPU device
under `reqd_sub_group_size(32)` reaches only lanes 0..15 of each sub-group.

| acpp 25.10 defect (SSCP) | Effect | Replacement |
| --- | --- | --- |
| Work-group `reduce_over_group` of float/double rounds to \f$\approx 16\f$ (float) / \f$\approx 42\f$ (double) mantissa bits (the broadcast bit-casts through the float scratch, `sscp/builtins/detail/reduction.hpp:101-103`) | norm, geqrf/orgqr, symv, sytrd, steqr, syevx, bdsdc wrong | sub-group reduce, then a typed local scratch (`detail::wg_reduce_floating`) |
| `joint_reduce(maximum)` pads with `numeric_limits<T>::min()` | wrong max of an all-negative range | start from `sycl::known_identity_v` |
| In-place `joint_exclusive_scan` overwrites unread input across chunks; one element drops `init` | stedc lost eigenvalues for merges \f$> 129\f$ | chunked scan carrying the running total |
| Host `joint_reduce` without `init` on `const T*` does not compile | — | overload keeping SYCL's item-to-element mapping |

Every floating `reduce_over_group`/`joint_reduce`/`joint_exclusive_scan` in `src/` goes through `portable::`.

## Compile-level differences: portable spellings {#sycl-impl-compile-differences}

DPC++ extensions or acpp gaps with a spelling legal in both. Use the portable form.

| # | Construct | Portable form |
| --- | --- | --- |
| C1, C2, C3, C11 | `q.get_backend()`, `backend::ext_oneapi_cuda`, `get_native`, `kernel_bundle`, `ext_oneapi_submit_barrier` | `impl::` helpers ([the interop seam](#sycl-impl-runtime-interop-seam)) |
| C4, C6 | `joint_reduce` over accessor iterators; a ternary between an accessor iterator and `T*` | raw pointers `&acc[0]` |
| C5, C9 | `group_broadcast` / `select_from_group` of a struct | `bl::group_broadcast` (word split; `group-invoke.hh`) |
| C7 | `sycl::vec<std::complex<T>, N>` | plain arrays |
| C8 | group reduce of `std::complex` | reduce `real` and `imag` separately |
| C10 | oneDPL random | `src/util/philox.hh` |
| C12 | `[[sycl::reqd_sub_group_size]]`, `[[intel::...]]` launch bounds | `BATCHLAS_REQD_SG_SIZE`, `BATCHLAS_LAUNCH_BOUNDS` |

## Implementation differences at run time {#sycl-impl-runtime-differences}

`tests/known-failures-acpp.txt` cites these rows. Costs: @ref perf_sycl_implementations.

| # | Behaviour on acpp | Cause | Resolution |
| --- | --- | --- | --- |
| A1 | `ptxas fatal: Unresolved extern function '__mulsc3'` | `std::complex` `*` lowers to Annex G libcalls with no SSCP device definition | device `__mulsc3`/`__muldc3`/`__divsc3`/`__divdc3` in `src/sycl/annexg_complex.hh`, force-included; `acpp_jit_tests` catches regressions |
| A2 | Launches above 48 KiB fail, CUDA error 1 | acpp reports 48 KiB and never opts in | `can_run`s read the budget ([local-memory budget](#sycl-impl-slm-budget)); Auto routes unchanged, budget-derived block sizes cost 1.22-2.66 in pinned cells ([perf](../perf/sycl-implementations.md#sycl-impl-ab-the-48-kib-budget-and-the-opt-in-variant)) |
| A3 | One bad launch would kill the process | default async handler terminates | [asynchronous errors](#sycl-impl-asynchronous-errors) |
| A4 | `info::device::version` is `"sm_120"` | different version string | `impl::cuda_cc` parses both; tables key `[sm_120]` on both |
| A5 | Hangs under divergence without `SscpBackend` | SSCP never sees `__NVPTX__`, so `sg_partition` was unmasked | [JIT-time target dispatch](#sycl-impl-device-target-dispatch) ([perf](../perf/sycl-implementations.md#sycl-impl-ab-sub-group-cta-kernels)) |
| A6 | Out-of-order queues segfault in vendor calls | stream not ordered with the queue | `run_native` through `AdaptiveCpp_enqueue_custom_operation`; 3-17 us per short call |
| A7 | `Queue::native_handle()` null under `SYCL_EXT_ONEAPI_BACKEND_CUDA` | DPC++-only macro | [the interop seam](#sycl-impl-runtime-interop-seam) |
| A8 | Death tests hang | `fork()` after the runtime's threads start | `death_test_style="threadsafe"` |
| A9 | Wrong answers (CTA potrf/getrf cdouble, orgqr, norm, geqrf, ...) | group-algorithm bugs, the 48 KiB budget | [group algorithms](#sycl-impl-group-algorithms), [budget](#sycl-impl-slm-budget); residue in the ledger |
| A10 | `BATCHLAS_LAUNCH_BOUNDS` empty; `reqd_sub_group_size` ignored | single-pass SSCP emits no `minnctapersm` | accepted: removing the bounds on DPC++ costs 0.99-1.03, so acpp's tiny-kernel losses are codegen ([perf](../perf/sycl-implementations.md#sycl-impl-ab-launch-bounds-r10)) |
| A11 | Contraction differed (acpp `fast` at -O2, DPC++ `on`) | driver defaults | `-ffp-contract=on` in `BatchLASSyclAcpp.cmake`; other FP settings already match |
| A12 | cp.async gemm pipeline compiled out | `BATCHLAS_GEMM_CP_ASYNC` needs `__NVPTX__`/`__SYCL_CUDA_ARCH__` | correct, slower; cost not measured |

## Correctness A/B {#sycl-impl-correctness-ab}

Each tree has its own ledger (`tests/known-failures{,-acpp,-acpp-cuda,-acpp-metal}.txt`); `compare_failures.py --sycl-impl` / `--build-dir`
picks it. An acpp tree is good when its failing set is the DPC++ set on the same box plus ledger entries with a cause from
[runtime differences](#sycl-impl-runtime-differences). `scripts/impl_diff.py` compares accuracy, `scripts/route_diff.sh` routes.

### The JIT-ed PTX check {#sycl-impl-jit-ptx-check}

`scripts/check_acpp_jit.py` (ctest `acpp_jit_tests`) is the acpp counterpart of the DPC++-only `device_calls_tests`. acpp caches the PTX it
hands the driver, and only for launched kernels, so the test first runs a set of CUDA cases. Any `call` or `.extern .func` fails; the
`REQUIRED` families must be JIT-ed at least once; the register-resident families must have no `__local_depot` beyond `STACK_KNOWN`.

## Performance A/B protocol {#sycl-impl-performance-ab}

On top of @ref dev_agent_guide §10: a per-campaign `ACPP_APPDB_DIR`; throwaway passes until the "new binaries JIT-compiled" warning
stops; a recorded `ACPP_ADAPTIVITY_LEVEL`; in-order queues with `ACPP_RT_SCHEDULER=direct`; saturation only.

## CI coverage of the acpp build {#sycl-impl-phases}

The hosted job `acpp-compile` ([CI](../ci.md#the-acpp-compile-job)) builds AdaptiveCpp and every target with CUDA off, then runs the tests on
the CPU against `tests/known-failures-acpp-cpu.txt`. The GPU gate is local.

## Rejected alternatives {#sycl-impl-decisions}

- `-fcx-limited-range` instead of Annex G definitions (A1): fixes the link, changes NaN/Inf results.
- Opting in above 48 KiB by default (A2): kept as `BATCHLAS_ACPP_SLM_OPTIN`.
- Dropping the vendor libraries from the acpp build: their cells run at parity.

## AdaptiveCpp Metal {#sycl-impl-metal}

The Apple GPU through AdaptiveCpp's Metal backend: vendor-free, no device fp64. Recipe and traps:
[macOS build](../guide/build.md#macos-apple-gpu-through-adaptivecpp-metal). The local AdaptiveCpp patches are in
`scripts/macos/adaptivecpp-patches/README.md`.

### Metal: the SSCP-to-MSL pipeline and configure {#sycl-impl-metal-pipeline}

At each kernel's first launch the generic IR becomes MSL and `newLibraryWithSource` compiles it, so errors surface at that launch. A
`Metal` GPU in `acpp-info` sets `BATCHLAS_HAS_SYCL_BACKEND` unless `BATCHLAS_ENABLE_METAL=OFF`. The OpenMP device is mandatory: double and
verification run there.

### Metal: Backend::SYCL and the no-fp64 policy {#sycl-impl-metal-fp64-policy}

MSL has no `double`, so a double kernel cannot be JIT-compiled for the GPU.

- **`Backend::SYCL`**: native kernels on a GPU with no vendor library. It gets float and complex<float>, plus double only under
  `BATCHLAS_HAS_DEVICE_FP64` (off on Metal).
- **The refusal.** When any container argument holds double or complex<double>, the SYCL branch throws `batchlas::unsupported` naming the
  op and the fix (a CPU `Queue`). Nothing reroutes silently, and `Queue::set_backend(NETLIB)` on the Apple GPU throws.
- **No internal double on Metal:** queue-less `Matrix` helpers use `Device::default_device_for<T>()`; `batchlas::verify` checks on a CPU
  queue ([verification](verification.md#verification-no-fp64-device)).
- **`ACPP_ADAPTIVITY_LEVEL=0` is refused:** level 0 JITs a TU's kernels together, host double ones included, so every float launch fails.

### Metal: launch limits {#sycl-impl-metal-launch-limits}

Measured on the M5 Max with patch 0003.

| Limit | Value | Where BatchLAS models it |
| --- | --- | --- |
| Threadgroup memory reported | 32,768 B | the `apple_gpu_*` row in `cmake/BatchLASDetectSYCL.cmake` (a hypothesis) |
| Hidden per-lane scratch | AdaptiveCpp adds \f$8 \cdot \mathrm{wg}\f$ bytes to every launch | `impl::local_mem_scratch_per_item` = 8; `local_mem_bytes(d)` assumes the largest wg (24,576 B at 1024) |
| Selector budget | 20,480 B at max wg (less the 4 KiB reserve) | `select::Device::slm_per_item`, `slm_budget_for(wg)`; gemm `reg` reads the per-width figure |
| Threads per threadgroup | 1024 for every pipeline (the compiler spills) | the getrs_fused register cap is skipped on Metal |
| Grid | no 65,535 cap; a dimension of \f$2^{32}\f$ work-items or more runs with wrong ids, no error | `impl::check_global_range` throws above \f$2^{32} - 1\f$; `select::Device::max_groups_yz` = \f$2^{32} - 1\f$ in the gemm, syrk, syr2k, trmm, symm `can_run` |
| Co-residency | not promised; atomics relaxed only | the latrd grid-barrier path is off on Metal ([sytrd](../perf/sytrd.md#sytrd-the-latrd-grid-kernel-and-its-co-residency-cap)) |
| Sub-groups per work-group (safe) | 1 | the unrecognised-GPU default (a hypothesis) |

`resident_capacity_tests` launches at and past the budget, and holds the copies in `select::describe` equal.

### Metal: coarse-grained events and error delivery {#sycl-impl-metal-coarse-events}

- **Coarse events by default**, unless profiling is on or `BATCHLAS_METAL_FLUSH_EACH_OP` is set: otherwise AdaptiveCpp commits one command
  buffer per op, 1.33-1.72x slower on small back-to-back calls. Such an event completes with the whole queue.
- **`~QueueImpl` always drains on Metal.**
- **Errors are asynchronous**: a command-buffer failure surfaces at `Queue::wait()` and may cover many ops;
  `BATCHLAS_METAL_FLUSH_EACH_OP=1` attributes it.

### Metal: device-code rules {#sycl-impl-metal-device-code-rules}

| Metal fact | Consequence | Where |
| --- | --- | --- |
| No generic address space (a run-time local/global pointer choice is rejected) | one body per storage combination under `on_metal()` | `sytrd_sb2st_cta.cc`, `tridiag_solver.cc` |
| No floating-point atomics on threadgroup memory | One/Inf norms give each sum to one work-item | `src/util/lange_norm.cc` |
| No static local memory | `wg_reduce_floating` uses AdaptiveCpp's reduce on Metal | `group-collectives.hh` |
| No vector types in the emitter | `Vec4`, `tiny_r4` are structs, `Raw16` an `unsigned __int128` under `BATCHLAS_DEVICE_NO_VECTOR_TYPES` | `include/batchlas/device/level3/packet.hh`, `tiny_device.hh`, `register_64x64_k16_wide.hh` |
| Float subnormals flush to zero; `info::device` claims denorms | tests needing a subnormal probe the device | `TrsmNativeSgLeft.NonFiniteReciprocalFallsBackToDivision` |
| `logb(0)`, `logb(inf)` are finite | Annex G division special values may be wrong; untested | `annexg::div` |
| arm64 hosts reject the `"l"` asm constraint | PTX L2-prefetch asm only on x86 hosts | `register_128x128.hh` |

`on_metal()` is JIT-time reflection (the backend spelled as 4: acpp 25.10 has no `metal`
enumerator); `group-collectives.hh` keeps a private copy because an installed header cannot include `src/`.

### Metal: device name, build shape and failure ledger {#sycl-impl-metal-failure-ledger}

- `select::apple_device_key` keys "Apple M5 Max" as `apple_m5_max` (family `apple`, `select_tests`).
- ld64 rejects the components' cyclic undefined symbols, so macOS requires
  `BATCHLAS_MONOLITHIC_LIBRARY=ON`. LAPACKE and CBLAS come from Homebrew's `libopenblas.dylib`
  (`BATCHLAS_OPENBLAS_ROOT`, frameworks off so vecLib headers never pair with it). A configure check
  enables the `cmake/compat/float-h` shim when the macOS 27 SDK leaves `FLT_MAX` undefined.
- Native suites have `Backend::SYCL` arms (float, complex<float>); double runs as NETLIB on the host.
  `tests/known-failures-acpp-metal.txt` (libc++ `std::__1::` spellings) holds hemm/herk/her2k
  complex<float> (vendor-only, `NoRouteError`), Upper `posv` \f$n = 33\f$ complex<float>
  ([Defect 19](known-defects.md#defect-19-upper-potrf-beyond-the-cta-ceiling-has-no-vendor-free-route))
  and lanczos ([Defect 3](known-defects.md#defect-3-lanczos-issues-a-two-column-multiply-and-consumes-one-column)).

## Open items {#sycl-impl-open-items}

| Item | Configuration | What would settle it |
| --- | --- | --- |
| Upstream opt-in above 48 KiB (A2) not requested | Linux acpp | an AdaptiveCpp issue or patch |
| Three cells (geqrf, potrf `blocked`, syev; float \f$n \ge 512\f$) gain over 10% per item at twice the batch | Linux acpp | re-measure at a larger batch |
| Vendor-free acpp tree not measured | Linux acpp | a `-DBATCHLAS_ENABLE_VENDOR_BLAS=OFF` A/B |
| cp.async gemm pipeline absent (A12), cost unknown | Linux acpp | A/B of the affected tiles |
| `getrf_panel_reg<cdouble, 32>` stack array, cause not investigated | Linux acpp | PTX/IR inspection |
| No Apple tuning tables; the CMake local-memory row and safe sub-group count are hypotheses | Metal | tables tuned on the M5 Max |
| Patches not upstream; each AdaptiveCpp bump must re-apply them and re-run the suites | Metal | upstream submission |
| Annex G special values under Metal `logb` untested | Metal | a special-value test |
