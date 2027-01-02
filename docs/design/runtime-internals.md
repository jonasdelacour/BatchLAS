# Runtime internals {#design_runtime_internals}

> **Status:** current · checked 2026-10-29

The private runtime under `src/` that every entry point runs through.

## Symbol visibility for private headers {#runtime-internals-symbol-visibility-for-private-headers}

`BATCHLAS_HIDDEN_VISIBILITY` (monolithic builds only; default ON, OFF when the tree builds tests)
builds the object libraries with `-fvisibility=hidden`; `BATCHLAS_API` restores default visibility
on public declarations (@ref design_symbol_visibility).

- **`BATCHLAS_INTERNAL_API`** (`src/util/internal-api.hh`, never installed) exports entities the
  tests reach through private `<src/...>` headers without promising them to consumers.
- **Process-wide state in private headers** (`g_enabled` in `src/util/kernel-trace.hh`,
  `QueueImpl::device_arrays`) must be `BATCHLAS_INTERNAL_API`: a hidden library copy does not fold
  with a test TU's copy, so the process silently gets two.
- **`BATCHLAS_QUEUE_EXPORTED_INLINE`** (`src/queue.hh`) is `[[gnu::used]] inline` (plain `inline` in
  the device pass), so out-of-line `Queue`/`Event` members are emitted even when nothing in the tree
  calls them.
- **`template struct BATCHLAS_API UnifiedVector<std::byte>;`**: an instantiation takes the minimum visibility of its arguments, and libstdc++
  gives `std::byte` none. Without the attribute a consumer fails to link.
- **Include spelling.** Private headers are `<src/...>`. Never add `-I${PROJECT_SOURCE_DIR}/src`, and never spell `<src/...>` in a public header.

## Namespace placement of out-of-line definitions {#runtime-internals-namespace-placement-of-out-of-line-definitions}

`src/util/queue-impl.cc`, `src/util/sycl-util-impl.cc` and `src/queue.hh` stay in `namespace
batchlas` to the end of the file; the global shim in `<batchlas/util/sycl-device-queue.hh>` only
introduces the names. At global scope an out-of-line `QueueImpl` defines an unrelated type, and the `UnifiedVector`/`Span` `operator<<` leaves
consumers with an undefined reference while the library build passes. Two things stay global on purpose: the kernel-name tags at the top
of `queue-impl.cc` (moving them renames every kernel) and `batchlas_throw_queue_wrong_thread`.

## Explicit instantiation macros {#runtime-internals-explicit-instantiation-macros}

`src/util/template-instantiations.hh`: `BATCHLAS_INSTANTIATE(SIG, FN, ...)` expands to
`template SIG FN<...>;`, where `SIG` is a function type from the `sig` namespace beside each
declaration in `include/batchlas/blas/functions/`. Each entry point is an overload set, so `decltype(FN<...>)` is ill-formed; function types
carry no default arguments, so spell out every parameter. `BATCHLAS_FOR_EACH_*` are the loops over types and enabled backends.

**No `BATCHLAS_API` inside the macro.** g++ 13 rejects an attribute on an explicit instantiation, and the instantiation inherits the
visibility of the annotated primary declaration.

## Vendor TUs instantiate only vendor symbols {#runtime-internals-vendor-tus-instantiate-only-vendor-symbols}

The vendor TUs in `src/backends/` instantiate only `backend::*_vendor` symbols. Public entry points
and their `*_buffer_size()` are instantiated in `src/ops/<op>/<op>.cc`, compiled in every build. A public-op row in a vendor TU would be a
duplicate symbol, and a vendor-free build would lose the op.

- `sig::trsm_vendor` puts `alpha` last, as cuBLAS does; public `trsm` takes it third.
- `rocsolver.cc` defines a `gesvd_vendor` stub that throws `batchlas::unsupported`. Netlib `gesvd_vendor` keeps a synchronous `ctx.wait()`: LAPACKE
  needs `A` on the host.
- `rocblas.cc` has no `symm`, `hemm`, `herk` or `her2k`.
- **`for_each_batch_item`** (`src/backends/batch_launch.hh`) loops the unbatched cuBLAS/rocBLAS level-3 calls.

## Per-queue workspace arena {#runtime-internals-the-per-queue-workspace-arena}

`WorkspaceArena` (`src/queue.hh`) backs `Queue::workspace()` and `WorkspaceLease`; lease design:
@ref design_workspace.

- **Append-only blocks.** Blocks never move under a live lease. A borrow that does not fit opens a
  USM-shared block of \f$\max(\text{request},\, 2 \times \text{last block},\, 64\ \text{KiB})\f$;
  released bytes are rewound, not freed.
- **Release order.** Only the innermost outstanding loan moves the cursor; an out-of-order return is marked and reclaimed when the loans
  above it return.
- **Drain on out-of-order queues.** A release that reclaims waits on the queue. Work on a derived in-order queue (`Queue(base, true)`) is not
  covered: `select::on_in_order_queue` drivers make `base` wait on its last event on return.
- **Freeing.** `trim()` refuses while a lease is outstanding; `trim()` and `~QueueImpl` drain before freeing.
- **`Queue::operator=(Queue&&)`** destroys the destination's `QueueImpl` without `~Queue`, so per-queue state belongs in `QueueImpl`.

## Queue thread ownership and the last-event holder {#runtime-internals-queue-thread-ownership-and-the-last-event-holder}

A `Queue` is single-threaded by contract. `QueueThreadOwner` (`src/queue.hh`) records the building
thread and checks it in `acquire()` and `trim()` (not `release()`, which is `noexcept`), throwing
`batchlas::api_misuse`. It is not a mutex. `Queue::attach_to_current_thread()` moves ownership and throws while a lease is outstanding.
`LastEvent` is a guarded holder for the last submitted event: two threads on one unsynchronised `std::optional<sycl::event>` abort.

## Settings loader {#runtime-internals-the-settings-loader}

`src/util/settings.cc` is the one place BatchLAS calls `std::getenv` for its own knobs (exceptions:
@ref design_environment).

- **Same parser as the call site.** A bespoke parser stays at its site; the field is an `EnvValue`.
- **Synthesised route variables** `"BATCHLAS_" + upper(op) + "_ROUTE"` for each op in `RoutingSettings::ops`: an op absent from that list silently
  has no environment pin.
- **`configure()` closes at the first Queue**: `*_buffer_size()` reads routing, so a later change would let two calls disagree on scratch size.
- **Unsafe gate.** Warns once per variable per process and refuses only the unsafe direction. `-DBATCHLAS_ALLOW_UNSAFE_ENV=ON` compiles the gate
  out.
- **Reload** applies only exported variables on top of the last `configure()`; an exported variable beats `configure()`.

## Per-item info span contract {#runtime-internals-the-per-item-info-span-contract}

`src/kernels/common/info_span.hh` implements the per-item status span. Caller conventions are in
[API conventions](api-conventions.md#api-conventions-per-item-info-spans) and, for the vendor-backed
ops, @ref design_vendor_independence.

- One `int32` per item in the caller's USM, written in place, no workspace. Empty means "not
  requested" (`info_ptr()` is `nullptr`, helpers are no-ops). `0` is converged; `> 0` counts failed
  off-diagonals, or is `1` where a tier tracks only "did not converge".
- **It is an accumulator.** Producers only raise (`info_report`, `fetch_max`); the entry point the
  caller invoked clears once (`info_clear`). Two clears with a producer between them lose a failure,
  so `stedc` calls its leaves through `steqr_dispatch` (raises, does not clear) and folds per-leaf
  status in with `info_item()` (leaf \f$j\f$ belongs to item \f$\lfloor j / 2^L \rfloor\f$).
- **Single-writer stores** (`info_store`, `info_from_flags`) are for tiers that alone write each item.
- **Vendor status arrays.** `detail::info_target` uses the caller's span or pool scratch.

## Matrix layout checks {#runtime-internals-matrix-layout-checks}

`src/matrix.cc` throws `batchlas::invalid_argument` on bad layout metadata (@ref design_matrix_model).

- **`Matrix`**: `ld >= rows`, `stride >= ld*cols`. **`MatrixView(data, rows, cols, ld, stride, batch)`** checks `ld >= rows` only; its argument order
  differs from `Matrix(rows, cols, batch, ld, stride)`. Shape-only stand-ins like `(nullptr, 0, 0, 1, 1, batch)` size workspaces.
- **Row-major pitch is a parameter**, never inferred from `ld`. The default (pitch `cols`) is accepted
  only when packed is the only layout the item can hold.
- **`triangularize(Uplo::Upper)` keeps the upper triangle** (extracting `R` from `geqrf`).
- **Dense to CSR** zeroes the whole offsets array, so `row_offsets()[b*(rows+1)]` is defined; `max_nnz`
  is the batch maximum.

## Host BLAS dgemm health check {#runtime-internals-the-host-blas-dgemm-health-check}

OpenBLAS 0.3.20's Cooperlake `dgemm` is wrong by \f$O(1)\f$ to \f$O(100)\f$ on recent Intel parts (Known Pitfalls in @ref dev_agent_guide).
`src/backends/host_blas_health.hh` probes it on first double use. It never calls `setenv()`: OpenBLAS reads the variable in a library
constructor. `BATCHLAS_BLAS_HEALTH=off|warn|error` (default `warn`).

## Host batches on every core {#runtime-internals-host-batches}

`for_each_host_item` (`src/backends/host_batch.hh`) runs the LAPACKE and CBLAS calls of the `NETLIB`
backend, one per matrix. Each thread takes whole matrices with one BLAS thread each.

- **How many threads**: as many as the BLAS would use, so `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `openblas_set_num_threads` hold here too, and
  1 brings the plain loop back.
- **Long items** are shared at once. **Short items** start in a plain loop for 30 us, which shows what the rest will take; under 300 us no
  thread is started.
- **When sharing loses** (OpenBLAS takes one lock of the whole process in every `potrf` and `getrf`), the threads stop and that kind of call
  is left alone for a while. Nothing is stored between runs.

Threads are started for each call: a pool would not survive `fork()` in Python. A second caller at the same time gets the plain loop.

## Build-time structure of the library {#runtime-internals-build-time-structure}

`src/CMakeLists.txt` cuts the library into OBJECT libraries: `batchlas_core_obj`,
`batchlas_selection_obj` (selection, every `src/ops/<op>/<op>.cc` but the level-3 seven, the tuned
tables), `batchlas_extensions_*_obj` (native drivers, grouped by device-link cluster in
`src/ops/CMakeLists.txt`), `batchlas_sycl_obj` (native BLAS kernels), the vendor
`batchlas_backends*_obj`, `batchlas_util_obj` and `batchlas_extra_obj`.

- **Selection is compiled unconditionally**; vendor calls are `if constexpr`-gated, so
  `-DBATCHLAS_ENABLE_VENDOR_BLAS=OFF` is a complete library. The CUDA vendor TUs are all-or-nothing
  (`BATCHLAS_HAS_CUDA_VENDOR_TUS`) because an empty OBJECT library is a CMake error.
- **`BATCHLAS_NO_CPU_OBJECT_LIBS`** (cta, posv, gesv, level3) build GPU-only; nothing warns if a
  source moves out of them and silently gains a CPU image.
- **A source sits with the sources whose device symbols it calls** (the `.so` is the device-link
  unit): split `potrf_blocked.cc`/`potrf_cta.cc` fail with `ptxas fatal: Unresolved extern function`
  once a shared helper is `SYCL_EXTERNAL`.
- **Tiny-kernel TUs** build with `-mllvm -pragma-unroll-threshold=262144` under DPC++, else
  `#pragma unroll` is silently declined; AdaptiveCpp uses `BATCHLAS_UNROLL_FULL`.
- **Split by default, monolithic for release** (`BATCHLAS_MONOLITHIC_LIBRARY`, required on macOS). The
  merged device link took 575 s of an 11 m 38 s `-j16` build on the RTX 4090 box. Hidden visibility
  is monolithic-only: split, inline process-wide state would get one copy per `.so`.
