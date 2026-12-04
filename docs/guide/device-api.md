# In-kernel BLAS and LAPACK: the device API {#guide_device_api}

> **Status:** current · checked 2026-12-03 against `include/batchlas/device/` for 1.0.0

`batchlas::device` is BLAS levels 1 to 3, the LAPACK routines BatchLAS ships and sparse products,
callable from inside your own SYCL kernel on one matrix per executor (a work-item, a sub-group or
part of one, or a work-group). This guide covers the launch frame and its short spelling, the
conventions every routine follows, executors, tiers, workspace, info values and their diagnostics,
the scalar types, what the device must provide, and per family what exists, with the compiled
examples. The members are in @ref api_device; every
signature, by group and header, with its brief, is on @ref design_device_la_api. The design
rationale is @ref design_device_la.

## What the device API is {#device-guide-what-it-is}

- **Your kernel, our routines.** You write the `parallel_for`; a device routine is a function you
  call inside it. BatchLAS's own host routes launch the same bodies, so `device::potrf` computes
  what the host `potrf` computes.
- **One matrix per executor.** An *executor* is the set of work-items that cooperates on one
  matrix. Every work-item of it calls the routine with the same arguments.
- **Everything that shapes code is a type.** The executor, the operand layout, the algorithm, the
  LAPACK modes (`Uplo`, `Side`, `Transpose`, ...) and the *tier* (where the matrix lives:
  registers, local memory or global memory) are template parameters, so a kernel compiles only the
  path it takes.
- **The caller owns the barriers.** A BLAS-level routine adds no barrier unless its signature
  names one; LAPACK-level routines are collective and make their results visible on return.
- **Routines return, never throw, on the device.** LAPACK-level routines return LAPACK's `info`.
  Host helpers (`with_tier`) throw `batchlas::` exceptions.

## Building a kernel {#device-guide-building-a-kernel}

The device API is header-only. Point the compiler at `include/` of a checkout or an install and
pass your usual SYCL flags; nothing is configured or linked but the SYCL runtime. The commands, the
`<batchlas/config.hh>` override macros and the AdaptiveCpp complex-arithmetic include are in
[The device API without building BatchLAS](../cpp-api.md#the-device-api-without-building-batchlas).
The interop overloads (`device::mat(KernelMatrixView)`, `device::item(view, b)`) take host views,
and building those views (`Matrix`, `Queue`) needs the built library.

### Which header to include {#device-guide-which-header-to-include}

- `<batchlas/device.hh>`: the core. Launch, tiers and workspace; executors; operands, views and
  interop; scalars and arithmetic; level 1, level 2, the register-tier level 3 and the LAPACK
  auxiliaries.
- `<batchlas/device/lapack.hh>`: the core and every LAPACK routine. One routine alone:
  `<batchlas/device/lapack/<routine>.hh>`, e.g. `<batchlas/device/lapack/potrf.hh>`.
- `<batchlas/device/level3/group.hh>`: the in-group level 3 (gemm and friends, one matrix per
  work-group, any m, n, k). `device.hh` does not include it; `lapack.hh` does, through the LAPACK
  headers built on it.
- `<batchlas/device/sparse.hh>`: CSR operands, `spmm` and ILU(k). Neither umbrella includes it;
  `<batchlas/device/sparse_run.hh>` adds `launch<Routine, Tier, T>::run` for them.
- The [short spelling](#device-guide-short-spelling): `<batchlas/device/frame_lapack.hh>` is
  `for_each_matrix`, `Frame` and the rest of `<batchlas/device/frame.hh>` with every LAPACK
  routine (it includes `lapack.hh`); `<batchlas/device/frame_sparse.hh>` is the same for the
  sparse routines (it includes `sparse_run.hh`). `frame.hh` alone includes no routine.
- Batch operands: `<batchlas/device/batch.hh>` (`BatchMat`, `BatchVec`),
  `<batchlas/device/usm_batch.hh>` (their USM owners; includes `batch.hh`) and
  `<batchlas/device/sparse_batch.hh>` (`BatchCsr`; includes `sparse.hh`).
- `<batchlas/device/diagnose.hh>`: host-side [diagnostics](#device-guide-diagnostics) of tiers
  and `info`. `<batchlas/device/level3/launch.hh>`: `l3::launch`, the in-group level 3 as a launch
  type (includes `level3/group.hh`).
- Neither umbrella includes any header of the three items above.
- `<batchlas/device/detail/...>` and `batchlas::device::detail` are private.

### Macros a kernel uses {#device-guide-macros}

| Macro | Where | Use |
| --- | --- | --- |
| `BATCHLAS_REQD_SG_SIZE(n)` | after the kernel lambda's parameter list | the sub-group size the tier is compiled for, `Potrf::sg_size`. DPC++: `[[sycl::reqd_sub_group_size(n)]]`; AdaptiveCpp: empty, kernels run at the native sub-group size |
| `BATCHLAS_DEVICE_INLINE`, `BATCHLAS_DEVICE_HELPER` | on your own device functions, optional | always-inline and plain `inline`; every public routine carries one of them |
| `BATCHLAS_DEVICE_BODY` | on a lambda passed to a loop routine (`for_each_owned` and friends) | always-inline |
| `BATCHLAS_LAUNCH_BOUNDS(max, min)` | on a kernel, optional | DPC++ NVPTX device code: `intel::max_work_group_size` and `intel::min_work_groups_per_cu`; empty elsewhere |

Call routines from the kernel lambda or from a named function, never first through a functor's
`operator()` or a local lambda: DPC++'s kernel front end mishandles a kernel body entered that way.

## Quick start: the launch frame {#device-guide-quick-start}

Every routine with a tier is launched this way; only the call inside the kernel changes. This is
the kernel of `examples/device/potrf_any_n.cc`, which ctest builds and runs (the whole program is
under [Worked examples](#device-guide-worked-examples)):

\snippet{trimleft} device/potrf_any_n.cc device-guide-frame

On the host, `with_tier` picks one tier for this `n` and device and calls the lambda with it. Each
tier is its own kernel. `launch<Routine, Tier, T>` (`launch.hh`) then gives that tier's launch,
here `Potrf`:

| Member of `launch<Routine, Tier, T>` | Meaning |
| --- | --- |
| `executor`, `exec(it)` | `tier_info<Routine, Tier, T>::executor`, built as `executor{it}` |
| `wg_size`, `sg_size` | the work-group and sub-group size the tier is compiled for |
| `per_group`, `team(it)` | matrices per work-group (`32 / N` for a packed tier, else 1); this item's executor in its work-group |
| `nd_range(batch)` | `ceil(batch / per_group)` work-groups of `wg_size` items |
| `slot(it, batch)` | `MatrixSlot{b, live}`: this executor's matrix index and whether it is a real matrix |
| `buffer_size(extents...)` | one matrix's `WorkspaceSize`; the same value as `device::buffer_size<Routine, Tier, T>(extents...)` |
| `workspace(it, slm, gws, sz)` | this matrix's `Workspace`: its `local_bytes` slice of `slm` and `global_slice(gws, sz, b)` |
| `local_workspace<Potrf>(h, sz)` (host) | the work-group's `LocalWorkspace`: `per_group` slices, 16-byte aligned, one slab when the tier needs none |
| `run(args...)` | the routine in this tier, with the tag's modes: `Potrf::run(ex, A, ws, s.live)` is `potrf<Uplo::Lower, Tier>(ex, A, ws, s.live)` |

The launch type describes the whole call, as a cuSOLVERDx descriptor does: the frame names the
routine and its modes once, in `PotrfRoutine`, and every member, the call included, comes from
`Potrf`. The examples name the routine tag `<Op>Routine` and its launch `<Op>`; a kernel that
chains routines declares one launch per routine on the same tier (`Getrf` and `Getrs` in
[getrs](#device-guide-family-lu)). `run` forwards to the routine's free function through
`routine_call<Routine>`, so the two spellings compile to the same kernel. The LAPACK routines'
`routine_call`s are in `<batchlas/device/lapack_run.hh>`, which `<batchlas/device/lapack.hh>`
includes; the sparse routines' are in `<batchlas/device/sparse_run.hh>`.

The routine tag names the routine and its modes: `device::routine::<op><modes...>`, e.g.
`routine::potrf<Uplo::Lower>`, `routine::ormqr<Side::Left, Transpose::ConjTrans>`,
`routine::syev<JobType::EigenVectors, Uplo::Lower>`. The in-group level 3 has no routine tag; its
launch type is `l3::launch<Cfg>` ([Level 3](#device-guide-family-blas3)).

## The short spelling {#device-guide-short-spelling}

`device::for_each_matrix` (`<batchlas/device/frame_lapack.hh>`) is the whole launch frame as one
host call: it picks the tier for `n`, owns the workspace, launches the kernel and waits for it.
Your lambda is the kernel body, called on every work-item with its frame `k`; it captures by value,
`[=]`, never `[&]` ([rules](#device-guide-short-spelling-rules)). This is
`examples/device/easy_potrf.cc`, the quick start's Cholesky (the whole program is under
[Worked examples](#device-guide-example-easy-potrf)):

\snippet{trimleft} device/easy_potrf.cc easy-potrf

`a` is the view of a `UsmBatchMat` ([Batch operands and USM owners](#device-guide-batch-operands)),
so `a[k.b]` is this executor's matrix. `k.run(...)` calls the routine with `k.ex` in front and
`k.ws` and `k.live` behind; `k.store_info` stores the `info` from a live slot's leader. `ran` is a
`TierRun`: the chosen tier's full name `tier` (its `tier_name`, e.g. `"Blocked<32>"`), its `kind`
and `bound`, its `wg_size`, `sg_size` and `per_group`, one matrix's `workspace`, and the kernel's
`event`.

This short form sizes the workspace at `n` alone, so it compiles only for a routine whose
`buffer_size` takes `n` alone. Every other routine, and every kernel that runs several routines,
names each routine with every extent its workspace is sized at, `sized<Routine>(extents...)`, and
names it again in each call (`examples/device/easy_getrs.cc`):

\snippet{trimleft} device/easy_getrs.cc easy-getrs

Only the tiers every routine lists in its `tiers_t` are tried, in the order they all list them,
so the choice does not depend on the order of the `sized<>` arguments. The first of them on which
every routine runs with one executor and launch geometry, that admits `n` for each, and on which
their shared workspace fits, runs. Routines that list no tier in common, or list their common tiers
in different orders, are a compile error; for the second, pass the order to try as
`for_each_matrix<T, tier::list<...>>`. The routines share one workspace of the larger size (`max_size`), since each carves its slices from
offset 0.

### What replaces what {#device-guide-short-spelling-map}

| Hand-written frame ([quick start](#device-guide-quick-start)) | Short spelling (`frame.hh` unless noted) |
| --- | --- |
| `with_tier<R, T>(device, n, [&]<class Tier>(Tier) { ... })` | `for_each_matrix<R, T, List>(q, batch, n, body)`: with_tier's choice over `List` (default `tiers_t<R, T>`) on `q`'s device; returns the `TierRun` |
| `using Potrf = launch<R, Tier, T>`, one per routine | `launch_set<Tier, T, R...>`: one launch for every routine of the kernel (`for_each_matrix` builds it) |
| `Potrf::buffer_size(n)`, the larger of several | `sized<R>(extents...)` per routine; `launch_set<...>::buffer_size(...)`; `max_size(sizes...)` (`frame.hh`) |
| `sycl::malloc_device` of `global_bytes * batch`, then `sycl::free` | `GlobalWorkspace`: `reserve(q, sz, batch)` grows it, its destructor frees it; `get()` is the pointer |
| `local_workspace<Potrf>(h, sz)` | the same, or the member `Potrf::local_workspace(h, sz)` (`launch.hh`) |
| `exec(it)`, `slot(it, batch)`, `workspace(it, slm, gws, sz)` | `const auto k = frame<L>(it, batch, slm, gws, sz)`: `k.ex`, `k.b`, `k.live`, `k.ws`, `k.it` |
| `Potrf::run(ex, A, ws, s.live)` | `k.run(A)`; with several routines `k.run(R{}, A, ...)` |
| `if (s.live && ex.leader()) info_out[s.b] = info` | `k.store_info(info_out, info)`, or `store_info(ex, s, info_out, info)` (`launch.hh`) |
| `device::mat(a + s.b * stride, n, n, ld)` | `a[k.b]` on a `BatchMat` (`batch.hh`) |
| `q.submit(...).wait_and_throw()` | done inside `for_each_matrix`; `for_each_matrix(q, ws, ...)` with a `GlobalWorkspace` returns without waiting |
| reading `info_out` back and testing it | `check_info<R>(infos)` (`diagnose.hh`) |

### Rules of the short spelling {#device-guide-short-spelling-rules}

- **Headers.** `frame.hh` holds `for_each_matrix`, `Frame`, `frame`, `launch_set`, `sized`,
  `options`, `GlobalWorkspace` and `TierRun`, and includes no routine. `k.run` needs the routine's
  `frame_probe`: include `<batchlas/device/frame_lapack.hh>` for a LAPACK routine and
  `<batchlas/device/frame_sparse.hh>` for `spmm` and ILU(k). Without it, `k.run` stops at the
  static_assert that begins `Frame::run: no frame_probe for this routine tag; include ...` and
  names the two headers.
- **Size with every extent.** `sized<Routine>(extents...)` takes every extent the routine's
  `buffer_size` takes, no fewer and no more: `sized<routine::geqrf>(m, n)`,
  `sized<routine::sytrs<Uplo::Lower>>(n, nrhs)`, `sized<routine::gesvd<JU, JVT>>(m, n)`. Any other
  count is a compile error naming the routine and the counts: a workspace sized from `n` alone
  under-allocates silently for a rectangular gesvd. The routines that need more than `n` are
  gebrd, geqrf, orgqr, ormqr, gesvd, sytrs, sysv, stein, sy2sb, sb2st and ritz_values. getrs and
  gesv may take `n` alone, since their `nrhs` does not enter the workspace. The short form
  `for_each_matrix<Routine, T>(q, batch, n, body)` compiles only for the routines sized by `n`
  alone; for the others its static_assert points to the `sized<>` form.
- **What `k.run` adds.** Pass the operands in the routine's order (C3) without `ex`, `ws` and
  `live`. At compile time `k.run` makes the first call the routine takes of
  `(ex, ops..., ws, live)`, `(ex, ops..., ws, default options, live)` and `(ex, ops..., ws)`. A
  last argument `device::options(o)` puts `o` after `ws`: `(ex, ops..., ws, o, live)`, else
  `(ex, ops..., ws, o)`. Options a routine takes before `ws` (`iluk_factorize`) are an ordinary
  operand. When the kernel runs several routines the routine tag comes first:
  `k.run(routine::getrf{}, A, P)`. `k.run` returns the routine's `info`. Operands of the wrong
  kind (matrix, vector, scalar) or in the wrong order are refused before the routine is
  instantiated, by a static_assert that begins `Frame::run: operands missing or out of order?`.
- **Dead slots still call.** `for_each_matrix` runs the body on every work-item, dead slots
  included, and `k.run` passes `k.live`, so a dead slot reaches every collective and touches
  nothing (C9). Never write `if (k.live) k.run(...)`: an item that skips a routine deadlocks its
  barriers and shuffles ([Executors](#device-guide-executors)). On a packed tier
  (`per_group > 1`) a call that cannot pass `live` does not compile: the static_assert says the
  call must pass live. Write per-matrix results only through `k.store_info`, which writes only on
  a live slot, or under `if (k.live)`.
- **Branches around `k.run`.** `Frame<L>::packed` is true on a packed tier, whose last
  work-group holds the dead slots. Its executors share their work-group's collectives, so there
  never branch on `k.live` or on a per-matrix value such as an `info` around `k.run`. On a tier with
  `packed == false` (one matrix per work-group) a branch on a value uniform over the executor is
  safe. `easy_sytrs.cc` skips `sytrs` when `sytrf` fails and pins that with
  `static_assert(!std::remove_cvref_t<decltype(k)>::packed)`; neither routine takes `live`, so
  the frame runs them only on unpacked tiers.
- **Square batches: `batch_square_mat`.** Its `a[b]` is `device::mat(p, n, n, ld)`, one extent
  for rows and columns as the hand-written spelling has, so a routine's `rows() == cols()` check
  folds away at compile time. `batch_mat(p, n, n, ld)` carries two run-time extents, and the check
  stays. A `UsmBatchMat` owner made by `UsmBatchMat<T>::square(...)` has the square view.
- **Right-hand sides: `a.rhs(x, k.b)`.** For the right-hand side of a square system write
  `a.rhs(x, k.b)` (or `a.rhs(x, slot)`): X's item with A's row count, the hand-written
  `mat(x + b * sb, n, nrhs, ldb)`, so the solve's `B.rows() == A.rows()` check folds away too.
  `x[k.b]` still works but hands the routine B's row count as a separate run-time value, so that
  check stays and costs getrs a few instructions on DPC++/CUDA. easy_getrs and easy_sytrs use
  `rhs`.
- **`[=]`, never `[&]`.** The body is copied to the device: capture by value and take the frame
  as `const auto& k`. A `[&]` body compiles, because a captured reference cannot be detected at
  compile time, and then fails at run time: its references point at host locals. Capture views and
  pointers (`view()` and `data()` of a `UsmBatchMat` or `UsmBatchVec`), never an owner or a
  container; a body that is not device-copyable (`sycl::is_device_copyable_v`) is refused by a
  static_assert.
- **Blocking by default.** `for_each_matrix(q, batch, n, ...)` allocates the global workspace,
  launches, waits with `wait_and_throw` (a kernel's error is rethrown there) and frees the
  workspace. `for_each_matrix(q, ws, batch, n, ...)` with a caller-owned `GlobalWorkspace` reuses
  `ws` and returns without waiting ([the middle layer](#device-guide-middle-layer)).
- **Errors.** When no tier admits `n`, `for_each_matrix` throws `batchlas::invalid_argument`
  naming every routine (`"<names>: no device tier admits n=<n> on this device; ..."`). A `double`
  or `complex<double>` scalar on a device without fp64 throws `batchlas::unsupported` naming fp64.
  Both messages point to `explain_tier` ([Diagnostics](#device-guide-diagnostics)), which lists
  each tier's reason.

### The middle layer: frame, launch_set and GlobalWorkspace {#device-guide-middle-layer}

The blocking `for_each_matrix` allocates and frees its global workspace on every call. A
`GlobalWorkspace` you own is allocated once:

- `GlobalWorkspace ws;` owns nothing. `ws.reserve(q, sz, batch)` makes it hold at least
  `sz.global_bytes * batch` bytes: it grows (after waiting for its last launch) only when a shape
  needs more, and never shrinks. `GlobalWorkspace(q, sz, batch)` does both in one step. It is
  movable, not copyable.
- It tracks the last launch recorded on it. In a command group `ws.depend(h)` orders the kernel
  after that launch; `ws.record(e)` records the kernel's event; `ws.wait()` waits for it.
  `reserve` and the destructor wait for it before freeing.
- `for_each_matrix(q, ws, batch, n, body)` and `for_each_matrix<T>(q, ws, batch, n, sized<R>(...)..., body)`
  reserve, depend and record for you and return without waiting; `TierRun::event` is the kernel.
  Keep every operand alive until that event completes. A kernel's error reaches the queue's
  asynchronous handler, or `ran.event.wait_and_throw()`.

Write the submit yourself, with the same per-item frame, when the command group needs state of its
own (a `local_accessor` beside the routine's, say) or you fix the tier and the launch yourself. `frame<L>(it, batch, slm, gws, sz)` builds the `Frame`
from the launch `L` (a `launch` or a `launch_set`), `L::local_workspace(h, sz)` allocates the
local slices, and the `GlobalWorkspace` holds the global ones. This is geqrf, a copy into `Q`, then
orgqr in one kernel, one workspace serving four shapes in a row
(`examples/device/easy_frame_reuse.cc`, the whole program under
[Worked examples](#device-guide-example-easy-frame-reuse)):

\snippet{trimleft} device/easy_frame_reuse.cc device-guide-middle-layer

`launch_set<Tier, T, Routines...>` refuses, at compile time, routines that run on different
executors, work-group or sub-group sizes or `per_group` on that tier; `Tier` may be a `tier::upto`,
which the first routine resolves. `buffer_size(sized<R>(...)...)` must name every routine of the
set, each with its full extent list.

### Batch operands and USM owners {#device-guide-batch-operands}

A batch descriptor is a pointer, the item extents and the distance between items; `A[b]` (or
`A[s]` with a `MatrixSlot`) is item b as the operand `device::mat` or `device::vec` builds, with
the hand-written spelling's address sum: `b * stride` in 64 bits for matrices and strided vectors,
an `int` product for contiguous vectors, as in `vec(ipiv + s.b * n, n)`. Descriptors are trivially
copyable: capture them by value. A dead slot's `A[b]` points past the batch and is never read
through.

| Descriptor | Made by | `A[b]` |
| --- | --- | --- |
| `BatchMat<T>` (`batch.hh`) | `batch_mat(p, m, n, ld[, stride])` | `device::mat(p + b * stride, m, n, ld)` |
| `BatchMat<T, true>` | `batch_square_mat(p, n, ld[, stride])`, or `square()` of an m == n batch | `device::mat(p + b * stride, n, n, ld)` |
| right-hand side of a `BatchMat` `a` | `a.rhs(x, b)` with `x` a `BatchMat` of the same row count | `device::mat(x.p + b * x.stride, rows of a, x.n, x.ld)` |
| `BatchVec<T>` (pointer, `n` and an `int` stride; no `inc`) | `batch_vec(p, n[, stride])` | `device::vec(p + b * stride, n)`, `b * stride` an `int` |
| `BatchVec<T, Dyn>` (64-bit stride) | `batch_vec(p, n, stride, inc)` | `device::vec(p + b * stride, n, inc)` |
| `BatchCsr<T>` (`sparse_batch.hh`) | `batch_csr(val, col, ro, nz_stride, ro_stride, m, n)` | the `CsrItem<T>` of item b, as `spmm` and ILU(k) take it |

- The default stride is `ld * n` for a matrix and `n` for a vector. The third argument of
  `batch_vec` is the distance between items, an `int`, not `device::vec`'s `inc`. A contiguous
  `BatchVec` forms `b * stride` as an `int`, so `batch * stride` must fit an `int`; matrix strides
  stay 64-bit.
- `elements(batch)` is the size of the allocation and `index(i, j, b)` (`index(i, b)` for a
  vector) the position of an element in it. A `T` batch converts to its `const T` batch.
- `UsmBatchMat<T>(q, batch, m, n[, ld])`, `UsmBatchMat<T>::square(q, batch, n[, ld])` and
  `UsmBatchVec<T>(q, batch, n)` (`usm_batch.hh`) own a batch in device USM: they allocate
  (uninitialised) memory packed at the default stride, `upload` from a pointer or a span of exactly
  `size()` elements, `download()` into a `std::vector`, and free it in the destructor. `upload`,
  `download` and the destructor first wait for all work on the owner's queue (`queue::wait()`), so
  they order after every kernel that uses the batch, on an out-of-order queue too; then they wait
  for their copy. An m x n owner with m == n still has a general view: square routines want
  `UsmBatchMat<T>::square`. They are movable, not copyable; `view()` is the descriptor and `data()` the
  pointer a kernel captures. A bad extent or `ld`, a `UsmBatchVec` with `batch * n` above
  `INT_MAX` (its view's offsets are `int` products), or an upload of the wrong size, throws
  `batchlas::invalid_argument`; a failed allocation, `batchlas::device_error`.
- All three headers are header-only, like the rest of the device API.

### The cost of the short spelling {#device-guide-short-spelling-cost}

`frame()` returns the values `exec`, `slot` and `workspace` return, `k.run` calls through the same
`routine_call` as `launch::run`, and `BatchMat::operator[]` builds the `device::mat` of the
hand-written spelling; everything inside the kernel is inline and resolved at compile time.
`tests/device_easy_frame_tests.cc` compares every spelling bit for bit with the hand-written frame
on the same input. In `float`, `complex<float>`, `double` and `complex<double>` (the last two where
the device has fp64) it runs potrf on `Reg<16>` (with a dead slot), `Cta<64>` and `Blocked<32>`
(`Blocked<16>` for `complex<double>`), getrf and getrs through `launch_set`, and geqrf and orgqr.
It also runs syev on the packed `Cta<8>` with default and given options, sytrf and sytrs, and
gesvd at 40 x 33 and 33 x 40 through `sized<>`, and checks that a caller-owned `GlobalWorkspace`,
grown and reused, gives the blocking form's results. `tests/device_easy_batch_tests.cc` does the
same for `BatchMat` items, `rhs`, `BatchVec` and `BatchCsr` items. Under DPC++/CUDA a kernel
receives any captured aggregate (the body of `for_each_matrix`, a `BatchMat` or `BatchCsr` view) as
one by-value parameter, where the hand-written frame's scalar captures are separate parameters, so
the generated SASS is not always the hand-written kernel's:

| Kernel (sm_89, run-time `n` and batch) | SASS against the hand-written frame |
| --- | --- |
| potrf `Cta<128>` and `Blocked<32>`, getrf + getrs `Blocked<32>` with `a.rhs`, sytrf + sytrs (`float`; `double` on `Blocked<1>`), gemm through `l3::launch` | identical |
| potrf `Reg<8>` | 3 more instructions, no loop; the same with any captured aggregate, the middle layer with batch views included |
| getrf + getrs with `x[k.b]` in place of `a.rhs(x, k.b)` | 3 more instructions |
| sytrf + sytrs, `double`, `Cta<32>` | 1 more parameter load, outside loops |
| syev `Cta<8>` | the same count; one compare has another form, inside a loop |
| spmm with `batch_csr` | 10 more instructions (`float`), 7 (`double`), some inside loops |

The middle layer with scalar and pointer captures only, as the hand-written frame has them, gives
the hand-written kernel in every case. Outside the kernel, the blocking `for_each_matrix` waits for
the launch and reads the device's limits on every call, and allocates and frees a global workspace
when the routine has one; the `GlobalWorkspace` overloads allocate only when a shape needs more and
do not wait.

<!-- COST-EVIDENCE -->
Timed against the hand-written frame on an RTX 4090 (DPC++/CUDA, `float`, 2026-12-04; 16 rounds of
alternating order at a saturating batch and at batch 16), no kernel above showed a device-time
difference the measurement could resolve, in the blocking form, the `GlobalWorkspace` form or the
middle layer, and every output was bit-identical; spmm was slightly faster. The getrf + getrs and
sytrf + sytrs `Cta<32>` timings were bimodal from run to run in every spelling, so there a
difference of a few percent is not excluded. The allocation of the blocking form's global workspace
was not timed on that device.

## Conventions {#device-guide-conventions}

The rules every public routine follows. If you know the netlib routine, these give you the call;
each header states its routine's contract.

| Rule | What you write |
| --- | --- |
| C1 Naming | The netlib name, lower case, one name for every scalar type: `potrf`, `gebd2`, `larfg`, never `_real` / `_complex`. Overloads differ only in operand kind (a `Thread` register tile or a group view), never in argument order or return type. |
| C2 Template parameters | `<modes in netlib order..., Tier or Cfg or Alg, Ops, Scope, deduced...>`; modes are enums: `ormqr<Side::Left, Transpose::ConjTrans, Tier>`, `sygst<Itype::AinvB, Uplo::Lower, Tier>`, `ormbr<Vect::Q, Side::Left, Transpose::NoTrans>`, `syev<JobType::EigenVectors, Uplo::Lower, Tier>`. |
| C3 Runtime arguments | `(ex, operands in netlib order, free sizes (kd, k), ws, opts, live)`; sizes, `ld` and LAPACK work arrays are dropped. BLAS puts alpha before its product and beta before the output at every level: `axpy(ex, alpha, x, y)`, `gemm<TA, TB, Cfg>(ex, alpha, A, B, beta, C, ws)`; out-of-place trmm is `trmm_out`. LAPACK: `getrs(ex, A, ipiv, B, ws, live)`, `ormqr(ex, A, tau, C, ws)`, `sb2st(ex, ab, d, e, tau, kd, ws)`. |
| C4 Operands are views | `Mat`, `Vec`, `ItemMat`, `Frag`, `LaneVec`; `ipiv` and `tau` are `Vec`s. Build them from pointers with `device::mat(p, m, n, ld)` and `device::vec(p, n[, inc])` (`operand.hh`), or from host views with `device::mat(view)`, `device::vec(view)` and `device::item(view, b)` (`interop.hh`). |
| C5 Executor | The tier's `tier_info<R, Tier, T>::executor`, built as `Ex ex{it}` (`launch<>::exec`); a partition of a sub-group is `device::make_partition<P>(sg)`. Indices and sizes are `int`. |
| C6 Tier names residency | `Reg` registers, `Cta` local memory, `Blocked` global memory plus a local panel or diagonal block. |
| C7 Workspace | `const Workspace& ws` in the C3 position (`= {}` where a routine may need none); `ws.global` is this matrix's slice. Size it with `launch<Routine, Tier, T>::buffer_size(extents...)` or `device::buffer_size<Routine, Tier, T>(extents...)`; there is no per-routine sizer. |
| C8 Return | A LAPACK-level routine returns `int info`, the same on every item. BLAS returns `void` or the reduced value. Options are `<Op>Options` structs with defaults (`SyevOptions<R>`, `StedcOptions<R>`, `BdsqrOptions<R>`, `SteqrOptions`, ...), `R` the real type, passed after `ws`. |
| C9 Dead slots | A packed tier (`per_group > 1`) takes a trailing `bool live = true`. A dead slot passes `s.live == false` and still calls: it reads and writes nothing, reaches every collective and returns 0. |
| C10 Modes, tags, scopes | Modes are enums (`Side`, `Uplo`, `Transpose`, `Diag`, `Direct`, `Refl`, `DiagFill`, `Vect`, `Itype`, `Axis`, `Storage`, `PackOrder`, and the host's `JobType`, `SvdVectors`, `NormType`, `OrthoAlgorithm`); one `Scope{Own, Sub, Group}`. Policy tags live only in `alg::` (algorithm, distribution, numerical convention), `arith::` (scalar arithmetic) and `epi::` (epilogue); reduction operators in `reduce_op::`. |
| C11 Style | `class` template parameters, the executor argument `ex`, lower-case runtime names. |

Where a header does not yet follow a rule, the design record lists it under
[open debts](../design/device-la.md#device-la-open-debts).

## Executors {#device-guide-executors}

| Executor | Items | Used by |
| --- | --- | --- |
| `WorkGroup<WG, SG>` | the whole work-group, `WG` a compile-time size | Cta and Blocked tiers, the in-group level 3 |
| `Teams<WG, P, Order, SG>` | `WG / P` teams of `P` items | team-per-row level 2 (gemv, symv) |
| `SubGroup<SG>` | one sub-group | panel factorizations, shuffle reductions |
| `Partition<P, Masked, Impl>` | `P` lanes of a sub-group, `32 / P` matrices per sub-group | Reg tiers (lane r holds row r) |
| `SgpPartition<P>` (`sg_partition.hh`) | a `Partition` over the backend's sub-group partition, `make_partition<P>(sg)` | the Cta tiers of syev, steqr, sytrd, gebrd; sb2st |
| `Thread` | one item | serial steps (lagtf / lagts, trsv) |
| `RtGroup<Scope, SG>` | a work-group or sub-group whose width is a run-time value | routines launched at several widths (sytrf, getrs) |

- Every item of the executor calls a routine with the same arguments. An item that returns early
  deadlocks the routine's next barrier or shuffle; a dead slot passes `live = false` instead.
- `ex.leader()` is the item that writes a uniform result such as `info`.
- Only `WorkGroup` and `RtGroup<Scope::Group>` have a work-group barrier. `sync(ex)` is the barrier
  of the executor's scope: a sub-group barrier on `Teams`, `SubGroup` and `Partition`, nothing on
  `Thread`.

## Tiers and with_tier {#device-guide-tiers}

| Tier | Where the matrix lives | Bound |
| --- | --- | --- |
| `tier::Reg<N, Exact>` | registers of a `Partition<N>` or `SubGroup` | `n <= N <= 32` (complex<double>: 16) |
| `tier::Cta<N, Alg>` | local memory of one `WorkGroup` or `SgpPartition<N>` | `n <= N`, and the plan fits the device's local memory |
| `tier::Blocked<NB, Alg>` | global memory; an NB-wide panel or diagonal block in local memory, the rest in your global workspace | any n |
| `tier::upto<NMax>` | the first tier of the routine's list admitting `NMax` (compile time) | |

Per routine, tier and scalar, `tier_info<Routine, Tier, T>` states `executor`, `wg_size`,
`sg_size`, `per_group`, `admits(n)` and `buffer_size(extents...)`. `tiers_t<Routine, T>` lists the
routine's tiers in the order `with_tier` tries them: by bound, smallest first, except a fallback
that follows the tier it replaces (sygst's `Blocked<16>` after `Blocked<32>`). `ortho` and `ritz_values` have a `tier_info` but no tier list:
name their tier yourself.

`with_tier<Routine, T, List = tiers_t<Routine, T>>(device_or_limits, n, f, name = Routine::name)`
runs on the host. It calls `f(Tier{})` for the first tier of `List` that admits `n`, fits the
device's local memory (`per_group` slices, less the launch scratch below) and maximum work-group
size, runs at a sub-group size the device has and, for a double `T`, finds fp64.

- Each listed tier is a separate instantiation of the kernel `f` launches, and exactly one runs.
  Pass your own `List` to compile fewer kernels, e.g. for potrf
  `tier::list<tier::Cta<64>, tier::Blocked<32>>`.
- When no tier admits `n`, it throws `batchlas::invalid_argument` with the message
  `"<name>: no device tier admits n=<n>"`.
- `device_or_limits` is a `sycl::device` or a `DeviceLimits` (local memory, sub-group sizes,
  maximum work-group size, fp64, per-item launch scratch), which you can fill by hand to plan for
  another device.

## Workspace {#device-guide-workspace}

| Type | Meaning |
| --- | --- |
| `WorkspaceSize` | `local_bytes` and `global_bytes` of ONE matrix, and their `align` (16) |
| `Workspace` | the matrix's slice: a decorated local pointer `local` and a global pointer `global` |
| `Plan` | a constexpr bump allocator over the two spaces; the free functions `carve_local` / `carve_global` turn its slots into pointers |
| `global_slice(base, size, b)` | matrix b's global slice of one buffer of `size.global_bytes * batch` |

- Size with `device::buffer_size<routine::<op><modes...>, Tier, T>(extents...)`. It is the plan
  the routine carves its pointers with, so the size and the use cannot drift apart.
- Local bytes go into the 16-byte aligned `sycl::local_accessor` that `local_workspace<Launch>(h, sz)`
  makes for the work-group. Global bytes are one device allocation of `global_bytes * batch`.
- Reg tiers need none. A Blocked tier's global slice holds what its level 3 cannot keep in local
  memory (ormqr's V, T and the larfb work arrays; stedc's two n x n blocks).
- The in-group level 3 has no routine tag: its stage is the first `l3::smem_bytes<Cfg>()` bytes of
  `ws.local`, and it needs no global part. `l3::launch<Cfg>::buffer_size()` is that size and its
  `local_workspace(h)` allocates it.
- `max_size(sizes...)` (`frame.hh`) is the workspace of several routines called one after another on one
  matrix: each carves from offset 0, so they share the member-wise maximum.

## Info values and errors {#device-guide-info-and-errors}

- A LAPACK-level routine returns LAPACK's `info`, the same value on every item of the executor:
  - `0`: success.
  - `k > 0`: the routine's own failure, with LAPACK's partial-result contract (see the table
    under [Scalar types](#device-guide-scalar-types)).
  - `< 0`: an invalid argument, where the routine checks its arguments. The numbering is per
    family, not one rule; each routine's reference lists its values, and its group says which
    rule it follows:
    - Cholesky (@ref api_device_lapack_chol), `syev`, `sytrd`, `steqr` and `sygst` count from
      the executor, `ex` being argument 1: -2 is `A` (not square, or `n` above the tier's bound)
      and the next numbers are the next operands and the workspace. For `syev` and `sytrd` -2
      also covers `n < 1`. `steqr` has no `A`: its -2 is `d` (`n < 1`, or `n` above the
      `tier::Cta` bound). So `n = 0` gives -2 from `syev`, `sytrd` and `steqr`, and 0 from
      `potrf` and `sygst`.
    - QR, `gebrd`, `ormbr`, `gesvd`, `sy2sb` and `sb2st` count from the first matrix, `A` being
      argument 1 (`geqrf`: -2 a short `tau`, -3 a null workspace).
    - `sytrf`, `sytrs` and `sysv` return LAPACK's own argument numbers (-1 the executor width,
      -2 `N`, -4 or -5 `LDA`, -7 `B`, -8 `LDB`).
    - `ortho` returns -2 when `k` exceeds the `tier::Cta<N>` bound.
    - `getrf`, `getrs`, `getri`, `gesv`, `inv`, `stedc`, `stebz`, `stein`, `bdsqr`, `bdsdc` and
      `ritz_values` check no arguments and return no negative value (`getrs` always returns 0).
- A routine never throws in device code. `info` is not written anywhere for you: store it from
  `ex.leader()`, as the quick start does.
- Host-side errors throw `batchlas::` types whose message opens with the routine's name (`with_tier`
  above); see [What gets thrown](../cpp-api.md#what-gets-thrown).
- On the host, `describe_info` puts an `info` into words and `check_info` scans a batch of them
  ([Diagnostics](#device-guide-diagnostics)).

## Diagnostics {#device-guide-diagnostics}

`<batchlas/device/diagnose.hh>` is host code only; nothing in it runs in or changes a kernel.

- `tier_name<Tier>()` is the tier's spelling (`"Reg<8>"`, `"Blocked<32>"`; the algorithm only when
  it is not `alg::Default`, Reg's `Exact` only when true) and `tier_kind<Tier>()` its kind
  (`"Reg"`, `"Cta"`, `"Blocked"`, `"upto"`). Both are constexpr strings in static storage.
- `explain_tier<Routine, T, List>(device_or_limits, n[, extents...])` runs with_tier's selection
  for `n`, in with_tier's order and with its predicate, without instantiating a kernel. It returns a
  `TierChoice`: the chosen tier (`ok`, `tier`, `executor`, `wg_size`, `sg_size`, `per_group`), the
  chosen tier's `workspace` at `extents` (else at `n`), and per listed tier a `TierCheck` with its
  status and the `TierReject` reasons. When no tier admits `n`, `ok` is false and `error` holds
  with_tier's message; nothing is thrown. It explains one routine: `for_each_matrix` with several
  routines tries only the tiers they all list, and also needs them on one executor, with their
  shared workspace in local memory.
- A `TierChoice` prints with `operator<<` or `to_string`. On an Apple M5 Max through AdaptiveCpp's
  Metal backend (2026-12-03), this program printed the explanation below it:

```cpp
using Potrf = device::routine::potrf<Uplo::Lower>;
std::cout << device::explain_tier<Potrf, float>(q.get_device(), 100);
std::cout << device::explain_tier<Potrf, double>(q.get_device(), 100);
```


```text
potrf<float> at n=100: Blocked<32> on WorkGroup<256, 32>
  device: 32768 B local memory less 8 B per item, sub-group sizes {32}, max work-group 1024, no fp64
  Reg<8>       rejected: n=100 is above the tier's bound 8
  Reg<16>      rejected: n=100 is above the tier's bound 16
  Reg<32>      rejected: n=100 is above the tier's bound 32
  Cta<64>      rejected: n=100 is above the tier's bound 64
  Cta<128>     rejected: needs 40544 B of local memory (1 x 40544 B), the device allows 30720 B at a work-group of 256
  Blocked<32>  chosen: WorkGroup<256, 32>, wg 256, sg 32, 1 matrix per work-group; workspace per matrix 6448 B local, 0 B global
potrf<double> at n=100: no tier (potrf: no device tier admits n=100)
  device: 32768 B local memory less 8 B per item, sub-group sizes {32}, max work-group 1024, no fp64
  Reg<8>       rejected: n=100 is above the tier's bound 8; needs fp64, which the device lacks
  Reg<16>      rejected: n=100 is above the tier's bound 16; needs fp64, which the device lacks
  Reg<32>      rejected: n=100 is above the tier's bound 32; needs fp64, which the device lacks
  Cta<64>      rejected: n=100 is above the tier's bound 64; needs fp64, which the device lacks
  Cta<128>     rejected: needs fp64, which the device lacks; needs 80976 B of local memory (1 x 80976 B), the device allows 30720 B at a work-group of 256
  Blocked<32>  rejected: needs fp64, which the device lacks
```

- `describe_info<Routine, Tier>(info)` (or `describe_info(name, info, kind)`) is the meaning of one
  `info` by the routine's contract: the positive value with k filled in, refined by the tier kind
  where it differs (syev, steqr), or the negative value's argument under the routine family's
  numbering rule ([Info values and errors](#device-guide-info-and-errors)). A value the routine
  never returns gets a message saying so. From the same program, `describe_info<Potrf>(3)`,
  `describe_info<Potrf>(-2)`, `describe_info<routine::sytrs<Uplo::Lower>>(-7)` and
  `describe_info<routine::syev<JobType::EigenVectors, Uplo::Lower>, tier::Cta<16>>(1)`:

```text
potrf: the leading minor of order 3 is not positive definite: a pivot <= 0 or NaN (info 3)
potrf: argument 2 (A) is invalid: not square, or n above the tier's bound (arguments counted from the executor: ex is 1)
sytrs: argument 7 (B) is invalid: B does not have n rows (LAPACK's ?SYTRF/?SYTRS/?SYSV argument numbers, not positions in this call)
syev: the QL/QR iteration did not converge within the sweep cap (tier::Cta reports 1) (info 1)
```

- `check_info<Routine>(infos)` scans a batch's infos after you copy them back (a span, or a
  pointer and a count) and returns an `InfoCheck`: `ok`, `failures`, the `first` failing matrix and
  its `info`, the first negative one, and `message()`, the first negative info's description if
  any, else the first failure's, with its matrix. For potrf's infos `{0, 0, 4, 0, 2, 0}` the same
  program printed:

```text
potrf: the leading minor of order 4 is not positive definite: a pivot <= 0 or NaN (info 4) [matrix 2; 2 of 6 matrices failed]
```

- `check_info_or_throw<Routine>(infos)` throws
  `batchlas::invalid_argument` when an info is negative and `batchlas::convergence_error` when one
  is positive.

## Scalar types {#device-guide-scalar-types}

Scalars are `float`, `double`, `std::complex<float>`, `std::complex<double>` and any plain
`{re, im}` struct such as `Cx<R>`, all through `Arith<T>`. `std::complex` arithmetic goes through
`Arith`, never the Annex G `operator*` (no `__mulsc3` in device code). Pivots are 1-based `int32`.

| Routine | Scalar types | `info > 0` |
| --- | --- | --- |
| potrf | all four; `Reg<32>` not complex<double>, whose Blocked tier is `Blocked<16>` | the leading minor of order k is not positive definite |
| potrs, posv, potri, trtri, lauum | all four (posv complex<double>: `Blocked<16>`) | posv as potrf; potri: the factor's diagonal entry k is exactly zero; trtri (`Diag::NonUnit` only): the diagonal entry k is exactly zero |
| getrf, getrs, gesv, getri, inv | all four; getrf `Reg<32>` not complex<double> | getrf, gesv, getri, inv: `U(k, k)` is exactly zero |
| sytrf, sytrs, sysv | all four | `D(k, k)` is exactly zero |
| geqrf, orgqr, ormqr, larft, larfb, ortho | all four (ormqr, larfb: complex `Trans` does not compile, use `ConjTrans`) | ortho, Cholesky algorithms: potrf's k when a pass's Gram matrix is not positive definite (A as the previous pass left it) |
| syev, sytrd, sygst, sy2sb, sb2st | all four | syev: the tridiagonal solver did not converge |
| steqr | real `d`, `e`; `z` real or complex on `Blocked<1>` | Cta: 1 when a block did not converge; Blocked: the number of `e(j) != 0` left |
| stedc, stebz, stein | real only | stedc: a secular root did not converge |
| gebrd | all four on `Blocked`; `Cta<N>` real only | |
| gesvd | all four | 1: bdsqr did not converge, or a singular value is NaN |
| bdsqr, bdsdc | real only | did not converge; bdsqr: 1, also when a singular value is NaN |
| spmm, iluk_factorize, iluk_apply | all four | iluk_factorize: row k's pivot is unusable (zero, and no shift is set) |

## Device requirements {#device-guide-device-requirements}

- **32-wide sub-groups.** Every tier is compiled for `sg_size = 32`, and `with_tier` skips a tier
  whose sub-group size the device does not list. The routines without a tier (`larft`, `larfb`,
  the in-group level 3) and the Blocked tiers that reach `larft` or `sy2sb` assume 32-wide
  sub-groups and do not check it at run time; see the sub-group-32 entry of
  [known defects](../design/known-defects.md#unverified-candidates).
- **Local memory.** A Cta tier holds the matrix in local memory and a Blocked tier a panel.
  `with_tier` compares the plan with the device's local memory, less the 8 bytes per item that
  AdaptiveCpp's Metal backend appends to every launch (`local_mem_bytes(d, wg)`;
  [the launch budget](../design/sycl-implementations.md#sycl-impl-slm-budget)).
- **fp64.** A `double` or `std::complex<double>` tier needs a device with fp64; `with_tier` skips it
  otherwise.
- **Apple GPUs (AdaptiveCpp Metal).** No fp64, 32 KB of local memory, and kernels run at the native
  sub-group size (32). The toolchain must carry BatchLAS's AdaptiveCpp patches: without them the
  complex<float> shaders of potrf, posv, potrs, potri and ortho do not compile, and a null pointer
  kernel argument is misread
  ([macOS: Apple GPU through AdaptiveCpp Metal](build.md#macos-apple-gpu-through-adaptivecpp-metal),
  [toolchain traps](../design/known-defects.md#known-defects-toolchain-traps)). A header-only
  build for Metal defines `BATCHLAS_DEVICE_NO_VECTOR_TYPES=1`.
- **CPU devices.** Local memory and sub-group sizes differ per runtime, and `with_tier` reads them.
  The DPC++ OpenCL CPU runtime has its own traps, listed under
  [toolchain traps](../design/known-defects.md#known-defects-toolchain-traps).

## Routines by family {#device-guide-routines-by-family}

Each family links its reference group, where every member has its contract. Tier lists are
`tiers_t<routine::<op>, T>`, in the order `with_tier` tries them.

### Launch, tiers and workspace {#device-guide-family-launch}

@ref api_device_launch. `launch`, `with_tier`, `tier::Reg` / `Cta` / `Blocked` / `upto` / `list`,
`tier_info`, `tiers_t`, `resolve_tier_t`, `DeviceLimits`, `local_mem_bytes` (`tier.hh`);
`local_workspace<Launch>` and the member `launch::local_workspace`, `LocalWorkspace`,
`buffer_size<Routine, Tier, T>`, `MatrixSlot` / `matrix_slot`, `store_info` (`launch.hh`);
`WorkspaceSize`, `Workspace`, `Plan`, `carve_local`, `carve_global`,
`sub_workspace`, `global_slice` (`workspace.hh`). The [short spelling](#device-guide-short-spelling):
`for_each_matrix`, `TierRun`, `Frame`, `frame`, `launch_set`, `sized` / `sized_routine`, `max_size`,
`options` / `options_arg`, `GlobalWorkspace`, `frame_probe` / `frame_probe_base` (`frame.hh`; the
probes are in `frame_lapack.hh` and `frame_sparse.hh`). [Diagnostics](#device-guide-diagnostics):
`tier_name`, `tier_kind`, `explain_tier`, `TierChoice`, `TierCheck`, `TierReject`,
`describe_info`, `check_info`, `check_info_or_throw`, `InfoCheck` (`diagnose.hh`).

### Executors {#device-guide-family-exec}

@ref api_device_exec. `WorkGroup`, `Teams`, `SubGroup`, `Partition`, `Thread`, `RtGroup` (members
`bcast`, `uniform`, `shuffle`, `shift`), `sync`, `sync<Scope>`, `Scratch`, `Slot<N>`, `Grid1D`
(`exec.hh`); `SgpPartition`, `make_partition<P>(sg)` (`sg_partition.hh`); `Grid2D`,
`batched2d_shape`, the host launcher `batched2d` (`grid.hh`).

### Operands, views and interop {#device-guide-family-operands}

@ref api_device_operands. Extents, `Scope`, layout and scalar tags, `MaybeZero`, `static_for`
(`core.hh`); `Vec`, `Mat`, `vec`, `mat`, `Frag`, `Tile`, `Published`, `load` / `store` / `fill`,
`LaneVec`, `mat_strided`, `mat_local` (`operand.hh`); `row` / `col` / `window`, `op_view<TR>`,
`conj_view`, `herm_view`, `sym_view`, `PackedTri`, `slice` (`view.hh`); `vec(VectorView)`,
`vec_unit`, `mat(KernelMatrixView)`, `item(view, b)`, `item(view, b, m, n)`, `ItemMat`, `ItemVec`
(`interop.hh`); `BatchMat`, `BatchVec`, `batch_mat`, `batch_square_mat`, `batch_vec`
(`batch.hh`); the owners `UsmBatchMat`, `UsmBatchVec` and their base `UsmBatchBase`
(`usm_batch.hh`). See [Batch operands and USM owners](#device-guide-batch-operands).

### Scalars and arithmetic {#device-guide-family-arith}

@ref api_device_arith. `Arith<T>`, `is_complex_v`, `real_t`, the `arith::` policies and
`arith_t<Ops, T>`, `abs1`, `abs2`, `conj`, `conj_if`, `store_epi` with the `epi::` epilogues
(`arith.hh`); `lartg`, `Givens`, `lae2`, `laev2`, `las2`, `larfg_scalars`, `lamch`, `SafeRecip`
(`scalar.hh`). The scalar routines take no executor and also run on the host.

### BLAS level 1 and reductions {#device-guide-family-blas1}

@ref api_device_blas1. `axpy`, `scal`, `copy`, `swap`, `fill`, `dot`, `dotc`, `nrm2<Alg>`,
`lassq`, `asum`, `iamax`, `allreduce`, `for_each_owned` and friends (`level1.hh`); `shuffle_xor`,
`shuffle_down`, `butterfly`, `ArgMax`, `argmax_allreduce`, `alg::NanAsInf` / `NanSkip` /
`NanPropagate` (`reduce.hh`). `nrm2` has no default algorithm: name `alg::Blue` for overflow
safety or `alg::Unscaled` for speed.

### BLAS level 2 {#device-guide-family-blas2}

@ref api_device_blas2. `gemv`, `symv` / `hemv`, `ger` / `geru` / `gerc`, `her2`, `trmv`, `trsv`,
`dgmm`, `gbmv` (`level2.hh`), in BLAS argument order `(ex, alpha, A, x, beta, y)`.

### BLAS level 3 {#device-guide-family-blas3}

@ref api_device_blas3. The register tier `gemm`, `gemm_sub` and `trsm` on a `Tile` (`level3.hh`),
and the in-group `gemm`, `symm` / `hemm`, `syrk` / `herk`, `syr2k` / `her2k`, `trmm_out` and
`trsm` on one matrix per work-group (`level3/group.hh`). The in-group forms take an `l3::cfg`
preset instead of a tier; it fixes the executor (`WorkGroup<Cfg::threads>`) and the local stage
(`l3::smem_bytes<Cfg>()` bytes at the start of `ws.local`). The frame of
`examples/device/gemm_group.cc`:

\snippet{trimleft} device/gemm_group.cc device-guide-gemm

`l3::launch<Cfg, SG = 32>` (`<batchlas/device/level3/launch.hh>`, which includes
`level3/group.hh`) is that frame as a launch type, one matrix per work-group of `Cfg::threads`
items, with `device::launch`'s members: `scalar_type` (also `value_type`), `executor`, `wg_size`, `sg_size`, `per_group` (1),
`buffer_size()` (the stage, no global part), `nd_range(batch)`, `local_workspace(h)`, `exec(it)`,
`team(it)`, `slot(it, batch)`, `workspace(it, slm)` (and `workspace(it, slm, gws, sz)`), and
`gemm`, `symm`, `hemm`, `syrk`, `herk`, `syr2k`, `her2k`, `trmm_out` and `trsm` with `Cfg`
supplied. `l3::cfg::Default<T>` is `RegTiled<T, 32, 32, 8, 2, 2>`, 256 items, the configuration
the library's Blocked tiers run their level 3 on; its stage is 2,208 bytes for `float` and 8,832
for `complex<double>`. On the host, `l3::can_launch<Cfg, SG>(device_or_limits)` says whether the
device runs the launch and `l3::require_launch<Cfg, SG>(device_or_limits, name)` throws
`batchlas::unsupported` naming the first check that fails (fp64, work-group size, sub-group size,
the stage in local memory), the checks with_tier makes for a tier. The frame of
`examples/device/easy_gemm.cc`:

\snippet{trimleft} device/easy_gemm.cc device-guide-easy-gemm

`tests/device_easy_l3_launch_tests.cc` compares each member call bit for bit with its free
function in the hand-written frame.

### Cholesky {#device-guide-family-chol}

@ref api_device_lapack_chol.

| Routine | Tiers |
| --- | --- |
| `potrf<UL, Tier>(ex, A, ws, live)` | `Reg<8>`, `Reg<16>`, `Reg<32>` (not complex<double>), `Cta<64>`, `Cta<128>`, `Blocked<32>` (complex<double>: `Blocked<16>`) |
| `potrs<UL, Tier>(ex, A, B, ws)`, `posv<UL, Tier>(ex, A, B, ws)` | `Blocked<32>` (posv complex<double>: `Blocked<16>`) |
| `potri<UL, Tier>`, `trtri<UL, DG, Tier>`, `lauum<UL, Tier>`, each `(ex, A, ws)` (`potri.hh`) | `Blocked<32>` |

### LU {#device-guide-family-lu}

@ref api_device_lapack_lu. `ipiv` is a `Vec<int>`, 1-based.

| Routine | Tiers |
| --- | --- |
| `getrf<Tier>(ex, A, ipiv, ws, live)` | `Reg<8>`, `Reg<16>`, `Reg<32>` (not complex<double>), `Cta<64>`, `Cta<96>`, `Cta<128>`, `Blocked<32>` |
| `getrs<TR, Tier>(ex, A, ipiv, B, ws, live)`, `gesv<Tier>(ex, A, ipiv, B, ws, live)`, `getri<Tier>(ex, A, ipiv, C, ws, live)`, `inv<Tier>(ex, A, Ainv, ws, live)` | `Blocked<32>` |

The getrs tiers share getrf's executor and local plan, so both run in one kernel
(`examples/device/getrs_any_n.cc`):

\snippet{trimleft} device/getrs_any_n.cc device-guide-getrs

### Symmetric indefinite (LDL^T) {#device-guide-family-ldl}

@ref api_device_lapack_ldl.

| Routine | Tiers |
| --- | --- |
| `sytrf<UL, Tier>(ex, A, ipiv, ws)` | `Cta<32>`, `Blocked<1>`; another `Blocked<NB>` when named |
| `sytrs<UL, Tier>(ex, A, ipiv, B, ws)` | `Cta<32>`, `Cta<64>`, `Cta<128>`, `Blocked<1>`; another `Blocked<NB>` when named |
| `sysv<UL, Tier>(ex, A, ipiv, B, ws)` | `Cta<32>` (one fused local tile), `Blocked<1>`; another `Blocked<NB>` when named |

### QR and orthogonal transforms {#device-guide-family-qr}

@ref api_device_lapack_qr.

| Routine | Tiers |
| --- | --- |
| `geqrf<Tier>(ex, A, tau, ws)`, `orgqr<Tier>(ex, A, tau, ws)`, `ormqr<SD, TR, Tier>(ex, A, tau, C, ws)` | `Blocked<larfb_default_nb<T>()>`: `Blocked<16>` for `double`, `Blocked<32>` for `float` and both complex types |
| `larft(ex, V, tau, T)`, `larfb<SD, TR, Direct, Cfg>(ex, V, T, C, ws)` | no tier; `larfb` takes an `l3::cfg` preset |
| `gebrd<Tier>(ex, A, d, e, tauq, taup, ws)` (m >= n) | `Blocked<16>` for every T; real T first `Cta<4>` .. `Cta<32>`, called as `gebrd<Tier>(ex, it, A, d, e, tauq, taup, ws, live)`; another `Blocked<NB>`, 1 <= NB <= 64, when named |
| `ormbr<Vect, SD, TR>(ex, A, tau, C, ws)` | `Blocked<1>` |
| `ortho<TR, Tier, Cfg, Alg>(ex, A, ws)` (CGS2, Cholesky QR) | no list: `Cta<N>`, or for CGS2 also `Blocked<NB>`, with N or NB named by you |

### Symmetric eigensolvers {#device-guide-family-eig}

@ref api_device_lapack_eig. `R` is the real type of `T`.

| Routine | Tiers |
| --- | --- |
| `syev<J, UL, Tier>(ex, A, W, ws, SyevOptions<R>{}, live)` (ascending `W`; `A` holds the eigenvectors) | `Cta<4>`, `Cta<8>`, `Cta<16>`, `Cta<32>`, `Blocked<32>` |
| `sytrd<UL, Tier>(ex, A, d, e, tau, ws, live)` | `Cta<4>` .. `Cta<32>`; `Blocked<32>` for `Uplo::Lower` only |
| `steqr<J, Tier>(ex, d, e, z, ws, SteqrOptions{}, live)` (eigenvalues unsorted in `d`) | `Cta<4>` .. `Cta<32>`, `Blocked<1>` |
| `stedc<J, Tier>(ex, d, e, w[, z], ws, StedcOptions<R>{})` | `Blocked<1>` |
| `stebz<Tier>(ex, d, e, w, m, ws, StebzOptions<R>{})` (`m` an `int&` out), `stein<Tier>(ex, d, e, w, kb, z, ws, SteinOptions<R>{})` | `Blocked<1>` |
| `sygst<Itype, UL, Tier>(ex, A, B, ws)` | `Cta<8>`, `Cta<16>`, `Cta<32>`, `Blocked<32>`, then `Blocked<16>` where the `Blocked<32>` diagonal block does not fit local memory |
| `sy2sb<UL, Tier>(ex, A, AB, tau, kd, ws)` (dense to band, `Uplo::Lower` only) | `Blocked<32>`; `Blocked<64>` when named |
| `sb2st<UL, Tier>(ex, ab, d, e, tau, kd, ws)` (band to tridiagonal) | `Cta<4096>`, `Blocked<32>` |
| `ritz_values<Tier, Cfg>(ex, A, V, w, ws)`; tier-free `ritz_values(ex, A, V, w)` | no list: `Blocked<NB>`, with NB named by you |

There is no device `syevx` or Jacobi solver: `syevx.hh` (the host syevx route's selection step)
and `jacobi.hh` (the host Jacobi kernels' rotations) hold only `device::detail` code. The merge kernels of `stedc` and `stein` (`laed2`, `laed3`,
`laed4`, `lagtf`, `lagts`) are in @ref api_device_lowlevel.

### Singular value decomposition {#device-guide-family-svd}

@ref api_device_lapack_svd.

| Routine | Tiers |
| --- | --- |
| `gesvd<JU, JVT, Tier>(ex, A, S, U, Vh, ws)` (any m x n) | `Blocked<16>` |
| `bdsqr<Tier>(ex, d, e, s[, U, Vh], ws, BdsqrOptions<R>{})`, `bdsdc<Tier>(ex, d, e, s, U, Vh, ws, BdsdcOptions{})` (real) | `Blocked<1>`, the default `Tier` |

The panel leaves of the QR and SVD routines, `geqr2`, `geqr2_reg`, `gebd2` (the unblocked
bidiagonal reduction) and `labrd` (the panel of the blocked one), are low-level helpers in
@ref api_device_lowlevel, not covered by the compatibility promise; call `geqrf` and `gebrd`.

### LAPACK auxiliaries {#device-guide-family-aux}

@ref api_device_lapack_aux. `lacpy`, `laset`, `mirror`, `laswp<Direct>`, `lapmr`, `rot`, `lasr`,
`largv` / `lartv` / `lar2v`, `larfg`, `larfg_lanes` (one element per item), `larf`,
`lanst<NormType>`, `lange<NormType>` (a matrix norm), `laqge`, `lascl`, `lacgv`, `trttp` /
`tpttr`, `geam` (`lapack_aux.hh`).

### Sparse {#device-guide-family-sparse}

@ref api_device_sparse (`<batchlas/device/sparse.hh>`). `BatchCsr` and `batch_csr`
(`<batchlas/device/sparse_batch.hh>`) describe a batch of CSR items; `frame_sparse.hh` lets
`k.run` call the sparse routines.

| Routine | Tiers |
| --- | --- |
| `spmm<TA, TB, Tier>(ex, alpha, A, B, beta, C, ws)`, `A` a CSR item from `csr_item(view, b)` | `Blocked<64 / sizeof(T)>`: `Blocked<16>` for `float`, `Blocked<8>` for `double` and `complex<float>`, `Blocked<4>` for `complex<double>` |
| `iluk_factorize<Tier>(ex, A, plan, M, opts, ws)` (options before `ws`), `iluk_apply<Tier>(ex, M, rhs, y, ws)` | `Blocked<1>` |

- `spmm` with `NoTrans` `A` gives a result bit-identical to the host route. With `Trans` or
  `ConjTrans` `A` it scales `C` by `beta` and then scatters into it with relaxed atomics, in an
  unspecified order, so the last bits of `C` may vary from run to run.
- `IlukPlan`, the symbolic plan `iluk_factorize` takes, has no installed builder: the library's
  host symbolic phase builds it for the ILU(k) route, and that code is not an installed header.
  Outside the library you can use `iluk_factorize` only by filling the plan's index arrays
  yourself, to the layout `IlukPlan` documents. `iluk_apply` also runs on a factor the host
  ILU(k) made (`iluk_batch` of its view).

### Low-level helpers {#device-guide-family-lowlevel}

@ref api_device_lowlevel lists the helpers that live in `batchlas::device` because the public
routines use them. They are documented so the public signatures can be read, and they are **not**
covered by the compatibility promise
([Versioning and compatibility](../cpp-api.md#versioning-and-compatibility)).

## Worked examples {#device-guide-worked-examples}

Each is a complete program in `examples/device/` that ctest builds and runs
(`device_example_<name>`); it exits 0 only when its residuals are small and every `info` it
reads is 0.
`device_header_only_tests` also builds each one from `include/` alone.

### Cholesky for any n: potrf_any_n.cc {#device-guide-example-potrf}

`with_tier` picks `Reg`, `Cta` or `Blocked` from `n`; batch 253 leaves dead slots in the packed
`Reg<8>` launch.

\include device/potrf_any_n.cc

### LU solve for any n: getrs_any_n.cc {#device-guide-example-getrs}

`getrf` then `getrs` in one kernel, with off-diagonal pivots.

\include device/getrs_any_n.cc

### Symmetric eigenproblem for any n: syev_any_n.cc {#device-guide-example-syev}

`Cta<N>` runs one matrix per `SgpPartition<N>` (32 / N per work-group), `Blocked<32>` one per
`WorkGroup<256>`.

\include device/syev_any_n.cc

### In-group gemm: gemm_group.cc {#device-guide-example-gemm}

No tier: the `l3::cfg` preset fixes the executor and the local stage.

\include device/gemm_group.cc

### QR, then Q: geqrf_orgqr.cc {#device-guide-example-geqrf}

\include device/geqrf_orgqr.cc

### LDL^T factor and solve: sytrf_sytrs.cc {#device-guide-example-sytrf}

\include device/sytrf_sytrs.cc

### Singular values for any n: gesvd_any_n.cc {#device-guide-example-gesvd}

\include device/gesvd_any_n.cc

### CSR times dense: spmm_csr.cc {#device-guide-example-spmm}

\include device/spmm_csr.cc

### Cholesky, short spelling: easy_potrf.cc {#device-guide-example-easy-potrf}

potrf_any_n.cc through `for_each_matrix`, `UsmBatchMat` and `check_info`; batch 253 leaves dead
slots in the packed `Reg<8>` launch.

\include device/easy_potrf.cc

### LU solve, short spelling: easy_getrs.cc {#device-guide-example-easy-getrs}

getrs_any_n.cc with two `sized` routines in one `for_each_matrix` kernel.

\include device/easy_getrs.cc

### LDL^T solve, short spelling: easy_sytrs.cc {#device-guide-example-easy-sytrs}

sytrf_sytrs.cc: the two routines are sized at different extents, and neither takes `live`, so
`k.run` passes the workspace alone.

\include device/easy_sytrs.cc

### In-group gemm through l3::launch: easy_gemm.cc {#device-guide-example-easy-gemm}

gemm_group.cc on `l3::cfg::Default<float>`, with `require_launch` checking the device first.

\include device/easy_gemm.cc

### The middle layer, one workspace reused: easy_frame_reuse.cc {#device-guide-example-easy-frame-reuse}

geqrf, `lacpy` and orgqr in one hand-submitted kernel through `launch_set` and `frame`, over four
shapes; one `GlobalWorkspace` grows with `reserve` and orders the launches with `depend` and
`record`.

\include device/easy_frame_reuse.cc

## Not provided as device routines {#device-guide-not-provided}

- `gesvdj` (one-sided Jacobi SVD) at any tier; use `gesvd`.
- The `syevd` and `syevx` drivers: compose `sytrd`, `stedc`, `stebz` and `stein` in one kernel.
- The two-stage `syev` driver: `sy2sb` and `sb2st` are routines, the driver is host-only.
- Cta tiers of `potrs`, `posv` and `potri`.
- Lanczos (operator-based, host-only).

Why each is missing: [migration status](../design/device-la.md#device-la-migration-status).

## Known limitations {#device-guide-known-limitations}

- The tier-free routines do not check for 32-wide sub-groups ([requirements](#device-guide-device-requirements)).
- Some headers deviate from the conventions (the `gebrd` Cta tier takes the `nd_item`;
  `iluk_factorize` takes its options before `ws`; `stebz` returns `m` through an `int&`): the
  [open debts](../design/device-la.md#device-la-open-debts) list them all.
- Unscaled sums of squares in `ortho` and `ritz_values` lose accuracy when every entry is below
  about \f$2^{-63}\f$ on a device that flushes subnormals
  ([known defects](../design/known-defects.md#unverified-candidates)).

## See also {#device-guide-see-also}

- @ref api_device &ndash; the reference groups and the compatibility rule.
- @ref guide_cpp_api &ndash; the host API, header-only use, versioning.
- @ref design_device_la &ndash; why the API looks this way; measurements in @ref perf_device_la.
- @ref design_workspace, @ref design_error_model, @ref design_known_defects.
