# In-kernel BLAS and LAPACK: the device API {#guide_device_api}

> **Status:** current · checked 2026-11-22 against `include/batchlas/device/` for 1.0.0

`batchlas::device` is BLAS levels 1 to 3, the LAPACK routines BatchLAS ships and sparse products,
callable from inside your own SYCL kernel on one matrix per executor (a work-item, a sub-group or
part of one, or a work-group). This guide covers the launch frame, the conventions every routine
follows, executors, tiers, workspace, calling a routine from your own kernel, info values, the
scalar types, what the device must provide, and per family what exists, with the compiled
examples. The members are in @ref api_device; every signature, by group and header, with its
brief, is on @ref design_device_la_api. The design rationale is @ref design_device_la.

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
- `<batchlas/device/diagnose.hh>` and `<batchlas/device/level3/launch_check.hh>`: host-side
  [diagnostics](#device-guide-diagnostics). Neither umbrella includes them.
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
`routine::syev<JobType::EigenVectors, Uplo::Lower>`. The in-group level 3 has no routine tag and
builds its frame by hand ([Level 3](#device-guide-family-blas3)).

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

**Work-group width.** A Blocked tier whose `Alg` is an `l3::cfg` preset runs on a
`WorkGroup<Alg::threads>`. `l3::cfg::ForWidth<T, W>`, W in {32, 64, 128, 256}, is the level 3
preset with W items, so `tier::Blocked<32, l3::cfg::ForWidth<T, 64>>` runs `getrf` (or `syev`) on
64-item work-groups. W = 256 is the default configuration itself. Real types use a 32 x 32 x 8
tile at every W, with 32 (W = 32) down to 4 (W = 256) elements per item. A complex register tile
of more than 8 (`complex<float>`) or 16 (`complex<double>`) elements went to a stack frame, so
complex takes a narrower tile instead: `complex<float>` 16 x 16 at W = 32 and 32 x 16 at 64,
`complex<double>` 32 x 16 at 32 (the table in `l3::cfg::ForWidth`). Those tiles stage less, so
`buffer_size` is smaller there; it is the same at every W for real types. `getrs`, and the solve
in `gesv`, choose their own trailing-update tile from the width, the type and nrhs, whatever
geometry `Alg` names. A tile's empty columns cost as much arithmetic as full ones, so for double
and `complex<double>` nrhs <= 16 runs on a 16-column tile of the same width (real double at
W = 256 keeps the 32-column one); FP32 measured no gain. Complex runs on fma chains, four fma per
complex multiply-add instead of six operations. The narrow tile stages no more than getrf's, so
`buffer_size` does not depend on nrhs. Set the width this way
for `getrf`, `getrs`, `gesv` and `syev` (whose `sytrd`, `steqr`
and `ormqr` stages run at that W). Name the tier in your own `List` (the default lists hold `Blocked<NB>` at 256). The other Blocked
tiers have a fixed width ([limitations](#device-guide-known-limitations)). Reductions run in a
different order at each W, so results at two widths differ by rounding.

Time per matrix in microseconds at n = 128 on an RTX 4090 (FP64 at 1/64 rate), 4096 matrices per
launch, kernel time only, `getrf` and `syev` with vectors:

| W | getrf float | complex float | double | complex double | syev float | complex float | double | complex double |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | 2.7 | 5.5 | 3.7 | 9.1 | 19 | 47 | 91 | 185 |
| 64 | 2.1 | 5.0 | 3.2 | 8.5 | 19 | 29 | 94 | 194 |
| 128 | 1.8 | 3.8 | 2.7 | 8.5 | 20 | 33 | 107 | 221 |
| 256 | 1.6 | 3.6 | 3.3 | 10.2 | 31 | 71 | 240 | 358 |

Smaller matrices favour smaller W: at n = 32, `syev` at W = 32 is 3.5 to 8 times faster than at
W = 256 for every type.

`getrs` (NoTrans) on the same box, n = 128, 4096 matrices, microseconds per matrix for nrhs = 1 and
nrhs = 16:

| W | float | complex float | double | complex double |
| --- | --- | --- | --- | --- |
| 32 | 0.23 / 0.61 | 0.40 / 1.06 | 0.58 / 0.79 | 2.1 / 2.6 |
| 64 | 0.25 / 0.42 | 0.34 / 1.01 | 0.65 / 0.76 | 2.3 / 2.5 |
| 128 | 0.29 / 0.43 | 0.50 / 0.68 | 0.68 / 0.80 | 2.2 / 2.4 |
| 256 | 0.47 / 0.56 | 0.81 / 1.00 | 1.20 / 1.30 | 2.8 / 2.9 |

Counting a complex multiply-add as four real ones, complex `getrs` runs at or above its real
type's rate at every W, n and nrhs measured (n 16 to 256, nrhs 1 to 64), except n = 16 with
nrhs >= 16 in `complex<float>` at W = 64 and 128 (0.8 to 1.0): there the whole solve is the
diagonal block, one item per right-hand side column.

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
| `workspace(local, global = nullptr)` | the `Workspace` of a slice of memory your own kernel owns ([Your own kernel](#device-guide-own-kernel)) |

- Size with `device::buffer_size<routine::<op><modes...>, Tier, T>(extents...)`. It is the plan
  the routine carves its pointers with, so the size and the use cannot drift apart.
- Local bytes go into the 16-byte aligned `sycl::local_accessor` that `local_workspace<Launch>(h, sz)`
  makes for the work-group. Global bytes are one device allocation of `global_bytes * batch`.
- Reg tiers need none. A Blocked tier's global slice holds what its level 3 cannot keep in local
  memory (ormqr's V, T and the larfb work arrays; stedc's two n x n blocks).
- The in-group level 3 has no routine tag: its stage is the first `l3::smem_bytes<Cfg>()` bytes of
  `ws.local`, and it needs no global part.

## Your own kernel and arena {#device-guide-own-kernel}

A kernel that already exists has its own `nd_range`, work-group size and local memory. It can
call a routine without the `launch` frame. It then does the frame's three jobs itself: it
builds the executor, picks the tier on the host, and hands the routine a workspace from its own
arena. This is the kernel of `examples/device/potrf_own_kernel.cc` (the whole program is under
[Worked examples](#device-guide-example-own-kernel)). It keeps nine floats of its own at the start
of a `local_accessor` and gives potrf the rest:

\snippet{trimleft} device/potrf_own_kernel.cc device-guide-own-kernel

**The executor.** Build the tier's executor from your `nd_item`, and launch at the work-group and
sub-group size it was compiled for. `tier_info<Routine, Tier, T>::executor` and `wg_size` name
them; a `static_assert` against them in your kernel catches a mismatch at compile time. Some
tiers take a wider work-group than `wg_size`: each routine's reference says which. potrf's `Cta`
tiers run on any `WorkGroup<WG, 32>` with WG a multiple of 32, and its `Blocked` tier runs only on
`WorkGroup<256, 32>`. Mark the kernel `BATCHLAS_REQD_SG_SIZE(32)`.

**The arena and the 16-byte rule.** The routine's local slice is `buffer_size(...).local_bytes`
long, and it must start on a 16-byte boundary. Its global slice is `global_bytes` long, and it
also starts on a 16-byte boundary (`WorkspaceSize::align`).

- A `sycl::local_accessor<std::byte>` is only byte-aligned. Declare the arena with a 16-byte
  aligned element type: the example's `struct alignas(16) Chunk`, or `sycl::float4`.
- Put your own data first and round its size up to a multiple of 16 before the routine's slice.
  Or put the routine's slice first: `local_bytes` is already a multiple of 16. Several matrices
  per work-group take slices `local_bytes` apart.
- One `sycl::malloc_device` of `global_bytes * batch` bytes, cut by `global_slice(gws, sz, b)`,
  keeps every global slice aligned. If you cut the global part out of a scratch buffer of your
  own, round its start up to 16 bytes.
- `with_tier` checks that the routine's slice fits the device's local memory, at the tier's own
  work-group size. It counts neither your own bytes nor your work-group size, so compare the whole
  arena with `device::local_mem_bytes(q.get_device(), wg)` (`tier.hh`) yourself, as the example
  does. Not with the raw `info::device::local_mem_size`: `local_mem_bytes` subtracts the per-item
  launch scratch some backends need and is the capacity every library check uses.

**From pointers to a Workspace.** `device::workspace(local, global)` (`workspace.hh`) turns the
two pointers into the routine's `ws`. It casts `local`, a generic pointer such as
`local_accessor::get_multi_ptr<decorated::no>().get()`, back to the local address space with
`sycl::address_space_cast<access::address_space::local_space, access::decorated::yes>`, and stores
`global` as it is. `Workspace::local` is a decorated local pointer, so the routine's accesses stay
local loads and stores rather than generic ones. On an older BatchLAS without `workspace()`, build the `Workspace` from that cast yourself.
A DPC++ build without `NDEBUG` asserts both alignments. AdaptiveCpp's CUDA device pass cannot link
`assert`, so there the check is yours.

**Choosing a tier when n is a run-time value.** A kernel compiles one tier. Do not branch on n
inside the kernel to choose among several tiers: every branch is compiled into the kernel, with
its registers and its compile time. Choose on the host instead:

- Call `with_tier<Routine, T, List>` with a `List` of only the tiers your executor can run, as the
  example does with `MyTiers`. Each listed tier is one instantiation of your kernel, and one of
  them runs. A `Reg` tier needs a `Partition<N>` executor, which packs 32 / N matrices into one
  sub-group, so it rarely fits a kernel written for one matrix per work-group.
- If the kernel must be a single instantiation, take the routine's `Blocked` tier. It admits any
  n, but it is the slowest tier for small n.
- If n has a compile-time bound, `tier::upto<NMax>` names the first tier of the routine's list
  that admits `NMax`.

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

`<batchlas/device/diagnose.hh>` and `<batchlas/device/level3/launch_check.hh>` are host code
only: pure functions of a device's limits or of returned `info` values. Nothing in them runs in or
changes a kernel.

- `tier_name<Tier>()` is the tier's spelling (`"Reg<8>"`, `"Blocked<32>"`; the algorithm only when
  it is not `alg::Default`, Reg's `Exact` only when true) and `tier_kind<Tier>()` its kind
  (`"Reg"`, `"Cta"`, `"Blocked"`, `"upto"`). Both are constexpr strings in static storage, usable
  inside a with_tier callable.
- `explain_tier<Routine, T, List>(device_or_limits, n[, extents...])` runs with_tier's selection
  for `n`, in with_tier's order and with its predicate, without instantiating a kernel. It returns a
  `TierChoice`: the chosen tier (`ok`, `tier`, `executor`, `wg_size`, `sg_size`, `per_group`), the
  chosen tier's `workspace` at `extents` (else at `n`), and per listed tier a `TierCheck` with its
  status and the `TierReject` reasons (bound, `admits`, fp64, work-group size, sub-group size,
  local memory). When no tier admits `n`, `ok` is false and `error` holds with_tier's message;
  nothing is thrown. A `TierChoice` prints, one line per tier, with `operator<<` or `to_string`.
- `describe_info<Routine, Tier>(info)` (or `describe_info(name, info, kind)`) is the meaning of one
  `info` by the routine's contract: the positive value with k filled in, refined by the tier kind
  where it differs (syev, steqr), or the negative value's argument under the family's numbering
  rule ([Info values and errors](#device-guide-info-and-errors)). A value the routine never
  returns gets a message saying so. For example:

```text
potrf: the leading minor of order 3 is not positive definite: a pivot <= 0 or NaN (info 3)
potrf: argument 2 (A) is invalid: not square, or n above the tier's bound (arguments counted from the executor: ex is 1)
sytrs: argument 7 (B) is invalid: B does not have n rows (LAPACK's ?SYTRF/?SYTRS/?SYSV argument numbers, not positions in this call)
```

- `check_info<Routine>(infos)` scans a batch's infos after you copy them back (a span, or a
  pointer and a count) and returns an `InfoCheck`: `ok`, `failures`, the `first` failing matrix and
  its `info`, the first negative one, and `message()`. `check_info_or_throw<Routine>(infos)` throws
  `batchlas::invalid_argument` when an info is negative and `batchlas::convergence_error` when one
  is positive.
- The in-group level 3 has no tier, so with_tier never checks its launch.
  `l3::can_launch<Cfg, SG>(device_or_limits)` makes with_tier's checks for an `l3::cfg`
  configuration (fp64, `Cfg::threads` against the maximum work-group size, `SG` among the
  sub-group sizes, the stage rounded up to 16-byte slabs against the local memory less the launch
  scratch), and `l3::require_launch<Cfg, SG>(device_or_limits, name)` throws
  `batchlas::unsupported` naming the first that fails. `gemm_group.cc` calls it before its submit.

## Scalar types {#device-guide-scalar-types}

Scalars are `float`, `double`, `std::complex<float>`, `std::complex<double>` and any plain
`{re, im}` struct such as `Cx<R>`, all through `Arith<T>`. `std::complex` arithmetic goes through
`Arith`, never the Annex G `operator*` (no `__mulsc3` in device code). Pivots are 1-based, in a
`Vec` of `int` or `std::int64_t`: the host routines' `int64_t` span passes straight in, and `int`
keeps a kernel's own pivot scratch narrow.

| Routine | Scalar types | `info > 0` |
| --- | --- | --- |
| potrf | all four; `Reg<32>` not complex<double>, whose Blocked tier is `Blocked<16>` | the leading minor of order k is not positive definite |
| potrs, posv, potri, trtri, lauum | all four (posv complex<double>: `Blocked<16>`) | posv as potrf; potri: the factor's diagonal entry k is exactly zero; trtri (`Diag::NonUnit` only): the diagonal entry k is exactly zero |
| getrf, getrs, gesv, getri, inv | all four; getrf `Reg<32>` not complex<double> | getrf, gesv, getri, inv: `U(k, k)` is exactly zero |
| sytrf, sytrs, sysv | all four | `D(k, k)` is exactly zero |
| geqrf, orgqr, ormqr, larft, larfb, ortho | all four (ormqr, larfb: complex `Trans` does not compile, use `ConjTrans`) | ortho, Cholesky algorithms: potrf's k when a pass's Gram matrix is not positive definite (A as the previous pass left it) |
| syev, sytrd, sygst, sy2sb, sb2st | all four | syev: the tridiagonal solver did not converge |
| steqr | real `d`, `e`; `z` real or complex on `Blocked<1>` | Cta: 1 when a block did not converge; Blocked: the number of `e(j) != 0` left |
| stedc, stebz, stein | real only | stedc: a secular root or a leaf did not converge |
| gebrd | all four on `Blocked`; `Cta<N>` real only | |
| gesvd | all four | 1: the bidiagonal solver did not converge, or a singular value is NaN |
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
`local_workspace<Launch>`, `LocalWorkspace`, `buffer_size<Routine, Tier, T>`, `MatrixSlot` / `matrix_slot`
(`launch.hh`); `WorkspaceSize`, `Workspace`, `Plan`, `carve_local`, `carve_global`,
`sub_workspace`, `global_slice`, `workspace` (`workspace.hh`).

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
(`interop.hh`).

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

### Cholesky {#device-guide-family-chol}

@ref api_device_lapack_chol.

| Routine | Tiers |
| --- | --- |
| `potrf<UL, Tier>(ex, A, ws, live)` | `Reg<8>`, `Reg<16>`, `Reg<32>` (not complex<double>), `Cta<64>`, `Cta<128>`, `Blocked<32>` (complex<double>: `Blocked<16>`) |
| `potrs<UL, Tier>(ex, A, B, ws)`, `posv<UL, Tier>(ex, A, B, ws)` | `Blocked<32>` (posv complex<double>: `Blocked<16>`) |
| `potri<UL, Tier>`, `trtri<UL, DG, Tier>`, `lauum<UL, Tier>`, each `(ex, A, ws)` (`potri.hh`) | `Blocked<32>` |

### LU {#device-guide-family-lu}

@ref api_device_lapack_lu. `ipiv` is a `Vec` of `int` or `std::int64_t`, 1-based.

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
| `syevd<J, UL, Tier>(ex, A, W, ws, SyevdOptions<R>{}, live)` (as `syev`; divide and conquer with and without vectors, @ref algo_syevd) | `Blocked<32>` |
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

@ref api_device_sparse (`<batchlas/device/sparse.hh>`).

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

### Cholesky in your own kernel: potrf_own_kernel.cc {#device-guide-example-own-kernel}

No `launch` frame: a `WorkGroup<256>` kernel with its own `local_accessor` arena, its tier picked
from three that 256 items can drive ([Your own kernel and arena](#device-guide-own-kernel)).

\include device/potrf_own_kernel.cc

### LU solve for any n: getrs_any_n.cc {#device-guide-example-getrs}

`getrf` then `getrs` in one kernel, with off-diagonal pivots, on 256- and 64-item work-groups:
the tier `Blocked<32, l3::cfg::ForWidth<T, kW>>` sets the width
([work-group width](#device-guide-tiers)).

\include device/getrs_any_n.cc

### Symmetric eigenproblem for any n: syev_any_n.cc {#device-guide-example-syev}

`Cta<N>` runs one matrix per `SgpPartition<N>` (32 / N per work-group),
`Blocked<32, l3::cfg::ForWidth<T, kW>>` one per `WorkGroup<kW>`, here 256 and 64.

\include device/syev_any_n.cc

### Divide and conquer for any n: syevd.cc {#device-guide-example-syevd}

`Blocked<32>`, one matrix per `WorkGroup<256>`, fp64; its global workspace is about three times
`syev`'s.

\include device/syevd.cc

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

## Not provided as device routines {#device-guide-not-provided}

- `gesvdj` (one-sided Jacobi SVD) at any tier; use `gesvd`.
- The `syevx` driver: compose `sytrd`, `stebz` and `stein` in one kernel.
- The two-stage `syev` driver: `sy2sb` and `sb2st` are routines, the driver is host-only.
- Cta tiers of `potrs`, `posv` and `potri`.
- Lanczos (operator-based, host-only).

Why each is missing: [migration status](../design/device-la.md#device-la-migration-status).

## Known limitations {#device-guide-known-limitations}

- The tier-free routines do not check for 32-wide sub-groups ([requirements](#device-guide-device-requirements)).
- These Blocked tiers run at a fixed work-group size of 256 that an `Alg` does not change
  ([work-group width](#device-guide-tiers)): `potrf`, `potrs`, `posv`, `potri` (and its `trtri`,
  `lauum`), `sytrf`, `sytrs`, `sysv`, `sygst`, `sy2sb`, `gebrd`, `gesvd`, `ormbr`, `stedc`, `stebz`,
  `stein`, `bdsqr` and `bdsdc`. The sparse Blocked tiers run at 128.
- `getri`, `inv`, `geqrf`, `orgqr` and a standalone `ormqr` accept an `l3::cfg::ForWidth` preset,
  but no test runs them at a width other than 256.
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
