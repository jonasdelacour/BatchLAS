# Device API: design record {#design_device_la}

> **Status:** current · checked 2026-11-22 against `include/batchlas/device/` for 1.0.0

Why `batchlas::device` looks the way it does. Executor, layout, algorithm and tier are compile-time types and the caller owns every barrier,
so a call compiles to the same GPU instructions as hand-written code; the host routes launch the same bodies. How to use the API: @ref guide_device_api. The
measurements: @ref perf_device_la.

## The rules {#device-la-the-rules}

- **Executor is a type.** `WorkGroup<WG,SG>` (with `RtGroup<Scope::Group, SG>`, the only executors
  with a work-group barrier), `Teams<WG,P,Order,SG>` (no barrier member: a barrier in a team region
  does not compile), `SubGroup<SG>`, `Partition<P,Masked,Impl>`, `Thread`, and `RtGroup<Scope,SG>`
  for a run-time width.
- **Layout is a type** (`Cyclic`, `RowFrag`, `ColPerLane`, `SgPerCol`, `Uniform`). Ops on the same
  executor and layout give an item the same elements, so they compose without a barrier.
- **Algorithm is a type.** A defaulted `Alg` parameter is chosen from (op, executor, trans); there is no run-time predicate on workspace,
  extents or sub-group size. `nrm2<Alg>` has **no default**: `Blue` costs several times the time of `Unscaled`
  ([measured](../perf/device-la.md#device-la-why-the-v1-layer-cost-performance)).
- **Tier is a type:** a run-time `if (n <= 32)` inside one kernel compiles both paths and the kernel carries the larger register count.
  `with_tier` therefore picks the tier on the host, and each tier is its own kernel.
- **Barriers belong to the caller.** An operand that needs cross-lane visibility is `Published<V>`, made
  only by `ex.publish(v)` (a barrier) or `assume_published(v)`. LAPACK-level ops are the exception: they
  are collective, read inputs visible on entry and end with a barrier, so results are visible on return.
- **Scalars are tags:** `One`, `Zero`, `NegOne`, `Scalar<T>`, `MaybeZero`. `beta = Zero` never reads the
  output. The host's run-time modes (uplo, side, trans, itype, job) are template parameters (C2).
- **Arithmetic policies** `arith::{Explicit, ExplicitInline, Native, Fma}` via `arith_t<Ops,T>`. Strict
  (1:1) ports use `Native` for bit identity; algorithm ports use `Explicit`.
- **Inline policy: take the attribute of the replaced code.** `BATCHLAS_DEVICE_INLINE` (always_inline) for leaf arithmetic and accessors;
  `BATCHLAS_DEVICE_HELPER` (plain inline) for ops that replace a plain-inline helper; `BATCHLAS_DEVICE_BODY` on lambdas passed to loop ops,
  which is also the sanctioned kernel-body invoker.
- **Call ops from the kernel lambda or a named function**, never first through a functor `operator()`
  or a local lambda: DPC++'s SemaSYCL mis-handles a kernel body entered that way
  (`kernel_entry_calls_tests` enforces it for in-tree kernels).
- **Reductions** expand packs; never `#pragma unroll` around a collective (stedc +40%, LDS 2-3x).
- **Floating-point shape is explicit where two targets must agree:** spell the `sycl::fma` the NVPTX build already forms.
- **Placement:** one implementation of everything. A helper is core (`include/batchlas/device/*.hh`) even with one user; only an op's own LAPACK
  routine lives in `include/batchlas/device/lapack/<routine>.hh`. Nothing under `src/` defines into `batchlas::device`
  (`device_placement_tests`).
- **Public surface:** the compatibility promise covers the members of the `api_device` child groups except @ref api_device_lowlevel.

## Conventions C1 to C11 {#device-la-conventions}

- **C1 Names** are netlib's, lower case, one for every scalar type. Overloads differ only in the operand kind.
- **C2 Template parameters:** modes in netlib order (enums), then `Tier`, `Cfg` or `Alg`, then `Ops`,
  `Scope` and deduced ones: `ormqr<Side::Left, Transpose::ConjTrans, Tier>`.
- **C3 Arguments:** `(ex, operands in netlib order, free sizes, ws, opts, live)`. BLAS puts alpha before its
  product and beta before the output. Out-of-place trmm is `trmm_out`.
- **C4 Operands** are views: `Mat`, `Vec`, `ItemMat`, `Frag`, `LaneVec`.
- **C5 Executor:** the tier's own, built as `Ex ex{it}`. Indices and sizes are `int`.
- **C6 Tiers** name where the matrix lives: `Reg`, `Cta`, `Blocked`.
- **C7 Workspace:** `const Workspace& ws`, sized by `buffer_size<Routine, Tier, T>(extents...)` only.
- **C8 Return:** LAPACK routines return `int info`, the same on every item; BLAS returns `void` or a reduced
  value. Options are `<Op>Options` structs with defaults.
- **C9 Dead slots:** a packed tier takes a trailing `bool live`. A dead slot still calls, reads and writes
  nothing, and returns 0.
- **C10 Tags:** policies live in `alg::`, `arith::` and `epi::`, reductions in `reduce_op::`.
- **C11 Style:** `class` template parameters, the executor is `ex`, lower-case run-time names.

## The SASS-parity gate {#device-la-the-sass-parity-gate}

`scripts/sass_parity.sh --base <build> --cand <build> --lib <target> [--mode strict|algo]` pairs kernels
across two builds and compares per kernel REG, STACK, LMEM, static SMEM, instruction count and an 18-class
histogram from `cuobjdump`. Exit 0 pass, 1 fail, 2 "A/B" (a run-time A/B decides), 77 no NVPTX image. `--identical` hashes each kernel's SASS text
instead.

| Rule | strict (1:1 port) | algo (algorithm change) |
| --- | --- | --- |
| BAR SHFL LDS STS LDG STG | equal | BAR <= base |
| REG | <= base + 2 | <= base + max(2, 5%) |
| Total instructions | +-3% | +-10% |
| FMA | >= base | >= 0.9 x base |
| Blocks/SM | any change: A/B | decrease fails, increase A/B |
| Run time (median cand/base) | <= 1.02 | A/B required |

Both modes fail new LDL/STL/STACK/LMEM, more SMEM, a new PTX call into `batchlas::device` or
`__mulsc3`-style helpers, and more generic LD/ST. `sass_parity_tests` runs the rule self-test, then checks each committed snapshot in
`tests/sass_snapshots/`; refresh one with `--snapshot-write` when a reviewed change moves it.

## What is not a device op {#device-la-migration-status}

gesvdj, the syevx and two-stage drivers, the Cta tiers of potrs, posv and potri, and Lanczos are launched from the host. Accepted exceptions
to the gate are on @ref perf_device_la.

## Open debts {#device-la-open-debts}

- clang 24 drops `[[intel::max_work_group_size]]` (`BATCHLAS_LAUNCH_BOUNDS`, `include/batchlas/device/detail/kernel_attrs.hh`):
  port it to the `max_work_group_size` kernel property before moving off clang 22.
- The routines without a tier (`larft`, `larfb`, the in-group Level 3) and the Blocked tiers that
  reach `larft` or `sy2sb` need 32-wide sub-groups and check nothing at run time
  ([known defects](known-defects.md#unverified-candidates)).
- `ortho` and `ritz_values` have a `tier_info` but no `tiers<>` list, so `tiers_t`, `with_tier` and
  `tier::upto` do not compile for them; the caller names the tier.
- Some headers do not yet follow the conventions: raw pointers instead of views in `geqr2_reg`, `larfb_from_panel` and `getf2_panel_device` (C4),
  an `nd_item` beside `ex` in the `gebrd` Cta tier (C5), no `buffer_size` for the in-group Level 3 (C7), `iluk_factorize` takes its options
  before `ws` (C8).
