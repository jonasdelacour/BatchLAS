# Build performance {#design_build_performance}

> **Status:** current · device-link numbers measured 2026-10-24 on the 2x RTX 4090 box (DPC++ at
> `/opt/dpcpp-cuda`, `spir64_x86_64,nvidia_gpu_sm_89`, -j8)

The build is SYCL device-link-bound: the shared library is the device-link unit, so one changed
object redoes `sycl-post-link`, ptxas and CPU AOT for its whole `.so`, and `-j` cannot shorten
that. Working rules (`-j8`, ccache, GPU-only trees): @ref dev_agent_guide §7; measured dead ends
are the §11 table.

## build performance: split components and the monolithic library {#build-performance-split-components-and-the-monolithic-library}

| `BATCHLAS_MONOLITHIC_LIBRARY` | Shape | Use |
| --- | --- | --- |
| `OFF` (default except macOS) | 16 component `.so` plus `batchlas_backends_cuda`/`_rocm` when built | development; an edit relinks only its component |
| `ON` (required on macOS, `release` preset) | one `batchlas` `.so` | release: one SONAME, one export set, no cross-`.so` cycles |

A monolithic `-j16` build takes 11m38s, 575 s of it the single link. A from-scratch `release` build is OOM-killed at `--parallel 8` on the 125 GB
box; use `--parallel 4`. `-fvisibility=hidden` applies only to a monolithic tree (@ref design_symbol_visibility).

## build performance: the umbrella header excludes device code {#build-performance-the-umbrella-header-excludes-device-code}

`<batchlas/blas/linalg.hh>` (and so `<batchlas.hh>`) includes neither `<batchlas/device.hh>`
(@ref guide_device_api) nor `<sycl/sycl.hpp>`; together they cost about 4.1 s per consumer
TU (measured before 2026-09-30, not re-measured).

- A consumer that needs `batchlas::device::*` includes `<batchlas/device.hh>` and builds with `-fsycl`.
- A consumer that passes a `sycl::queue` or `sycl::event` across the boundary includes
  `<batchlas/sycl_interop.hh>`, the one public non-device header that includes `<sycl/sycl.hpp>`.

**Both edges must stay cut.** The headers form a cycle, so restoring either include brings back the
whole umbrella. Consumers must configure with the same SYCL compiler (`docs/cpp-api.md`, "Building
against BatchLAS").

## build performance: device-link mechanisms

- **One module is the link floor.** `sycl-post-link -split=auto` cuts a library into modules, run `BATCHLAS_SYCL_LINK_JOBS` at a time. A module
  is never split, so the largest floors every relink of its library.
- **Global-offset twins are off.** DPC++ gives every kernel a `<name>_with_offset` twin that nothing launches.
  `BATCHLAS_SYCL_GLOBAL_OFFSET=OFF` halves posv_tiny's module; a kernel that used a SYCL 1.2.1 global offset would not see it.
- **No CPU AOT for GPU-only code.** `batchlas_extensions_level3`, `_posv` and `_gesv` are `NO_CPU_TARGETS` libraries. gemm's CPU image cannot be
  dropped: a vendor-free CPU queue runs it.
- **gemm shards.** gemm's reg and wide config rows are generated shard TUs (`BATCHLAS_GEMM_SHARDS`); a `static_assert` fails on a row with no shard.
- **No executable relinks.** `BATCHLAS_LINK_DEPENDS_NO_SHARED=ON` skips them and links with `-Wl,-z,now`, so a stale executable missing a removed
  symbol fails at load. `scripts/gate.sh` turns it off.
- **Private TMPDIR.** A killed DPC++ link leaves tens of GiB in `$TMPDIR`; `BATCHLAS_PRIVATE_TMPDIR=ON` gives each compile and link a fresh one.
- **`tuning_params.hh` fan-out.** Public-header default arguments are `0`, resolved inside the `.cc`, so an edit recompiles 11 objects, not 128.

## build performance: what is still slow

The sycl relink (194 s), the posv and gesv links (about 169 s each, one module), and header edits: about 280 of 318 objects include `matrix.hh`,
`settings`, `error`, `enums` or `workspace`. Seed a new tree instead of building it cold (`scripts/seed_build_tree.sh`, 9 s).
