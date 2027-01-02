# Vendor independence {#design_vendor_independence}

> **Status:** current · checked 2026-10-29 against `src/select/vendor.hh`, the CMake files and `ci.yml`.

BatchLAS configures, builds, loads and runs with no vendor math library. This page covers what decides vendor use, the contracts every
public entry point keeps, the coverage instrument and the verification scripts.

## Vendor independence today

Two independent questions decide whether a call can reach a vendor library:

| axis | type | question it answers | where |
|---|---|---|---|
| device family | `Backend` | which SYCL runtime family the call is compiled for | `include/batchlas/blas/enums.hh` |
| library present | `BATCHLAS_HAS_<LIB>` | which third-party math library exists in this build | `cmake/BatchLASDependencies.cmake` → `batchlas/backend_config.h` |

- "NVIDIA GPU with no cuBLAS" is `Backend::CUDA` with `BATCHLAS_HAS_CUBLAS == 0`, not a new family.
- "NVIDIA GPU with no cuBLAS" is `Backend::CUDA` with `BATCHLAS_HAS_CUBLAS == 0`. Never test `B == Backend::CUDA` to mean "cuBLAS is here".
- `Backend::SYCL` (AdaptiveCpp Metal) has no vendor library.
- `-DBATCHLAS_ENABLE_VENDOR_BLAS=OFF` is the one switch over every vendor library. The three CUDA libraries are all-or-nothing.

The vendor library is the kernel family `vendor`. Without the library the first runnable native family runs; nothing runnable is a
`NoRouteError` whose message names the op, the scalar and the switch that restores it.

## The vendor gate

`src/select/vendor.hh` asks per **library group**, not per device family. An op names its group once
in `OpSpec::vendor` (`select::Lib`).

| predicate | `select::Lib` | ops | CUDA | ROCM | SYCL | NETLIB |
|---|---|---|---|---|---|---|
| `level3_vendor_available<B>` | `level3` | `gemm` `gemv` `trsm` `trmm` `symm` `hemm` `syrk` `herk` `syr2k` `her2k` | `kHasCudaVendor` | `ROCBLAS` | false | `kHasNetlib` |
| `factorization_vendor_available<B>` | `factorization` | `geqrf` `orgqr` `getrf` `getrs` `getri` `ormqr` | `kHasCudaVendor` | `ROCSOLVER` | false | `kHasNetlib` |
| `solver_vendor_available<B>` | `solver` | `potrf` `syev` `gesvd` | `kHasCudaVendor` | `ROCSOLVER` | false | `kHasNetlib` |
| `sparse_vendor_available<B>` | `sparse` | `spmm` | `kHasCudaVendor` | `ROCSPARSE` | false | `kHasNetlib` |
| — | `none` | `gesv`, `posv` (no vendor family) | — | — | — | — |

- `kHasCudaVendor` means cuBLAS, cuSOLVER and cuSPARSE are all there; `kHasNetlib` means LAPACKE and CBLAS are.
- rocBLAS has no `hemm`, `herk`, `her2k` or batched `symm`.

The vendor arm is an `if constexpr` on the same predicate, so with the library absent the vendor call is not compiled. Its `else` is
`select::no_vendor<B, T>(spec)`: a coverage `miss`, then `NoRouteError`. Non-op callers use the `*_vendor_or_throw` shims.

### The vendor gate: why the tile route predicate is per backend and scalar

Whether `sytrd_blocked`, `ortho` and `ormqr_blocked` swap a gemm for a level-3 tile kernel is
`select::level3_tile_substitution_enabled<B, T>`. A bare `true` is too wide in type (`syr2k` has no non-float tile route everywhere) and in
backend (the native level-3 kernels are wired only for CUDA and SYCL). Widening it changes ortho's and ormqr's choices, which are
unmeasured.

### The host-native gate

A vendor-free build's host queue (`Backend::NETLIB` with no LAPACKE/CBLAS) runs BatchLAS's own
kernels, the ones the GPU runs; nothing is skipped and no host reference code is added.

- CMake derives `BATCHLAS_HAS_HOST_NATIVE`: a host backend and a CPU SYCL target, without LAPACKE and CBLAS. The tiny kernels then keep
  their CPU images, which makes that build's device link long.
- `select::native_backend<B>` (compile time) is `native_gpu_backend<B> || (B == NETLIB && kHostNative)`. `select::natives_run_on(d)` (run
  time) is `d.is_gpu || (kHostNative && !d.has_vendor)`. In a build with netlib neither changes anything.
- gemm, gemv and spmm keep the rule `d.is_gpu || !d.has_vendor`: their kernels have a CPU image in every build.

An op adopts the gate in its `src/ops/<op>/<op>.cc` and changes both halves together. If only one
half changes, the op either compiles a route that `can_run` never admits, or admits a family whose
launch throws `internal_error`. The worked example is `syrk.cc`:

```cpp
// can_run
const bool native = select::native_backend<B> && select::natives_run_on(d) && homogeneous && ...;
// launch, each native arm
if constexpr (select::native_backend<B>) return <native kernel>; else throw batchlas::internal_error(...);
```

- **trsm, getrf, getri, getrs, gesv, geqrf, orgqr, ormqr, syev, gesvd and sygst** change only the run-time half, because their kernels are
  not templated on the backend or are compiled for NETLIB in every build. Their pivots are safe there: native getrf writes 1-based int64.
- **gesv's tiny tier** keeps its sub-group broadcast: the OpenCL CPU image of its local-memory pivot row solves float N = 32 wrongly.
- **gesvd Blocked** takes the unblocked gebrd on NETLIB and refuses a batch mask. gesvd's Jacobi and Cta stay GPU-only.
- **syev** runs `blocked` on the host. `two_stage`, `cta`, `cta_fused` and `jacobi` stay GPU-only: on the OpenCL CPU the 32-wide kernels return
  NaN or read out of bounds (2026-11-21, not localised). steqr runs steqr_wg there.
- **syevx** DirectSubset degrades to Direct. **stedc** runs the divide and conquer instead of `steqr_legacy`, whose rotation store would be
  37 GB at \f$n = 300\f$, batch 1024, double.

To verify an op, read its `BATCHLAS_COVERAGE_OUT` `reached` rows on `NETLIB` in a vendor-free tree.

## Vendor independence: headers keyed on the library axis

The math-library includes in `src/linalg-impl.hh` and the CUDA handle types are guarded by `BATCHLAS_HAS_<LIB>`, not by the family flag,
because a CUDA device with no math libraries is valid. `LinalgHandle<Backend::CUDA>` names the handles of the calling thread for the
queue's GPU, because the libraries bind a handle to one GPU and to one calling thread at a time. Symbols follow the same split; see
[runtime internals](runtime-internals.md#runtime-internals-vendor-tus-instantiate-only-vendor-symbols).

## The entry-point facade

Public definitions live in `src/ops/<op>/<op>.cc`; the vendor TUs define and instantiate only `backend::<op>_vendor<B, T>`. A public
definition in a vendor TU disappears with its library.

- **Instantiation is keyed on the device family.** An instantiation binds as hard as a definition.
- **Selection runs before the vendor-available test**: each op chooses first and throws second.
- **An op moves together with its `*_buffer_size` query**, or the two choose differently.
- **A native driver calls the public op**, passed in as a lambda, never a native kernel directly.

`scripts/facade_symbol_check.sh` verifies this by symbol: a forwarder left behind still compiles.

## Positional validators: reject only what no route can serve

Each positional (workspace-taking) entry point of `geqrf`, `orgqr`, `getrf`, `getrs`, `getri`, `potrf` and `trsm` has an
`<op>_validate_params`, run before selection. They throw `batchlas::invalid_argument`.

**Validate only what no kernel could serve.** A native `can_run` that rejects a shape steers the
choice to another family, usually `vendor`; it does not make the call invalid. The stricter checks live in the option and arena
overloads (`include/batchlas/blas/options.hh`).

| op | checked | not checked, and why |
|---|---|---|
| `potrf` | negative extents, squareness, `uplo` | a short non-empty `info` span silently becomes pool scratch (`detail::info_target`) |
| `geqrf` | negative extents | squareness and `m >= n` (tall panels are the point; the vendor serves wide views); `tau` length |
| `orgqr` | negative extents | `n <= m` (handed to a vendor); `tau` length |
| `getrf` | negative extents | squareness; pivot length |
| `getrs` | negative extents | \f$A\f$ square, `A.rows() == B.rows()`, batch, pivot length (a non-conforming pair goes to the vendor) |
| `getri` | negative extents of \f$A\f$ | squareness of \f$A\f$ and \f$C\f$, order and batch agreement, pivot length |

## Per-item info spans for potrf, getrf and getri

`info` on `potrf`, `getrf` and `getri` (and through them `posv` and `gesv`) is one `int32` per batch
item, 0 on success; above 0 it names the failing leading minor (`potrf`), the column where \f$U\f$ is
exactly singular (`getrf`) or the zero diagonal of \f$U\f$ (`getri`). An empty span means "not requested";
a short non-empty span is treated the same on the positional path and rejected on the option overloads. `info` is a separate inline
overload, not a defaulted parameter, because the `sig::` aliases behind `BATCHLAS_INSTANTIATE` are function types and cannot carry
defaults.

## Info spans on syev, gesvd and steqr: forwarder or default

`syev`, `syevx`, `gesvd`, `steqr`, `stedc` and every tier below them take a trailing `Span<int32_t> info`. Public `syev` and `gesvd` use an
old-arity inline forwarder, for the same `sig::` reason. `backend::syev_vendor`, `backend::gesvd_vendor` and the lower tiers use a defaulted
trailing parameter; a forwarder would be ambiguous with the primary there.

## Vendor independence: the coverage instrument

`src/select/coverage.hh` writes three kinds of row to `$BATCHLAS_COVERAGE_OUT.<pid>`. A symbol that
is present is not a kernel that runs.

| row kind | question | how produced |
|---|---|---|
| `linked` | is the kernel in this build | `coverage::static_table()`, reported for `float` |
| `reached` | did a call get there | `coverage::record_choice` from `select::run` |
| `miss` | nothing served the call | `select::throw_no_vendor_route` |

- `shape_class` buckets `max(m,n,k)` and `batch` by power of two, and rows are **first-writer-wins**: the `m`, `n`, `k`, `batch` columns can show
  another call's shape. Prove a particular shape ran with a deliberate break that fails only for it.
- Gated at run time. A compile-time switch is sound only if every TU in the process agrees: a test binary with its own weak resolver
  copy wrote zero `reached` rows.

## Verification tooling

| script | what it is for |
|---|---|
| `scripts/route_diff.sh capture` / `compare` | prove a change moved no selection decision; zero `reached` rows is a hard error. It applies no backend filter, so `AUTO` rows inflate diffs |
| `scripts/coverage_merge.sh` | merge the per-pid shards of a ctest run |
| `scripts/facade_symbol_check.sh` | public entry points are not defined in a vendor component |
| `scripts/rocm_syntax_check.sh` | `-fsyntax-only` the three ROCm vendor TUs; only `get_native` `<ext_oneapi_hip>` errors are expected |
| `scripts/register_probe.sh` | register and spill residency of the device link; gate on `0 bytes spill` and `resident::sm89_fits(regs, wg)` |
| `scripts/sass_parity.sh` | SASS parity of kernel pairs across two builds; verdicts pass, FAIL (exit 1) and A/B (exit 2); `--snapshot-check` compares with `tests/sass_snapshots/` |
| `scripts/check_kernel_entry_calls.py` | kernel bodies call no local lambda or view `operator()` directly (the DPC++ SemaSYCL kernel-body quirk); a `BATCHLAS_DEVICE_BODY` callee is the sanctioned invoker |
| `BATCHLAS_SELECT_TRACE=1` | print each decision and the runner-up |

## Vendor-free status

| | vendor-free CUDA | Metal (AdaptiveCpp, Apple GPU) |
|---|---|---|
| configure | `-DBATCHLAS_ENABLE_VENDOR_BLAS=OFF -DBATCHLAS_ENABLE_CUDA=ON` | preset `acpp-metal-tests` |
| CI | nightly `gpu-gate`: the build gates, the tests only report | not in CI |
| ledger | none | `tests/known-failures-acpp-metal.txt` |

Both build, link, load and run; the vendor-free CUDA suite is not green. Count the `NoRouteError`s by op and diff them with the failing
test names, not the passes.

## What is still open, architecturally

1. **The host path.** A CPU SYCL device must be correct, not fast.
2. **Vendor-only cells on a GPU:** `syr2k` complex<double>, `syrk` complex<double> beyond the `gram` range.
3. There is no Intel or oneMKL backend, and ROCm is reachable only through `rocm_syntax_check.sh`, so statements about it are unverified.
4. No run-time switch turns the vendor off; the build switch does.

Adding an op: [Adding entry points](../extending.md).
