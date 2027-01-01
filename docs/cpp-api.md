# The BatchLAS C++ API {#guide_cpp_api}

> **Status:** current · checked against `include/batchlas/` on 2026-10-29

Matrices are column-major and batched, every call enqueues work and returns immediately, and the
backend, the workspace and the device all come from the `Queue`. This page teaches that model and
its traps. Signatures, parameters and preconditions are in the API reference (@ref api_reference);
environment variables in @ref design_environment, exceptions in @ref design_error_model, spelling
rules in @ref design_api_conventions.

## The short version

```cpp
#include <batchlas.hh>                        // umbrella header
using namespace batchlas;

int main() {
    const int n = 128, batch = 512;

    Queue ctx(Device::default_device());      // backend resolved from the device
    Matrix<float> A(n, n, batch), B(n, n, batch), C(n, n, batch);

    A.fill_random(ctx, /*hermitian=*/false, /*seed=*/1);
    B.fill_random(ctx, /*hermitian=*/false, /*seed=*/2);

    gemm(ctx, A, B, C, {.alpha = 2.0f});   // C := 2 A B
    ctx.wait();                               // nothing is readable before this

    float c00 = C(0, 0, 0);                   // Matrix owns USM shared memory
}
```

Everything is in namespace `batchlas`, and nothing is declared at global scope. Defining
`BATCHLAS_GLOBAL_NAMES` before the first BatchLAS include re-exports `Queue`, `Device`, `Event`,
`Span`, `UnifiedVector`, `BumpAllocator` and their neighbours at global scope, for code written
against the 1.0 default (the migration note is in the [changelog](changelog.md));
`BATCHLAS_NO_GLOBAL_NAMES` is still accepted and wins. `Matrix` and `MatrixView` default to
`<float, MatrixFormat::Dense>`; spell the format only when it is not `Dense`.

### Building and installing BatchLAS

Build the library and every consumer with the same SYCL compiler: DPC++ (developed with intel/llvm
built with `--cuda`) or AdaptiveCpp (`-DBATCHLAS_SYCL_IMPL=ACPP`). The host backend needs LAPACKE
and CBLAS; the CUDA backend the CUDA toolkit. CMake 3.17+ for BatchLAS, 3.21+ for a consumer.

```bash
git clone https://github.com/jonasdelacour/BatchLAS.git && cd BatchLAS
make install PREFIX="$HOME/inst"              # <prefix> below; `make help` lists the knobs
```

The root `Makefile` runs the `release` preset (`release-metal` on macOS) and finds a DPC++ on
`PATH`, in `/opt/dpcpp-cuda` or in oneAPI's default prefix; `CMAKE_ARGS=-DCMAKE_CXX_COMPILER=...`
picks another. The same build by hand:

```bash
cmake -S . -B build \
      -DCMAKE_CXX_COMPILER=/opt/dpcpp-cuda/bin/clang++ \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DBATCHLAS_BUILD_TESTS=OFF
cmake --build build -j"$(nproc)"
cmake --install build --prefix "$HOME/inst"   # <prefix> below
```

Every option and preset: @ref guide_build.

### Building against BatchLAS

**Configure the whole consuming project with the compiler BatchLAS was built with.** GCC and
clang < 16 compile the headers, then fail at link with undefined references to
`batchlas::Matrix<...>` constructors (they mangle C++20 requires-clauses differently). A
translation unit that writes no kernels may use another clang >= 16 instead (`clang++` 20 and 21
were checked; @ref consumer_example). The package warns for GCC and clang < 16, prints one status
line for another clang >= 16 (host calls link; kernels of your own still need the build's
compiler), and `-DBATCHLAS_REQUIRE_MATCHING_COMPILER=ON` makes any mismatch an error.

The package sets no C++ standard: pick C++20 or later yourself, with `CMAKE_CXX_STANDARD` or a
`-std` flag (never both: AdaptiveCpp rejects two `-std` flags). A `CMAKE_CXX_STANDARD` below 20 is
a configure error.

```cmake
cmake_minimum_required(VERSION 3.21)
project(my_app CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(BatchLAS 2.0 CONFIG REQUIRED)    # any 2.x; no COMPONENTS
add_executable(my_app main.cc)
target_link_libraries(my_app PRIVATE BatchLAS::batchlas)
```

```bash
cmake -S . -B build -DCMAKE_CXX_COMPILER=/opt/dpcpp-cuda/bin/clang++ -DCMAKE_PREFIX_PATH=<prefix>
cmake --build build
LD_LIBRARY_PATH=/opt/dpcpp-cuda/lib:<prefix>/lib ./build/my_app
```

@ref consumer_example (`examples/consumer/`) is this project, runnable.

Without CMake, the install's `lib/pkgconfig/batchlas.pc` gives the compiler and one line of flags:

```bash
export PKG_CONFIG_PATH=<prefix>/lib/pkgconfig
$(pkg-config --variable=cxx batchlas) -std=c++20 main.cc $(pkg-config --cflags --libs batchlas) -o my_app
./my_app
```

Unlike the CMake package, its `Cflags`/`Libs` carry the SYCL flags and the device targets the
library was built with (your own kernels then run on the same devices), and an rpath to
`<prefix>/lib` and the DPC++ runtime. They carry no `-std`: name C++20 or later yourself, once.
DPC++ still loads its device adapters (`libur_adapter_cuda.so`) from `LD_LIBRARY_PATH`: without
`LD_LIBRARY_PATH=/opt/dpcpp-cuda/lib` the program starts and finds no device. AdaptiveCpp needs
neither variable.

For AdaptiveCpp multipass CUDA (`cuda:sm_XX`) neither the `.pc` nor `BatchLAS_SYCL_COMPILE_OPTIONS`
names the CUDA toolkit the library was built with: your acpp uses its configured
`default-cuda-path`, or the `--acpp-cuda-path=<12.x toolkit>` you pass.

- `BatchLAS::batchlas` is the only target. On Linux it propagates `-Wl,--no-as-needed`; keep it if
  you override the link line.
- A translation unit that only calls the documented API needs no SYCL flags. One that includes
  `<sycl/sycl.hpp>` or `<batchlas/sycl_interop.hh>`, or writes kernels, passes `-fsycl
  -fsycl-targets=...` itself, plus `"SHELL:${BatchLAS_SYCL_BACKEND_OPTIONS}"` when the package's
  targets are plain `nvptx64-nvidia-cuda` (otherwise your kernels build for sm_75).

### The device API without building BatchLAS

The in-kernel API (`<batchlas/device.hh>`, `<batchlas/device/...>`, @ref guide_device_api) is
header-only. Point the compiler at a checkout and add your usual SYCL flags; nothing is
configured, installed or linked:

```bash
git clone https://github.com/jonasdelacour/BatchLAS.git
clang++ -fsycl -fsycl-targets=nvidia_gpu_sm_89 -std=c++20 -I BatchLAS/include my_kernel.cc  # DPC++
acpp --acpp-targets=generic -std=c++20 -I BatchLAS/include my_kernel.cc                       # AdaptiveCpp
```

`<batchlas/config.hh>` uses a build's or install's generated configuration when one is on the
include path, and otherwise derives it from the SYCL implementation's headers
(`BATCHLAS_HEADER_ONLY` is then 1). Override any value with `-D`:

| Macro | Header-only default | Set it when |
| --- | --- | --- |
| `BATCHLAS_DEVICE_NO_VECTOR_TYPES` | `0` | `1` for AdaptiveCpp's Metal target (Apple GPUs) |
| `BATCHLAS_SYCL_IMPL_ACPP` | `1` under AdaptiveCpp, else `0` | never, normally |
| `BATCHLAS_ACPP_SLM_OPTIN` | `0` | your AdaptiveCpp takes the local-memory opt-in (library builds probe it) |

AdaptiveCpp kernels that multiply or divide `std::complex` also need
`-include BatchLAS/src/sycl/annexg_complex.hh` (an install has it at
`<prefix>/include/batchlas/acpp/annexg_complex.hh`). The host API (`<batchlas.hh>`, `Queue`,
`Matrix`) still needs the built library. `device_header_only_tests` builds `examples/device/` and
every public device header this way.

## Versioning and compatibility

BatchLAS follows [Semantic Versioning](https://semver.org): within one major version, code
written against the covered surface below keeps compiling, and a program linked against an earlier
2.x keeps running against a later 2.x built with the same compiler (the same-compiler rule above).
A minor release only adds; a patch release only fixes. Nothing checks the ABI mechanically yet:
the promise is kept by review.

| Query | Gives |
| --- | --- |
| `<batchlas/version.hh>` (included by `<batchlas.hh>`, header-only) | `BATCHLAS_VERSION_MAJOR`, `_MINOR`, `_PATCH`, `BATCHLAS_VERSION_STRING` |
| `find_package(BatchLAS 2.0 CONFIG)` | any installed 2.x at or above 2.0; refuses 1.x and 3.x. `BatchLAS_VERSION` is the full number |
| `pkg-config --modversion batchlas` | the full number |
| `batchlas.__version__` (Python) | the full number of the library the module was built with |
| the SONAME | the major: `libbatchlas*.so.2`, `libbatchlas*.2.dylib` |

**Covered** (every installed header is in one of these two lists):

- `<batchlas.hh>` and the API it declares in `namespace batchlas`. That includes `Device`, `Event`,
  `Queue`, `Span`, `UnifiedVector` and `WorkspaceLease`, which it reaches through
  `<batchlas/util/sycl-device-queue.hh>`, `sycl-span.hh`, `sycl-vector.hh` and `workspace.hh`: the
  names are covered, those four `util/` paths are not (include `<batchlas.hh>`).
- The headers under `<batchlas/blas/>`.
- `<batchlas/error.hh>` (the exception types and what they derive from) and
  `<batchlas/no_route.hh>` (`NoRouteError`, `Op`, `ScalarKind`; a minor release may add an `Op`).
- `<batchlas/settings.hh>`, `<batchlas/version.hh>`, and `<batchlas/sycl_interop.hh>` (the four
  functions in [Interop](#interop-with-cuda-and-with-your-own-sycl) below).
- `<batchlas/config.hh>`: including it, and the three override macros in
  [the header-only table](#the-device-api-without-building-batchlas).
- The device API, `<batchlas/device.hh>` and `<batchlas/device/...>`: the members of the child
  groups of @ref api_device (launch, executors, operands, arithmetic, BLAS levels 1 to 3, the
  LAPACK groups and sparse), except @ref api_device_lowlevel.
- The names the Python module `batchlas` and `batchlas.linalg` export.

**Not covered** (may change in any release, minor or patch):

- `<batchlas/internal/...>`: installed because public headers include them, not API.
- In the device headers: the members of @ref api_device_lowlevel, anything in `batchlas::device`
  that is in no child group of @ref api_device, `<batchlas/device/detail/...>` and
  `batchlas::device::detail`.
- The other `<batchlas/util/...>` headers: `env.hh`, `mempool.hh` (`BumpAllocator`),
  `group-collectives.hh`, `group-invoke.hh`, `kernel-heuristics.hh`, `miniacc.hh` and
  `sycl-local-accessor-helpers.hh`, the library's and the benchmarks' own helpers.
- The generated `<batchlas/backend_config.h>` and `<batchlas/export.hh>` (read them through
  `<batchlas/config.hh>`) and AdaptiveCpp's `<batchlas/acpp/annexg_complex.hh>` (the package adds
  its `-include` itself).
- `<batchlas/tuning_params.hh>` and the kernel selection rules: which route runs, and with it
  the speed and the last bits of a result, can change in any release.
- The `BATCHLAS_*` tuning environment variables and the `BATCHLAS_<OP>_ROUTE` route spellings (a pin
  that no longer names a route throws; @ref design_environment lists them).

Not installed: `<batchlas/verify/...>`, `<batchlas/util/minibench*.hh>`,
`<batchlas/util/bench_structured.hh>` and the rest of the benchmark tooling. Anything not listed as
covered is outside the promise. The ROCm backend is unsupported (code paths only; never built or
run).

## Devices and queues

A `Queue` names the device, carries the backend, owns a workspace arena and orders the work.
`Device::default_device()` is the first GPU, else the first CPU, else the host device.

```cpp
Queue ctx(Device::get_devices(DeviceType::GPU).at(1));   // the second GPU
Queue cpu("cpu");                                        // "cpu", "gpu", "accelerator"
Queue host(device, Backend::NETLIB);                     // backend pinned
Queue sibling(ctx, /*in_order=*/true);                   // ctx's SYCL context and device
```

- A `Queue` is movable, not copyable, and belongs to one thread
  ([Synchronisation and threading](#synchronisation-and-threading)).
- In-order is the default and is what makes an arena-backed workspace free; on an out-of-order
  queue pass your own workspace spans.
- **The first call costs about half a second, once per process.** Which call pays depends on the
  build and the route. On an RTX 4090 at batch 128, a DPC++ build's first cuBLAS `gemm` took
  570 ms and later ones 0.3 ms. A vendor-free AdaptiveCpp build's first blocked `potrf` took
  620 ms, and its first `Queue` 70 ms; a second `Queue` cost nothing. Only `gemm` and `potrf` were
  measured, so treat any op's first call as possibly slow. Make one representative call before you time
  anything or enter a latency-bound loop.

## What the operations compute

An empty problem is a no-op: a batch of 0, and \f$n = 0\f$ for every operation on square matrices, for
which a requested `info` reads 0. `gesv` and `posv` with no right-hand side still factor `A`.

Every entry point is batched and applies one operation to every item; **all matrix arguments of
one call must have the same batch size**. What each call computes and writes is in its group:
@ref api_blas2, @ref api_blas3, @ref api_factorizations, @ref api_qr, @ref api_eigen,
@ref api_svd, @ref api_sparse. `W` and `S` are the real counterpart of `T`.

**Pivots** are 1-based `int64_t` at every public boundary: item \f$b\f$'s pivot \f$i\f$ is
`pivots[b * min(m, n) + i]` on every backend and route of `getrf`, `gesv`, `sytrf` and `sysv`,
`getrs`, `getri` and `sytrs` read them so, the `MatrixView` pivot checks and
`verify::getrf_pivots` take the same width, and the device API accepts it beside `int`. This is
the convention of oneMKL's SYCL `getrf_batch` and the cuSOLVER 64-bit API (`cusolverDnXgetrf`),
so a pivot span passes between them and BatchLAS without a conversion.

> **Warning:** `trmm` and `getri` write a second operand (`C`) and leave the input alone, unlike
> reference `?trmm`; `trsm` is in place. `syrk`, `herk`, `syr2k` and `her2k` write only the `uplo`
> triangle of `C`; mirror it with `C.symmetrize(ctx, uplo)` (`hermitize` for `herk`/`her2k`)
> before using it as a full matrix.

### trsm: alpha follows the matrices {#trsm-alpha-moved-next-to-the-matrices}

Positionally, `alpha` is argument 4, as in `trmm`: `trsm<B>(ctx, A, B, alpha, side, uplo, trans,
diag)`. The old alpha-last order is a `= delete` overload, so it fails to compile.

### Which type each parameter takes {#which-type-each-parameter-takes}

- **Matrices** take `Matrix<T>` or `MatrixView<T>`, mixed freely. A `Matrix` is a `MatrixView`;
  pass `.view()` only to a generic (`auto`) parameter, which would otherwise copy.
- **Vectors** (`gemv`'s `x`, `y`; the extension surface's per-item vectors) take `VectorView<T>`;
  `Vector<T>` is one.
- **Flat arrays** (`W`, `S`, `tau`, `pivots`, `info`, workspaces) take `Span<T>`;
  `UnifiedVector<T>` converts implicitly. `VectorView` and `Span` do not interconvert: a strided
  view demoted to a span would read the wrong elements.

> **Warning:** write `Vector<T>(size, batch_size, Stride{s}, Inc{i})`; the bare-int forms are
> deleted, because a swapped `inc`/`stride` pair fits the same buffer and reads wrong elements.

## Options are structs with defaults

```cpp
gemm(ctx, A, B, C, {.alpha = 2.0f, .transA = Transpose::Trans});
syev(ctx, A, W, {.jobz = JobType::NoEigenVectors});
gemm(ctx, A, B, C);                         // every option at its default
posv(ctx, A, B, {.uplo = Uplo::Upper});     // solvers lease their own workspace
sygvd(ctx, A, B, W);                        // A x = lambda B x
syevx(ctx, A, W, /*neigs=*/4);              // four extremal eigenvalues
```

The structs are in @ref api_options. Defaults: `alpha = 1`, `beta = 0`, `side = Left`,
`uplo = Lower`, `trans = NoTrans`, `diag = NonUnit`, `jobz = EigenVectors`.

> **Warning:** every `uplo` defaults to `Uplo::Lower`. Fill the upper triangle and call `potrf` or
> `syev` with default options and the lower one is factorised, with no report.

- The transpose field is `transA`/`transB` on `gemm` and `gemv`, `trans` elsewhere.
- `herk`, `her2k` and `hemm` on real matrices run `syrk`, `syr2k` and `symm`, so one spelling serves
  every type.
- When you also pass a workspace, write `PotrfOptions{}`, never a bare `{}`
  ([why](design/api-conventions.md#api-conventions-the-bare-braces-potrf-trap)).
- `SyevxParams` is the `params` field of `SyevxOptions`. The other `*Params` structs
  (`SteqrParams`, ...) belong to positional entry points with no option-struct spelling; read the
  declaration for their position.

### Which spelling each entry point takes {#which-spelling-each-entry-point-takes}

- **Option struct, backend from the queue:** the dense BLAS calls and `spmm`; `gesv`, `posv`,
  `sysv`, `potrf`, `potrs`, `potri`, `sytrf`, `sytrs`, `getrs`; `syev`, `syevx`, `sygst`, `sygvd`,
  `syfn`, `ormqr`, `gesvd`, `ortho`. The options can be left out, and the workspace is leased.
  `potrf`, `getrs`, `syev`, `ormqr`, `gesvd` and `ortho` also take your own workspace after the
  options; the others take it in their positional spelling.
- **No options:** `getrf`, `getri`, `geqrf`, `orgqr` and `inv` lease their workspace
  (`getrf(ctx, A, pivots)`); `gtsv`, `pttrf`, `pttrs` and the band routines need none.
- **Positional with a workspace span:** the building blocks of the eigen and SVD solvers (`steqr`,
  `stedc`, `bdsqr`, ...); lease the span yourself ([Workspaces](#workspaces-come-from-the-queues-arena)).
- **Explicit `f<Backend, T>(...)` only:** entry points whose template arguments cannot be deduced,
  such as `tridiagonal_solver_buffer_size` and the `random_*_with_log10_cond_metric` generators.

`T` is deduced from the matrices, never from the option struct.

## Data layout and memory

### Column-major, always {#column-major-always}

Element `(i, j)` of batch item `b` of a dense view `V` lives at
`V.data_ptr()[b * V.stride() + j * V.ld() + i]`, counted in elements. `ld = 0` means `rows` and
`stride = 0` means `ld * cols`; `Matrix(rows, cols, batch)` is packed and unpadded. Access is
`M(i, j, b)`; the batch index is required. Layout rules: @ref design_matrix_model.

> **Warning:** `stride = 0` is the packed default, not cuBLAS's broadcast; BatchLAS has no
> broadcast operand. The batch count is the *sixth* `MatrixView` argument, so
> `MatrixView<float> V(p, n, n, batch)` sets `ld = batch` and throws.

A view can carry a per-item batch mask; see @ref design_masked_batches.

### Row-major source data {#row-major-source-data}

For `gemm`, swap the operands (\f$C^T = B^T A^T\f$): no copy.

```cpp
// Row-major A (m x k), B (k x n), C (m x n), packed, in USM at pa/pb/pc.
MatrixView<float> At(pa, k, m, k), Bt(pb, n, k, n), Ct(pc, n, m, n);
gemm(ctx, Bt, At, Ct, GemmOptions<float>{});  // C = A B, row-major
```

Otherwise adopt the buffer packed and convert; `to_row_major()` converts back. Both synchronise.

```cpp
Matrix<float> A(Span<const float>(src, size_t(rows) * cols), rows, cols, /*ld=*/0);
auto col_major = A.to_column_major();     // or to_column_major(row_pitch) for a padded source
```

### Where the memory has to live: the USM contract {#where-the-memory-has-to-live-the-usm-contract}

**Every pointer given to `MatrixView` or `Span` must be device-accessible for the queue's
backend.** Queue-dispatched entry points check each pointer and throw
`batchlas::invalid_argument`; the explicit `f<Backend, T>(...)` spellings do not, and a host
pointer there aborts the process (check with `Queue::is_device_accessible(ptr)`).

Accepted on a GPU: `sycl::malloc_device`/`_shared`/`_host`, `cudaMalloc`, `cudaMallocManaged`.
Not: `malloc`, `new`, `std::vector`. A CPU device accepts host memory, so test on the device you
ship on.

`Matrix` owns USM shared memory, readable from the host. Load host data with the copying
constructor `Matrix<float>(Span<const float>(...), rows, cols, ld, stride, batch)`, whose
`(ld, stride)` describe the source. For device-resident data, wrap `sycl::malloc_device` memory
(from `batchlas::sycl_queue(ctx)`) in a `MatrixView` and pass its `data_ptrs` array (`T**`,
length `batch`): without it, batched vendor calls that need one throw `batchlas::invalid_argument`.

> **Warning:** `Random`, `fill_random` and the other random fills default to seed **42** and are a
> pure function of `(seed, index)`: two default-seeded operands are bit-identical.

### The CSR non-zero count has its own type {#the-csr-non-zero-count-has-its-own-type}

```cpp
Matrix<float, MatrixFormat::CSR> S(rows, cols, NonZeros{nnz}, batch_size);
```

`NonZeros{}` is a per-item **capacity**. `nnz()` is that stride, `nnz(b)` what item `b` stores
(read from its row offsets) and `nnz_capacity()` the slots allocated; on a heterogeneous batch,
loop to `nnz(b)`.

## What gets thrown {#what-gets-thrown}

Every exception BatchLAS raises is a `batchlas::` type from `batchlas/error.hh`, deriving from both
the matching `std::` exception and the tag base `batchlas::exception` (which has no `what()`; use
`e.message()`).

```cpp
try {
    syev(ctx, A, W.to_span());
} catch (const batchlas::workspace_error& e) {   // re-query *_buffer_size or halve the batch
} catch (const batchlas::exception& e) {         // anything BatchLAS diagnosed
} catch (const std::exception& e) {              // plus std::bad_alloc and sycl::exception
}
```

| class | means | retry helps? |
| --- | --- | --- |
| `invalid_argument`, `out_of_range` | The call violates the contract (shape, batch size, short span, non-USM pointer, index). | No. |
| `unsupported` | Nothing in this build on this device serves the request. | With another pin, backend, type or shape. |
| `device_error` | The device or vendor runtime failed. | Sometimes. |
| `workspace_error` | Scratch too small, or the arena ran out. | Yes. |
| `convergence_error` | Iteration or factorisation failed. | Prefer the per-item `info` spans. |
| `internal_error` | BatchLAS is inconsistent. | No; report it. |
| `api_misuse` | Wrong state: a `Queue` used from another thread, `configure()` after a `Queue` exists. | No. |
| `NoRouteError` (`<batchlas/no_route.hh>`) | No kernel in this build serves the call (typically a vendor-free build). | Not in this build. |

`std::bad_alloc` and `sycl::exception` are outside the hierarchy; device-side errors surface at
`ctx.wait_and_throw()`, not at the enqueuing call.

### Per-item status

`potrf`, `getrf`, `getri`, `inv`, `gesv`, `posv`, `potri`, `sytrf`, `sysv`, `gtsv`, `pttrf`,
`gbtrf`, `pbtrf`, `sygvd` and the eigen/SVD routines take an optional `Span<int32_t> info`, one
entry per batch item, LAPACK convention (`0` good). It is the `info` field of the option struct, and
a trailing parameter of the calls without one and of the positional spellings. Empty (the default)
costs nothing; a non-empty span shorter than the batch throws. `info` flags only an exactly singular
(or not positive-definite) item: a near-singular one reports `0`, so check the residual
when inputs are not known to be well-conditioned.

```cpp
UnifiedVector<int32_t> info(batch);
getrf(ctx, A, pivots.to_span(), info.to_span());
ctx.wait();
if (info[37] != 0) { /* item 37 is singular */ }
```

### Convergence status: `syev`, `syevx`, `gesvd`, `steqr`, `stedc` {#convergence-status-syev-syevx-gesvd-steqr-stedc}

Without `info`, a non-converged item is invisible: the call and `ctx.wait()` return normally. The
span is an **accumulator**: the called entry point zeroes it and nested solves only raise it, so
poison it with `-1` first if the check must be honest.

## Synchronisation and threading

Every entry point enqueues and returns an `Event`. Outputs are not readable until `e.wait()`,
`ctx.wait()` or `ctx.wait_and_throw()` (which also rethrows asynchronous errors). A fresh `Matrix`
is uninitialised, not zeroed.

**A `Queue` is single-threaded.** Its arena and event chain are unsynchronised, and its members
throw `batchlas::api_misuse` from any thread but the one that built it. Use one per thread; to move
one, call `attach_to_current_thread()` from the new owner.

## The backend comes from the Queue

`Backend::Auto` resolves once from the device vendor: `CUDA` on NVIDIA, `ROCM` on AMD, `SYCL`
(native kernels only) on other GPUs, `NETLIB` (host LAPACK) otherwise. `ctx.backend()` returns it;
`Queue(device, Backend::NETLIB)` or `ctx.set_backend(...)` pins it, and an unavailable backend
throws `batchlas::unsupported`. For a compile-time backend use `with_backend`:

```cpp
with_backend(ctx, [&](auto Back) {
    constexpr Backend Bk = Back.value;
    gemm<Bk>(ctx, A, B, C, 1.0f, 0.0f, Transpose::NoTrans, Transpose::NoTrans);
});
```

The backend does not pick the kernel. Each op chooses a native kernel family or `vendor` among
the families whose correctness predicate admits the call: by fixed rules on a CPU queue, and by timing
the likeliest ones on your own calls on a GPU queue ([rules and race](design/rules-and-race.md)).
`BATCHLAS_<OP>_ROUTE=<spelling>` pins one (a bad pin throws) and `BATCHLAS_SELECT_TRACE=1` prints
each choice. Design: [flat kernel selection](design/flat-kernel-selection.md); families per op:
@ref op_kernels.

## Configuration {#configuration}

Everything BatchLAS reads from the environment is parsed once into `batchlas::settings()`
(`<batchlas/settings.hh>`, @ref api_config); the variables are listed in @ref design_environment.

```cpp
Settings s = batchlas::settings();
s.routing.route("gemm") = EnvValue::of("native");
batchlas::configure(s);                     // before the first Queue
```

- On/off variables accept `1`/`0`, `true`/`false`, `on`/`off` and `yes`/`no` in any letter case; an
  empty or unrecognised value means the default.
- `configure()` after any `Queue` exists throws `batchlas::api_misuse`.
- Code that changes the environment mid-process must call `batchlas::detail::reload_settings()`
  (`ScopedEnvVar` does), and must not do it between a `*_buffer_size()` query and its call.
- Variables that remove a safety check (`BATCHLAS_SKIP_POINTER_CHECKS`,
  `BATCHLAS_LATRD_GRID_FORCE_UNSAFE`, `BATCHLAS_BLAS_HEALTH=off`) are ignored, with a warning,
  unless the build sets `-DBATCHLAS_ALLOW_UNSAFE_ENV=ON` (the `dev*` presets do, `cuda` and
  `release` do not).

## Workspaces come from the queue's arena {#workspaces-come-from-the-queues-arena}

Omit the workspace and the call leases scratch from the queue's arena, sized by its
`*_buffer_size`. To own it, size and pass a span:

```cpp
with_backend(ctx, [&](auto Back) {
    constexpr Backend Bk = Back.value;
    UnifiedVector<std::byte> ws(potrf_buffer_size<Bk, float>(ctx, A, Uplo::Lower));
    potrf<Bk, float>(ctx, A, Uplo::Lower, ws.to_span());
    ctx.wait();                                // ws must outlive the kernels
});
```

- A `*_buffer_size` query reads only shapes: a view over a null pointer, built before the
  operands are allocated, sizes the same as the real one.
- The arena keeps its peak; `ctx.trim_workspace()` frees it when no lease is outstanding.
- Pass your own span on an out-of-order queue or a sibling queue; never one backed by a local
  `UnifiedVector` that dies before the kernels run.

Lifetime rules: @ref design_workspace.

## Interop with CUDA and with your own SYCL

`Queue::native_handle()` returns the native stream (`cudaStream_t` on CUDA, `hipStream_t` on HIP,
else `nullptr`); it belongs to the `Queue`. Work you push to it runs after BatchLAS's; call
`ctx.create_event_after_external_work()` to make BatchLAS wait for yours.

A `host_task` you submit through `sycl_queue(ctx)` is ordered like any other work. On DPC++ a call
that uses a vendor library (cuBLAS, cuSOLVER, cuSPARSE, rocBLAS, ...) blocks the calling thread
while such a task, or work queued behind one, is pending.

`<batchlas/sycl_interop.hh>`, the one header that includes `<sycl/sycl.hpp>`, provides
`sycl_queue(ctx)`, `sycl_event(e)`, `event_from_sycl(ev)` (pass to `ctx.enqueue`) and
`queue_from_sycl(context, device, in_order)`, which builds a `Queue` in your SYCL context so USM
from that context is used zero-copy. It throws `batchlas::device_error` for a sub-device or a
device outside the context.

## The `linalg` convenience layer

`batchlas::linalg` (@ref api_linalg) returns results by value and leases its workspace:

```cpp
auto C = linalg::matmul(ctx, A, B);   // allocates and returns C
auto s = linalg::solve(ctx, A, B);    // s.x, s.info
auto e = linalg::eigh(ctx, A);        // e.values, e.vectors, e.info
ctx.wait();                           // before reading any of them
```

- Factorisation, solve, eigen and SVD results carry a per-item `info`; check it.
- Solvers by structure: `solve` (general), `solve_spd`, `solve_symmetric`, `solve_triangular`.
  `eigh(ctx, A, B)` solves the generalized problem, and
  `matrix_function(ctx, A, SyfnFunction<float>::inv_sqrt())` gives \f$A^{-1/2}\f$.
- `solve_banded(ctx, AB, kl, ku, B)` solves tridiagonal and other band systems from their diagonals, one per row of
  `AB` as in SciPy; it blocks.
- A [batch mask](design/masked-batches.md) on an operand applies to the whole call; an inactive item reads 0 in every result.
- `multiply` is elementwise; `matmul` is the matrix product, and its options have no `beta`.
- `eigvals` gives the eigenvalues of general square matrices, complex and in no particular order; it blocks too.
- `lstsq` solves least squares problems with a matrix of full rank (`s.x`, `s.residuals`, `s.info`); it blocks too.
- `slogdet` gives the sign and the logarithm of every determinant (`d.sign`, `d.logabsdet`); it blocks too.
- `qr` is the reduced QR of a tall or square \f$A\f$ (`f.q` \f$m \times n\f$, `f.r` \f$n \times n\f$ upper triangular); like
  `svd` it blocks before returning.

Adding an entry point rather than calling one? See [extending.md](extending.md).
