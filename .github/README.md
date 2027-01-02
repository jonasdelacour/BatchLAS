<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jonasdelacour/BatchLAS/main/docs/theme/logo/name-dark.svg">
    <img src="https://raw.githubusercontent.com/jonasdelacour/BatchLAS/main/docs/theme/logo/name-light.svg" alt="BatchLAS" width="320">
  </picture>
</div>

# BatchLAS

Batched dense and sparse linear algebra in SYCL. Every operation takes a batch of matrices and
picks, per shape, between BatchLAS's own kernels and the vendor library (cuBLAS, cuSOLVER,
cuSPARSE, host LAPACK), timing its kernels on your GPU to pick the fastest.

**Documentation: <https://jonasdelacour.github.io/BatchLAS/>** (C++ API, guides, design notes and
every measurement behind a routing decision).

## Status

- **Releases**: what changed in each one, breaking changes included, is in the
  [changelog](../docs/changelog.md), and what 2.x keeps stable in
  [versioning and compatibility](../docs/guide/compatibility.md). Tests with known
  failures per toolchain are tracked in `tests/known-failures*.txt` ([CI](../docs/ci.md)).
- **Scalar types**: `float`, `double`, `std::complex<float>`, `std::complex<double>`.
- **SYCL implementations**: DPC++ (`intel/llvm` built with CUDA) and AdaptiveCpp 25.10
  (`-DBATCHLAS_SYCL_IMPL=ACPP`) from one tree
  ([two SYCL implementations](../docs/design/sycl-implementations.md)).
- **Tested platforms** ([full table](../docs/guide/build.md#tested-platforms)): DPC++ with CUDA on
  RTX 4090 (`sm_89`) and RTX PRO 6000 (`sm_120`); vendor-free builds on the same GPUs and
  their host CPU. AdaptiveCpp on Linux (generic SSCP and multipass CUDA) is **experimental**. Apple
  GPUs need AdaptiveCpp with every local patch in `scripts/macos/adaptivecpp-patches/` (0001 to
  0014; [macOS](../docs/guide/build.md#macos-apple-gpu-through-adaptivecpp-metal)). ROCm is
  **unsupported (code paths only)**.

| Backend | Runs on | Status |
| --- | --- | --- |
| `CUDA` | NVIDIA GPUs: native SYCL kernels plus cuBLAS/cuSOLVER/cuSPARSE | RTX 4090 (`sm_89`) and RTX PRO 6000 (`sm_120`) built and tested by hand before releases |
| `SYCL` | a GPU without a vendor library: native kernels only | Apple M5 Max through AdaptiveCpp Metal; `float` and `complex<float>` only; not in CI |
| `NETLIB` | host LAPACKE/CBLAS plus native kernels on a CPU device | tested in CI on a CPU (AdaptiveCpp), and beside the GPU backends |
| `ROCM` | AMD GPUs: rocBLAS/rocSOLVER/rocSPARSE | **unsupported (code paths only)**: no build or CI job compiles them, nothing runs them |

A vendor-free build (`-DBATCHLAS_ENABLE_VENDOR_BLAS=OFF`) runs native kernels only; its gaps are in
[vendor independence](../docs/design/vendor-independence.md#vendor-free-status).

## Supported operations

| Area | Operations |
| --- | --- |
| BLAS | `gemm`, `gemv`, `symm`, `syrk`, `syr2k`, `trmm`, `trsm`, `hemm`, `herk`, `her2k` |
| Factorizations and solvers | `potrf`, `posv`, `getrf`, `getrs`, `getri`, `gesv`, `inv`, `geqrf`, `orgqr`, `ormqr` |
| Tridiagonal solvers | `gtsv`, `pttrf`, `pttrs` |
| Band solvers | `gbtrf`, `gbtrs`, `pbtrf`, `pbtrs` |
| Eigenvalues | `geev` (general matrices, no vectors), `syev`, `syevx` (selected range: direct, filtered, LOBPCG), `lanczos`, `ritz_values` |
| SVD | `gesvd` (one-sided Jacobi and blocked), `gebrd`, `bdsqr`, `bdsdc`, `ormbr` |
| Tridiagonal and band reduction | `sytrd`, `steqr`, `stedc`, `stebz`, `stein`, `tridiagonal_solver` |
| Sparse | `spmm` (CSR), `iluk` |
| Utilities | `ortho`, `norm`, `cond`, `transpose`, `lascl`, matrix generators; the `linalg::` layer (`matmul`, `solve`, `eigh`, `svd`, elementwise ops) |
| Python | optional pybind11 package with NumPy, SciPy, PyTorch, JAX and CuPy interop (`-DBATCHLAS_BUILD_PYTHON=ON`) |

Which kernel runs for each op, and where the vendor still wins, is on the
[performance pages](../docs/perf/README.md).

## Install

Requirements: CMake 3.17+, a SYCL 2020 compiler **with a backend for your GPU** (for NVIDIA, a
DPC++ built with `--cuda` or oneAPI plus the Codeplay NVIDIA plugin; stock `icpx` silently builds
CPU-only), and optionally LAPACKE/CBLAS and the CUDA toolkit.

```bash
git clone https://github.com/jonasdelacour/BatchLAS.git && cd BatchLAS
make install PREFIX="$HOME/inst"     # release build; CMAKE_ARGS=-DCMAKE_CXX_COMPILER=... for another compiler
make check                           # optional: build and run an outside consumer against the install
```

`make` wraps the CMake presets (`make help`; the [building guide](../docs/guide/build.md) has the
plain `cmake` route). It prints the compiler and SYCL targets it found: the line must name your GPU
(`nvidia_gpu_sm_89`); `spir64_x86_64` alone means a CPU-only build. Consume the install **with the
same compiler** (`g++` compiles against it and then fails to link; a translation unit that writes no
kernels may use `clang++` 20 or 21, see [examples/consumer/](../examples/consumer/README.md)), from
CMake:

```cmake
set(CMAKE_CXX_STANDARD 20)   # or newer; the install does not choose one for you
find_package(BatchLAS CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE BatchLAS::batchlas)
```

or from anything else through pkg-config:

```bash
export PKG_CONFIG_PATH="$HOME/inst/lib/pkgconfig"
$(pkg-config --variable=cxx batchlas) -std=c++20 main.cc $(pkg-config --cflags --libs batchlas) -o my_app
LD_LIBRARY_PATH=/opt/dpcpp-cuda/lib ./my_app   # DPC++ finds its device adapters there; acpp needs nothing
```

```cpp
#include <batchlas.hh>
using namespace batchlas;

Queue ctx(Device::default_device());                 // backend comes from the device
Matrix<float> A(n, n, batch), B(n, n, batch), C(n, n, batch), S(n, n, batch);
(void)A.fill_random(ctx, /*hermitian=*/false, /*seed=*/1);
(void)B.fill_random(ctx, /*hermitian=*/false, /*seed=*/2);
(void)S.fill_random_spd(ctx);

(void)gemm(ctx, A, B, C, {.alpha = 2.0f});           // C := 2 A B
(void)potrf(ctx, S, PotrfOptions{.uplo = Uplo::Lower}); // S := its Cholesky factor
ctx.wait();                                          // nothing is readable before this
```

Matrices are column-major in device-accessible (USM) memory.

From Python, with NumPy arrays in and out (install with `-DBATCHLAS_BUILD_PYTHON=ON` in `CMAKE_ARGS`,
or as a [conda package](../docs/guide/build.md) you build yourself):

```python
import numpy as np
from batchlas import linalg

x = np.random.rand(1000, 32, 32)                     # 1000 matrices, 32 x 32
w, v, info = linalg.eigh(x + x.transpose(0, 2, 1))   # all their eigenvalues and eigenvectors
assert (info == 0).all()                             # one status per matrix
```

A PyTorch, JAX or CuPy array that is on an NVIDIA GPU stays there, and so do the results:

```python
import torch

x = torch.rand(1000, 32, 32, device="cuda")
w, v, info = linalg.eigh(x + x.mT)                   # three tensors on the same GPU
```

The in-kernel API (`batchlas::device`: BLAS and LAPACK called from your own kernels) needs no
build at all: `-I BatchLAS/include` plus your SYCL flags
([header-only use](../docs/guide/device-api.md),
[examples/device/](https://github.com/jonasdelacour/BatchLAS/tree/main/examples/device)).

- Toolchain, presets, CMake options, tests, benchmarks, Python, macOS:
  [building guide](../docs/guide/build.md).
- The API contract and the consumer recipe: [C++ API](../docs/cpp-api.md); a runnable outside
  project: [examples/consumer/](../examples/consumer/README.md).

## Kernel selection

On a GPU, each op times its candidate kernels during the first calls of a shape and keeps the
fastest; on the CPU it follows fixed rules ([how it works](../docs/design/rules-and-race.md)).
`BATCHLAS_SELECT=rules` makes GPU queues follow fixed rules too, so every run picks the same kernels.
`BATCHLAS_<OP>_ROUTE=<choice>` pins one op's kernel (e.g. `BATCHLAS_GEMM_ROUTE=vendor`);
`BATCHLAS_SELECT_TRACE=1` prints every choice.

## License

MIT. See `LICENSE`.
