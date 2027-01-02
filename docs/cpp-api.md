# BatchLAS from C++ {#guide_cpp_api}

> **Status:** current

Solve thousands of small matrix problems in one call. Copy the program, change one line, done.

## Copy this {#cpp-copy-this}

```cpp
#include <batchlas.hh>
#include <cstdio>
using namespace batchlas;

int main() {
    const int n = 32, batch = 1000;
    Queue ctx;                                        // the first GPU, else the CPU

    Matrix<float> A(n, n, batch), B(n, 1, batch);     // 1000 matrices and right-hand sides
    A.fill_random_spd(ctx).wait();
    B.fill_random(ctx).wait();

    auto s = linalg::solve(ctx, A, B);                // A x = B, for every matrix
    ctx.wait();                                       // results are ready after this

    std::printf("x[0] of matrix 7: %g, status %d\n", s.x(0, 0, 7), s.info[7]);
}
```

`info` has one status per matrix: 0 is good, anything else means that this matrix has no usable
result.

## Change one line {#cpp-change-one-line}

`batchlas::linalg` returns its results and manages its own memory (@ref api_linalg):

| You want | Call | You get |
| --- | --- | --- |
| Product | `linalg::matmul(ctx, A, B)` | the matrix |
| Solve, any square matrix | `linalg::solve(ctx, A, B)` | `x`, `info` |
| Solve, positive definite | `linalg::solve_spd(ctx, A, B)` | `x`, `info` |
| Solve, banded or tridiagonal | `linalg::solve_banded(ctx, AB, kl, ku, B)`, one diagonal per row of `AB` | `x`, `info` |
| Least squares | `linalg::lstsq(ctx, A, B)` | `x`, `residuals`, `info` |
| Inverse | `linalg::inv(ctx, A)` | `inverse`, `info` |
| Eigenvalues and vectors, symmetric | `linalg::eigh(ctx, A)` | `values`, `vectors`, `info` |
| Eigenvalues, any square matrix | `linalg::eigvals(ctx, A)` | the values, complex |
| Singular values and vectors | `linalg::svd(ctx, A)` | `U`, `values`, `Vh`, `info` |
| QR | `linalg::qr(ctx, A)` | `q`, `r` |

## Use it in your project {#cpp-use-it}

Install BatchLAS ([building guide](guide/build.md)), then:

```cmake
cmake_minimum_required(VERSION 3.21)
project(my_app CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(BatchLAS 2.0 CONFIG REQUIRED)
add_executable(my_app main.cc)
target_link_libraries(my_app PRIVATE BatchLAS::batchlas)
```

```bash
cmake -S . -B build -DCMAKE_CXX_COMPILER=/opt/dpcpp-cuda/bin/clang++ -DCMAKE_PREFIX_PATH=<prefix>
cmake --build build
LD_LIBRARY_PATH=/opt/dpcpp-cuda/lib ./build/my_app
```

Use the compiler that built BatchLAS. With `g++` your code compiles and then fails to link.
@ref consumer_example is this project, ready to run, and
[using an installed BatchLAS](guide/build.md#guide_build_use) has pkg-config.

## Your own matrices {#column-major-always}

Matrices are column-major. Element `(i, j)` of matrix `b` is `A(i, j, b)`. Copy an array in:

```cpp
Matrix<float> A(Span<const float>(host.data(), host.size()), n, n, /*ld=*/n, /*stride=*/0, batch);
```

Row-major data? `A.to_column_major()` converts it.

### Memory that is already on the GPU {#where-the-memory-has-to-live-the-usm-contract}

Wrap it without a copy:

```cpp
MatrixView<float> A(ptr, n, n, /*ld=*/n, /*stride=*/n * n, batch);
```

`ptr` comes from `sycl::malloc_device`, `sycl::malloc_shared` or `cudaMalloc`. Memory from `new` or
`std::vector` throws on a GPU.

## Keep control of memory {#cpp-keep-control}

The functions outside `linalg` have LAPACK's names and write into matrices you own:

```cpp
(void)gemm(ctx, A, B, C, {.alpha = 2.0f});    // C = 2 A B
(void)syev(ctx, A, W);                        // W: eigenvalues, A: eigenvectors
(void)potrf(ctx, S, {.info = info});          // S: its Cholesky factor
(void)getrf(ctx, M, pivots);                  // M: L and U
ctx.wait();
```

- `W`, `pivots` and `info` are `UnifiedVector`s that hold all matrices, one after another: `n * batch`
  eigenvalues, `n * batch` pivots (`int64_t`, counted from 1), `batch` statuses.
- Each call returns an `Event` you can wait for. `(void)` says that you don't.
- Options are structs with defaults. Every `uplo` is `Lower` unless you say otherwise.
- `trsm` works in place; `trmm` and `getri` write to a second matrix.

Everything there is: @ref api_blas3, @ref api_factorizations, @ref api_qr, @ref api_eigen, @ref api_svd,
@ref api_sparse.

### Scratch memory {#workspaces-come-from-the-queues-arena}

Each call borrows scratch memory from the queue, which keeps its largest size for the next call.
`ctx.trim_workspace()` gives it back. To pass your own, ask the matching `*_buffer_size` function
(@ref design_workspace).

## Devices and threads {#cpp-devices}

```cpp
Queue gpu1(Device::get_devices(DeviceType::GPU).at(1));   // the second GPU
Queue cpu("cpu");
```

Calls on one queue run in order. Use one `Queue` per thread.

## When something goes wrong {#what-gets-thrown}

Bad arguments and device failures throw, and every exception is a `batchlas::exception`:

```cpp
try {
    (void)gemm(ctx, A, B, C);
    ctx.wait_and_throw();
} catch (const batchlas::exception& e) {
    std::printf("%s\n", e.message());
}
```

One bad matrix doesn't throw. Look at `info`. The classes: @ref design_error_model.

### Did every matrix converge? {#convergence-status-syev-syevx-gesvd-steqr-stedc}

`linalg` always tells you, in `info`. `syev`, `gesvd` and the other solvers outside it only do when you
pass an `info`; without one, a matrix that did not converge goes unnoticed.

## With your own SYCL or CUDA code {#cpp-interop}

```cpp
#include <batchlas/sycl_interop.hh>

sycl::queue& q = sycl_queue(ctx);             // submit your own kernels here, in order with ours
auto stream = ctx.native_handle();            // the cudaStream_t
(void)ctx.create_event_after_external_work(); // after pushing work to the stream yourself
```

## Settings {#configuration}

BatchLAS picks the kernel for you: on a GPU it times the likeliest ones during your first calls and
keeps the fastest. The first call of a program is therefore slow, so make one before you time
anything. `BATCHLAS_SELECT=rules` turns the timing off, and `BATCHLAS_GEMM_ROUTE=vendor` pins one
function. All variables: @ref design_environment.

To set them from code, before the first `Queue`:

```cpp
Settings s = batchlas::settings();
s.routing.route("gemm") = EnvValue::of("native");
batchlas::configure(s);
```

## Next {#cpp-next}

- Every function: @ref api_reference.
- BLAS and LAPACK inside your own kernel: @ref guide_device_api.
- What stays the same between versions: @ref guide_compatibility.
