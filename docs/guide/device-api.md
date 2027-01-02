# BatchLAS inside your own kernel {#guide_device_api}

> **Status:** current

`batchlas::device` is BLAS and LAPACK as functions you call from a SYCL kernel you write yourself. It is
header-only: nothing to build or link.

## 1. Copy this {#device-guide-copy-this}

A complete program: the Cholesky factor of 1000 matrices.

\include device/cholesky.cc

```bash
git clone https://github.com/jonasdelacour/BatchLAS.git
clang++ -fsycl -fsycl-targets=nvidia_gpu_sm_89 -std=c++20 -I BatchLAS/include cholesky.cc   # DPC++
acpp --acpp-targets=generic -std=c++20 -I BatchLAS/include cholesky.cc                      # AdaptiveCpp
```

What happens in it:

- `with_tier` picks the kernel that fits `n`: small matrices live in registers, larger ones in local
  memory, and any size works from global memory.
- `Potrf` then has everything that kernel needs: how many work-items to start, which matrix a work-item
  belongs to, and how much scratch memory one matrix takes.
- All work-items that share a matrix call the routine together, with the same arguments.

## 2. Change one line {#device-guide-change-one-line}

**Another routine.** Put its name in `Routine` and its arguments in `run`. The rest stays the same.

| You want | `Routine`, after `device::routine::` | Call in the kernel | Sizes |
| --- | --- | --- | --- |
| Cholesky | `potrf<Uplo::Lower>` | `run(ex, A, ws, slot.live)` | `n` |
| Solve, positive definite | `posv<Uplo::Lower>` | `run(ex, A, B, ws, slot.live)` | `n` |
| LU | `getrf` | `run(ex, A, ipiv, ws, slot.live)` | `n` |
| Solve, any square matrix | `gesv` | `run(ex, A, ipiv, B, ws, slot.live)` | `n` |
| Inverse | `inv` | `run(ex, A, Ainv, ws, slot.live)` | `n` |
| QR | `geqrf` | `run(ex, A, tau, ws)` | `m, n` |
| Eigenvalues and vectors | `syev<JobType::EigenVectors, Uplo::Lower>` | `run(ex, A, w, ws, device::SyevOptions<float>{}, slot.live)` | `n` |
| Singular values and vectors | `gesvd<SvdVectors::All, SvdVectors::All>` | `run(ex, A, s, U, Vh, ws)` | `m, n` |

The sizes go into `buffer_size`.

**Another type.** Replace `float` with `double`, `std::complex<float>` or `std::complex<double>`.

**Your own layout.** `device::mat(pointer, rows, columns, ld)` is a matrix and `device::vec(pointer, n)`
a vector. Both are only views, so they work on any memory the kernel can read. Matrices are
column-major.

## Your own kernel {#device-guide-own-kernel}

Is there a kernel already, with its own work-groups and local memory? Call the routine from there. Three
things come from you: the work-items that share a matrix, a kernel size that fits, and a piece of
your local memory.

\snippet{trimleft} device/potrf_own_kernel.cc device-guide-own-kernel

- List only the sizes your work-group can run, as `MyTiers` does. Each routine's page names them.
- The routine's piece of local memory starts on a 16-byte boundary.

## BLAS inside a kernel {#device-guide-blas}

Vector and matrix-vector operations need no `launch`. Call them on the work-items you have:

```cpp
device::axpy(ex, alpha, x, y);                                       // y += alpha x
device::gemv<Transpose::NoTrans>(ex, 1.0f, A, ex.publish(y), 0.0f, z);   // z = A y
```

`ex.publish(y)` waits until every work-item sees the new `y`. Use it whenever a call reads what the
previous one wrote.

For `gemm` and the other matrix products with one matrix per work-group, start from
[gemm_group.cc](https://github.com/jonasdelacour/BatchLAS/blob/main/examples/device/gemm_group.cc).

## 3. Look up your routine {#device-guide-look-up}

Its arguments, sizes, limits and status values stand there:

- @ref api_device_lapack_chol
- @ref api_device_lapack_lu
- @ref api_device_lapack_ldl
- @ref api_device_lapack_qr
- @ref api_device_lapack_eig
- @ref api_device_lapack_svd
- @ref api_device_blas1, @ref api_device_blas2, @ref api_device_blas3, @ref api_device_lapack_aux
- @ref api_device_sparse

A complete program for each of these is in
[examples/device](https://github.com/jonasdelacour/BatchLAS/tree/main/examples/device).

**The status is not 0?** `device::check_info` turns the statuses into a sentence on the host
(`<batchlas/device/diagnose.hh>`).

Everything else is in the reference: @ref api_device. How the API is put together:
@ref design_device_la.
