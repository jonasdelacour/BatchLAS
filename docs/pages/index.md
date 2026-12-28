# BatchLAS documentation {#mainpage}

\htmlonly
<div class="bl-hero"><p>Batched dense and sparse linear algebra for SYCL: thousands of small-to-medium problems in one call. Each call is routed, per op, size and batch, between native SYCL kernels and the vendor library (cuBLAS, cuSOLVER, cuSPARSE, host LAPACK), whichever measured faster.</p></div>
<div class="bl-cards">
<a class="bl-card" href="guide_index.html"><p class="bl-card-title">User guide</p><p>Build, install, and call BatchLAS from C++ or Python.</p><span class="bl-card-link">Get started &rarr;</span></a>
<a class="bl-card" href="group__api__reference.html"><p class="bl-card-title">API reference</p><p>Every function, type and option, grouped by operation family.</p><span class="bl-card-link">Browse the API &rarr;</span></a>
<a class="bl-card" href="architecture_index.html"><p class="bl-card-title">Architecture</p><p>Matrix model, kernel selection, workspaces, errors and the environment.</p><span class="bl-card-link">Read the design &rarr;</span></a>
<a class="bl-card" href="algorithms_index.html"><p class="bl-card-title">Algorithms</p><p>The mathematics behind the solvers.</p><span class="bl-card-link">See the algorithms &rarr;</span></a>
<a class="bl-card" href="perf_evidence.html"><p class="bl-card-title">Performance</p><p>Which kernel runs for a shape, and the measurements behind that choice.</p><span class="bl-card-link">See the evidence &rarr;</span></a>
<a class="bl-card" href="developer_index.html"><p class="bl-card-title">Developer guide</p><p>Build, test, benchmark, tune and document the library.</p><span class="bl-card-link">Contribute &rarr;</span></a>
</div>
\endhtmlonly

## A minimal call

```cpp
#include <batchlas.hh>
using namespace batchlas;

Queue ctx(Device::default_device());          // the backend comes from the device
gemm(ctx, A, B, C, {.alpha = 2.0f});
potrf(ctx, S, PotrfOptions{.uplo = Uplo::Upper});
ctx.wait();                                   // nothing is readable before this
```

Every entry point enqueues and returns an Event. Matrices are column-major in device-accessible
(USM) memory. Use one Queue per thread. The full contract is in @ref guide_cpp_api.

Supported operations, backends and install: the @ref md__8github_2README "project README".
BLAS and LAPACK inside your own SYCL kernel, header-only: @ref guide_device_api.

## Performance against cuSOLVER

Float, RTX 4090, CUDA backend, large batch.

| Op | BatchLAS | cuSOLVER | Speed-up | Conditions |
| --- | --- | --- | --- | --- |
| syev with eigenvectors, \f$n = 320\f$, batch 819 | 67.8 µs/matrix | 203.0 µs/matrix | 3.0× | [measurement](../perf/syev.md#syev-the-blocked-over-cusolver-headline-measurement) |
| syev with eigenvectors, \f$n = 448\f$, batch 585 | (ratio only) | (ratio only) | 2.1× | same |
| gesvd vs `cusolverDnXgesvdjBatched`, \f$n = 8\f$, batch 16384 | 0.0064 µs/matrix | 0.339 µs/matrix | 53× | [comparison](../perf/gesvd.md#gesvd-readme-headline-jacobi-vs-gesvdjbatched-per-matrix) |
| gesvd vs `cusolverDnXgesvdjBatched`, \f$n = 32\f$ | 0.468 µs/matrix | 0.768 µs/matrix | 1.6× | same |

Where the vendor library is faster for a shape, it runs instead (@ref design_rules_and_race).

Source, issues and releases: [github.com/jonasdelacour/BatchLAS](https://github.com/jonasdelacour/BatchLAS).

@subpage guide_index

@subpage architecture_index

@subpage algorithms_index

@subpage perf_evidence

@subpage results_index

@subpage developer_index
