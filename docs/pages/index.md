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

## Speed

Many matrices in one call on an RTX 4090, by matrix size. Higher is faster; the number says how many times as fast as NVIDIA.

\htmlinclude speed_front.html

[Charts for 28 functions](speed.md), and how they were measured.

Source, issues and releases: [github.com/jonasdelacour/BatchLAS](https://github.com/jonasdelacour/BatchLAS).

@subpage guide_index

@subpage architecture_index

@subpage algorithms_index

@subpage speed_charts

@subpage perf_evidence

@subpage results_index

@subpage developer_index
