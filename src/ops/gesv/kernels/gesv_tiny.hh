// SPDX-License-Identifier: MIT
#pragma once

// The launch, DECLARED only: gesv_tiny.cc dispatches, the generated shards (src/ops/CMakeLists.txt)
// instantiate its <T, N, NR> rows from gesv_tiny_kernel.hh. A row in no shard is a link error.

#include <src/ops/gesv/gesv_native.hh>

#include <complex>
#include <cstdint>
#include <type_traits>

namespace batchlas::ops::gesv {

// cdouble stops at 16, as getrf_tiny. evidence: docs/perf/lu.md#d3-why-cdouble-stops-at-n16
template <typename Scalar>
constexpr int tiny_cap() {
    return std::is_same_v<Scalar, std::complex<double>> ? 16 : 32;
}

template <typename T, int N, int NR>
Event gesv_tiny_launch(Queue& ctx,
                       T* a_ptr, int lda, int stride_a,
                       T* b_ptr, int ldb, int stride_b,
                       int n, int nrhs, int batch,
                       int* piv_ptr, int32_t* info_ptr, const std::uint8_t* mask);

}  // namespace batchlas::ops::gesv
