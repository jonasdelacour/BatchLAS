// SPDX-License-Identifier: MIT
#pragma once

// The launch, DECLARED only: posv_tiny.cc dispatches, the generated shards (src/ops/CMakeLists.txt)
// instantiate its <T, N, NR> rows from posv_tiny_kernel.hh. A row in no shard is a link error.

#include <src/ops/posv/posv_native.hh>

#include <complex>
#include <cstdint>
#include <type_traits>

namespace batchlas::ops::posv {

// potrf_tiny's flat ceiling, for its reason: no local memory, so no budget walk applies.
template <typename Scalar>
constexpr int tiny_cap() {
    return std::is_same_v<Scalar, std::complex<double>> ? 16 : 32;
}

template <typename T, int N, int NR, bool Masked>
Event posv_tiny_launch(Queue& ctx,
                       T* a_ptr, int lda, int stride_a,
                       T* b_ptr, int ldb, int stride_b,
                       bool upper, int n, int nrhs, int batch, int32_t* info_ptr,
                       const std::uint8_t* mask);

}  // namespace batchlas::ops::posv
