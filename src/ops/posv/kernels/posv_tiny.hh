// SPDX-License-Identifier: MIT
#pragma once

// The posv tiny tier's launch, DECLARED only: posv_tiny.cc dispatches to it and each generated
// shard (BATCHLAS_POSV_TINY_SHARDS, src/ops/CMakeLists.txt) instantiates some <T, N, NR> rows of
// posv_tiny_kernel.hh, so the rows compile in parallel. A row no shard lists is a link error.

#include <src/ops/posv/posv_native.hh>

#include <complex>
#include <cstdint>
#include <type_traits>

namespace batchlas::ops::posv {

// The same flat compile-time ceiling potrf_tiny carries, for the same reason: the tier
// allocates no local memory, so no budget walk applies to it.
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
