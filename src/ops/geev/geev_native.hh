// SPDX-License-Identifier: MIT
#pragma once

// geev's native kernel (kernels/geev_wg.cc): the launcher, its workspace and its argument checks.

#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>

#include <complex>
#include <cstddef>
#include <cstdint>

namespace batchlas::ops::geev {

inline constexpr int kGeevWgMin = 32;  ///< the narrowest work-group the kernel launches

template <typename Scalar>
Event geev_wg_dispatch(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                       Span<std::complex<typename base_type<Scalar>::type>> eigenvalues, Span<std::byte> workspace,
                       Span<std::int32_t> info);

template <typename Scalar>
std::size_t geev_wg_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A);

}  // namespace batchlas::ops::geev
