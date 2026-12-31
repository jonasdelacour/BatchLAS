// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief The values norm() and cond() take their spectral result from.

#include <batchlas/blas/functions/gesvd.hh>
#include <batchlas/blas/functions/syev.hh>
#include <batchlas/util/sycl-vector.hh>
#include <src/queue.hh>
#include <src/util/batch_mask.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace batchlas::detail {

/// True when every active item equals its conjugate transpose exactly. Sets `broken` to 1 for items that hold
/// a NaN or infinity, which not every solver reports, and to 0 for the others. Waits for the queue.
template <typename Scalar>
bool is_hermitian(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Span<std::int32_t> broken) {
    const auto mask = call_mask("is_hermitian", A);
    const std::uint8_t* mk = mask_ptr(mask);
    const bool masked = mk != nullptr;  // a captured null pointer can read as non-null on AdaptiveCpp Metal
    const std::size_t n = A.rows(), batch = A.batch_size();
    if (n == 0 || batch == 0) return true;
    UnifiedVector<int> differs(1, 0);
    int* const flag = differs.data();
    std::int32_t* const bad = broken.data();
    const Scalar* const data = A.data_ptr();
    const std::size_t ld = A.ld(), stride = A.stride();
    ctx->fill(bad, std::int32_t(0), batch);
    ctx.wait();
    ctx->parallel_for(sycl::range<2>(batch, n), [=](sycl::id<2> id) {
        const std::size_t b = id[0], j = id[1];
        if (masked && !mk[b]) return;
        const Scalar* a = data + b * stride;
        bool same = true;
        for (std::size_t i = 0; i <= j && same; ++i) {
            const Scalar upper = a[i + j * ld], lower = a[j + i * ld];
            if constexpr (std::is_same_v<Scalar, typename base_type<Scalar>::type>) {
                same = upper == lower;
            } else {
                same = upper.real() == lower.real() && upper.imag() == -lower.imag();
            }
        }
        bool finite = true;
        for (std::size_t i = 0; i < n; ++i) {
            const Scalar value = a[i + j * ld];
            if constexpr (std::is_same_v<Scalar, typename base_type<Scalar>::type>) {
                finite = finite && sycl::isfinite(value);
            } else {
                finite = finite && sycl::isfinite(value.real()) && sycl::isfinite(value.imag());
            }
        }
        using Flag = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>;
        if (!same) Flag(*flag).store(1);
        if (!finite) Flag(bad[b]).store(1);
    });
    ctx.wait();
    return differs[0] == 0;
}

/// Workspace bytes of spectral_values() for the same arguments.
template <Backend B, typename Scalar>
std::size_t spectral_values_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                        Span<typename base_type<Scalar>::type> values, bool hermitian) {
    if (hermitian) return syev_buffer_size<B, Scalar>(ctx, A, values, JobType::NoEigenVectors, Uplo::Lower);
    const MatrixView<Scalar, MatrixFormat::Dense> none;
    return gesvd_buffer_size<B, Scalar>(ctx, A, values, none, none, SvdVectors::None, SvdVectors::None);
}

/// n values per item whose magnitudes are the singular values of the square A, in no fixed order: the
/// eigenvalues when `hermitian` (cheaper), else the singular values. Destroys A. An item with nonzero `info`
/// has no usable values, and neither has one that is_hermitian() called broken.
template <Backend B, typename Scalar>
Event spectral_values(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                      Span<typename base_type<Scalar>::type> values, bool hermitian, Span<std::byte> workspace,
                      Span<std::int32_t> info) {
    if (hermitian) return syev<B, Scalar>(ctx, A, values, JobType::NoEigenVectors, Uplo::Lower, workspace, info);
    const MatrixView<Scalar, MatrixFormat::Dense> none;
    return gesvd<B, Scalar>(ctx, A, values, none, none, SvdVectors::None, SvdVectors::None, workspace, info);
}

}  // namespace batchlas::detail
