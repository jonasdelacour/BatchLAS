// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief Eigenvalues of a batch of general (non-symmetric) matrices (geev).
/// @ingroup api_eigen

#include <batchlas/config.hh>
#include <complex>
#include <cstddef>
#include <cstdint>

#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/blas/enums.hh>
#include <batchlas/blas/queue-dispatch.hh>

namespace batchlas {

// Signature aliases for explicit instantiation (BATCHLAS_INSTANTIATE in
// src/util/template-instantiations.hh); keep in sync with the declarations below.
namespace sig {
template <typename Scalar>
using geev = Event(Queue&, const MatrixView<Scalar, MatrixFormat::Dense>&,
                   Span<std::complex<typename base_type<Scalar>::type>>, Span<std::byte>, Span<int32_t>);

template <typename Scalar>
using geev_buffer_size = size_t(Queue&, const MatrixView<Scalar, MatrixFormat::Dense>&);

template <typename Scalar> using geev_vendor = geev<Scalar>;
template <typename Scalar> using geev_vendor_buffer_size = geev_buffer_size<Scalar>;
}  // namespace sig

/// @brief Eigenvalues of a batch of general square matrices (LAPACK `?geev` without vectors).
///
/// Balances each matrix, reduces it to Hessenberg form and runs the shifted QR iteration. A GPU
/// queue runs one work-group per matrix; a CPU queue calls LAPACK. Eigenvectors are not available.
///
/// The eigenvalues are complex for real matrices too, and come in no particular order, except that the
/// two of a complex pair of a real matrix are neighbours, the one with positive imaginary part first.
/// For a symmetric or Hermitian matrix syev() is faster and more accurate.
///
/// Asynchronous: @p eigenvalues and @p info are readable after the returned event is waited on.
/// @tparam B       backend; the backend-deducing overload takes it from `ctx.backend()`
/// @tparam Scalar  scalar type (float, double, std::complex<float>, std::complex<double>)
/// @param[in]     ctx          queue the work is enqueued on
/// @param[in,out] A            batch of \f$n \times n\f$ matrices; contents undefined on return
/// @param[out]    eigenvalues  \f$n\f$ complex eigenvalues per batch item, packed
/// @param[out]    workspace    scratch of at least geev_buffer_size() bytes; contents undefined on return
/// @param[out]    info         per-item status: 0, or \f$i > 0\f$ if the iteration did not find all
///                             eigenvalues; the missing ones, among the first \f$i\f$, are then NaN. A
///                             matrix with a NaN or an infinity gives \f$n\f$. Empty span = not requested.
/// @return event of the last enqueued kernel
/// @throws batchlas::invalid_argument if @p A is not square, or @p eigenvalues or a nonempty @p info is
///         too short
/// @throws batchlas::workspace_error if @p workspace is smaller than the chosen kernel needs
/// @ingroup api_eigen
template <Backend B, typename Scalar>
BATCHLAS_API Event geev(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                        Span<std::complex<typename base_type<Scalar>::type>> eigenvalues, Span<std::byte> workspace,
                        Span<int32_t> info);

/// @brief Workspace, in bytes, that geev() needs for this shape on this queue.
/// @param[in] ctx  queue the call will run on
/// @param[in] A    batch of \f$n \times n\f$ matrices; only the shape is read
/// @return bytes to pass as the `workspace` span of geev()
/// @ingroup api_eigen_lowlevel
template <Backend B, typename Scalar>
BATCHLAS_API size_t geev_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A);

}  // namespace batchlas

namespace batchlas::backend {

/// @brief Vendor arm of geev(), LAPACKE on the host; called by geev(), not by users.
/// @param[in]     ctx          queue the work is enqueued on
/// @param[in,out] A            batch of matrices; destroyed
/// @param[out]    eigenvalues  as geev()'s
/// @param[out]    workspace    unused
/// @param[out]    info         as geev()'s
/// @return event of the host task
/// @ingroup api_dispatch
template <Backend B, typename Scalar>
BATCHLAS_API Event geev_vendor(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                               Span<std::complex<typename base_type<Scalar>::type>> eigenvalues,
                               Span<std::byte> workspace, Span<int32_t> info);

/// @brief Workspace query of the vendor arm of geev().
/// @param[in] ctx  queue the call will run on
/// @param[in] A    batch of matrices; only the shape is read
/// @return 0
/// @ingroup api_dispatch
template <Backend B, typename Scalar>
BATCHLAS_API size_t geev_vendor_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A);

}  // namespace batchlas::backend

namespace batchlas {

BATCHLAS_DISPATCH_ON_QUEUE(geev)
BATCHLAS_DISPATCH_ON_QUEUE(geev_buffer_size)

}  // namespace batchlas
