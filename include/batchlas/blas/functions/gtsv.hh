// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief Batched solve of general tridiagonal systems (gtsv), with partial pivoting.
/// @ingroup api_factorizations

#include <batchlas/config.hh>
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
using gtsv = Event(Queue&, const VectorView<Scalar>&, const VectorView<Scalar>&, const VectorView<Scalar>&,
                   const MatrixView<Scalar, MatrixFormat::Dense>&, Span<int32_t>);

template <typename Scalar>
using gtsv_vector = Event(Queue&, const VectorView<Scalar>&, const VectorView<Scalar>&, const VectorView<Scalar>&,
                          const VectorView<Scalar>&, Span<int32_t>);
}  // namespace sig

/// @brief Batched solve of \f$ A X = B \f$ for general tridiagonal \f$A\f$, LAPACK ?gtsv semantics.
///
/// Gaussian elimination with partial pivoting (row interchanges), so \f$A\f$ need not be
/// diagonally dominant. The three diagonals are overwritten with \f$U\f$, which has two
/// superdiagonals; the multipliers and interchanges are not kept. No workspace is needed.
///
/// The operands may be packed per item (`inc` 1) or interleaved (`inc` = batch, `stride` = 1),
/// each on its own; interleaved right-hand sides use the VectorView overload.
///
/// Asynchronous: \f$B\f$ and @p info are readable after the returned event is waited on.
/// @tparam Back    backend; the backend-deducing overload takes it from `ctx.backend()`
/// @tparam Scalar  scalar type (float, double, std::complex<float>, std::complex<double>)
/// @param[in]     ctx   queue the kernel is enqueued on
/// @param[in,out] dl    subdiagonal, at least \f$n-1\f$ entries per item; the first \f$n-2\f$ are
///                      overwritten with the second superdiagonal of \f$U\f$, the last with zero
/// @param[in,out] d     diagonal, \f$n\f$ entries per item; overwritten with the diagonal of \f$U\f$
/// @param[in,out] du    superdiagonal, at least \f$n-1\f$ entries per item; overwritten with the
///                      first superdiagonal of \f$U\f$
/// @param[in,out] B     batch of \f$n \times n_{\mathrm{rhs}}\f$ right-hand sides; overwritten with \f$X\f$
/// @param[out]    info  per-item status: 0 on success, \f$i > 0\f$ if \f$U_{i,i}\f$ (1-based) is exactly
///                      zero; that item's diagonals and \f$B\f$ are then undefined (LAPACK stops
///                      earlier and leaves partial results). Empty span = not requested.
/// @return event of the enqueued kernel
/// @throws batchlas::invalid_argument for mismatched sizes or batch sizes, a nonempty @p info
///         shorter than the batch, a heterogeneous @p B, or operands with different batch masks
/// @ingroup api_factorizations
template <Backend Back, typename Scalar>
BATCHLAS_API Event gtsv(Queue& ctx, const VectorView<Scalar>& dl, const VectorView<Scalar>& d,
                        const VectorView<Scalar>& du, const MatrixView<Scalar, MatrixFormat::Dense>& B,
                        Span<int32_t> info = Span<int32_t>());

/// @brief gtsv() with one right-hand side per item, at any `inc` and `stride`.
/// @param[in]     ctx   queue the kernel is enqueued on
/// @param[in,out] dl    subdiagonal, as for the matrix overload
/// @param[in,out] d     diagonal, as for the matrix overload
/// @param[in,out] du    superdiagonal, as for the matrix overload
/// @param[in,out] b     right-hand side, \f$n\f$ entries per item; overwritten with the solution
/// @param[out]    info  per-item status, as for the matrix overload
/// @return event of the enqueued kernel
/// @ingroup api_factorizations
template <Backend Back, typename Scalar>
BATCHLAS_API Event gtsv(Queue& ctx, const VectorView<Scalar>& dl, const VectorView<Scalar>& d,
                        const VectorView<Scalar>& du, const VectorView<Scalar>& b,
                        Span<int32_t> info = Span<int32_t>());

BATCHLAS_DISPATCH_ON_QUEUE(gtsv)

}  // namespace batchlas
