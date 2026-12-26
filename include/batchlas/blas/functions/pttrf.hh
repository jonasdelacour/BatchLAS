// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief Batched factorization (pttrf) and solve (pttrs) of Hermitian positive definite tridiagonals.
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
using pttrf = Event(Queue&, const VectorView<float_t<Scalar>>&, const VectorView<Scalar>&, Span<int32_t>);

template <typename Scalar>
using pttrs = Event(Queue&, const VectorView<float_t<Scalar>>&, const VectorView<Scalar>&,
                    const MatrixView<Scalar, MatrixFormat::Dense>&, Uplo);

template <typename Scalar>
using pttrs_vector = Event(Queue&, const VectorView<float_t<Scalar>>&, const VectorView<Scalar>&,
                           const VectorView<Scalar>&, Uplo);
}  // namespace sig

/// @brief Batched factorization \f$ A = L D L^H \f$ of a symmetric (complex: Hermitian) positive
///        definite tridiagonal \f$A\f$, LAPACK ?pttrf semantics.
///
/// \f$D\f$ is real and diagonal, \f$L\f$ unit lower bidiagonal. The same numbers are the factor
/// \f$ A = U^H D U \f$ when @p e is given as the superdiagonal; pttrs() is told which it was. No
/// pivoting and no workspace. Operands may be packed per item (`inc` 1) or interleaved (`inc` =
/// batch, `stride` = 1).
///
/// Asynchronous: the factor and @p info are readable after the returned event is waited on.
/// @tparam Back    backend; the backend-deducing overload takes it from `ctx.backend()`
/// @tparam Scalar  scalar type of @p e (float, double, std::complex<float>, std::complex<double>)
/// @param[in]     ctx   queue the kernel is enqueued on
/// @param[in,out] d     real diagonal, \f$n\f$ entries per item; overwritten with \f$D\f$
/// @param[in,out] e     sub- or superdiagonal, at least \f$n-1\f$ entries per item; overwritten with
///                      the off-diagonal of \f$L\f$ or \f$U\f$
/// @param[out]    info  per-item status: 0 on success, \f$i > 0\f$ if the leading minor of order
///                      \f$i\f$ is not positive (or is NaN); that item's factor is then undefined.
///                      Empty span = not requested.
/// @return event of the enqueued kernel
/// @throws batchlas::invalid_argument for mismatched sizes or batch sizes, a nonempty @p info
///         shorter than the batch, or operands with different batch masks
/// @ingroup api_factorizations
template <Backend Back, typename Scalar>
BATCHLAS_API Event pttrf(Queue& ctx, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e,
                         Span<int32_t> info = Span<int32_t>());

/// @brief Batched solve of \f$ A X = B \f$ with the factor from pttrf(), LAPACK ?pttrs semantics.
///
/// No status is reported: an item whose pttrf() `info` was positive gives an undefined \f$X\f$. No
/// workspace is needed.
///
/// Asynchronous: \f$B\f$ is readable after the returned event is waited on.
/// @tparam Back    backend; the backend-deducing overload takes it from `ctx.backend()`
/// @tparam Scalar  scalar type of @p e and @p B
/// @param[in]     ctx   queue the kernel is enqueued on
/// @param[in]     d     \f$D\f$ from pttrf(), \f$n\f$ entries per item
/// @param[in]     e     off-diagonal of the factor from pttrf(), at least \f$n-1\f$ entries per item
/// @param[in,out] B     batch of \f$n \times n_{\mathrm{rhs}}\f$ right-hand sides; overwritten with \f$X\f$
/// @param[in]     uplo  which off-diagonal of \f$A\f$ pttrf() was given: Lower (the subdiagonal) or
///                      Upper (the superdiagonal). No effect for real types.
/// @return event of the enqueued kernel
/// @throws batchlas::invalid_argument for mismatched sizes or batch sizes, an invalid @p uplo, a
///         heterogeneous @p B, or operands with different batch masks
/// @ingroup api_factorizations
template <Backend Back, typename Scalar>
BATCHLAS_API Event pttrs(Queue& ctx, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e,
                         const MatrixView<Scalar, MatrixFormat::Dense>& B, Uplo uplo = Uplo::Lower);

/// @brief pttrs() with one right-hand side per item, at any `inc` and `stride`.
/// @param[in]     ctx   queue the kernel is enqueued on
/// @param[in]     d     \f$D\f$ from pttrf()
/// @param[in]     e     off-diagonal of the factor from pttrf()
/// @param[in,out] b     right-hand side, \f$n\f$ entries per item; overwritten with the solution
/// @param[in]     uplo  as for the matrix overload
/// @return event of the enqueued kernel
/// @ingroup api_factorizations
template <Backend Back, typename Scalar>
BATCHLAS_API Event pttrs(Queue& ctx, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e,
                         const VectorView<Scalar>& b, Uplo uplo = Uplo::Lower);

BATCHLAS_DISPATCH_ON_QUEUE(pttrf)
BATCHLAS_DISPATCH_ON_QUEUE(pttrs)

}  // namespace batchlas
