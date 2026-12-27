// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief Batched Cholesky (pbtrf) and solve (pbtrs) of Hermitian positive definite band matrices.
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
using pbtrf = Event(Queue&, const MatrixView<Scalar, MatrixFormat::Dense>&, int, Uplo, Span<int32_t>);

template <typename Scalar>
using pbtrs = Event(Queue&, const MatrixView<Scalar, MatrixFormat::Dense>&, int,
                    const MatrixView<Scalar, MatrixFormat::Dense>&, Uplo);
}  // namespace sig

/// @brief Batched Cholesky factorization \f$ A = L L^H \f$ or \f$ A = U^H U \f$ of a symmetric
///        (complex: Hermitian) positive definite band matrix, LAPACK ?pbtrf semantics.
///
/// @p AB is LAPACK band storage with one column per column of \f$A\f$: \f$A_{ij}\f$ is entry
/// \f$(i - j, j)\f$ for Lower and \f$(k_d + i - j, j)\f$ for Upper (0-based). Entries of @p AB outside
/// the matrix are neither read nor written. No workspace is needed.
///
/// Asynchronous: the factor and @p info are readable after the returned event is waited on.
/// @tparam Back    backend; the backend-deducing overload takes it from `ctx.backend()`
/// @tparam Scalar  scalar type (float, double, std::complex<float>, std::complex<double>)
/// @param[in]     ctx   queue the kernel is enqueued on
/// @param[in,out] AB    band storage, \f$n\f$ columns and at least \f$k_d + 1\f$ rows per item;
///                      overwritten with \f$L\f$ or \f$U\f$ in the same layout
/// @param[in]     kd    number of sub- or superdiagonals, \f$k_d \ge 0\f$
/// @param[in]     uplo  which triangle @p AB holds
/// @param[out]    info  per-item status: 0 on success, \f$i > 0\f$ if the leading minor of order
///                      \f$i\f$ is not positive (or is NaN); that item's factor is then undefined.
///                      Empty span = not requested.
/// @return event of the enqueued kernel
/// @throws batchlas::invalid_argument if @p AB has too few rows for @p kd, for an invalid @p uplo, a
///         heterogeneous batch, or a nonempty @p info shorter than the batch
/// @ingroup api_factorizations
template <Backend Back, typename Scalar>
BATCHLAS_API Event pbtrf(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kd,
                         Uplo uplo = Uplo::Lower, Span<int32_t> info = Span<int32_t>());

/// @brief Batched solve of \f$ A X = B \f$ with the factor from pbtrf(), LAPACK ?pbtrs semantics.
///
/// No status is reported: an item whose pbtrf() `info` was positive gives an undefined \f$X\f$. No
/// workspace is needed.
///
/// Asynchronous: \f$B\f$ is readable after the returned event is waited on.
/// @tparam Back    backend; the backend-deducing overload takes it from `ctx.backend()`
/// @tparam Scalar  scalar type
/// @param[in]     ctx   queue the kernel is enqueued on
/// @param[in]     AB    factor from pbtrf()
/// @param[in]     kd    as given to pbtrf()
/// @param[in,out] B     batch of \f$n \times n_{\mathrm{rhs}}\f$ right-hand sides; overwritten with \f$X\f$
/// @param[in]     uplo  as given to pbtrf()
/// @return event of the enqueued kernel
/// @throws batchlas::invalid_argument as pbtrf(), and for mismatched sizes, batch sizes or batch masks
/// @ingroup api_factorizations
template <Backend Back, typename Scalar>
BATCHLAS_API Event pbtrs(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kd,
                         const MatrixView<Scalar, MatrixFormat::Dense>& B, Uplo uplo = Uplo::Lower);

BATCHLAS_DISPATCH_ON_QUEUE(pbtrf)
BATCHLAS_DISPATCH_ON_QUEUE(pbtrs)

}  // namespace batchlas
