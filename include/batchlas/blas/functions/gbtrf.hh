// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief Batched LU with partial pivoting (gbtrf) and solve (gbtrs) of general band matrices.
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
using gbtrf = Event(Queue&, const MatrixView<Scalar, MatrixFormat::Dense>&, int, int, Span<int64_t>, Span<int32_t>);

template <typename Scalar>
using gbtrs = Event(Queue&, const MatrixView<Scalar, MatrixFormat::Dense>&, int, int, Span<int64_t>,
                    const MatrixView<Scalar, MatrixFormat::Dense>&, Transpose);
}  // namespace sig

/// @brief Batched LU factorization with partial pivoting of a square band matrix, LAPACK ?gbtrf
///        semantics.
///
/// @p AB is LAPACK band storage with one column per column of \f$A\f$: \f$A_{ij}\f$ is entry
/// \f$(k_l + k_u + i - j, j)\f$ (0-based). The first \f$k_l\f$ rows need not be set; they receive the
/// fill, because the interchanges widen \f$U\f$ to \f$k_l + k_u\f$ superdiagonals. The multipliers of
/// \f$L\f$ are below the diagonal and are not interchanged, as in LAPACK. Entries of @p AB outside the
/// matrix are neither read nor written. No workspace is needed.
///
/// Asynchronous: the factor, @p pivots and @p info are readable after the returned event is waited on.
/// @tparam Back    backend; the backend-deducing overload takes it from `ctx.backend()`
/// @tparam Scalar  scalar type (float, double, std::complex<float>, std::complex<double>)
/// @param[in]     ctx     queue the kernel is enqueued on
/// @param[in,out] AB      band storage, \f$n\f$ columns and at least \f$2 k_l + k_u + 1\f$ rows per item
/// @param[in]     kl      number of subdiagonals, \f$k_l \ge 0\f$
/// @param[in]     ku      number of superdiagonals, \f$k_u \ge 0\f$
/// @param[out]    pivots  `n * batch` entries: row \f$i\f$ was interchanged with row `pivots[i]`, 1-based
/// @param[out]    info    per-item status: 0 on success, \f$i > 0\f$ if \f$U_{ii}\f$ is exactly zero (the
///                        first such \f$i\f$); the factorization is complete, but gbtrs() would divide
///                        by zero. Empty span = not requested.
/// @return event of the enqueued kernel
/// @throws batchlas::invalid_argument if @p AB has too few rows, for a heterogeneous batch, or for a
///         @p pivots or nonempty @p info that is too short
/// @ingroup api_factorizations
template <Backend Back, typename Scalar>
BATCHLAS_API Event gbtrf(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kl, int ku,
                         Span<int64_t> pivots, Span<int32_t> info = Span<int32_t>());

/// @brief Batched solve of \f$ \mathrm{op}(A) X = B \f$ with the factor from gbtrf(), LAPACK ?gbtrs
///        semantics.
///
/// No status is reported: an item whose gbtrf() `info` was positive gives an undefined \f$X\f$. No
/// workspace is needed.
///
/// Asynchronous: \f$B\f$ is readable after the returned event is waited on.
/// @tparam Back    backend; the backend-deducing overload takes it from `ctx.backend()`
/// @tparam Scalar  scalar type
/// @param[in]     ctx     queue the kernel is enqueued on
/// @param[in]     AB      factor from gbtrf()
/// @param[in]     kl      as given to gbtrf()
/// @param[in]     ku      as given to gbtrf()
/// @param[in]     pivots  pivots from gbtrf()
/// @param[in,out] B       batch of \f$n \times n_{\mathrm{rhs}}\f$ right-hand sides; overwritten with \f$X\f$
/// @param[in]     trans   \f$\mathrm{op}(A)\f$: NoTrans, Trans or ConjTrans
/// @return event of the enqueued kernel
/// @throws batchlas::invalid_argument as gbtrf(), and for an invalid @p trans or mismatched sizes,
///         batch sizes or batch masks
/// @ingroup api_factorizations
template <Backend Back, typename Scalar>
BATCHLAS_API Event gbtrs(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kl, int ku,
                         Span<int64_t> pivots, const MatrixView<Scalar, MatrixFormat::Dense>& B,
                         Transpose trans = Transpose::NoTrans);

BATCHLAS_DISPATCH_ON_QUEUE(gbtrf)
BATCHLAS_DISPATCH_ON_QUEUE(gbtrs)

}  // namespace batchlas
