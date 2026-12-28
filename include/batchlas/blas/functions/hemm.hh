// SPDX-License-Identifier: MIT
#pragma once

#include <batchlas/config.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/blas/enums.hh>
#include <batchlas/blas/functions/symm.hh>
#include <batchlas/blas/queue-dispatch.hh>

namespace batchlas {

// Signature aliases for explicit instantiation; see BATCHLAS_INSTANTIATE in
// src/util/template-instantiations.hh. Keep in sync with the declarations below.
namespace sig {
template <typename Scalar>
using hemm = Event(Queue&,
                   const MatrixView<Scalar, MatrixFormat::Dense>&,
                   const MatrixView<Scalar, MatrixFormat::Dense>&,
                   const MatrixView<Scalar, MatrixFormat::Dense>&,
                   Scalar, Scalar, Side, Uplo);

// Spelled out, not aliased to sig::hemm: a vendor parameter order may differ
// from the public one (trsm's alpha is last).
template <typename Scalar>
using hemm_vendor = Event(Queue&,
                          const MatrixView<Scalar, MatrixFormat::Dense>&,
                          const MatrixView<Scalar, MatrixFormat::Dense>&,
                          const MatrixView<Scalar, MatrixFormat::Dense>&,
                          Scalar,
                          Scalar,
                          Side,
                          Uplo);
}  // namespace sig

/// @brief Batched Hermitian matrix-matrix multiply.
///
/// For every batch item computes
/// \f[ C := \alpha A B + \beta C \quad (\texttt{Side::Left}), \qquad
///     C := \alpha B A + \beta C \quad (\texttt{Side::Right}) \f]
/// with `A` Hermitian. Only the triangle of `A` named by `uplo` is read; the
/// other is taken to be its conjugate transpose, and the imaginary part of the
/// diagonal is taken to be zero whatever is stored there. `B` and `C` are \f$m \times n\f$;
/// `A` is \f$m \times m\f$ (Left) or \f$n \times n\f$ (Right).
///
/// For real `T`, where Hermitian and symmetric are the same statement, the overload
/// below forwards to symm(). Also callable as
/// `hemm(ctx, A, B, C, HemmOptions<T>{...})`, with owning `Matrix` arguments,
/// and without `Ba` (taken from `ctx.backend()`).
///
/// The kernel is chosen per call (@ref design_rules_and_race): `expand` writes the Hermitian matrix into scratch
/// and runs one strided-batched gemm per batch chunk; `vendor` is the per-item `cublas?hemm` /
/// `cblas_?hemm` loop. `BATCHLAS_HEMM_ROUTE` = `auto` | `native` | `vendor` | `expand` pins it.
///
/// @tparam Ba  backend the call is compiled for; must match `ctx`'s device
/// @tparam T   `std::complex<float>` or `std::complex<double>`
/// @param[in]     ctx    queue the work is enqueued on
/// @param[in]     A      batch of Hermitian \f$m \times m\f$ (Left) or \f$n \times n\f$ (Right)
///                       matrices; only the `uplo` triangle is read
/// @param[in]     B      batch of \f$m \times n\f$ matrices; not modified
/// @param[in,out] C      batch of \f$m \times n\f$ matrices; input scaled by \f$\beta\f$, overwritten
///                       with the result
/// @param[in]     alpha  scale \f$\alpha\f$ of the product
/// @param[in]     beta   scale \f$\beta\f$ of the input `C`
/// @param[in]     side   whether `A` multiplies from the left or the right
/// @param[in]     uplo   which triangle of `A` holds the data
/// @return event of the last enqueued kernel; `C` is valid once it completes
/// @pre All operands have the same batch size and conforming shapes per item.
/// @throws std::invalid_argument if the shapes do not conform (`Backend::CUDA`; the host
///         backend checks inside its deferred host task and throws std::runtime_error there)
/// @throws std::invalid_argument if `BATCHLAS_HEMM_ROUTE` names a family that is not compiled for
///         `T` or cannot run the shape
/// @throws batchlas::NoRouteError when no family can run the call (a CPU queue without netlib, or a
///         heterogeneous batch vendor-free)
/// @note On `Backend::ROCM` only `expand` runs (rocBLAS has no ?hemm wrapper here).
/// @see symm, HemmOptions, @ref md_docs_2cpp-api, @ref md_docs_2perf_2level3 (the rule's crossover)
/// @ingroup api_blas3
template <Backend Ba, ComplexScalar T>
BATCHLAS_API Event hemm(Queue& ctx,
                        const MatrixView<T, MatrixFormat::Dense>& A,
                        const MatrixView<T, MatrixFormat::Dense>& B,
                        const MatrixView<T, MatrixFormat::Dense>& C,
                        T alpha,
                        T beta,
                        Side side,
                        Uplo uplo);

/// @brief hemm() for real `T`, where it is symm().
/// @tparam Ba  backend the call is compiled for; must match `ctx`'s device
/// @tparam T   `float` or `double`
/// @param[in]     ctx    queue the work is enqueued on
/// @param[in]     A      batch of symmetric matrices, \f$m \times m\f$ (`Left`) or \f$n \times n\f$
///                       (`Right`); only the `uplo` triangle is read
/// @param[in]     B      batch of \f$m \times n\f$ matrices; not modified
/// @param[in,out] C      batch of \f$m \times n\f$ matrices; scaled by \f$\beta\f$, then overwritten
/// @param[in]     alpha  scale \f$\alpha\f$ of the product
/// @param[in]     beta   scale \f$\beta\f$ of the input `C`
/// @param[in]     side   which side of `B` the matrix `A` multiplies from
/// @param[in]     uplo   which triangle of `A` is read
/// @return event of the last enqueued kernel; `C` is valid once it completes
/// @note Selected, traced and pinned as `symm`: `BATCHLAS_HEMM_ROUTE` does not apply.
/// @ingroup api_blas3
template <Backend Ba, RealScalar T>
inline Event hemm(Queue& ctx,
                  const MatrixView<T, MatrixFormat::Dense>& A,
                  const MatrixView<T, MatrixFormat::Dense>& B,
                  const MatrixView<T, MatrixFormat::Dense>& C,
                  float_t<T> alpha,
                  float_t<T> beta,
                  Side side,
                  Uplo uplo) {
    return symm<Ba, T>(ctx, A, B, C, alpha, beta, side, uplo);
}

}  // namespace batchlas

namespace batchlas::backend {

// DECLARATION ONLY: each vendor TU defines and instantiates it for its Backend;
// the public hemm is defined in src/ops/hemm/hemm.cc.
// evidence: docs/design/vendor-independence.md#the-entry-point-facade
/// @brief Vendor-library implementation of hemm (cuBLAS, host BLAS).
///
/// Not an entry point: batchlas::hemm calls it. Same arguments and semantics.
/// @tparam Back  backend whose vendor library runs the call
/// @tparam T     `std::complex<float>` or `std::complex<double>`
/// @param[in]     ctx    queue the work is enqueued on
/// @param[in]     A      batch of Hermitian \f$m \times m\f$ (Left) or \f$n \times n\f$ (Right)
///                       matrices; only the `uplo` triangle is read
/// @param[in]     B      batch of \f$m \times n\f$ matrices; not modified
/// @param[in,out] C      batch of \f$m \times n\f$ matrices; input scaled by \f$\beta\f$, overwritten
///                       with the result
/// @param[in]     alpha  scale \f$\alpha\f$ of the product
/// @param[in]     beta   scale \f$\beta\f$ of the input `C`
/// @param[in]     side   whether `A` multiplies from the left or the right
/// @param[in]     uplo   which triangle of `A` holds the data
/// @return event of the last enqueued vendor call; `C` is valid once it completes
/// @ingroup api_dispatch
template <Backend Back, ComplexScalar T>
BATCHLAS_API Event hemm_vendor(Queue& ctx,
                               const MatrixView<T, MatrixFormat::Dense>& A,
                               const MatrixView<T, MatrixFormat::Dense>& B,
                               const MatrixView<T, MatrixFormat::Dense>& C,
                               T alpha,
                               T beta,
                               Side side,
                               Uplo uplo);

}  // namespace batchlas::backend

namespace batchlas {

// Owning-argument (`f(ctx, Matrix, ...)`) and backend-deducing (`f(ctx, ...)`)
// overloads; see blas/queue-dispatch.hh.

BATCHLAS_DISPATCH_ON_QUEUE(hemm)

}  // namespace batchlas
