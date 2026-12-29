// SPDX-License-Identifier: MIT
#pragma once

#include <batchlas/config.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/blas/enums.hh>
#include <batchlas/blas/functions/syrk.hh>
#include <batchlas/blas/queue-dispatch.hh>

namespace batchlas {

// Signature aliases for explicit instantiation; see BATCHLAS_INSTANTIATE in
// src/util/template-instantiations.hh. Keep in sync with the declarations below.
namespace sig {
template <typename Scalar>
using herk = Event(Queue&,
                   const MatrixView<Scalar, MatrixFormat::Dense>&,
                   const MatrixView<Scalar, MatrixFormat::Dense>&,
                   float_t<Scalar>, float_t<Scalar>, Uplo, Transpose);

// Spelled out, not aliased to sig::herk: a vendor parameter order may differ
// from the public one (trsm's alpha is last).
template <typename Scalar>
using herk_vendor = Event(Queue&,
                          const MatrixView<Scalar, MatrixFormat::Dense>&,
                          const MatrixView<Scalar, MatrixFormat::Dense>&,
                          float_t<Scalar>,
                          float_t<Scalar>,
                          Uplo,
                          Transpose);
}  // namespace sig

/// @brief Batched Hermitian rank-k update.
///
/// For every batch item computes
/// \f[ C := \alpha A A^H + \beta C \quad (\texttt{NoTrans},\ A \text{ is } n \times k), \qquad
///     C := \alpha A^H A + \beta C \quad (\texttt{ConjTrans},\ A \text{ is } k \times n) \f]
/// with `C` Hermitian \f$n \times n\f$. Only the triangle of `C` named by `uplo` is written;
/// the other triangle is left exactly as it was (use `MatrixView::hermitize` to
/// mirror it). The diagonal comes out real: an imaginary part on `C`'s diagonal
/// is neither read nor produced.
///
/// \f$\alpha\f$ and \f$\beta\f$ are real (`float_t<T>`), as in BLAS `?herk`: a complex
/// \f$\alpha\f$ would make \f$\alpha A A^H\f$ non-Hermitian. For real `T`
/// the overload below forwards to syrk(). Also callable as
/// `herk(ctx, A, C, HerkOptions<T>{...})`, with owning `Matrix` arguments, and
/// without `Ba` (taken from `ctx.backend()`).
///
/// The kernel is chosen per call (@ref design_rules_and_race): `fold` runs one strided-batched gemm into scratch
/// folded into the `uplo` triangle; `gram` (\f$n \le 128\f$) and `triangular` (complex<float>) are tile
/// kernels over that triangle only; `vendor` is the per-item `cublas?herk` / `cblas_?herk` loop.
/// `BATCHLAS_HERK_ROUTE` = `auto` | `native` | `vendor` | `gram` | `triangular` | `fold` pins it.
///
/// @tparam Ba  backend the call is compiled for; must match `ctx`'s device
/// @tparam T   `std::complex<float>` or `std::complex<double>`
/// @param[in]     ctx     queue the work is enqueued on
/// @param[in]     A       batch of \f$n \times k\f$ (`NoTrans`) or \f$k \times n\f$ (`ConjTrans`)
///                        matrices; not modified
/// @param[in,out] C       batch of Hermitian \f$n \times n\f$ matrices; the `uplo` triangle is read
///                        scaled by \f$\beta\f$ and overwritten with the result, the other is untouched
/// @param[in]     alpha   real scale \f$\alpha\f$ of the product
/// @param[in]     beta    real scale \f$\beta\f$ of the input `C`
/// @param[in]     uplo    which triangle of `C` is read and written
/// @param[in]     transA  `Transpose::NoTrans` or `Transpose::ConjTrans`
/// @return event of the last enqueued kernel; `C` is valid once it completes
/// @pre `A` and `C` have the same batch size and conforming shapes per item.
/// @throws std::invalid_argument if the shapes do not conform (`Backend::CUDA`; the host
///         backend checks inside its deferred host task and throws std::runtime_error there)
/// @throws std::invalid_argument if `BATCHLAS_HERK_ROUTE` names a family that is not compiled for
///         `T` or cannot run the shape
/// @throws batchlas::NoRouteError when no family can run the call (a CPU queue without netlib, or a
///         heterogeneous batch vendor-free)
/// @note On `Backend::ROCM` only `fold` runs (rocBLAS has no ?herk wrapper here).
/// @see syrk, her2k, HerkOptions, @ref md_docs_2cpp-api, @ref md_docs_2perf_2level3 (the rule's crossover)
/// @ingroup api_blas3
template <Backend Ba, ComplexScalar T>
BATCHLAS_API Event herk(Queue& ctx,
                        const MatrixView<T, MatrixFormat::Dense>& A,
                        const MatrixView<T, MatrixFormat::Dense>& C,
                        float_t<T> alpha,
                        float_t<T> beta,
                        Uplo uplo,
                        Transpose transA);

/// @brief herk() for real `T`, where it is syrk(): `ConjTrans` means `Trans`.
/// @tparam Ba  backend the call is compiled for; must match `ctx`'s device
/// @tparam T   `float` or `double`
/// @param[in]     ctx     queue the work is enqueued on
/// @param[in]     A       batch of \f$n \times k\f$ (`NoTrans`) or \f$k \times n\f$ matrices; not modified
/// @param[in,out] C       batch of symmetric \f$n \times n\f$ matrices; only the `uplo` triangle is
///                        read (scaled by \f$\beta\f$) and written
/// @param[in]     alpha   scale \f$\alpha\f$ of the product
/// @param[in]     beta    scale \f$\beta\f$ of the input `C`
/// @param[in]     uplo    which triangle of `C` is read and written
/// @param[in]     transA  `NoTrans`, or `ConjTrans` / `Trans` for \f$A^T A\f$
/// @return event of the last enqueued kernel; `C` is valid once it completes
/// @note Selected, traced and pinned as `syrk`: `BATCHLAS_HERK_ROUTE` does not apply.
/// @ingroup api_blas3
template <Backend Ba, RealScalar T>
inline Event herk(Queue& ctx,
                  const MatrixView<T, MatrixFormat::Dense>& A,
                  const MatrixView<T, MatrixFormat::Dense>& C,
                  T alpha,
                  T beta,
                  Uplo uplo,
                  Transpose transA) {
    return syrk<Ba, T>(ctx, A, C, alpha, beta, uplo,
                       transA == Transpose::ConjTrans ? Transpose::Trans : transA);
}

}  // namespace batchlas

namespace batchlas::backend {

// Declaration only: each vendor TU defines and instantiates it for its Backend.
// The public herk is defined in src/ops/herk/herk.cc, outside every vendor TU.
// evidence: docs/design/vendor-independence.md#the-entry-point-facade
/// @brief Vendor-library implementation of herk (cuBLAS, host BLAS).
///
/// Not an entry point: batchlas::herk calls it. Same arguments and semantics.
/// @tparam Back  backend whose vendor library runs the call
/// @tparam T     `std::complex<float>` or `std::complex<double>`
/// @param[in]     ctx     queue the work is enqueued on
/// @param[in]     A       batch of \f$n \times k\f$ (`NoTrans`) or \f$k \times n\f$ (`ConjTrans`)
///                        matrices; not modified
/// @param[in,out] C       batch of Hermitian \f$n \times n\f$ matrices; the `uplo` triangle is read
///                        scaled by \f$\beta\f$ and overwritten with the result
/// @param[in]     alpha   real scale \f$\alpha\f$ of the product
/// @param[in]     beta    real scale \f$\beta\f$ of the input `C`
/// @param[in]     uplo    which triangle of `C` is read and written
/// @param[in]     transA  `Transpose::NoTrans` or `Transpose::ConjTrans`
/// @return event of the last enqueued vendor call; `C` is valid once it completes
/// @ingroup api_dispatch
template <Backend Back, ComplexScalar T>
BATCHLAS_API Event herk_vendor(Queue& ctx,
                               const MatrixView<T, MatrixFormat::Dense>& A,
                               const MatrixView<T, MatrixFormat::Dense>& C,
                               float_t<T> alpha,
                               float_t<T> beta,
                               Uplo uplo,
                               Transpose transA);

}  // namespace batchlas::backend

namespace batchlas {

// Owning-argument (`f(ctx, Matrix, ...)`) and backend-deducing (`f(ctx, ...)`)
// overloads; see blas/queue-dispatch.hh.

BATCHLAS_DISPATCH_ON_QUEUE(herk)

}  // namespace batchlas
