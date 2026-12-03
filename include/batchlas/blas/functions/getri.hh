// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief Batched matrix inverse from LU factors (getri) and its workspace query.
/// @ingroup api_factorizations

#include <batchlas/config.hh>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/blas/enums.hh>
#include <batchlas/blas/queue-dispatch.hh>

namespace batchlas {

// Signature aliases for explicit instantiation; see BATCHLAS_INSTANTIATE in
// src/util/template-instantiations.hh. Keep in sync with the declarations below.
namespace sig {
template <typename Scalar>
using getri = Event(Queue&,
                    const MatrixView<Scalar, MatrixFormat::Dense>&,
                    const MatrixView<Scalar, MatrixFormat::Dense>&,
                    Span<int64_t>, Span<std::byte>, Span<int32_t>);

template <typename Scalar>
using getri_buffer_size = size_t(Queue&,
                                 const MatrixView<Scalar, MatrixFormat::Dense>&);

// Vendor signatures are spelled out, not aliased: a vendor parameter list can differ.
template <typename Scalar>
using getri_vendor = Event(Queue&,
                           const MatrixView<Scalar, MatrixFormat::Dense>&,
                           const MatrixView<Scalar, MatrixFormat::Dense>&,
                           Span<int64_t>,
                           Span<std::byte>,
                           Span<int32_t>);

template <typename Scalar>
using getri_vendor_buffer_size = size_t(Queue&,
                                        const MatrixView<Scalar, MatrixFormat::Dense>&);
}  // namespace sig

/// @brief Validates A for getri_buffer_size(): non-negative extents only.
/// @tparam Scalar  scalar type (float, double, std::complex<float>, std::complex<double>)
/// @param[in] A  batch of LU factors getri_buffer_size() will get; only the extents are read
/// @throws batchlas::invalid_argument on negative extents
/// @ingroup api_factorizations_lowlevel
// Runs before choose() in src/ops/getri/getri.cc, because the key reads A.rows()/A.cols().
// Two arities because the query takes A alone and getri's key and can_run are
// functions of A alone; neither checks squareness, agreement of A and C, or the
// pivots length (a non-square A fails can_run(Blocked) and goes to the vendor).
// evidence: docs/design/vendor-independence.md#positional-validators-reject-only-what-no-route-can-serve
template <typename Scalar>
inline void getri_validate_params(const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    if (A.rows() < 0 || A.cols() < 0) {
        throw batchlas::invalid_argument(
            "getri: Matrix dimensions cannot be negative (A: rows=" +
            std::to_string(A.rows()) + ", cols=" + std::to_string(A.cols()) + ")");
    }
}

/// @brief Validates A and C for the positional getri(): non-negative extents, C not aliasing A.
/// @tparam Scalar  scalar type (float, double, std::complex<float>, std::complex<double>)
/// @param[in] A  batch of LU factors getri() will get; only the extents and data pointer are read
/// @param[in] C  batch of outputs getri() will get; only the extents and data pointer are read
/// @throws batchlas::invalid_argument on negative extents of A or C, or if a non-empty C
///         starts at A's storage (getri is out of place on every backend)
/// @ingroup api_factorizations_lowlevel
template <typename Scalar>
inline void getri_validate_params(const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                  const MatrixView<Scalar, MatrixFormat::Dense>& C) {
    getri_validate_params<Scalar>(A);
    if (C.rows() < 0 || C.cols() < 0) {
        throw batchlas::invalid_argument(
            "getri: Matrix dimensions cannot be negative (C: rows=" +
            std::to_string(C.rows()) + ", cols=" + std::to_string(C.cols()) + ")");
    }
    if (A.rows() > 0 && A.batch_size() > 0 && C.data_ptr() == A.data_ptr()) {
        throw batchlas::invalid_argument("getri: C aliases A; getri is out of place");
    }
}

/// @brief Batched inverse \f$ C = A^{-1} \f$ from the LU factors produced by getrf().
///
/// A and @p pivots must be exactly what getrf() produced (see getrf() for the
/// 1-based int64 pivot format, identical on every backend). The inverse is
/// written to C, out of place; A is not part of the output.
///
/// Asynchronous: C and @p info are readable after the returned event is waited on.
/// @tparam B  backend; the backend-deducing overload takes it from `ctx.backend()`
/// @tparam Scalar  scalar type (float, double, std::complex<float>, std::complex<double>)
/// @param[in]  ctx        queue the kernels are enqueued on
/// @param[in]  A          batch of \f$n \times n\f$ LU factors from getrf(); not modified
/// @param[out] C          batch of \f$n \times n\f$ outputs, receives \f$ A^{-1} \f$; must not alias A
/// @param[in]  pivots     pivots from getrf() on the same backend, `n * batch` entries
/// @param[out] workspace  device-accessible scratch of at least getri_buffer_size() bytes;
///                        contents undefined on return
/// @param[out] info       per-item LAPACK status, one int32 per batch item: 0 on
///                        success, \f$i > 0\f$ if \f$U_{ii}\f$ is exactly zero, so the item has
///                        no inverse (its C is not meaningful). Empty span = not requested.
/// @return event of the last enqueued kernel
/// @pre A and C square of the same order and batch, and
///      `pivots.size() >= n * batch` (checked by the option overloads only)
/// @throws batchlas::invalid_argument on negative extents, or if C aliases A
/// @throws batchlas::NoRouteError if no native kernel can run the shape and the
///         vendor library was not built in
/// @note The workspace size does not depend on whether @p info is requested.
/// @ingroup api_factorizations
// evidence: docs/design/vendor-independence.md#per-item-info-spans-for-potrf-getrf-and-getri
template <Backend B, typename Scalar>
BATCHLAS_API Event getri(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         const MatrixView<Scalar, MatrixFormat::Dense>& C,
                         Span<int64_t> pivots,
                         Span<std::byte> workspace,
                         Span<int32_t> info);

/// @brief getri() without per-item status (`info` not requested).
/// @param[in]  ctx        queue the kernels are enqueued on
/// @param[in]  A          batch of \f$n \times n\f$ LU factors from getrf(); not modified
/// @param[out] C          batch of \f$n \times n\f$ outputs, receives \f$ A^{-1} \f$; must not alias A
/// @param[in]  pivots     pivots from getrf() on the same backend, `n * batch` entries
/// @param[out] workspace  scratch of at least getri_buffer_size() bytes; contents undefined on return
/// @return event of the last enqueued kernel
/// @ingroup api_factorizations
// Not a defaulted `info`: the sig:: aliases are function types (see potrf.hh).
template <Backend B, typename Scalar>
inline Event getri(Queue& ctx,
            const MatrixView<Scalar, MatrixFormat::Dense>& A,
            const MatrixView<Scalar, MatrixFormat::Dense>& C,
            Span<int64_t> pivots,
            Span<std::byte> workspace) {
        return getri<B, Scalar>(ctx, A, C, pivots, workspace, Span<int32_t>{});
}

/// @brief Workspace, in bytes, that getri() needs for A on this queue.
///
/// Takes A alone: the kernel choice, and therefore the size, depends only on A.
/// @param[in] ctx  queue the inversion will run on (kernel selection reads its device)
/// @param[in] A    batch of \f$n \times n\f$ LU factors getri() will get; only the shape is read
/// @return bytes to pass as the `workspace` span of getri()
/// @ingroup api_factorizations_lowlevel
template <Backend B, typename Scalar>
BATCHLAS_API size_t getri_buffer_size(Queue& ctx,
                                      const MatrixView<Scalar, MatrixFormat::Dense>& A);

}  // namespace batchlas

namespace batchlas::backend {

/// @brief Vendor arm of getri(); called by getri() when it selects the `vendor`
///        kernel family, not by users.
/// @param[in]  ctx        queue the kernels are enqueued on
/// @param[in]  A          batch of \f$n \times n\f$ LU factors from getrf(); not modified
/// @param[out] C          batch of \f$n \times n\f$ outputs, receives \f$ A^{-1} \f$
/// @param[in]  pivots     pivots from getrf() on the same backend
/// @param[out] workspace  scratch of at least getri_vendor_buffer_size() bytes; contents undefined
///                        on return
/// @param[out] info_out   per-item LAPACK status as getri()'s `info`; empty means not requested
/// @return event of the last enqueued kernel
/// @ingroup api_dispatch
// DECLARATION ONLY: the public getri is defined in src/ops/getri/getri.cc.
// evidence: docs/design/vendor-independence.md#the-entry-point-facade
template <Backend B, typename Scalar>
BATCHLAS_API Event getri_vendor(Queue& ctx,
                                const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                const MatrixView<Scalar, MatrixFormat::Dense>& C,
                                Span<int64_t> pivots,
                                Span<std::byte> workspace,
                                Span<int32_t> info_out);

/// @brief Workspace query of the vendor arm of getri().
/// @param[in] ctx  queue the call will run on
/// @param[in] A    batch of \f$n \times n\f$ LU factors the call will get; only the shape is read
/// @return bytes to pass as the `workspace` span of backend::getri_vendor()
/// @ingroup api_dispatch
template <Backend B, typename Scalar>
BATCHLAS_API size_t getri_vendor_buffer_size(Queue& ctx,
                                             const MatrixView<Scalar, MatrixFormat::Dense>& A);

}  // namespace batchlas::backend

namespace batchlas {

// Owning-container and backend-deducing overloads; see blas/queue-dispatch.hh.

BATCHLAS_DISPATCH_ON_QUEUE(getri)
BATCHLAS_DISPATCH_ON_QUEUE(getri_buffer_size)

}  // namespace batchlas
