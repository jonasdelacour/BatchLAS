// SPDX-License-Identifier: MIT
// orgqr (flat-kernel-selection.md §4.3, R1): select::run takes the first entry of the nearest
// tuned/orgqr.<device>.txt row that can_run() admits. Blocked writes an identity and applies Q to
// it through the public ormqr, which picks its own kernel; Vendor is the library's per-item orgqr loop.

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/orgqr.hh>
#include <batchlas/blas/functions/ormqr.hh>

#include <src/ops/orgqr/choice.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/ops/orgqr/orgqr_native.hh>
#include <src/util/template-instantiations.hh>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <variant>

namespace batchlas {
namespace ops::orgqr {

using select::overloaded;

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

// No table reads `batch`; a race times one batch size.
template <typename Scalar>
select::Key key_of(const MV<Scalar>& A) {
    return {{"m", A.rows()}, {"n", A.cols()}, {"batch", A.batch_size()}};
}

// Correctness only (R3): false means the driver would throw. Blocked's clauses are
// orgqr_blocked_dispatch's own checks (one identity and one apply serve the whole batch, and
// Q's columns live in C^m, so n <= m); its tau-length check is an argument error, left to the
// driver. The vendor runs each item at the top-level (m, n): no heterogeneous batch.
template <Backend B, typename Scalar>
bool can_run(const OrgqrChoice& c, const select::Device& d, const MV<Scalar>& A) {
    const bool masked = detail::any_batch_mask(A);
    return std::visit(overloaded{
        // Masked: the identity and copy-back kernels skip an inactive item, and the apply is the
        // routed ormqr (Left, NoTrans).
        [&](Blocked) {
            return select::natives_run_on(d) && !A.is_heterogeneous() &&
                   A.rows() >= 1 && A.cols() >= 1 && A.batch_size() >= 1 && A.cols() <= A.rows();
        },
        // NETLIB's host loop skips an inactive item; a strided vendor call cannot.
        [&](Vendor) { return d.has_vendor && !A.is_heterogeneous() && (!masked || B == Backend::NETLIB); },
    }, c);
}

// The apply seams: the public ormqr and its sizing, so the apply picks its own kernel and its
// workspace comes from the same routed query as the call.
template <Backend B, typename Scalar>
Event apply_q(Queue& c, const MV<Scalar>& oa, const MV<Scalar>& oc, Side os, Transpose ot, Span<Scalar> otau,
              Span<std::byte> ows, int32_t obs) {
    return ::batchlas::ormqr<B, Scalar>(c, oa, oc, os, ot, otau, ows, obs);
}
template <Backend B, typename Scalar>
std::size_t apply_q_size(Queue& c, const MV<Scalar>& oa, const MV<Scalar>& oc, Side os, Transpose ot, Span<Scalar> otau,
                         int32_t obs) {
    return ormqr_buffer_size<B, Scalar>(c, oa, oc, os, ot, otau, obs);
}

template <Backend B, typename Scalar>
Event launch(Queue& q, const OrgqrChoice& c, const MV<Scalar>& A, Span<Scalar> tau, Span<std::byte> ws) {
    return std::visit(overloaded{
        [&](Blocked) {
            return ops::orgqr::orgqr_blocked_dispatch<Scalar>(q, A, tau, ws, apply_q<B, Scalar>, apply_q_size<B,
                                                              Scalar>);
        },
        [&](Vendor) -> Event {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::orgqr_vendor<B, Scalar>(q, A, tau, ws);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

// Exactly the chosen family's need (R5). The vendor's is batch-linear (a per-item loop), so a
// native call must never be sized by it (gigabytes at saturating batch).
// evidence: docs/perf/qr.md#the-orgqr_buffer_size-latent-defect
template <Backend B, typename Scalar>
std::size_t workspace(Queue& q, const OrgqrChoice& c, const MV<Scalar>& A, Span<Scalar> tau) {
    return std::visit(overloaded{
        [&](Blocked) { return ops::orgqr::orgqr_blocked_buffer_size<Scalar>(q, A, tau, apply_q_size<B, Scalar>); },
        [&](Vendor) -> std::size_t {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::orgqr_vendor_buffer_size<B, Scalar>(q, A, tau);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::orgqr

template <Backend Back, typename Scalar>
Event orgqr(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Span<Scalar> tau, Span<std::byte> workspace) {
    orgqr_validate_params<Scalar>(A);
    (void)detail::call_mask("orgqr", A);
    // An empty batch or matrix is a no-op under any pin, as gemm's is: it never reaches selection.
    if (A.batch_size() == 0 || A.rows() == 0 || A.cols() == 0) return ctx.create_event_after_external_work();
    // The coverage row's key: k = min(m, n) reflectors, (Left, NoTrans).
    const coverage::Shape shape{.m = A.rows(), .n = A.cols(), .k = std::min(A.rows(), A.cols()),
                                .batch = A.batch_size(), .transA = Transpose::NoTrans, .side = Side::Left};
    const select::Key key = ops::orgqr::key_of<Scalar>(A);
    auto fits = select::fits_in<ops::orgqr::OrgqrChoice>(
        workspace.size(), [&](const auto& c) { return ops::orgqr::workspace<Back, Scalar>(ctx, c, A, tau); });
    return select::run<Back, Scalar>(
        ops::orgqr::spec, ctx, key, ops::orgqr::candidates<Scalar>(),
        [&](const auto& c, const auto& d) { return ops::orgqr::can_run<Back, Scalar>(c, d, A); }, shape, key,
        [&](const auto& c) { return ops::orgqr::launch<Back, Scalar>(ctx, c, A, tau, workspace); },
        fits);
}

template <Backend Back, typename Scalar>
size_t orgqr_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Span<Scalar> tau) {
    orgqr_validate_params<Scalar>(A);
    (void)detail::call_mask("orgqr_buffer_size", A);
    if (A.batch_size() == 0 || A.rows() == 0 || A.cols() == 0) return 0;
    return select::workspace_of<Back, Scalar>(
        ops::orgqr::spec, ctx, ops::orgqr::key_of<Scalar>(A), ops::orgqr::candidates<Scalar>(),
        [&](const auto& k, const auto& d) { return ops::orgqr::can_run<Back, Scalar>(k, d, A); },
        [&](const auto& c) { return ops::orgqr::workspace<Back, Scalar>(ctx, c, A, tau); });
}

#define ORGQR_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, orgqr) BATCHLAS_INSTANTIATE_OP(B_, fp, orgqr_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(ORGQR_INSTANTIATE)
#undef ORGQR_INSTANTIATE

}  // namespace batchlas
