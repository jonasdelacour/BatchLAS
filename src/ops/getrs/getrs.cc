// SPDX-License-Identifier: MIT
// getrs (flat-kernel-selection.md §4.3, R1): select::run takes the first entry of the nearest
// tuned/getrs.<device>.txt row that can_run() admits. Cta permutes and solves both triangles in
// one kernel with the right-hand sides resident in local memory; Blocked applies the interchanges and
// calls the public trsm twice.

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/getrs.hh>
#include <batchlas/blas/functions/trsm.hh>

#include <src/ops/getrs/choice.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/ops/getrs/getrs_native.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <variant>

namespace batchlas {
namespace ops::getrs {

using select::overloaded;

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

// No table reads `trans`; a race compares calls that do the same work.
template <typename Scalar>
select::Key key_of(const MV<Scalar>& A, const MV<Scalar>& B, Transpose transA) {
    return {{"trans", transA == Transpose::NoTrans ? "N" : "T"}, {"n", A.rows()}, {"nrhs", B.cols()},
            {"batch", A.batch_size()}};
}

// Correctness only (R3): false means the driver would throw or answer wrongly. Both natives
// re-check exactly this at their entry. A non-conforming pair (A not square, rows or batch
// disagreeing) is left to the vendor, as before. No native runs under NETLIB unless the build has no
// LAPACKE (select::kHostNative): a gate from the old packed-int32 format (every route now writes
// 1-based int64), kept until a routing follow-up drops it.
// Masked: cta, blocked and NETLIB's host loop skip an inactive item; the strided vendor calls cannot.
template <Backend B, typename Scalar>
bool can_run(const GetrsChoice& c, const select::Device& d, const MV<Scalar>& A, const MV<Scalar>& Bm) {
    const bool masked = detail::any_batch_mask(A, Bm);
    const std::int64_t n = A.rows(), nrhs = Bm.cols();
    const bool conforming = A.cols() == n && Bm.rows() == n && Bm.batch_size() == A.batch_size();
    const bool native = (B != Backend::NETLIB || select::kHostNative) && select::natives_run_on(d) && d.has_sg32 &&
                        conforming && !A.is_heterogeneous() &&
                        !Bm.is_heterogeneous() && n >= 1 && nrhs >= 1 && A.batch_size() >= 1;
    return std::visit(overloaded{
        [&](Cta) {
            // The fused work-group never drops below 32 lanes (getrs_fused_wg).
            const auto cap = ops::getrs::getrs_fused_max_rhs_elems<Scalar>(static_cast<std::size_t>(d.slm_budget));
            return native && d.max_wg >= 32 &&
                   nrhs <= ops::getrs::kGetrsFusedMaxRhs &&
                   static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs) <= cap;
        },
        [&](Blocked) { return native; },
        [&](Vendor) {
            return d.has_vendor && !A.is_heterogeneous() && !Bm.is_heterogeneous() && (!masked || B == Backend::NETLIB);
        },
    }, c);
}

template <Backend B, typename Scalar>
Event launch(Queue& q, const GetrsChoice& c, const MV<Scalar>& A, const MV<Scalar>& Bm, Transpose transA,
             Span<std::int64_t> pivots, Span<std::byte> ws) {
    return std::visit(overloaded{
        [&](Cta) { return ops::getrs::getrs_fused_dispatch<Scalar>(q, A, Bm, transA, pivots, ws); },
        [&](Blocked) {
            return ops::getrs::getrs_blocked_dispatch<Scalar>(
                q, A, Bm, transA, pivots, ws,
                [](Queue& c2, const MV<Scalar>& ta, const MV<Scalar>& tb, Scalar talpha, Side tside, Uplo tuplo,
                   Transpose ttrans,
                   Diag tdiag) { return trsm<B, Scalar>(c2, ta, tb, talpha, tside, tuplo, ttrans, tdiag); });
        },
        [&](Vendor) -> Event {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::getrs_vendor<B, Scalar>(q, A, Bm, transA, pivots, ws);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

// Exactly the chosen family's need (R5). Nothing here dereferences A or B: a measuring pass
// hands null data pointers.
template <Backend B, typename Scalar>
std::size_t workspace(Queue& q, const GetrsChoice& c, const MV<Scalar>& A, const MV<Scalar>& Bm, Transpose transA) {
    return std::visit(overloaded{
        [&](Cta) { return ops::getrs::getrs_fused_buffer_size<Scalar>(q, A, Bm, transA); },
        [&](Blocked) { return ops::getrs::getrs_blocked_buffer_size<Scalar>(q, A, Bm, transA); },
        [&](Vendor) -> std::size_t {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::getrs_vendor_buffer_size<B, Scalar>(q, A, Bm, transA);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::getrs

template <Backend Back, typename Scalar>
Event getrs(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, const MatrixView<Scalar,
            MatrixFormat::Dense>& B,
            Transpose transA, Span<int64_t> pivots, Span<std::byte> workspace) {
    getrs_validate_params<Scalar>(A, B);
    // Both operands carry the call's mask whichever brought it, so the solves' children see it.
    const auto mask = detail::call_mask("getrs", A, B);
    const bool adopt = !mask.empty() && A.batch_size() == B.batch_size();
    const auto Am = adopt ? A.with_batch_mask(mask) : A;
    const auto Bmk = adopt ? B.with_batch_mask(mask) : B;
    // An empty batch or matrix is a no-op under any pin, as gemm's is: it never reaches selection.
    if (A.batch_size() == 0 || B.rows() == 0 || B.cols() == 0) return ctx.create_event_after_external_work();
    // The coverage row's key: m = k = order, n = nrhs, and transA (the field separating rows).
    const coverage::Shape shape{.m = A.rows(), .n = B.cols(), .k = A.rows(), .batch = A.batch_size(),
                                .transA = transA};
    const select::Key key = ops::getrs::key_of<Scalar>(A, B, transA);
    auto fits = select::fits_in<ops::getrs::GetrsChoice>(
        workspace.size(), [&](const auto& c) { return ops::getrs::workspace<Back, Scalar>(ctx, c, A, B, transA); });
    return select::run<Back, Scalar>(
        ops::getrs::spec, ctx, key, ops::getrs::candidates<Scalar>(),
        [&](const auto& c, const auto& d) { return ops::getrs::can_run<Back, Scalar>(c, d, A, B); }, shape, key,
        [&](const auto& c) { return ops::getrs::launch<Back, Scalar>(ctx, c, Am, Bmk, transA, pivots, workspace); },
        fits);
}

template <Backend Back, typename Scalar>
size_t getrs_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         const MatrixView<Scalar, MatrixFormat::Dense>& B, Transpose transA) {
    getrs_validate_params<Scalar>(A, B);
    (void)detail::call_mask("getrs_buffer_size", A, B);
    if (A.batch_size() == 0 || B.rows() == 0 || B.cols() == 0) return 0;
    return select::workspace_of<Back, Scalar>(
        ops::getrs::spec, ctx, ops::getrs::key_of<Scalar>(A, B, transA), ops::getrs::candidates<Scalar>(),
        [&](const auto& k, const auto& d) { return ops::getrs::can_run<Back, Scalar>(k, d, A, B); },
        [&](const auto& c) { return ops::getrs::workspace<Back, Scalar>(ctx, c, A, B, transA); });
}

#define GETRS_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, getrs) BATCHLAS_INSTANTIATE_OP(B_, fp, getrs_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(GETRS_INSTANTIATE)
#undef GETRS_INSTANTIATE

}  // namespace batchlas
