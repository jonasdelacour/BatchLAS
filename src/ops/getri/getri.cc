// SPDX-License-Identifier: MIT
// getri (flat-kernel-selection.md §4.3, R1): select::run takes the first kernel in the op's rules (or
// race) that can_run() admits. Blocked writes P into C and solves with two public trsm calls (each picks
// its own kernel); Vendor is cublas<t>getriBatched / rocsolver / LAPACKE.  getri_buffer_size has no C, so
// the key and can_run read A alone and both entry points reach the same choice (R5). Sizing runs under
// BumpAllocator::measuring() (inv.cc): nothing here touches the workspace or dereferences A.data_ptr().

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/getri.hh>
#include <batchlas/blas/functions/trsm.hh>

#include <src/kernels/common/info_span.hh>
#include <src/ops/getri/choice.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/ops/getri/getri_native.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <variant>

namespace batchlas {
namespace ops::getri {

using select::overloaded;

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

template <typename Scalar>
select::Key key_of(const MV<Scalar>& A) {
    return {{"n", A.rows()}, {"batch", A.batch_size()}};
}

// Correctness only (R3): false means the driver would throw or answer wrongly. Blocked's clauses
// are getri_blocked_dispatch's own checks on A (C, the pivot span and aliasing are argument
// errors the driver reports itself), plus a NETLIB refusal kept from the old packed-int32 format
// (every route now writes 1-based int64; a routing follow-up may drop it). Without LAPACKE
// (select::kHostNative) Blocked runs there. evidence: docs/perf/lu.md#lu-correctness-findings
// Vendor: exactly the launch's own guard. Not d.has_vendor && d.has_vendor: on ROCm
// rocSOLVER and rocBLAS are separate options, and getri_vendor<ROCM> needs only rocSOLVER.
template <Backend B, typename Scalar>
bool can_run(const GetriChoice& c, const select::Device& d, const MV<Scalar>& A) {
    // Masked: blocked and NETLIB's host loop skip an inactive item; the strided vendor calls cannot.
    const bool masked = detail::any_batch_mask(A);
    return std::visit(overloaded{
        [&](Blocked) {
            return select::natives_run_on(d) && d.has_sg32 && (B != Backend::NETLIB || select::kHostNative) &&
                   A.rows() == A.cols() && A.rows() >= 1 && A.batch_size() >= 1 && !A.is_heterogeneous();
        },
        [&](Fused) {
            return select::natives_run_on(d) && d.has_sg32 && (B != Backend::NETLIB || select::kHostNative) &&
                   A.rows() == A.cols() && A.batch_size() >= 1 && !A.is_heterogeneous() &&
                   ops::getri::getri_fused_fits<Scalar>(
                       A.rows(), static_cast<std::size_t>(d.slm_budget_for(ops::getri::getri_fused_wg(A.rows()))), d.max_wg);
        },
        [&](Vendor) {
            return select::factorization_vendor_available<B> && !A.is_heterogeneous() && (!masked || B == Backend::NETLIB);
        },
    }, c);
}

template <Backend B, typename Scalar>
Event launch(Queue& q, const GetriChoice& c, const MV<Scalar>& A, const MV<Scalar>& C, Span<int64_t> pivots,
             Span<std::byte> ws, Span<int32_t> info) {
    return std::visit(overloaded{
        [&](Blocked) {
            return ops::getri::getri_blocked_dispatch<Scalar>(
                q, A, C, pivots, ws, info,
                [](Queue& c2, const MV<Scalar>& ta, const MV<Scalar>& tb, Scalar talpha, Side tside, Uplo tuplo,
                   Transpose ttrans,
                   Diag tdiag) { return trsm<B, Scalar>(c2, ta, tb, talpha, tside, tuplo, ttrans, tdiag); });
        },
        [&](Fused) { return ops::getri::getri_fused_dispatch<Scalar>(q, A, C, pivots, info); },
        [&](Vendor) -> Event {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::getri_vendor<B, Scalar>(q, A, C, pivots, ws, info);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

// Exactly the chosen family's need (R5); Blocked's trsm calls take no workspace.
template <Backend B, typename Scalar>
std::size_t workspace(Queue& q, const GetriChoice& c, const MV<Scalar>& A) {
    return std::visit(overloaded{
        [&](Blocked) { return ops::getri::getri_blocked_buffer_size<Scalar>(q, A); },
        [&](Fused) -> std::size_t { return 0; },
        [&](Vendor) -> std::size_t {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::getri_vendor_buffer_size<B, Scalar>(q, A);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::getri

template <Backend Back, typename Scalar>
Event getri(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A_, const MatrixView<Scalar,
            MatrixFormat::Dense>& C_,
            Span<int64_t> pivots, Span<std::byte> workspace, Span<int32_t> info) {
    getri_validate_params<Scalar>(A_, C_);
    // Selection reads A alone, so A and C both carry the call's mask whichever operand brought it.
    const auto mask = detail::call_mask("getri", A_, C_);
    const bool adopt = !mask.empty() && A_.batch_size() == C_.batch_size();
    const auto A = adopt ? A_.with_batch_mask(mask) : A_;
    const auto C = adopt ? C_.with_batch_mask(mask) : C_;
    // An empty batch or matrix is a no-op under any pin, as gemm's is: it never reaches selection.
    if (A.batch_size() == 0) return ctx.create_event_after_external_work();
    if (A.rows() == 0) return detail::empty_problem(ctx, info, A.batch_size(), mask);
    // The coverage row's key: m = k = order, n = A.cols (equal unless the vendor takes a non-square A).
    const coverage::Shape shape{.m = A.rows(), .n = A.cols(), .k = A.rows(), .batch = A.batch_size()};
    const select::Key key = ops::getri::key_of<Scalar>(A);
    auto fits = select::fits_in<ops::getri::GetriChoice>(
        workspace.size(), [&](const auto& c) { return ops::getri::workspace<Back, Scalar>(ctx, c, A); });
    return select::run<Back, Scalar>(
        ops::getri::spec, ctx, key, ops::getri::candidates<Scalar>(),
        [&](const auto& c, const auto& d) { return ops::getri::can_run<Back, Scalar>(c, d, A); }, shape, key,
        [&](const auto& c) { return ops::getri::launch<Back, Scalar>(ctx, c, A, C, pivots, workspace, info); },
        fits);
}

template <Backend Back, typename Scalar>
size_t getri_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    getri_validate_params<Scalar>(A);
    (void)detail::call_mask("getri_buffer_size", A);
    if (A.batch_size() == 0 || A.rows() == 0) return 0;
    return select::workspace_of<Back, Scalar>(
        ops::getri::spec, ctx, ops::getri::key_of<Scalar>(A), ops::getri::candidates<Scalar>(),
        [&](const auto& k, const auto& d) { return ops::getri::can_run<Back, Scalar>(k, d, A); },
        [&](const auto& c) { return ops::getri::workspace<Back, Scalar>(ctx, c, A); });
}

#define GETRI_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, getri) BATCHLAS_INSTANTIATE_OP(B_, fp, getri_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(GETRI_INSTANTIATE)
#undef GETRI_INSTANTIATE

}  // namespace batchlas
