// SPDX-License-Identifier: MIT
// potrf (flat-kernel-selection.md §4.3, R1): select::run takes the first kernel in the op's rules (or
// race) that can_run() admits. Kernel bodies live in kernels/potrf_{tiny,cta,lpanel,blocked,tiled}.cc.

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/gemm.hh>
#include <batchlas/blas/functions/potrf.hh>
#include <batchlas/blas/functions/trsm.hh>

#include <src/kernels/common/info_span.hh>
#include <src/ops/potrf/choice.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/ops/potrf/potrf_native.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <cstddef>
#include <variant>

namespace batchlas {
namespace ops::potrf {

using select::overloaded;

template <typename Scalar>
select::Key key_of(const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo uplo) {
    return {{"uplo", uplo == Uplo::Lower ? "L" : "U"}, {"n", A.rows()}, {"batch", A.batch_size()}};
}

// Correctness only (R3): false means the driver would throw or answer wrongly. Each clause
// is the argument check at the top of that driver's *_dispatch. The vendor factors each item at
// the storage order, so no family takes a heterogeneous batch (known-defects #12).
template <typename Scalar>
bool can_run(const PotrfChoice& c, const select::Device& d, const MatrixView<Scalar, MatrixFormat::Dense>& A,
             Uplo uplo) {
    // Every native family honours a batch mask; the vendor's batched call cannot skip an item.
    const bool masked = detail::any_batch_mask(A);
    const int64_t n = A.rows();
    const auto budget = static_cast<std::size_t>(d.slm_budget);
    // The kernels take no backend parameter, so only the run-time half of the host-native gate applies.
    const bool native = select::natives_run_on(d) && d.has_sg32 && !A.is_heterogeneous() && n >= 1 &&
                        A.batch_size() >= 1;
    return std::visit(overloaded{
        [&](Tiny) {
            return native && n <= ops::potrf::potrf_tiny_max_n<Scalar>() &&
                   d.max_wg >= resident::kTinyWgSize;
        },
        [&](Cta) { return native && n <= ops::potrf::potrf_cta_max_n_for_slm<Scalar>(budget); },
        [&](const Lpanel& l) {
            // 0 for a panel width this scalar type does not instantiate.
            return native && uplo == Uplo::Lower &&
                   n <= ops::potrf::potrf_lpanel_max_n_for_slm<Scalar>(budget, d.max_wg,
                                                                       resident::kMinBlocksPerSm, l.panel);
        },
        [&](Blocked) {
            // Either triangle; its leaf is the CTA kernel, so CTA must hold at least order 1.
            return native &&
                   ops::potrf::potrf_cta_max_n_for_slm<Scalar>(budget) >= 1;
        },
        [&](Tiled) {
            return native && uplo == Uplo::Lower &&
                   ops::potrf::potrf_tiled_fits<Scalar>(budget, d.max_wg, A.rows(), A.batch_size());
        },
        [&](Vendor) { return d.has_vendor && !A.is_heterogeneous() && !masked; },
    }, c);
}

template <Backend B, typename Scalar>
Event launch(Queue& q, const PotrfChoice& c, const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo uplo,
             Span<std::byte> ws, Span<int32_t> info) {
    using MV = MatrixView<Scalar, MatrixFormat::Dense>;
    return std::visit(overloaded{
        [&](Tiny) { return ops::potrf::potrf_tiny_dispatch<Scalar>(q, A, uplo, ws, info); },
        [&](Cta) { return ops::potrf::potrf_cta_dispatch<Scalar>(q, A, uplo, ws, info); },
        [&](const Lpanel& l) {
            return ops::potrf::potrf_lpanel_dispatch<Scalar>(q, A, uplo, ws, info, resident::kMinBlocksPerSm,
                                                             l.panel);
        },
        [&](Blocked) {
            // The public gemm and trsm: each child decides its own kernel.
            return ops::potrf::potrf_blocked_dispatch<Scalar>(
                q, A, uplo, ws, info,
                [](Queue& c, const MV& a, const MV& b, const MV& r, Scalar alpha, Scalar beta, Transpose ta,
                   Transpose tb, ComputePrecision p) { return gemm<B, Scalar>(c, a, b, r, alpha, beta, ta, tb, p); },
                [](Queue& c, const MV& a, const MV& b, Scalar alpha, Side s, Uplo u, Transpose t, Diag dg) {
                    return trsm<B, Scalar>(c, a, b, alpha, s, u, t, dg);
                });
        },
        [&](Tiled) { return ops::potrf::potrf_tiled_dispatch<Scalar>(q, A, uplo, ws, info); },
        [&](Vendor) -> Event {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::potrf_vendor<B, Scalar>(q, A, uplo, ws, info);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

// Exactly the chosen family's need (R5). Pure: no launch, no data read.
template <Backend B, typename Scalar>
std::size_t workspace(Queue& q, const PotrfChoice& c, const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo uplo) {
    return std::visit(overloaded{
        [&](Tiny) { return ops::potrf::potrf_tiny_buffer_size<Scalar>(q, A); },
        [&](Cta) { return ops::potrf::potrf_cta_buffer_size<Scalar>(q, A); },
        [&](const Lpanel&) { return ops::potrf::potrf_lpanel_buffer_size<Scalar>(q, A); },
        [&](Blocked) { return ops::potrf::potrf_blocked_buffer_size<Scalar>(q, A, uplo); },
        [&](Tiled) { return ops::potrf::potrf_tiled_buffer_size<Scalar>(q, A); },
        [&](Vendor) -> std::size_t {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::potrf_vendor_buffer_size<B, Scalar>(q, A, uplo);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::potrf

template <Backend B, typename Scalar>
Event potrf(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo uplo, Span<std::byte> workspace,
            Span<int32_t> info) {
    potrf_validate_params<Scalar>(A, uplo);
    const auto mask = detail::call_mask("potrf", A);
    // An empty batch or matrix is a no-op under any pin, as gemm's is: it never reaches selection.
    if (A.batch_size() == 0) return ctx.create_event_after_external_work();
    if (A.rows() == 0) return detail::empty_problem(ctx, info, A.batch_size(), mask);
    // uplo is part of the coverage key; never inferred.
    const coverage::Shape shape{.m = A.rows(), .n = A.rows(), .k = A.rows(), .batch = A.batch_size(), .uplo = uplo};
    auto fits = select::fits_in<ops::potrf::PotrfChoice>(
        workspace.size(), [&](const auto& c) { return ops::potrf::workspace<B, Scalar>(ctx, c, A, uplo); });
    return select::run<B, Scalar>(
        ops::potrf::spec, ctx, ops::potrf::key_of(A, uplo), ops::potrf::candidates<Scalar>(),
        [&](const auto& c, const auto& d) { return ops::potrf::can_run<Scalar>(c, d, A, uplo); }, shape, {},
        [&](const auto& c) { return ops::potrf::launch<B, Scalar>(ctx, c, A, uplo, workspace, info); },
        fits);
}

template <Backend B, typename Scalar>
size_t potrf_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo uplo) {
    potrf_validate_params<Scalar>(A, uplo);
    (void)detail::call_mask("potrf_buffer_size", A);
    if (A.batch_size() == 0 || A.rows() == 0) return 0;
    return select::workspace_of<B, Scalar>(
        ops::potrf::spec, ctx, ops::potrf::key_of(A, uplo), ops::potrf::candidates<Scalar>(),
        [&](const auto& k, const auto& d) { return ops::potrf::can_run<Scalar>(k, d, A, uplo); },
        [&](const auto& c) { return ops::potrf::workspace<B, Scalar>(ctx, c, A, uplo); });
}

#define POTRF_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, potrf) BATCHLAS_INSTANTIATE_OP(B_, fp, potrf_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(POTRF_INSTANTIATE)
#undef POTRF_INSTANTIATE

}  // namespace batchlas
