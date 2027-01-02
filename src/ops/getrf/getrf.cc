// SPDX-License-Identifier: MIT
// getrf (flat-kernel-selection.md §4.3, R1; phase 5): select::run takes the first kernel in the op's
// rules (or race) that can_run() admits. Tiny holds the whole matrix in registers, Cta in local memory;
// Blocked factorises Cta-sized panels and updates the rest with the public trsm and gemm, each of which
// picks its own kernel. PIVOTS: every family writes 1-based int64 (getrf_native.hh; the vendor adapters
// widen). No native family runs on NETLIB unless it has no LAPACKE (select::kHostNative), a gate from the
// old packed-int32 format that a routing follow-up may drop. An m x n item has min(m, n) pivots at stride
// min(m, n); Cta and Blocked take it, Tiny is square-only. evidence:
// docs/perf/lu.md#getrf-non-square-m-x-n

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/gemm.hh>
#include <batchlas/blas/functions/getrf.hh>
#include <batchlas/blas/functions/trsm.hh>

#include <src/kernels/common/broken_input.hh>
#include <src/kernels/common/info_span.hh>
#include <src/ops/getrf/choice.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/ops/getrf/getrf_native.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <variant>

namespace batchlas {
namespace ops::getrf {

using select::overloaded;

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

template <typename Scalar>
select::Key key_of(const MV<Scalar>& A) {
    return {{"n", A.rows()}, {"batch", A.batch_size()}};
}

// Correctness only (R3): false means the driver would throw or answer wrongly. Each clause is the
// argument check at the top of that driver's *_dispatch. One launch covers the batch with a single
// (n, ld, stride), so no family takes a heterogeneous batch: every vendor runs each item at the
// top-level order (known-defects #12). Masked: tiny, cta, blocked and NETLIB's host loop skip an
// inactive item; the strided vendor calls cannot.
template <Backend B, typename Scalar>
bool can_run(const GetrfChoice& c, const select::Device& d, const MV<Scalar>& A) {
    const bool masked = detail::any_batch_mask(A);
    const std::int64_t m = A.rows(), n = A.cols();
    const bool native = (B != Backend::NETLIB || select::kHostNative) && select::natives_run_on(d) && d.has_sg32 &&
                        !A.is_heterogeneous() && m >= 1 &&
                        n >= 1 && A.batch_size() >= 1;
    const auto budget = static_cast<std::size_t>(d.slm_budget);
    return std::visit(overloaded{
        [&](Tiny) {
            return native && m == n && n <= ops::getrf::getrf_tiny_max_n<Scalar>() &&
                   d.max_wg >= resident::kTinyWgSize;
        },
        [&](Cta) {
            return native && (m == n ? n <= ops::getrf::getrf_cta_max_n_for_slm<Scalar>(budget)
                                     : ops::getrf::getrf_cta_fits_rect<Scalar>(static_cast<int>(m), static_cast<int>(n),
                                                                               budget));
        },
        [&](Blocked) {
            // min_blocks 1: the driver asks whether the panel leaf's argmax slots fit at all.
            return native &&
                   ops::getrf::getrf_cta_max_n_for_slm<Scalar>(budget, 1) >= 1;
        },
        // cuBLAS getrfBatched is square-only (it would factor rows() x rows()); LAPACKE and rocSOLVER take m x n.
        [&](Vendor) {
            return d.has_vendor && !A.is_heterogeneous() && (B != Backend::CUDA || A.rows() == A.cols()) &&
                   (!masked || B == Backend::NETLIB);
        },
    }, c);
}

template <Backend B, typename Scalar>
Event launch(Queue& q, const GetrfChoice& c, const MV<Scalar>& A, Span<int64_t> pivots, Span<std::byte> ws,
             Span<int32_t> info) {
    return std::visit(overloaded{
        [&](Tiny) { return ops::getrf::getrf_tiny_dispatch<Scalar>(q, A, pivots, ws, info); },
        [&](Cta) { return ops::getrf::getrf_cta_dispatch<Scalar>(q, A, pivots, ws, info); },
        [&](Blocked) {
            // The public gemm and trsm (each picks its kernel): the operands are sub-views carrying the
            // parent's ld, where the native GEMM collapses.
            // evidence: docs/perf/gemm.md#the-strided-ld-defect-and-the-routing-fix
            return ops::getrf::getrf_blocked_dispatch<Scalar>(
                q, A, pivots, ws, info,
                [](Queue& c2, const MV<Scalar>& ga, const MV<Scalar>& gb, const MV<Scalar>& gc, Scalar galpha,
                   Scalar gbeta, Transpose gta,
                   Transpose gtb, ComputePrecision gp) {
                    return gemm<B, Scalar>(c2, ga, gb, gc, galpha, gbeta, gta, gtb, gp);
                },
                [](Queue& c2, const MV<Scalar>& ta, const MV<Scalar>& tb, Scalar talpha, Side tside, Uplo tuplo,
                   Transpose ttrans,
                   Diag tdiag) { return trsm<B, Scalar>(c2, ta, tb, talpha, tside, tuplo, ttrans, tdiag); });
        },
        [&](Vendor) -> Event {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::getrf_vendor<B, Scalar>(q, A, pivots, ws, info);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

// Exactly the chosen family's need (R5); Blocked's gemm and trsm take no workspace. None of these
// may read A.data_ptr(): inv.cc sizes getrf from a layout pass with a null data pointer.
template <Backend B, typename Scalar>
std::size_t workspace(Queue& q, const GetrfChoice& c, const MV<Scalar>& A) {
    return std::visit(overloaded{
        [&](Tiny) { return ops::getrf::getrf_tiny_buffer_size<Scalar>(q, A); },
        [&](Cta) { return ops::getrf::getrf_cta_buffer_size<Scalar>(q, A); },
        [&](Blocked) { return ops::getrf::getrf_blocked_buffer_size<Scalar>(q, A); },
        [&](Vendor) -> std::size_t {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::getrf_vendor_buffer_size<B, Scalar>(q, A);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::getrf

template <Backend B, typename Scalar>
Event getrf(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Span<int64_t> pivots,
            Span<std::byte> workspace, Span<int32_t> info) {
    getrf_validate_params<Scalar>(A);
    const auto mask = detail::call_mask("getrf", A);
    // An empty batch or matrix is a no-op under any pin, as gemm's is: it never reaches selection.
    if (A.batch_size() == 0) return ctx.create_event_after_external_work();
    if (A.rows() == 0 || A.cols() == 0) return detail::empty_problem(ctx, info, A.batch_size(), mask);
    // The coverage row's key: m, n are A's extents, k = m.
    const coverage::Shape shape{.m = A.rows(), .n = A.cols(), .k = A.rows(), .batch = A.batch_size()};
    const select::Key key = ops::getrf::key_of<Scalar>(A);
    auto fits = select::fits_in<ops::getrf::GetrfChoice>(
        workspace.size(), [&](const auto& c) { return ops::getrf::workspace<B, Scalar>(ctx, c, A); });
    return select::run<B, Scalar>(
        ops::getrf::spec, ctx, key, ops::getrf::candidates<Scalar>(),
        [&](const auto& c, const auto& d) { return ops::getrf::can_run<B, Scalar>(c, d, A); }, shape, key,
        [&](const auto& c) {
            return detail::report_broken<Scalar>(ctx, A, std::nullopt, info, [&](Queue& q) {
                return ops::getrf::launch<B, Scalar>(q, c, A, pivots, workspace, info);
            });
        },
        fits);
}

template <Backend B, typename Scalar>
size_t getrf_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    getrf_validate_params<Scalar>(A);
    (void)detail::call_mask("getrf_buffer_size", A);
    if (A.batch_size() == 0 || A.rows() == 0 || A.cols() == 0) return 0;
    return select::workspace_of<B, Scalar>(
        ops::getrf::spec, ctx, ops::getrf::key_of<Scalar>(A), ops::getrf::candidates<Scalar>(),
        [&](const auto& k, const auto& d) { return ops::getrf::can_run<B, Scalar>(k, d, A); },
        [&](const auto& c) { return ops::getrf::workspace<B, Scalar>(ctx, c, A); });
}

#define GETRF_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, getrf) BATCHLAS_INSTANTIATE_OP(B_, fp, getrf_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(GETRF_INSTANTIATE)
#undef GETRF_INSTANTIATE

}  // namespace batchlas
