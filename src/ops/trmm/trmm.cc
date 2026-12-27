// SPDX-License-Identifier: MIT
// trmm (flat-kernel-selection.md §4.3, R1; §12): select::run takes the first entry of the nearest
// tuned/trmm.<device>.txt row that can_run() admits. Triangular is the Side::Left tile kernel that
// skips the zero half of A (trmm_triangular_tiles.hh); Expand materialises op(A)'s triangle into scratch and
// hands it to the public gemm; Vendor is cuBLAS / rocBLAS / netlib trmm.

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/gemm.hh>
#include <batchlas/blas/functions/trmm.hh>
#include <batchlas/error.hh>
#include <batchlas/util/mempool.hh>

#include <src/ops/level3/batched.hh>
#include <src/ops/trmm/choice.hh>
#include <src/backends/level3_shape.hh>
#include <src/kernels/common/triangular_expand.hh>
#include <src/ops/trmm/kernels/trmm_triangular_tiles.hh>
#include <src/expansion_budget.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <variant>

namespace batchlas {
namespace ops::trmm {

using select::overloaded;

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

// The extent of B the triangular order does not occupy.
template <typename Scalar>
std::int64_t rhs_count(const MV<Scalar>& B, Side side) {
    return side == Side::Left ? B.cols() : B.rows();
}

// No table reads `trans`; a race compares calls that do the same work.
template <typename Scalar>
select::Key key_of(const MV<Scalar>& A, const MV<Scalar>& B, Side side, Transpose transA) {
    return {{"trans", transA == Transpose::NoTrans ? "N" : "T"}, {"side", side == Side::Left ? "L" : "R"},
            {"order", A.rows()}, {"q", rhs_count<Scalar>(B, side)}, {"batch", A.batch_size()}};
}

// Correctness only (R3); shapes were validated at entry. Both native launches address every item
// as base + b * stride at one (order, q), so neither takes a heterogeneous batch (the expansion's
// gemm throws on one). Both put the batch in grid z and chunk it, expand also to its scratch
// budget; triangular puts its tile list in grid y, which no chunking shrinks.
// Every vendor loop (cuBLAS, rocBLAS, netlib) runs each item at the top-level (m, n), a wrong
// answer for a heterogeneous batch, so the vendor is refused one on every backend too.
// evidence: docs/design/known-defects.md#defect-25-cublas-strmm-column-window
template <Backend B, typename Scalar>
bool vendor_fails(const MV<Scalar>& A, const MV<Scalar>& C, Side side) {
    return B == Backend::CUDA && std::is_same_v<Scalar, float> && side == Side::Left && A.rows() >= 64 &&
           C.cols() >= (1 << 21) && C.cols() < (1 << 22);
}

template <Backend B, typename Scalar>
bool can_run(const TrmmChoice& c, const select::Device& d, Queue& q, const MV<Scalar>& A, const MV<Scalar>& Bm,
             const MV<Scalar>& C, Side side) {
    // Both natives honour a batch mask; the vendor's per-item loop cannot skip an item.
    const bool masked = batchlas::detail::any_batch_mask(A, Bm, C);
    constexpr bool kWired = select::native_backend<B>;  // D6: portable kernels: CUDA, SYCL, vendor-free NETLIB
    const bool homogeneous = !A.is_heterogeneous() && !Bm.is_heterogeneous() && !C.is_heterogeneous();
    const bool native = kWired && select::natives_run_on(d) && homogeneous && d.max_wg >= kNativeWg &&
                        C.rows() >= 1 && C.cols() >= 1 && A.batch_size() >= 1;
    return std::visit(overloaded{
        [&](Triangular) {
            return native && backend::detail::trmm_tiles_supported(A, Bm, C, side) &&
                   backend::detail::trmm_tile_groups<Scalar>(C.rows(), C.cols()) <= d.max_groups_yz;
        },
        [&](Expand) { return native && backend::detail::expansion_chunk<Scalar>(q, A.rows(), 1,
                                                                                d.max_groups_yz) >= 1; },
        [&](Vendor) { return d.has_vendor && homogeneous && !masked && !vendor_fails<B, Scalar>(A, C, side); },
    }, c);
}

// op(A)'s triangle written densely into a workspace lease (zeros opposite it, ones on a Unit
// diagonal), then one strided-batched gemm at beta = 0: the caller's A may hold anything in the
// storage TRMM must not read, so the gemm cannot be pointed at it.
template <Backend B, typename Scalar>
Event launch_expand(Queue& ctx, const MV<Scalar>& A, const MV<Scalar>& Bm_, const MV<Scalar>& C_, Scalar alpha,
                    Side side, Uplo uplo,
                    Transpose transA, Diag diag) {
    // The gemm sees scratch in place of A, so B and C carry the mask whichever operand brought it.
    const auto mask = batchlas::detail::call_mask("trmm", A, Bm_, C_);
    const MV<Scalar> Bm = level3::adopt_mask(Bm_, mask), C = level3::adopt_mask(C_, mask);
    const int k = A.rows(), batch = A.batch_size();
    const int ld = backend::detail::expanded_ld<Scalar>(k);
    const int chunk = backend::detail::expansion_chunk<Scalar>(ctx, k, batch, level3::grid_chunk<B>(ctx));
    auto ws = ctx.workspace(backend::detail::expanded_workspace_bytes<Scalar>(ctx, k, chunk));
    BumpAllocator pool(ws.span());
    auto storage = pool.allocate<Scalar>(ctx, static_cast<std::size_t>(ld) * static_cast<std::size_t>(k) *
                                                  static_cast<std::size_t>(chunk));
    return level3::for_each_chunk(ctx, batch, chunk, [&](int first, int count) {
        const MV<Scalar> expanded(storage.data(), k, k, ld, ld * k, count);
        Event expansion =
            backend::detail::expand_triangular<Scalar>(ctx, expanded, level3::batch_range(A, first, count), uplo, diag);
        // An out-of-order queue orders nothing across the SYCL / vendor-stream boundary.
        if (!ctx.in_order()) expansion.wait();
        const MV<Scalar> Bc = level3::batch_range(Bm, first, count), Cc = level3::batch_range(C, first, count);
        if (side == Side::Left)
            return gemm<B, Scalar>(ctx, expanded, Bc, Cc, alpha, Scalar(0), transA, Transpose::NoTrans,
                                   ComputePrecision::Default);
        return gemm<B, Scalar>(ctx, Bc, expanded, Cc, alpha, Scalar(0), Transpose::NoTrans, transA,
                               ComputePrecision::Default);
    });
}

template <Backend B, typename Scalar>
Event launch(Queue& q, const TrmmChoice& c, const MV<Scalar>& A, const MV<Scalar>& Bm, const MV<Scalar>& C,
             Scalar alpha, Side side,
             Uplo uplo, Transpose transA, Diag diag) {
    return std::visit(overloaded{
        [&](Triangular) -> Event {
            if constexpr (select::native_backend<B>)
                return level3::for_each_chunk(q, A.batch_size(), level3::grid_chunk<B>(q), [&](int f, int n) {
                    return backend::detail::trmm_triangular_tiles<Scalar>(q, level3::batch_range(A, f, n),
                                                                          level3::batch_range(Bm, f, n),
                                                                          level3::batch_range(C, f, n), alpha, uplo,
                                                                          transA, diag);
                });
            else
                throw batchlas::internal_error("trmm: triangular is wired for native backends only");  // can_run refuses it
        },
        [&](Expand) -> Event {
            if constexpr (select::native_backend<B>)
                return launch_expand<B, Scalar>(q, A, Bm, C, alpha, side, uplo, transA, diag);
            else
                throw batchlas::internal_error("trmm: expand is wired for native backends only");  // can_run refuses it
        },
        [&](Vendor) -> Event {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::trmm_vendor<B, Scalar>(q, A, Bm, C, alpha, side, uplo, transA, diag);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::trmm

// trmm takes no caller workspace (no trmm_buffer_size); Expand leases its scratch from the
// Queue's arena, so R5 has nothing to size.
template <Backend Back, typename Scalar>
Event trmm(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, const MatrixView<Scalar,
           MatrixFormat::Dense>& B,
           const MatrixView<Scalar, MatrixFormat::Dense>& C, Scalar alpha, Side side, Uplo uplo, Transpose transA,
           Diag diag) {
    (void)batchlas::detail::call_mask("trmm", A, B, C);
    (void)backend::shape::validate_product<batchlas::invalid_argument>("trmm", A, B, C, side);
    // An empty problem is a no-op under any pin: both native launches throw on an empty batch,
    // and the cuBLAS loop faults on one.
    if (A.batch_size() == 0 || C.rows() == 0 || C.cols() == 0) return ctx.create_event_after_external_work();
    // The coverage row's key: C's extents and A's order.
    const coverage::Shape shape{.m = C.rows(), .n = C.cols(), .k = A.rows(), .batch = A.batch_size(),
                                .transA = transA, .uplo = uplo, .side = side, .diag = diag};
    const select::Key key = ops::trmm::key_of<Scalar>(A, B, side, transA);
    return select::run<Back, Scalar>(
        ops::trmm::spec, ctx, key, ops::trmm::candidates<Scalar>(),
        [&](const auto& c, const auto& d) { return ops::trmm::can_run<Back, Scalar>(c, d, ctx, A, B, C, side); },
        shape, key,
        [&](const auto& c) {
            return ops::trmm::launch<Back, Scalar>(ctx, c, A, B, C, alpha, side, uplo, transA, diag);
        });
}

#define TRMM_INSTANTIATE(B_, fp) BATCHLAS_INSTANTIATE_OP(B_, fp, trmm)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(TRMM_INSTANTIATE)
#undef TRMM_INSTANTIATE

}  // namespace batchlas
