// SPDX-License-Identifier: MIT
#include <src/util/batch_mask.hh>
#include <src/linalg-impl.hh>
#include <batchlas/util/sycl-vector.hh>
#include <batchlas/util/sycl-span.hh>
#include <src/queue.hh>
#include <batchlas/util/mempool.hh>

#include <src/util/template-instantiations.hh>

namespace batchlas {

template <typename Scalar>
struct InvWorkspace {
    MatrixView<Scalar, MatrixFormat::Dense> Acopy;
    Span<int64_t> pivots;
    Span<std::byte> getri_ws;
    Span<std::byte> getrf_ws;
};

// Single description of inv's workspace; see workspace_bytes() in
// util/mempool.hh. Note the nested size queries ask about the caller's A,
// not about Acopy: Acopy lives in the workspace and has no backing memory
// while this runs. The two are shape-identical, which is what makes that
// substitution sound.
template <Backend B, typename Scalar>
InvWorkspace<Scalar> inv_layout(Queue& ctx,
                                BumpAllocator& pool,
                                const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    // getrf and getri read rows x rows out of A whatever A.cols() says.
    if (A.rows() != A.cols())
        throw batchlas::invalid_argument("inv: A must be square, got " + std::to_string(A.rows()) + "x" +
                                         std::to_string(A.cols()));
    auto data = pool.allocate<Scalar>(ctx, A.data().size());
    auto ptrs = pool.allocate<Scalar*>(ctx, A.batch_size());
    // A raw-pointer view starts unmasked: Acopy re-attaches A's mask for getrf and getri.
    return {
        MatrixView<Scalar, MatrixFormat::Dense>(data.data(),
                                                A.rows(), A.cols(), A.ld(), A.stride(), A.batch_size(),
                                                ptrs.data()).with_batch_mask(A.batch_mask()),
        pool.allocate<int64_t>(ctx, static_cast<std::size_t>(A.rows()) * A.batch_size()),
        pool.allocate<std::byte>(ctx, getri_buffer_size<B>(ctx, A)),
        pool.allocate<std::byte>(ctx, getrf_buffer_size<B>(ctx, A)),
    };
}

template <Backend B, typename Scalar>
Event inv(Queue& ctx,
          const MatrixView<Scalar, MatrixFormat::Dense>& A_,
          const MatrixView<Scalar, MatrixFormat::Dense>& Ainv_,
          Span<std::byte> workspace,
          Span<int32_t> info) {
    if (!info.empty() && info.size() < static_cast<std::size_t>(A_.batch_size()))
        throw batchlas::invalid_argument("inv: info has " + std::to_string(info.size()) +
                                         " entries for a batch of " + std::to_string(A_.batch_size()));
    // Both operands carry the call's mask whichever brought it.
    const auto mask = detail::call_mask("inv", A_, Ainv_);
    const bool adopt = !mask.empty() && A_.batch_size() == Ainv_.batch_size();
    const auto A = adopt ? A_.with_batch_mask(mask) : A_;
    const auto Ainv = adopt ? Ainv_.with_batch_mask(mask) : Ainv_;
    BumpAllocator pool(workspace);
    auto ws = inv_layout<B, Scalar>(ctx, pool, A);
    (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(ctx, ws.Acopy, A);
    // (void) on an Event: deliberate. This Queue is in-order, so the next submission
    // is already ordered after this one and the Event carries nothing the caller needs.
    (void)getrf<B>(ctx, ws.Acopy, ws.pivots, ws.getrf_ws, info);
    (void)getri<B>(ctx, ws.Acopy, Ainv, ws.pivots, ws.getri_ws);
    return ctx.get_event();
}

template <Backend B, typename Scalar>
Event inv(Queue& ctx,
          const MatrixView<Scalar, MatrixFormat::Dense>& A,
          const MatrixView<Scalar, MatrixFormat::Dense>& Ainv,
          Span<std::byte> workspace) {
    return inv<B, Scalar>(ctx, A, Ainv, workspace, Span<int32_t>{});
}

template <Backend B, typename Scalar>
size_t inv_buffer_size(Queue& ctx,
                       const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    (void)detail::call_mask("inv_buffer_size", A);
    return workspace_bytes([&](BumpAllocator& pool) { return inv_layout<B, Scalar>(ctx, pool, A); });
}

template <Backend B, typename Scalar>
Matrix<Scalar, MatrixFormat::Dense> inv(Queue& ctx,
                                        const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    (void)detail::call_mask("inv", A);
    Matrix<Scalar, MatrixFormat::Dense> Aout(A.rows(), A.cols(), A.batch_size());
    // Arena-backed rather than a local UnifiedVector: this overload returns
    // without waiting, so a local would sycl::free the workspace while the
    // kernels using it were still only enqueued. Arena memory is owned by the
    // queue and outlives the call; the next lease reuses it, which the
    // in-order queue orders behind this work.
    auto workspace = ctx.workspace(inv_buffer_size<B>(ctx, A));
    (void)inv<B>(ctx, A, Aout, workspace.span());
    return Aout;
}

#define INV_INSTANTIATE(back, fp) \
template Event inv<back, BATCHLAS_UNPAREN fp>(Queue&, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, Span<std::byte>, Span<int32_t>); \
template Event inv<back, BATCHLAS_UNPAREN fp>(Queue&, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, Span<std::byte>); \
template size_t inv_buffer_size<back, BATCHLAS_UNPAREN fp>(Queue&, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&); \
template Matrix<BATCHLAS_UNPAREN fp, MatrixFormat::Dense> inv<back, BATCHLAS_UNPAREN fp>(Queue&, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&);

BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(INV_INSTANTIATE)

#undef INV_INSTANTIATE

}  // namespace batchlas
