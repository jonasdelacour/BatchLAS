// SPDX-License-Identifier: MIT
#pragma once

// Shared pieces of the level-3 native families: batch chunking (a launch holds at most
// Device::max_groups_yz items, and an expansion at most what its scratch budget admits), the
// mirrored expansion feeding the public gemm (symm, hemm), and the gemm-plus-fold of a rank-k
// product into one triangle (herk, her2k, syrk, syr2k).
// evidence: docs/perf/level3.md#level-3-scratch-expansions-and-their-ceilings

#include <batchlas/blas/functions/gemm.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/mempool.hh>

#include <src/expansion_budget.hh>
#include <src/kernels/common/triangular_expand.hh>
#include <src/math-helpers.hh>
#include <src/queue.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/util/kernel-trace.hh>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace batchlas::ops::level3 {

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

/// Items [first, first + count) of a homogeneous view: same extents, ld and stride, and the
/// matching slice of its batch mask (MatrixView::batch_range), so a chunk's launch skips its holes.
template <typename Scalar>
MV<Scalar> batch_range(const MV<Scalar>& v, int first, int count) {
    return v.batch_range(first, count);
}

/// `v` carrying the call's batch mask `m` (empty: `v` as it is), so a launch over scratch in place
/// of the operand that brought the mask still hands it on. A broadcast operand stays unmasked.
template <typename Scalar>
MV<Scalar> adopt_mask(const MV<Scalar>& v, Span<const std::uint8_t> m) {
    return m.empty() || static_cast<std::size_t>(v.batch_size()) != m.size() ? v : v.with_batch_mask(m);
}

/// The grid-z item ceiling of one launch on this device, as an int.
template <Backend B>
int grid_chunk(const Queue& q) {
    const std::int64_t z = select::device_of<B>(q).max_groups_yz;
    return static_cast<int>(std::clamp<std::int64_t>(z, 1, std::numeric_limits<int>::max()));
}

/// f(first, count) per chunk of at most `chunk` items: batch / chunk launches, not batch. An
/// out-of-order queue orders nothing between chunks, so there each one is waited out.
template <typename F>
Event for_each_chunk(Queue& q, int batch, int chunk, F&& f) {
    if (batch <= chunk) return f(0, batch);
    const select::race::Parts one_winner(true);
    Event last;
    for (int first = 0; first < batch; first += chunk) {
        last = f(first, std::min(chunk, batch - first));
        if (!q.in_order()) last.wait();
    }
    return last;
}

template <typename Scalar>
inline constexpr bool is_complex_scalar = !std::is_same_v<Scalar, float_t<Scalar>>;

/// Fold a dense rank-k product P into the referenced triangle of a Hermitian (Conjugate) or symmetric C:
/// \f$C = P + \beta C\f$, or for TwoSided \f$C = P + P^H + \beta C\f$. \f$\alpha A B^H\f$ and \f$\bar\alpha B A^H\f$ are
/// conjugate transposes of each other, so one gemm and a mirrored read give her2k both terms.
/// The other triangle is neither read nor written. Hermitian: the diagonal is real on exit, and its
/// imaginary part is not an input (\f$\beta\f$ is real and \f$C = C^H\f$). Symmetric: \f$P^T\f$ for \f$P^H\f$, any \f$\beta\f$.
template <typename Scalar, bool TwoSided, bool Conjugate>
Event fold_triangle(Queue& q, const MV<Scalar>& C, const MV<Scalar>& P, Scalar beta, Uplo uplo) {
    using real_t = float_t<Scalar>;
    constexpr bool kComplex = is_complex_scalar<Scalar>;
    static_assert(kComplex || !Conjugate, "a real fold is symmetric");
    const int n = C.rows();
    const int batch = C.batch_size();
    const bool lower = uplo == Uplo::Lower;
    Scalar* dst = C.data_ptr();
    const Scalar* src = P.data_ptr();
    const int ldc = C.ld();
    const int ldp = P.ld();
    const std::size_t stride_c = static_cast<std::size_t>(C.stride());
    const std::size_t stride_p = static_cast<std::size_t>(P.stride());
    // C's batch mask (P is scratch): an inactive item's C is untouched (I1, no barrier here).
    const std::uint8_t* mask = batchlas::detail::mask_ptr(batchlas::detail::call_mask("fold_triangle", C));

    const auto shape = backend::detail::expand_group_shape(n);
    const sycl::range<3> global(static_cast<std::size_t>(batch),
                                static_cast<std::size_t>(detail::ceil_div(n, shape.cols) * shape.cols),
                                static_cast<std::size_t>(detail::ceil_div(n, shape.rows) * shape.rows));
    const sycl::range<3> local(1, static_cast<std::size_t>(shape.cols), static_cast<std::size_t>(shape.rows));

    q->parallel_for(sycl::nd_range<3>(global, local), [=](sycl::nd_item<3> item) {
        const int i = static_cast<int>(item.get_global_id(2));
        const int j = static_cast<int>(item.get_global_id(1));
        if (i >= n || j >= n || (lower ? (i < j) : (i > j))) return;
        const int b = static_cast<int>(item.get_group(0));
        if (mask != nullptr && mask[b] == 0) return;
        const std::size_t p_base = static_cast<std::size_t>(b) * stride_p;
        Scalar value = src[p_base + static_cast<std::size_t>(j) * ldp + i];
        if constexpr (TwoSided) {
            const Scalar mirrored = src[p_base + static_cast<std::size_t>(i) * ldp + j];
            if constexpr (Conjugate) value = Scalar(value.real() + mirrored.real(), value.imag() - mirrored.imag());
            else value += mirrored;
        }
        Scalar* c = dst + static_cast<std::size_t>(b) * stride_c + static_cast<std::size_t>(j) * ldc + i;
        if (beta != Scalar(0)) {
            const Scalar prev = *c;
            if constexpr (Conjugate)
                value = Scalar(value.real() + beta.real() * prev.real(),
                               i == j ? value.imag() : value.imag() + beta.real() * prev.imag());
            else if constexpr (kComplex)
                value = Scalar(value.real() + (beta.real() * prev.real() - beta.imag() * prev.imag()),
                               value.imag() + (beta.real() * prev.imag() + beta.imag() * prev.real()));
            else value += beta * prev;
        }
        if constexpr (Conjugate) *c = i == j ? Scalar(value.real(), real_t(0)) : value;
        else *c = value;
    });
    return q.get_event();
}

/// The dense symmetric (Conjugate = false) or Hermitian (true) copy of A's `uplo` triangle in a
/// workspace lease, times B through the public gemm: \f$C = \alpha A B + \beta C\f$ (Left) or
/// \f$\alpha B A + \beta C\f$ (Right). Chunked so each chunk's scratch fits; @pre expansion_chunk >= 1.
// The scratch is a lease on the queue's arena, not a Matrix: a managed allocation migrates on first
// touch (an order of magnitude over the gemm at n=512 batch=512) and would be freed while enqueued.
template <Backend B, typename Scalar, bool Conjugate>
Event expand_gemm(Queue& q, const MV<Scalar>& A, const MV<Scalar>& Bm_, const MV<Scalar>& C_, Scalar alpha, Scalar beta,
                  Side side,
                  Uplo uplo) {
    const auto mask = batchlas::detail::call_mask(Conjugate ? "hemm" : "symm", A, Bm_, C_);
    const MV<Scalar> Bm = adopt_mask(Bm_, mask), C = adopt_mask(C_, mask);  // the gemm sees scratch, not A
    const int k = A.rows(), batch = A.batch_size();
    const int ld = backend::detail::expanded_ld<Scalar>(k);
    const int chunk = backend::detail::expansion_chunk<Scalar>(q, k, batch, grid_chunk<B>(q));
    auto ws = q.workspace(backend::detail::expanded_workspace_bytes<Scalar>(q, k, chunk));
    BumpAllocator pool(ws.span());
    auto storage = pool.allocate<Scalar>(q, std::size_t(ld) * std::size_t(k) * std::size_t(chunk));
    return for_each_chunk(q, batch, chunk, [&](int first, int count) {
        const MV<Scalar> full(storage.data(), k, k, ld, ld * k, count);
        Event expansion;
        {
            BATCHLAS_KERNEL_TRACE_SCOPE(Conjugate ? "hemm.expand" : "symm.expand");
            expansion = backend::detail::expand_mirrored<Scalar, Conjugate>(q, full, batch_range(A, first, count),
                                                                            uplo);
        }
        // An out-of-order queue orders nothing between the expansion and a vendor gemm's stream.
        if (!q.in_order()) expansion.wait();
        const MV<Scalar> Bc = batch_range(Bm, first, count), Cc = batch_range(C, first, count);
        if (side == Side::Left)
            return gemm<B, Scalar>(q, full, Bc, Cc, alpha, beta, Transpose::NoTrans, Transpose::NoTrans,
                                   ComputePrecision::Default);
        return gemm<B, Scalar>(q, Bc, full, Cc, alpha, beta, Transpose::NoTrans, Transpose::NoTrans,
                               ComputePrecision::Default);
    });
}

/// herk (TwoSided = false, Bop = A) and her2k (true): one gemm of \f$\mathrm{op}(A)\,\mathrm{op}(\mathtt{Bop})^H\f$ over the whole
/// \f$n \times n\f$ product into scratch, then fold_triangle. Conjugate = false is syrk and syr2k. The gemm cannot target C: it would write both
/// triangles. Chunked as expand_gemm; @pre expansion_chunk >= 1.
template <Backend B, typename Scalar, bool TwoSided, bool Conjugate = true>
Event gemm_fold(Queue& q, const MV<Scalar>& A_, const MV<Scalar>& Bop_, const MV<Scalar>& C_, Scalar alpha,
                Scalar beta, Uplo uplo,
                Transpose transA) {
    constexpr const char* kName = Conjugate ? (TwoSided ? "her2k" : "herk") : (TwoSided ? "syr2k" : "syrk");
    // The gemm writes scratch and the fold sees C alone: each must carry the mask whoever brought it.
    const auto mask = batchlas::detail::call_mask(kName, A_, Bop_, C_);
    const MV<Scalar> A = adopt_mask(A_, mask), Bop = adopt_mask(Bop_, mask), C = adopt_mask(C_, mask);
    const int n = C.rows(), batch = C.batch_size();
    const int ld = backend::detail::expanded_ld<Scalar>(n);
    const int chunk = backend::detail::expansion_chunk<Scalar>(q, n, batch, grid_chunk<B>(q));
    auto ws = q.workspace(backend::detail::expanded_workspace_bytes<Scalar>(q, n, chunk));
    BumpAllocator pool(ws.span());
    auto storage = pool.allocate<Scalar>(q, std::size_t(ld) * std::size_t(n) * std::size_t(chunk));
    const Transpose transB = transA == Transpose::NoTrans ? (Conjugate ? Transpose::ConjTrans : Transpose::Trans)
                                                          : Transpose::NoTrans;
    return for_each_chunk(q, batch, chunk, [&](int first, int count) {
        const MV<Scalar> product(storage.data(), n, n, ld, ld * n, count);
        Event g = gemm<B, Scalar>(q, batch_range(A, first, count), batch_range(Bop, first, count), product, alpha,
                                  Scalar(0), transA, transB, ComputePrecision::Default);
        if (!q.in_order()) g.wait();  // the vendor gemm runs on the native stream
        BATCHLAS_KERNEL_TRACE_SCOPE(Conjugate ? (TwoSided ? "her2k.fold" : "herk.fold")
                                              : (TwoSided ? "syr2k.fold" : "syrk.fold"));
        return fold_triangle<Scalar, TwoSided, Conjugate>(q, batch_range(C, first, count), product, beta, uplo);
    });
}

}  // namespace batchlas::ops::level3
