// SPDX-License-Identifier: MIT
// syr2k (flat-kernel-selection.md §4.3, R1; §12): select::run takes the first kernel in the op's rules
// (or race) that can_run() admits. Triangular is the 128x128x8 tile-masked kernel that writes only the
// requested half of C.

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/syr2k.hh>
#include <batchlas/error.hh>

#include <src/ops/level3/batched.hh>
#include <src/ops/syr2k/choice.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/backends/level3_shape.hh>
#include <src/ops/syr2k/kernels/syr2k_triangular_tiles.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace batchlas {
namespace ops::syr2k {

using select::overloaded;

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

// op(A)'s inner extent: the k of C = alpha (op(A) op(B)^T + op(B) op(A)^T) + beta C.
template <typename Scalar>
std::int64_t inner(const MV<Scalar>& A, Transpose transA) {
    return transA == Transpose::NoTrans ? A.cols() : A.rows();
}

// No rule reads `trans`; a race compares calls that do the same work.
template <typename Scalar>
select::Key key_of(const MV<Scalar>& A, const MV<Scalar>& C, Transpose transA) {
    return {{"trans", transA == Transpose::NoTrans ? "N" : "T"}, {"n", C.rows()}, {"k", inner<Scalar>(A, transA)},
            {"batch", C.batch_size()}};
}

// Correctness only (R3). The kernel is portable SYCL wired for CUDA, SYCL and a vendor-free NETLIB
// (design D6), any real Scalar. One launch covers the batch with a single (n, k, ld, stride), so no
// heterogeneous operand. A real ConjTrans is Trans, folded by the launch, so it is no term. The
// launch chunks the batch (grid z); the tile-count term is grid y's own limit. Every vendor loop (cuBLAS,
// rocBLAS, netlib) runs each item at the top-level (n, k), a wrong answer for a heterogeneous
// batch, so the vendor is refused one too.
template <Backend B, typename Scalar>
bool can_run(const Syr2kChoice& c, const select::Device& d, Queue& q, const MV<Scalar>& A, const MV<Scalar>& Bm,
             const MV<Scalar>& C,
             Transpose transA) {
    // Triangular and Fold honour a batch mask; the vendor's per-item loop cannot skip an item.
    const bool masked = batchlas::detail::any_batch_mask(A, Bm, C);
    const std::int64_t n = C.rows(), k = inner<Scalar>(A, transA), batch = C.batch_size();
    const std::int64_t side = (n + backend::detail::kTriangularTile - 1) / backend::detail::kTriangularTile;
    const bool homogeneous = !A.is_heterogeneous() && !Bm.is_heterogeneous() && !C.is_heterogeneous();
    return std::visit(overloaded{
        [&](Triangular) {
            return select::native_backend<B> && select::natives_run_on(d) && d.max_wg >= 256 &&
                   d.slm_budget >= triangular_slm_bytes<Scalar>() &&
                   homogeneous && n >= 1 && k >= 1 && batch >= 1 &&
                   side * (side + 1) / 2 <= d.max_groups_yz;
        },
        [&](Fold) {
            return select::native_backend<B> && select::natives_run_on(d) && homogeneous && n >= 1 && k >= 1 &&
                   batch >= 1 && d.max_wg >= kFoldWg &&
                   backend::detail::expansion_chunk<Scalar>(q, int(n), 1, d.max_groups_yz) >= 1;
        },
        [&](Vendor) { return vendor_wired<B, Scalar> && d.has_vendor && homogeneous && !masked; },
    }, c);
}

template <Backend B, typename Scalar>
Event launch(Queue& q, const Syr2kChoice& c, const MV<Scalar>& A, const MV<Scalar>& Bm, const MV<Scalar>& C,
             Scalar alpha, Scalar beta,
             Uplo uplo, Transpose transA) {
    return std::visit(overloaded{
        [&](Triangular) -> Event {
            // Instantiated only where can_run can admit it, so no other (B, Scalar) compiles the kernel.
            if constexpr (select::native_backend<B> && !std::is_same_v<Scalar, std::complex<double>>) {
                const Transpose t = transA == Transpose::ConjTrans ? Transpose::Trans : transA;  // real Scalar
                return level3::for_each_chunk(q, C.batch_size(), level3::grid_chunk<B>(q), [&](int f, int n) {
                    return backend::detail::syr2k_triangular_tiles<Scalar>(q, level3::batch_range(A, f, n),
                                                                               level3::batch_range(Bm, f, n),
                                                                               level3::batch_range(C, f, n), alpha,
                                                                               beta, uplo, t);
                });
            } else
                throw batchlas::internal_error("syr2k: triangular reached for a (backend, dtype) can_run refuses");
        },
        [&](Fold) -> Event {
            if constexpr (select::native_backend<B>) {
                const Transpose t = transA == Transpose::NoTrans ? transA : Transpose::Trans;  // real ConjTrans
                return level3::gemm_fold<B, Scalar, /*TwoSided=*/true, /*Conjugate=*/false>(q, A, Bm, C, alpha, beta, uplo, t);
            } else
                throw batchlas::internal_error("syr2k: fold is wired for native backends only");
        },
        [&](Vendor) -> Event {
            if constexpr (vendor_wired<B, Scalar>)
                return backend::syr2k_vendor<B, Scalar>(q, A, Bm, C, alpha, beta, uplo, transA);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::syr2k

// syr2k takes no workspace (no syr2k_buffer_size), so R5 has nothing to size.
template <Backend Back, FloatingOrComplexScalar T>
Event syr2k(Queue& ctx, const MatrixView<T, MatrixFormat::Dense>& A, const MatrixView<T, MatrixFormat::Dense>& B,
            const MatrixView<T, MatrixFormat::Dense>& C, T alpha, T beta, Uplo uplo, Transpose transA) {
    (void)batchlas::detail::call_mask("syr2k", A, B, C);
    backend::shape::validate_rank_2k<batchlas::invalid_argument>("syr2k", A, B, C, transA, /*hermitian=*/false);
    if (ComplexScalar<T> && transA == Transpose::ConjTrans)
        throw batchlas::invalid_argument("syr2k: ConjTrans with a complex T is her2k's, not a symmetric update");
    // An empty batch or C launches nothing under any pin, as syrk's does (the cuBLAS loop faults on one).
    if (C.batch_size() == 0 || C.rows() == 0) return ctx.create_event_after_external_work();
    // The coverage row's key: m = n = C's order, k = op(A)'s inner extent.
    const coverage::Shape shape{.m = C.rows(), .n = C.rows(), .k = ops::syr2k::inner<T>(A, transA),
                                .batch = C.batch_size(), .transA = transA, .uplo = uplo};
    const select::Key key = ops::syr2k::key_of<T>(A, C, transA);
    return select::run<Back, T>(
        ops::syr2k::spec, ctx, key, ops::syr2k::candidates<T>(),
        [&](const auto& c, const auto& d) { return ops::syr2k::can_run<Back, T>(c, d, ctx, A, B, C, transA); },
        shape, key,
        [&](const auto& c) { return ops::syr2k::launch<Back, T>(ctx, c, A, B, C, alpha, beta, uplo, transA); });
}

#define SYR2K_INSTANTIATE(B_, fp) BATCHLAS_INSTANTIATE_OP(B_, fp, syr2k)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(SYR2K_INSTANTIATE)
#undef SYR2K_INSTANTIATE

}  // namespace batchlas
