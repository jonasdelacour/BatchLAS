// SPDX-License-Identifier: MIT
// gemv (flat-kernel-selection.md §4.3, R1; docs/design/flat-kernel-selection.md#phase-5-gemv):
// select::run takes the first kernel in the op's rules (or race) that can_run() admits. Direct is one
// work-item per output (bodies 1/2/4), Cta one sub-group per output (bodies 3/5); which body runs is
// derived inside the driver. evidence: docs/perf/gemv.md

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/gemv.hh>

#include <src/ops/gemv/choice.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/ops/gemv/gemv_native.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <type_traits>
#include <cstdint>
#include <string>
#include <variant>

namespace batchlas {
namespace ops::gemv {

using select::overloaded;

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

// y's length (out) and x's length (red) swap with transA; A's extents are as stored.
template <typename Scalar>
std::int64_t out_len(const MV<Scalar>& A, Transpose t) {
    return t == Transpose::NoTrans ? A.rows() : A.cols();
}
template <typename Scalar>
std::int64_t red_len(const MV<Scalar>& A, Transpose t) {
    return t == Transpose::NoTrans ? A.cols() : A.rows();
}

// ConjTrans folds to T: the transposed bodies differ only in a conjugation.
template <typename Scalar>
select::Key key_of(const MV<Scalar>& A, Transpose transA) {
    return {{"trans", transA == Transpose::NoTrans ? "N" : "T"},
            {"out", out_len<Scalar>(A, transA)},
            {"red", red_len<Scalar>(A, transA)},
            {"batch", A.batch_size()}};
}

// Every family reads A.batch_size() items of all three views with one (m, n), so x and y must match A in
// batch and length or the call indexes past them. m == 0 or n == 0 is legal; the drivers quick-return.
template <typename Scalar>
void validate(const MV<Scalar>& A, const VectorView<Scalar>& X, const VectorView<Scalar>& Y, Transpose transA) {
    const std::int64_t red = red_len<Scalar>(A, transA), out = out_len<Scalar>(A, transA);
    if (red >= 0 && out >= 0 && X.size() == red && Y.size() == out && X.batch_size() == A.batch_size() &&
        Y.batch_size() == A.batch_size())
        return;
    auto items = [](std::int64_t len, std::int64_t batch) {
        return std::to_string(len) + " (batch " + std::to_string(batch) + ")";
    };
    throw batchlas::invalid_argument("gemv: incompatible dimensions: op(A) needs x of length " +
                                     items(red, A.batch_size()) + " and y of length " + items(out, A.batch_size()) +
                                     ", got x " + items(X.size(), X.batch_size()) + " and y " +
                                     items(Y.size(), Y.batch_size()));
}

// Correctness only (R3); validate() has already checked the shapes. The vendor takes any homogeneous
// call (defect 13 fixed).
// evidence: docs/design/known-defects.md#defect-13-complexdouble-cublas-calls-segfault-inside-cublaslt
template <Backend B, typename Scalar>
bool can_run(const GemvChoice& c, const select::Device& d, const MV<Scalar>& A, const VectorView<Scalar>& X,
             const VectorView<Scalar>& Y, Transpose transA) {
    if (std::holds_alternative<Vendor>(c) && batchlas::detail::any_batch_mask(A, X, Y)) return false;  // strided
    const bool homogeneous = !A.is_heterogeneous();
    if (!device_allows(c, d, transA != Transpose::NoTrans)) return false;
    return std::visit(overloaded{
        [&](Cta) { return homogeneous; },
        [&](Direct) { return homogeneous; },
        [&](Split) { return homogeneous && gemv_split_fits(d.max_wg, A.rows(), A.cols(), A.batch_size()); },
        [&](Vendor) { return homogeneous; },
    }, c);
}

template <Backend B, typename Scalar>
Event launch(Queue& q, const GemvChoice& c, const MV<Scalar>& A, const VectorView<Scalar>& X,
             const VectorView<Scalar>& Y,
             Scalar alpha, Scalar beta, Transpose transA) {
    return std::visit(overloaded{
        [&](Cta) { return ops::gemv::gemv_native_cta<Scalar>(q, A, X, Y, alpha, beta, transA); },
        [&](Direct) { return ops::gemv::gemv_native_direct<Scalar>(q, A, X, Y, alpha, beta, transA); },
        [&](Split) { return ops::gemv::gemv_native_split<Scalar>(q, A, X, Y, alpha, beta, transA); },
        [&](Vendor) -> Event {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::gemv_vendor<B, Scalar>(q, A, X, Y, alpha, beta, transA);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::gemv

// gemv takes no workspace (no gemv_buffer_size), so R5 has nothing to size.
template <Backend Back, typename Scalar>
Event gemv(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, const VectorView<Scalar>& X,
           const VectorView<Scalar>& Y,
           Scalar alpha, Scalar beta, Transpose transA) {
    (void)batchlas::detail::call_mask("gemv", A, X, Y);
    // An empty batch is a no-op under any pin, as gemm's is: it never reaches selection.
    if (A.batch_size() == 0) return ctx.create_event_after_external_work();
    ops::gemv::validate<Scalar>(A, X, Y, transA);
    // The coverage row's key, as before: m, n are A's stored extents, k repeats m.
    const coverage::Shape shape{.m = A.rows(), .n = A.cols(), .k = A.rows(), .batch = A.batch_size(),
                                .transA = transA};
    const select::Key key = ops::gemv::key_of<Scalar>(A, transA);
    return select::run<Back, Scalar>(
        ops::gemv::spec, ctx, key, ops::gemv::candidates<Scalar>(),
        [&](const auto& c,
            const auto& d) { return ops::gemv::can_run<Back, Scalar>(c, d, A, X, Y, transA); }, shape, key,
        [&](const auto& c) { return ops::gemv::launch<Back, Scalar>(ctx, c, A, X, Y, alpha, beta, transA); });
}

#define GEMV_INSTANTIATE(B_, fp) BATCHLAS_INSTANTIATE_OP(B_, fp, gemv)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(GEMV_INSTANTIATE)
#undef GEMV_INSTANTIATE

}  // namespace batchlas
