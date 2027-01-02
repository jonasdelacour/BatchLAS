// SPDX-License-Identifier: MIT
// posv (flat-kernel-selection.md §4.3, R1; flat-kernel-selection.md#phase-3-posv): select::run takes the
// first kernel in the op's rules (or race) that can_run() admits. Tiny is the fused factor-and-solve
// kernel; Cta and Blocked compose the public potrf with one fused solve (Cta) or two public trsm calls
// (Blocked), and each child picks its own kernel.

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/posv.hh>
#include <batchlas/blas/functions/potrf.hh>
#include <batchlas/blas/functions/trsm.hh>

#include <src/kernels/common/broken_input.hh>
#include <src/kernels/common/info_span.hh>
#include <src/ops/posv/choice.hh>
#include <src/ops/potrs/potrs.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/ops/getrs/getrs_native.hh>
#include <src/ops/posv/posv_native.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <cstddef>
#include <string>
#include <type_traits>
#include <variant>

namespace batchlas {
namespace ops::posv {

using select::overloaded;

template <typename Scalar>
select::Key key_of(const MatrixView<Scalar, MatrixFormat::Dense>& A, const MatrixView<Scalar, MatrixFormat::Dense>& B,
                   Uplo uplo) {
    return {{"uplo", uplo == Uplo::Lower ? "L" : "U"}, {"n", A.rows()}, {"nrhs", B.cols()},
            {"batch", A.batch_size()}};
}

// Correctness only (R3): false means the driver would throw. Each clause is the argument
// check at the top of that driver's *_dispatch; Blocked's children decide for themselves,
// except on a heterogeneous batch: vendor potrf and trsm accept it and solve at the full
// storage order, a silent wrong answer, so no family may take one.
template <typename Scalar>
bool can_run(const PosvChoice& c, const select::Device& d, const MatrixView<Scalar, MatrixFormat::Dense>& A,
             const MatrixView<Scalar, MatrixFormat::Dense>& B) {
    // tiny honours a batch mask; cta and blocked run their children (potrf, the solve) on the masked views.
    const int64_t n = A.rows(), nrhs = B.cols();
    const bool homogeneous = !A.is_heterogeneous() && !B.is_heterogeneous();
    const bool native = select::natives_run_on(d) && d.has_sg32 && homogeneous && n >= 1 && nrhs >= 1 &&
                        A.batch_size() >= 1;
    return std::visit(overloaded{
        [&](Tiny) {
            // A vendor-free host has the posv library's CPU image (off BATCHLAS_NO_CPU_OBJECT_LIBS).
            return native && n <= ops::posv::posv_tiny_max_n<Scalar>() && nrhs <= ops::posv::kPosvTinyMaxRhs &&
                   d.max_wg >= resident::kTinyWgSize;
        },
        [&](Cta) { return native && ops::potrs::fused_fits<Scalar>(d, n, nrhs); },
        [&](Blocked) { return homogeneous; },
    }, c);
}

template <Backend B, typename Scalar>
Event launch(Queue& q, const PosvChoice& c, const MatrixView<Scalar, MatrixFormat::Dense>& A,
             const MatrixView<Scalar, MatrixFormat::Dense>& Bm, Uplo uplo, Span<std::byte> ws, Span<int32_t> info) {
    // The children see one operand each first (potrf sees A alone): both views carry the call's mask.
    const Span<const std::uint8_t> mask = detail::call_mask("posv", A, Bm);
    const auto Am = A.with_batch_mask(mask), Bx = Bm.with_batch_mask(mask);
    return std::visit(overloaded{
        [&](Tiny) {
            return detail::report_broken<Scalar>(q, Am, uplo, info, [&](Queue& in_order) {
                return ops::posv::posv_tiny_dispatch<Scalar>(in_order, A, Bm, uplo, ws, info);
            });
        },
        [&](Cta) {
            // The public potrf, then BOTH triangular solves in one kernel: two nrhs = 1 trsm
            // launches stream L twice at a fraction of the bandwidth one fused pass gets.
            (void)potrf<B, Scalar>(q, Am, uplo, ws, info);
            return ops::potrs::solve<B, Scalar>(q, Am, Bx, uplo, true);
        },
        [&](Blocked) {
            // No split: the solve takes no workspace, so potrf owns the whole span.
            (void)potrf<B, Scalar>(q, Am, uplo, ws, info);
            return ops::potrs::solve<B, Scalar>(q, Am, Bx, uplo, false);
        },
    }, c);
}

// Exactly the chosen family's need (R5); neither solve of Cta or Blocked takes workspace.
template <Backend B, typename Scalar>
std::size_t workspace(Queue& q, const PosvChoice& c, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                      const MatrixView<Scalar, MatrixFormat::Dense>& Bm, Uplo uplo) {
    return std::visit(overloaded{
        [&](Tiny) { return ops::posv::posv_tiny_buffer_size<Scalar>(q, A, Bm); },
        [&](Cta) { return potrf_buffer_size<B, Scalar>(q, A, uplo); },
        [&](Blocked) { return potrf_buffer_size<B, Scalar>(q, A, uplo); },
    }, c);
}

// A heterogeneous batch has no kernel, so it throws before choose(): neither Auto nor a pin can take it.
template <typename Scalar>
void throw_if_unservable(const MatrixView<Scalar, MatrixFormat::Dense>& A, const MatrixView<Scalar,
                         MatrixFormat::Dense>& Bm,
                         const char* who) {
    if (A.is_heterogeneous() || Bm.is_heterogeneous())
        throw batchlas::invalid_argument(std::string(who) + ": a heterogeneous batch (per-item active dims on " +
                                       (A.is_heterogeneous() ? "A" : "B") + "), which no posv kernel serves.");
}

}  // namespace ops::posv

template <Backend Back, typename Scalar>
Event posv(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, const MatrixView<Scalar,
           MatrixFormat::Dense>& B,
           Uplo uplo, Span<std::byte> workspace, Span<int32_t> info) {
    posv_validate_params<Scalar>(A, B, uplo);
    const auto mask = detail::call_mask("posv", A, B);
    // An empty batch is a no-op under any pin, as gemm's is: it never reaches selection.
    if (A.batch_size() == 0) return ctx.create_event_after_external_work();
    ops::posv::throw_if_unservable<Scalar>(A, B, "posv");
    // Empty problems, under any pin: n = 0 is a no-op, and nrhs = 0 leaves only the factorisation.
    if (A.rows() == 0) return detail::empty_problem(ctx, info, A.batch_size(), mask);
    if (B.cols() == 0) return potrf<Back, Scalar>(ctx, A.with_batch_mask(mask), uplo, workspace, info);
    // The coverage row's key: m = k = order, n = nrhs, and uplo (the only field separating rows).
    const coverage::Shape shape{.m = A.rows(), .n = B.cols(), .k = A.rows(), .batch = A.batch_size(), .uplo = uplo};
    auto fits = select::fits_in<ops::posv::PosvChoice>(
        workspace.size(), [&](const auto& c) { return ops::posv::workspace<Back, Scalar>(ctx, c, A, B, uplo); });
    return select::run<Back, Scalar>(
        ops::posv::spec, ctx, ops::posv::key_of(A, B, uplo), ops::posv::candidates<Scalar>(),
        [&](const auto& c, const auto& d) { return ops::posv::can_run<Scalar>(c, d, A, B); }, shape,
        {{"n", A.rows()}, {"nrhs", B.cols()}, {"batch", A.batch_size()}},
        [&](const auto& c) {
            // Cta and Blocked chain potrf into the solves, so they need an in-order queue.
            return select::on_in_order_queue(ctx, [&](Queue& q) {
                return ops::posv::launch<Back, Scalar>(q, c, A, B, uplo, workspace, info);
            });
        },
        fits);
}

template <Backend Back, typename Scalar>
size_t posv_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                        const MatrixView<Scalar, MatrixFormat::Dense>& B, Uplo uplo) {
    posv_validate_params<Scalar>(A, B, uplo);
    const auto mask = detail::call_mask("posv_buffer_size", A, B);
    if (A.batch_size() == 0) return 0;
    ops::posv::throw_if_unservable<Scalar>(A, B, "posv_buffer_size");
    if (A.rows() == 0) return 0;
    if (B.cols() == 0) return potrf_buffer_size<Back, Scalar>(ctx, A.with_batch_mask(mask), uplo);
    return select::workspace_of<Back, Scalar>(
        ops::posv::spec, ctx, ops::posv::key_of(A, B, uplo), ops::posv::candidates<Scalar>(),
        [&](const auto& k, const auto& d) { return ops::posv::can_run<Scalar>(k, d, A, B); },
        [&](const auto& c) { return ops::posv::workspace<Back, Scalar>(ctx, c, A, B, uplo); });
}

// Keyed on the device family: posv has no vendor arm, so every build with the device has it.
#define POSV_INSTANTIATE(B_, fp) BATCHLAS_INSTANTIATE_OP(B_, fp, posv) BATCHLAS_INSTANTIATE_OP(B_, fp, posv_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(POSV_INSTANTIATE)
#undef POSV_INSTANTIATE

}  // namespace batchlas
