// SPDX-License-Identifier: MIT
// sygst: the two-sided triangular reduction of sygvd. select::run takes the first entry of the nearest
// tuned/sygst.<device>.txt row that can_run() admits. Blocked is LAPACK's dsygst/zhegst schedule on the
// uplo triangles only: the SLM diagonal kernel (kernels/sygst_diag.cc) and the public trsm, gemm (for
// LAPACK's hemm/symm), her2k/syr2k and trmm, each selecting its own kernel. TwoSided mirrors A and applies the factor from
// both sides with two full trsm or trmm; Vendor is LAPACKE ?sygst/?hegst on the host (cuSOLVER has none).
// evidence: docs/perf/sygvd.md#sygvd-routes, docs/perf/sygvd.md#sygst-the-blocked-family

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/sygst.hh>

#include <src/ops/sygst/choice.hh>
#include <src/ops/sygst/sygst_native.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/select/vendor.hh>
#include <src/util/template-instantiations.hh>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>

namespace batchlas {
namespace ops::sygst {

using select::overloaded;

template <Backend B>
inline constexpr bool vendor_linked = B == Backend::NETLIB && select::kHasNetlib;

template <class Scalar>
select::Key key_of(const MV<Scalar>& A, int itype, Uplo uplo) {
    return {{"itype", itype}, {"uplo", uplo == Uplo::Lower ? "L" : "U"}, {"n", A.rows()}, {"batch", A.batch_size()}};
}

inline bool blocked_nb_compiled(int nb) { return nb == 32 || nb == 64 || nb == 128 || nb == 256; }

// Correctness only. The children refuse what they cannot run; a heterogeneous batch has no family.
// Blocked's children are level-3 natives (a GPU, or a vendor-free host: select::natives_run_on), and
// its diagonal kernel must fit the device's SLM.
template <Backend B, class Scalar>
bool can_run(const SygstChoice& c, const select::Device& d, const MV<Scalar>& A, const MV<Scalar>& Bf) {
    const bool homogeneous = !A.is_heterogeneous() && !Bf.is_heterogeneous() && A.rows() >= 1;
    // Every family honours a batch mask: Blocked and TwoSided through their native children, the
    // vendor (NETLIB only) in its host loop.
    return std::visit(overloaded{
        [&](const Blocked& b) {
            const int kb = std::min(ops::sygst::kDiagMaxOrder, A.rows());
            // sygst_diag's own sizing (blocks per group under diag_slm_cap), against the budget at
            // its work-group size: Metal's runtime takes 8 B per work-item.
            const std::size_t cap = ops::sygst::diag_slm_cap(d.slm_budget_for(ops::sygst::kDiagWg));
            return homogeneous && select::natives_run_on(d) && blocked_nb_compiled(b.nb) &&
                   d.max_wg >= ops::sygst::kDiagWg &&
                   static_cast<std::int64_t>(ops::sygst::diag_slm_bytes<Scalar>(kb, cap)) <=
                       d.slm_budget_for(ops::sygst::diag_group_size<Scalar>(kb, cap));
        },
        [&](TwoSided) { return homogeneous; },
        [&](Vendor) { return vendor_linked<B> && d.has_vendor && homogeneous; },
    }, c);
}

// ---- dispatch -------------------------------------------------------------------------------------

template <Backend B, class Scalar>
std::size_t workspace(Queue& q, const SygstChoice& c, const MV<Scalar>& A, int itype) {
    return std::visit(overloaded{
        [&](const Blocked& b) { return blocked_workspace<Scalar>(q, A, b.nb, itype); },
        [&](TwoSided) { return twosided_workspace<Scalar>(q, A, itype); },
        [&](Vendor) -> std::size_t { return 0; },
    }, c);
}

template <Backend B, class Scalar>
Event launch(Queue& q, const SygstChoice& c, const MV<Scalar>& A, const MV<Scalar>& Bf, int itype, Uplo uplo,
             Span<std::byte> ws) {
    return std::visit(overloaded{
        [&](const Blocked& b) { return blocked<B, Scalar>(q, A, Bf, b.nb, itype, uplo, ws); },
        [&](TwoSided) { return twosided<B, Scalar>(q, A, Bf, itype, uplo, ws); },
        [&](Vendor) -> Event {
            if constexpr (vendor_linked<B>) return backend::sygst_vendor<B, Scalar>(q, A, Bf, itype, uplo, ws);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::sygst

template <Backend Back, typename Scalar>
Event sygst(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, const MatrixView<Scalar,
            MatrixFormat::Dense>& B,
            int itype, Uplo uplo, Span<std::byte> work_space) {
    sygst_validate_params<Scalar>("sygst", A, B, itype, uplo);
    (void)batchlas::detail::call_mask("sygst", A, B);
    if (A.batch_size() == 0 || A.rows() == 0) return ctx.create_event_after_external_work();
    const coverage::Shape shape{.m = A.rows(), .n = A.rows(), .k = A.rows(), .batch = A.batch_size(), .uplo = uplo};
    const select::Key key = ops::sygst::key_of<Scalar>(A, itype, uplo);
    auto fits = select::fits_in<ops::sygst::SygstChoice>(
        work_space.size(), [&](const auto& c) { return ops::sygst::workspace<Back, Scalar>(ctx, c, A, itype); });
    return select::run<Back, Scalar>(
        ops::sygst::spec, ctx, key, ops::sygst::candidates<Scalar>(),
        [&](const auto& c, const auto& d) { return ops::sygst::can_run<Back, Scalar>(c, d, A, B); }, shape, key,
        [&](const auto& c) {
            if (!fits(c))
                throw batchlas::workspace_error("sygst: workspace is shorter than sygst_buffer_size()");
            // Every child reads the previous one's output, so they need an in-order queue.
            return select::on_in_order_queue(ctx, [&](Queue& q) {
                return ops::sygst::launch<Back, Scalar>(q, c, A, B, itype, uplo, work_space);
            });
        },
        fits);
}

template <Backend Back, typename Scalar>
size_t sygst_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         const MatrixView<Scalar, MatrixFormat::Dense>& B, int itype, Uplo uplo) {
    sygst_validate_params<Scalar>("sygst_buffer_size", A, B, itype, uplo);
    (void)batchlas::detail::call_mask("sygst_buffer_size", A, B);
    if (A.batch_size() == 0 || A.rows() == 0) return 0;
    return select::workspace_of<Back, Scalar>(
        ops::sygst::spec, ctx, ops::sygst::key_of<Scalar>(A, itype, uplo), ops::sygst::candidates<Scalar>(),
        [&](const auto& k, const auto& d) { return ops::sygst::can_run<Back, Scalar>(k, d, A, B); },
        [&](const auto& c) { return ops::sygst::workspace<Back, Scalar>(ctx, c, A, itype); });
}

#define SYGST_INSTANTIATE(B_, fp) BATCHLAS_INSTANTIATE_OP(B_, fp, sygst) BATCHLAS_INSTANTIATE_OP(B_, fp, sygst_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(SYGST_INSTANTIATE)
#undef SYGST_INSTANTIATE

}  // namespace batchlas
