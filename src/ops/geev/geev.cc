// SPDX-License-Identifier: MIT
// geev (flat-kernel-selection.md §4.3): select::run takes the first kernel in the op's rules (or race)
// that can_run() admits. evidence: docs/algorithms/geev.md

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions.hh>

#include <src/kernels/common/info_span.hh>
#include <src/ops/geev/choice.hh>
#include <src/ops/geev/geev_native.hh>
#include <src/select/select.hh>
#include <src/select/vendor.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>

namespace batchlas {
namespace ops::geev {

using select::overloaded;

template <class Scalar> using MV = MatrixView<Scalar, MatrixFormat::Dense>;
template <class Scalar> using Values = Span<std::complex<typename base_type<Scalar>::type>>;

template <Backend B> inline constexpr bool vendor_linked = B == Backend::NETLIB && select::kHasNetlib;

template <class Scalar>
select::Key key_of(const MV<Scalar>& A) {
    return {{"n", A.rows()}, {"batch", A.batch_size()}};
}

template <Backend B, class Scalar>
bool can_run(const GeevChoice& c, const select::Device& d, const MV<Scalar>& A) {
    return std::visit(overloaded{
        [&](Wg) { return !A.is_heterogeneous() && d.max_wg >= kGeevWgMin; },
        [&](Vendor) { return vendor_linked<B> && d.has_vendor && !A.is_heterogeneous(); },
    }, c);
}

template <Backend B, class Scalar>
Event launch(Queue& q, const GeevChoice& c, const MV<Scalar>& A, Values<Scalar> w, Span<std::byte> ws,
             Span<int32_t> info) {
    return std::visit(overloaded{
        [&](Wg) { return geev_wg_dispatch<Scalar>(q, A, w, ws, info); },
        [&](Vendor) -> Event {
            if constexpr (vendor_linked<B>) return backend::geev_vendor<B, Scalar>(q, A, w, ws, info);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

template <Backend B, class Scalar>
std::size_t workspace(Queue& q, const GeevChoice& c, const MV<Scalar>& A) {
    return std::visit(overloaded{
        [&](Wg) { return geev_wg_buffer_size<Scalar>(q, A); },
        [&](Vendor) -> std::size_t {
            if constexpr (vendor_linked<B>) return backend::geev_vendor_buffer_size<B, Scalar>(q, A);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::geev

template <Backend B, typename Scalar>
Event geev(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
           Span<std::complex<typename base_type<Scalar>::type>> eigenvalues, Span<std::byte> workspace,
           Span<int32_t> info) {
    detail::require_square("geev", "A", A);
    detail::require_span_at_least("geev", "eigenvalues", eigenvalues.size(),
                                  static_cast<std::size_t>(A.rows()) * static_cast<std::size_t>(A.batch_size()));
    detail::require_info_span("geev", info.size(), static_cast<std::size_t>(A.batch_size()));
    const auto mask = detail::call_mask("geev", A);
    detail::require_device_fp64<Scalar>(ctx, "geev");
    if (A.batch_size() == 0) return ctx.create_event_after_external_work();
    if (A.rows() == 0) return detail::empty_problem(ctx, info, A.batch_size(), mask);
    const coverage::Shape shape{.m = A.rows(), .n = A.rows(), .k = A.rows(), .batch = A.batch_size()};
    const select::Key key = ops::geev::key_of<Scalar>(A);
    auto fits = select::fits_in<ops::geev::GeevChoice>(
        workspace.size(), [&](const auto& c) { return ops::geev::workspace<B, Scalar>(ctx, c, A); });
    return select::run<B, Scalar>(
        ops::geev::spec, ctx, key, ops::geev::candidates<Scalar>(),
        [&](const auto& c, const auto& d) { return ops::geev::can_run<B, Scalar>(c, d, A); }, shape, key,
        [&](const auto& c) { return ops::geev::launch<B, Scalar>(ctx, c, A, eigenvalues, workspace, info); }, fits);
}

template <Backend B, typename Scalar>
size_t geev_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    detail::require_square("geev_buffer_size", "A", A);
    (void)detail::call_mask("geev_buffer_size", A);
    if (A.batch_size() == 0 || A.rows() == 0) return 0;
    return select::workspace_of<B, Scalar>(
        ops::geev::spec, ctx, ops::geev::key_of<Scalar>(A), ops::geev::candidates<Scalar>(),
        [&](const auto& k, const auto& d) { return ops::geev::can_run<B, Scalar>(k, d, A); },
        [&](const auto& c) { return ops::geev::workspace<B, Scalar>(ctx, c, A); });
}

#define GEEV_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, geev) BATCHLAS_INSTANTIATE_OP(B_, fp, geev_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(GEEV_INSTANTIATE)
#undef GEEV_INSTANTIATE

}  // namespace batchlas
