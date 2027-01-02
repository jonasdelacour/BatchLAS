// SPDX-License-Identifier: MIT
// sysv (flat-kernel-selection.md §4.3): select::run takes the first kernel in the op's rules (or race)
// that can_run() admits. Cta is the fused factor-and-solve kernel; Compose is the public sytrf then the
// routed sytrs (each selects its own kernel). evidence: docs/perf/sytrf.md

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/sysv.hh>
#include <batchlas/blas/functions/sytrf.hh>
#include <batchlas/util/mempool.hh>

#include <src/kernels/common/broken_input.hh>
#include <src/kernels/common/info_span.hh>
#include <src/ops/sysv/choice.hh>
#include <src/ops/sytrf/sytrf_native.hh>
#include <src/ops/sytrs/sytrs.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/select/vendor.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>

namespace batchlas {
namespace ops::sysv {

using select::overloaded;

template <class Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

template <class Scalar>
select::Key key_of(const MV<Scalar>& A, const MV<Scalar>& B) {
    return {{"n", A.rows()}, {"nrhs", B.cols()}, {"batch", A.batch_size()}};
}

// Correctness only (R3); Compose's children decide for themselves, except on a heterogeneous batch,
// which no sytrf family serves. Both honour a batch mask (Compose's children are routed on it).
template <class Scalar>
bool can_run(const SysvChoice& c, const select::Device& d, const MV<Scalar>& A, const MV<Scalar>& B) {
    const bool homogeneous = !A.is_heterogeneous() && !B.is_heterogeneous();
    return std::visit(overloaded{
        [&](Cta) {
            return select::natives_run_on(d) && d.has_sg32 && homogeneous && d.max_wg >= ops::sytrf::kSytrfCtaWg &&
                   A.rows() >= 1 &&
                   A.rows() <= ops::sytrf::kSytrfCtaMaxN;
        },
        [&](Compose) { return homogeneous; },
    }, c);
}

// sytrs skips an item whose sytrf status is nonzero (LAPACK ?sysv keeps that B), so Compose always
// needs the status: the caller's span when it is long enough, else one drawn here. Then the routed
// sytrf's workspace and the routed sytrs's.
template <Backend Back, class Scalar>
Span<int32_t> compose_layout(Queue& q, BumpAllocator& pool, const MV<Scalar>& A, const MV<Scalar>& Bm, Uplo uplo,
                             Span<int32_t> info, Span<std::byte>* fws, Span<std::byte>* sws) {
    const auto batch = static_cast<std::size_t>(A.batch_size());
    Span<int32_t> st = info.size() >= batch ? info : pool.allocate<int32_t>(q, batch);
    Span<std::byte> f = pool.allocate<std::byte>(q, sytrf_buffer_size<Back, Scalar>(q, A, uplo));
    const std::size_t solve = Bm.cols() > 0 ? ops::sytrs::buffer_size<Back, Scalar>(q, A, Bm) : 0;
    Span<std::byte> s = pool.allocate<std::byte>(q, solve);
    if (fws) *fws = f;
    if (sws) *sws = s;
    return st;
}

template <Backend Back, class Scalar>
Event launch(Queue& q, const SysvChoice& c, const MV<Scalar>& A, const MV<Scalar>& Bm, Uplo uplo, Span<int64_t> pivots,
             Span<std::byte> ws, Span<int32_t> info) {
    return std::visit(overloaded{
        [&](Cta) {
            const auto looked_at = A.with_batch_mask(detail::call_mask("sysv", A, Bm));
            return detail::report_broken<Scalar>(q, looked_at, uplo, info, [&](Queue& in_order) {
                return ops::sytrf::sysv_cta_dispatch<Scalar>(in_order, A, Bm, uplo, pivots, ws, info);
            });
        },
        [&](Compose) {
            BumpAllocator pool(ws);
            Span<std::byte> fws, sws;
            const Span<int32_t> st = compose_layout<Back, Scalar>(q, pool, A, Bm, uplo, info, &fws, &sws);
            Event e = batchlas::sytrf<Back, Scalar>(q, A, uplo, pivots, fws, st);
            if (Bm.cols() == 0) return e;
            return ops::sytrs::run<Back, Scalar>(q, A, Bm, uplo, pivots, sws, st.data());
        },
    }, c);
}

template <Backend Back, class Scalar>
std::size_t workspace(Queue& q, const SysvChoice& c, const MV<Scalar>& A, const MV<Scalar>& Bm, Uplo uplo) {
    return std::visit(overloaded{
        [&](Cta) { return ops::sytrf::sytrf_native_buffer_size<Scalar>(q, A); },
        [&](Compose) {
            return workspace_bytes([&](BumpAllocator& p) {
                return compose_layout<Back, Scalar>(q, p, A, Bm, uplo, Span<int32_t>{}, nullptr, nullptr);
            });
        },
    }, c);
}

}  // namespace ops::sysv

template <Backend Back, typename Scalar>
Event sysv(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, const MatrixView<Scalar,
           MatrixFormat::Dense>& B,
           Uplo uplo, Span<int64_t> pivots, Span<std::byte> work_space, Span<int32_t> info) {
    sytrs_validate_params<Scalar>(A, B, uplo);
    const auto mask = detail::call_mask("sysv", A, B);
    if (A.batch_size() == 0) return ctx.create_event_after_external_work();
    if (A.is_heterogeneous() || B.is_heterogeneous())
        throw batchlas::invalid_argument("sysv: a heterogeneous batch, which no sysv kernel serves.");
    if (A.rows() == 0) return detail::empty_problem(ctx, info, A.batch_size(), mask);
    const coverage::Shape shape{.m = A.rows(), .n = B.cols(), .k = A.rows(), .batch = A.batch_size(), .uplo = uplo};
    const select::Key key = ops::sysv::key_of<Scalar>(A, B);
    auto fits = select::fits_in<ops::sysv::SysvChoice>(
        work_space.size(), [&](const auto& c) { return ops::sysv::workspace<Back, Scalar>(ctx, c, A, B, uplo); });
    return select::run<Back, Scalar>(
        ops::sysv::spec, ctx, key, ops::sysv::candidates<Scalar>(),
        [&](const auto& c, const auto& d) { return ops::sysv::can_run<Scalar>(c, d, A, B); }, shape, key,
        [&](const auto& c) {
            // Compose chains sytrf into sytrs, so it needs an in-order queue.
            return select::on_in_order_queue(ctx, [&](Queue& q) {
                return ops::sysv::launch<Back, Scalar>(q, c, A, B, uplo, pivots, work_space, info);
            });
        },
        fits);
}

template <Backend Back, typename Scalar>
size_t sysv_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                        const MatrixView<Scalar, MatrixFormat::Dense>& B, Uplo uplo) {
    sytrs_validate_params<Scalar>(A, B, uplo);
    (void)detail::call_mask("sysv", A, B);
    if (A.batch_size() == 0 || A.rows() == 0) return 0;
    if (A.is_heterogeneous() || B.is_heterogeneous())
        throw batchlas::invalid_argument("sysv_buffer_size: a heterogeneous batch, which no sysv kernel serves.");
    return select::workspace_of<Back, Scalar>(
        ops::sysv::spec, ctx, ops::sysv::key_of<Scalar>(A, B), ops::sysv::candidates<Scalar>(),
        [&](const auto& k, const auto& d) { return ops::sysv::can_run<Scalar>(k, d, A, B); },
        [&](const auto& c) { return ops::sysv::workspace<Back, Scalar>(ctx, c, A, B, uplo); });
}

#define SYSV_INSTANTIATE(B_, fp) BATCHLAS_INSTANTIATE_OP(B_, fp, sysv) BATCHLAS_INSTANTIATE_OP(B_, fp, sysv_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(SYSV_INSTANTIATE)
#undef SYSV_INSTANTIATE

}  // namespace batchlas
