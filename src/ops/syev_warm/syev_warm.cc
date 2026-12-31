// SPDX-License-Identifier: MIT
// syev_warm: all eigenpairs from a nearby start. A composition of gemm, its own element-wise kernels
// and syev() for the items the start does not help; no Op and no route of its own. Items leave the
// batch as they finish: the unfinished ones are kept in the first slots of the workspace.
// evidence: docs/algorithms/syev_warm.md

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/gemm.hh>
#include <batchlas/blas/functions/syev.hh>
#include <batchlas/blas/functions/syev_warm.hh>
#include <batchlas/blas/functions/syfn.hh>
#include <batchlas/util/mempool.hh>

#include <src/kernels/common/info_span.hh>
#include <src/ops/syev_warm/syev_warm_native.hh>
#include <src/queue.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace batchlas {
namespace ops::syev_warm {

// Angles above which the passes still to come cost more than syev(). evidence: docs/algorithms/syev_warm.md
constexpr double kFarStart = 1.0;

template <typename Scalar>
MV<Scalar> slots_view(Span<Scalar> p, int64_t n, int64_t slots) {
    return MV<Scalar>(p.data(), int(n), int(n), int(n), int(n * n), int(slots));
}

// syev runs on as many slots as fell back, which is not known here; another batch size may take
// another kernel with a larger workspace, so take the largest over halving counts.
template <Backend B, typename Scalar>
size_t syev_bytes(Queue& q, int64_t n, int64_t slots, Uplo uplo) {
    const MV<Scalar> H(static_cast<Scalar*>(nullptr), int(n), int(n), int(n), int(n * n), int(slots));
    return syev_buffer_size<B, Scalar>(q, H, Span<float_t<Scalar>>(nullptr, size_t(n * slots)), JobType::EigenVectors, uplo);
}

template <Backend B, typename Scalar>
Work<Scalar> carve(Queue& q, BumpAllocator& pool, int64_t n, int64_t batch, int max_passes) {
    Work<Scalar> ws;
    const Device dev = q.device();
    const size_t vectors = size_t(n * batch), full = vectors * size_t(n);
    ws.h = pool.allocate<Scalar>(dev, full);
    ws.w = pool.allocate<float_t<Scalar>>(dev, vectors);
    ws.item = pool.allocate<int32_t>(dev, size_t(batch));
    ws.move = pool.allocate<int32_t>(dev, 2 * size_t(batch));
    ws.status = pool.allocate<int32_t>(dev, size_t(batch));
    if (max_passes > 0) {
        for (Span<Scalar>* p : {&ws.v, &ws.u, &ws.g, &ws.m}) *p = pool.allocate<Scalar>(dev, full);
        ws.d = pool.allocate<float_t<Scalar>>(dev, vectors);
        ws.part = pool.allocate<float_t<Scalar>>(dev, size_t(kPart * ((n + kTile - 1) / kTile) * batch));
        ws.stats = pool.allocate<float_t<Scalar>>(dev, size_t(kStats * batch));
    }
    size_t bytes = 0;
    for (int64_t m = batch; m > 0; m /= 2) bytes = std::max(bytes, syev_bytes<B, Scalar>(q, n, m, Uplo::Lower));
    ws.syev = pool.allocate<std::byte>(dev, bytes);
    return ws;
}

template <typename T>
void upload(Queue& q, Span<T> to, const std::vector<T>& from) {
    if (from.empty()) return;
    q->memcpy(to.data(), from.data(), from.size() * sizeof(T)).wait();
}

template <typename Scalar>
int passes_for(const Queue& q, int max_passes) {
    if (max_passes >= 0) return max_passes;
    return q.device().type == DeviceType::GPU ? 7 : 0;
}

template <Backend B, typename Scalar>
void half_pass(Queue& q, int64_t n, Work<Scalar>& ws, int64_t slots) {
    constexpr Transpose herm = is_std_complex_v<Scalar> ? Transpose::ConjTrans : Transpose::Trans;
    constexpr Transpose no = Transpose::NoTrans;
    const auto view = [&](Span<Scalar> p) { return slots_view(p, n, slots); };
    const auto product = [&](Span<Scalar> a, Transpose ta, Span<Scalar> b, Span<Scalar> c) {
        (void)gemm<B, Scalar>(q, view(a), view(b), view(c), Scalar(1), Scalar(0), ta, no);
    };
    product(ws.h, no, ws.v, ws.u);
    product(ws.v, herm, ws.u, ws.g);
    product(ws.v, herm, ws.v, ws.m);
    launch_angles<B, Scalar>(q, n, ws, slots);
    product(ws.u, no, ws.u, ws.g);
    launch_update<B, Scalar>(q, n, ws, slots);
}

template <Backend B, typename Scalar>
Event run(Queue& q, const MV<Scalar>& A, const MV<Scalar>& V, Span<float_t<Scalar>> W, Uplo uplo, int max_passes,
          Work<Scalar> ws, Span<int32_t> info, Span<int32_t> passes, Span<const std::uint8_t> mask) {
    using R = float_t<Scalar>;
    const int64_t n = A.rows(), batch = A.batch_size();
    std::vector<int32_t> active, cold, move;
    std::vector<std::uint8_t> keep(size_t(batch), 1);
    if (!mask.empty()) q->memcpy(keep.data(), mask.data(), keep.size()).wait();
    for (int64_t b = 0; b < batch; ++b)
        if (keep[size_t(b)]) active.push_back(int32_t(b));
    std::vector<int32_t> used(size_t(batch), 0);
    if (max_passes == 0) cold.swap(active);
    if (!active.empty()) {
        upload(q, ws.item, active);
        launch_gather<B, Scalar>(q, A, &V, uplo, ws, int64_t(active.size()));
    }
    constexpr double eps = std::numeric_limits<R>::epsilon();
    std::vector<R> stats;
    for (int pass = 1; pass <= max_passes && !active.empty(); ++pass) {
        const int64_t slots = int64_t(active.size());
        half_pass<B, Scalar>(q, n, ws, slots);
        stats.resize(size_t(slots * kStats));
        q->memcpy(stats.data(), ws.stats.data(), stats.size() * sizeof(R)).wait();
        // A pass leaves an off-diagonal of about off * angle and an orthogonality error of about
        // ortho * max(ortho, angle): converged when both predictions are at rounding level.
        std::vector<std::uint8_t> stays(size_t(slots), 0);
        move.clear();
        for (int64_t s = 0; s < slots; ++s) {
            const R* o = stats.data() + s * kStats;
            const double off = o[0], ortho = o[1], angle = o[2], left = o[3];
            const int32_t b = active[size_t(s)];
            const bool sane = std::isfinite(off) && std::isfinite(ortho) && std::isfinite(angle);
            const bool settled = sane && angle <= angle_limit<R>() && off * angle < 0.85 * eps &&
                                 ortho * std::max(angle, ortho) < 2.5 * eps;
            if (settled && left <= noise<R>(n)) {
                move.insert(move.end(), {int32_t(s), b});
                used[size_t(b)] = pass;
            } else if (!sane || settled || angle >= kFarStart || ortho > 0.5 || pass == max_passes) {
                cold.push_back(b);
            } else {
                stays[size_t(s)] = 1;
            }
        }
        const int64_t left = std::count(stays.begin(), stays.end(), std::uint8_t(1));
        if (left == 0 && move.empty()) break;
        (void)gemm<B, Scalar>(q, slots_view(ws.v, n, slots), slots_view(ws.g, n, slots), slots_view(ws.u, n, slots),
                              Scalar(1), Scalar(0), Transpose::NoTrans, Transpose::NoTrans);
        std::swap(ws.u, ws.v);
        if (!move.empty()) {
            upload(q, ws.move, move);
            launch_scatter<B, Scalar>(q, ws.v.data(), ws.w.data(), V, W, ws, int64_t(move.size() / 2), true);
            q->wait();
        }
        // Fill the holes among the first `left` slots from behind them.
        move.clear();
        for (int64_t to = 0, from = left; to < left; ++to) {
            if (stays[size_t(to)]) continue;
            while (!stays[size_t(from)]) ++from;
            move.insert(move.end(), {int32_t(from), int32_t(to)});
            active[size_t(to)] = active[size_t(from++)];
        }
        active.resize(size_t(left));
        if (!move.empty()) {
            upload(q, ws.move, move);
            launch_compact<B, Scalar>(q, n, ws, int64_t(move.size() / 2));
            q->wait();
        }
    }
    std::vector<int32_t> status(size_t(batch), 0);
    if (!cold.empty()) {
        const int64_t slots = int64_t(cold.size());
        upload(q, ws.item, cold);
        launch_gather<B, Scalar>(q, A, nullptr, uplo, ws, slots);
        (void)::batchlas::syev<B, Scalar>(q, slots_view(ws.h, n, slots), Span<R>(ws.w.data(), size_t(n * slots)), JobType::EigenVectors,
                        Uplo::Lower, ws.syev, Span<int32_t>(ws.status.data(), size_t(slots)));
        std::vector<int32_t> got(static_cast<size_t>(slots), 0);
        q->memcpy(got.data(), ws.status.data(), got.size() * sizeof(int32_t)).wait();
        move.clear();
        for (int64_t s = 0; s < slots; ++s) {
            status[size_t(cold[size_t(s)])] = got[size_t(s)];
            move.insert(move.end(), {int32_t(s), cold[size_t(s)]});
        }
        upload(q, ws.move, move);
        launch_scatter<B, Scalar>(q, ws.h.data(), ws.w.data(), V, W, ws, slots, false);
    }
    const auto report = [&](Span<int32_t> out, const std::vector<int32_t>& values) {
        if (out.empty()) return;
        // An inactive item's entry stays as it was: write runs of active items.
        for (int64_t b = 0; b < batch;) {
            int64_t e = b;
            while (e < batch && keep[size_t(e)]) ++e;
            if (e > b) q->memcpy(out.data() + b, values.data() + b, size_t(e - b) * sizeof(int32_t));
            b = e + 1;
        }
    };
    report(info, status);
    report(passes, used);
    q.wait();
    return q.get_event();
}

template <typename Scalar>
void validate(const MV<Scalar>& A, const MV<Scalar>& V, Span<float_t<Scalar>> W, Uplo uplo, int max_passes) {
    const auto fail = [](const std::string& what) { throw batchlas::invalid_argument("syev_warm: " + what); };
    if (A.is_heterogeneous() || V.is_heterogeneous()) fail("heterogeneous batches are not supported");
    if (A.rows() != A.cols()) fail("A must be square, got " + std::to_string(A.rows()) + "x" + std::to_string(A.cols()));
    if (V.rows() != A.rows() || V.cols() != A.cols() || V.batch_size() != A.batch_size())
        fail("V must have the shape of A, " + std::to_string(A.rows()) + "x" + std::to_string(A.cols()) + " with batch " +
             std::to_string(A.batch_size()));
    if (int64_t(A.rows()) * A.rows() > int64_t(std::numeric_limits<int>::max())) fail("n * n exceeds the int range");
    if (uplo != Uplo::Lower && uplo != Uplo::Upper) fail("invalid uplo " + std::to_string(int(uplo)));
    if (max_passes < -1) fail("max_passes must be -1 (automatic) or at least 0");
    if (W.size() < size_t(A.rows()) * size_t(A.batch_size()))
        fail("eigenvalues holds " + std::to_string(W.size()) + " values, the call needs n * batch");
    if (detail::syfn_storage_overlaps(A, V)) fail("V must not overlap A");
}

}  // namespace ops::syev_warm

template <Backend B, typename Scalar>
Event syev_warm(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                const MatrixView<Scalar, MatrixFormat::Dense>& V, Span<typename base_type<Scalar>::type> eigenvalues,
                Uplo uplo, int max_passes, Span<std::byte> workspace, Span<int32_t> info, Span<int32_t> passes) {
    const Span<const std::uint8_t> mask = detail::call_mask("syev_warm", A, V);
    ops::syev_warm::validate<Scalar>(A, V, eigenvalues, uplo, max_passes);
    const int64_t n = A.rows(), batch = A.batch_size();
    for (const Span<int32_t>& s : {info, passes})
        if (!s.empty() && s.size() < size_t(batch))
            throw batchlas::invalid_argument("syev_warm: info or passes holds " + std::to_string(s.size()) +
                                             " values, need batch = " + std::to_string(batch));
    if (batch == 0) return ctx.create_event_after_external_work();
    if (n == 0) {
        (void)detail::empty_problem(ctx, passes, batch, mask);
        return detail::empty_problem(ctx, info, batch, mask);
    }
    return detail::on_in_order_queue(ctx, [&](Queue& q) {
        BumpAllocator pool(workspace);
        const int most = ops::syev_warm::passes_for<Scalar>(q, max_passes);
        const auto ws = ops::syev_warm::carve<B, Scalar>(q, pool, n, batch, most);
        try {
            return ops::syev_warm::run<B, Scalar>(q, A, V, eigenvalues, uplo, most, ws, info, passes, mask);
        } catch (...) {
            q.wait();  // the kernels already enqueued use the caller's workspace
            throw;
        }
    });
}

template <Backend B, typename Scalar>
size_t syev_warm_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                             const MatrixView<Scalar, MatrixFormat::Dense>& V,
                             Span<typename base_type<Scalar>::type> eigenvalues, Uplo uplo, int max_passes) {
    (void)detail::call_mask("syev_warm", A, V);
    ops::syev_warm::validate<Scalar>(A, V, eigenvalues, uplo, max_passes);
    if (A.batch_size() == 0 || A.rows() == 0) return 0;
    BumpAllocator pool = BumpAllocator::measuring();
    (void)ops::syev_warm::carve<B, Scalar>(ctx, pool, A.rows(), A.batch_size(),
                                           ops::syev_warm::passes_for<Scalar>(ctx, max_passes));
    return pool.required_bytes();
}

#define SYEV_WARM_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, syev_warm) BATCHLAS_INSTANTIATE_OP(B_, fp, syev_warm_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(SYEV_WARM_INSTANTIATE)
#undef SYEV_WARM_INSTANTIATE

}  // namespace batchlas
