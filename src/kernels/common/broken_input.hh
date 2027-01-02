// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <optional>

#include <batchlas/blas/linalg-ops.hh>
#include <batchlas/util/sycl-device-queue.hh>

#include <src/kernels/common/info_span.hh>

namespace batchlas::detail {

// Runs solve(q), then stores -1 in info for every item whose A holds a NaN or an infinity: several kernels
// call such an item solved. Looks first, since solvers overwrite A. Without a usable info it only runs solve.
template <typename Scalar, typename Solve>
Event report_broken(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, std::optional<Uplo> uplo,
                    Span<int32_t> info, Solve&& solve) {
    const int64_t batch = A.batch_size();
    int32_t* const out = info_ptr(info, batch);
    if (!out) return solve(ctx);
    return on_in_order_queue(ctx, [&](Queue& q) {
        const auto items = static_cast<std::size_t>(batch);
        auto lease = q.workspace(items * sizeof(int32_t));
        auto* const broken = reinterpret_cast<int32_t*>(lease.data());
        q->memset(broken, 0, items * sizeof(int32_t));
        (void)linalg::flag_broken<Scalar>(q, A, Span<int32_t>(broken, items), uplo);
        (void)solve(q);
        q->submit([&](sycl::handler& h) {
            batchlas::impl::parallel_for(h, sycl::range<1>(items), [=](sycl::id<1> id) {
                if (broken[id[0]] != 0) out[id[0]] = -1;
            });
        });
        return q.get_event();
    });
}

}  // namespace batchlas::detail
