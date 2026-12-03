// SPDX-License-Identifier: MIT
#pragma once

// The vendor adapters' int32 <-> int64 pivot bridge: cuBLAS, rocSOLVER, cuSOLVER sytrf and LAPACKE
// take int32 ipiv, the public span holds 1-based int64. The library runs on int32 workspace scratch,
// narrowed before or widened after; a masked item keeps its pivots. evidence: docs/design/vendor-independence.md

#include <batchlas/util/mempool.hh>
#include <batchlas/util/sycl-span.hh>
#include <src/queue.hh>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace batchlas::detail {

inline Span<int32_t> pivot_scratch(Queue& ctx, BumpAllocator& pool, std::size_t per_item, std::size_t batch) {
    return pool.allocate<int32_t>(ctx, per_item * batch);
}

// dst[i] := src[i] for every element of a live item, ordered after all prior SYCL work on ctx.
template <typename From, typename To>
void convert_pivots(Queue& ctx, const From* src, To* dst, std::size_t per_item, std::size_t batch,
                    const std::uint8_t* mask) {
    const std::size_t total = per_item * batch;
    if (total == 0) return;
    ctx->parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        const std::size_t i = id[0];
        if (mask != nullptr && mask[i / per_item] == 0) return;
        dst[i] = static_cast<To>(src[i]);
    });
}

// Before an int32 library call: `scratch` holds the narrowed list when a call on the native
// stream starts (an out-of-order queue orders nothing across that boundary, so it is waited out).
inline void narrow_pivots(Queue& ctx, Span<int64_t> pivots, Span<int32_t> scratch, std::size_t per_item,
                          std::size_t batch, const std::uint8_t* mask = nullptr) {
    convert_pivots(ctx, pivots.data(), scratch.data(), per_item, batch, mask);
    if (!ctx.in_order()) ctx.wait();
}

// After an int32 library call (native stream or host task): widen into the caller's span.
inline Event widen_pivots(Queue& ctx, Span<int32_t> scratch, Span<int64_t> pivots, std::size_t per_item,
                          std::size_t batch, const std::uint8_t* mask = nullptr) {
    (void)ctx.create_event_after_external_work();
    if (!ctx.in_order()) ctx.wait();
    convert_pivots(ctx, scratch.data(), pivots.data(), per_item, batch, mask);
    return ctx.get_event();
}

}  // namespace batchlas::detail
