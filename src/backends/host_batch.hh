// SPDX-License-Identifier: MIT
#pragma once
// Spreads a batch of host BLAS/LAPACK calls over the processor cores.
// design: docs/design/runtime-internals.md#runtime-internals-host-batches

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <type_traits>

namespace batchlas::detail {

using HostItem = void (*)(void* context, int item);

// Whether sharing items of about this duration has paid off for one kind of call. Some do not: an OpenBLAS
// factorization takes a lock of the whole process. Learned while running, and asked again now and then.
class HostBatchMemory {
public:
    // `loop_us` is what the batch takes unshared. Another try is due after `retry_us` of such work, and
    // after twice as much with each try that loses again.
    bool advises_against(double item_us, double loop_us, double retry_us) {
        Entry& entry = at(item_us);
        const int losses = entry.losses.load(std::memory_order_relaxed);
        if (losses < 2) return false;
        retry_us = std::ldexp(retry_us, losses - 2);
        const double waited = entry.waited_us.load(std::memory_order_relaxed) + loop_us;
        entry.waited_us.store(waited < retry_us ? waited : 0, std::memory_order_relaxed);
        return waited < retry_us;
    }
    void note(double item_us, bool lost) {
        auto& losses = at(item_us).losses;
        losses.store(lost ? std::min(losses.load(std::memory_order_relaxed) + 1, 8) : 0, std::memory_order_relaxed);
    }

private:
    struct Entry {
        std::atomic<int> losses{0};
        std::atomic<double> waited_us{0};
    };
    // One entry for each doubling, from 1/32 us.
    Entry& at(double item_us) { return entries_[std::clamp(std::ilogb(item_us) + 5, 0, 15)]; }
    Entry entries_[16];
};

// What one item takes. A BLAS uses many threads well in one large product, but not in one factorization.
struct HostWork {
    double multiplications;  // real ones, roughly
    bool product;
};

template <typename Scalar>
HostWork host_product(double a, double b, double c) {
    return {a * b * c * (std::is_floating_point_v<Scalar> ? 1 : 4), true};
}
template <typename Scalar>
HostWork host_factorization(double a, double b, double c) {
    return {a * b * c * (std::is_floating_point_v<Scalar> ? 1 : 4), false};
}

void host_batch(int batch, HostWork work, HostItem run, void* context, HostBatchMemory& memory);

// Calls item(i) once for each i in [0, batch), from several threads and in no fixed order, and returns
// when all are done. Items must not write to each other's data. Rethrows the first exception.
template <typename Item>
void for_each_host_item(int batch, HostWork work, Item&& item) {
    using Body = std::remove_reference_t<Item>;
    static HostBatchMemory memory;
    host_batch(batch, work, [](void* context, int i) { (*static_cast<Body*>(context))(i); },
               const_cast<void*>(static_cast<const void*>(std::addressof(item))), memory);
}

}  // namespace batchlas::detail
