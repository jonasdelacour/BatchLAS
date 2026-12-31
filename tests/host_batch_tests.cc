// SPDX-License-Identifier: MIT
// Batches of host BLAS/LAPACK calls shared by several threads (src/backends/host_batch.hh).
// design: docs/design/runtime-internals.md#runtime-internals-host-batches
#include <gtest/gtest.h>

#include <src/backends/host_batch.hh>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using batchlas::detail::for_each_host_item;
using batchlas::detail::HostWork;

const HostWork kKinds[] = {{0, true}, {1e5, false}, {1e7, true}, {1e7, false}};

void busy_for(std::chrono::microseconds time) {
    const auto end = std::chrono::steady_clock::now() + time;
    while (std::chrono::steady_clock::now() < end) {
    }
}

bool each_once(int batch, HostWork work, std::chrono::microseconds time) {
    std::vector<int> runs(static_cast<std::size_t>(batch));
    for_each_host_item(batch, work, [&](int i) {
        busy_for(time);
        ++runs[static_cast<std::size_t>(i)];
    });
    return std::all_of(runs.begin(), runs.end(), [](int n) { return n == 1; });
}

TEST(HostBatch, RunsEachItemOnce) {
    for (const HostWork work : kKinds) {
        for (const int batch : {0, 1, 2, 3, 5, 17, 1000}) {
            for (const int us : {0, 5, 50}) {
                EXPECT_TRUE(each_once(batch, work, std::chrono::microseconds(us)))
                    << "batch " << batch << ", " << us << " us, " << work.multiplications;
            }
        }
    }
}

TEST(HostBatch, LongItemsUseSeveralThreads) {
    const char* const set = std::getenv("OMP_NUM_THREADS");
    const int allowed = set ? std::atoi(set) : 0;
    if (allowed < 2) GTEST_SKIP() << "OMP_NUM_THREADS does not ask for several";
    std::vector<std::thread::id> ran(64);
    for_each_host_item(64, HostWork{1e7, false}, [&](int i) {
        ran[static_cast<std::size_t>(i)] = std::this_thread::get_id();
        busy_for(std::chrono::milliseconds(1));
    });
    std::sort(ran.begin(), ran.end());
    const auto threads = std::unique(ran.begin(), ran.end()) - ran.begin();
    EXPECT_GT(threads, 1);
    EXPECT_LE(threads, allowed);
}

TEST(HostBatch, SeveralCallersAtOnce) {
    std::atomic<int> wrong{0};
    std::vector<std::thread> callers;
    for (int c = 0; c < 4; ++c) {
        callers.emplace_back([&wrong, c] {
            for (int r = 0; r < 20; ++r) {
                if (!each_once(200, kKinds[(c + r) % 4], std::chrono::microseconds(5))) ++wrong;
            }
        });
    }
    for (auto& caller : callers) caller.join();
    EXPECT_EQ(wrong, 0);
}

TEST(HostBatch, PassesOnAnException) {
    for (const HostWork work : kKinds) {
        for (const int bad : {0, 1, 500, 999}) {
            EXPECT_THROW(for_each_host_item(1000, work,
                                            [&](int i) {
                                                busy_for(std::chrono::microseconds(5));
                                                if (i == bad) throw std::runtime_error("item");
                                            }),
                         std::runtime_error);
            EXPECT_TRUE(each_once(100, work, std::chrono::microseconds(5)));
        }
    }
}

}  // namespace
