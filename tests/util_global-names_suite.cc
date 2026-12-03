// SPDX-License-Identifier: MIT
// A consumer that owns the global names BatchLAS's headers used to re-export (fullerenes owns
// ::Device, ::DeviceType and ::DeviceProperty). Declared BEFORE <batchlas.hh>, so a shim that is on
// by default fails this TU with "target of using declaration conflicts with declaration already in
// scope". Deliberate break: -DBATCHLAS_GLOBAL_NAMES on this file must not compile.
struct Device {
    int own = 7;
};
enum class DeviceType { Mine };
struct DeviceProperty {};
struct Event {};
struct EventImpl {};
struct Queue {};
struct QueueImpl {};
struct Policy {};
enum class Vendor { Mine };
template <class T> struct Span {};
template <class T> struct is_std_array {};
template <class T> struct UnifiedVector {};
struct BumpAllocator {};
inline int workspace_bytes = 3;
inline int str_to_vendor = 4;

#include <batchlas.hh>
#include <batchlas/blas/linalg.hh>
#include <batchlas/util/mempool.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/util/sycl-vector.hh>

#include <gtest/gtest.h>

#include <type_traits>

static_assert(!std::is_same_v<::Device, batchlas::Device>);
static_assert(!std::is_same_v<::Queue, batchlas::Queue>);
static_assert(!std::is_same_v<::Span<float>, batchlas::Span<float>>);
static_assert(!std::is_same_v<::UnifiedVector<float>, batchlas::UnifiedVector<float>>);
static_assert(!std::is_same_v<::BumpAllocator, batchlas::BumpAllocator>);

TEST(GlobalNames, OffByDefaultSoTheConsumerOwnsThem) {
    const ::Device mine;
    EXPECT_EQ(mine.own, 7);
    EXPECT_EQ(::workspace_bytes + ::str_to_vendor, 7);
    batchlas::Event done;
    done.wait();
}
