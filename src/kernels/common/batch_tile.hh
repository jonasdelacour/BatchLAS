// SPDX-License-Identifier: MIT
#pragma once

// The recurrences of gtsv and pttrf are serial in the row, so the batch is the only parallelism: one
// lane per item. A kernel body is written once against a window of consecutive rows of the lane's
// item and runs on one of two policies: Registers, where each lane reads its own rows (interleaved
// operands), or TileGroup, where 32 lanes copy the rows of their 32 items together (packed ones).
// Both issue many independent loads before the first use, so a pass waits for global memory a few
// times, not once per row. evidence: docs/algorithms/gtsv.md#gtsv-tiled-streaming

#include <batchlas/blas/matrix.hh>
#include <batchlas/device/exec.hh>
#include <batchlas/util/sycl-device-queue.hh>

#include <src/queue.hh>
#include <src/sycl/device_scalar.hh>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace batchlas::batch_tile {

inline constexpr int kTileLanes = 32;    // items per work-group: one lane each
inline constexpr int kMaxTileRows = 32;  // one interchange bit per row in a uint32

/// Rows per register window, and per batch of overlapped loads in a tile copy.
template <typename D>
inline constexpr int kChunk = sizeof(D) <= 8 ? 8 : 4;

template <typename Scalar>
using Dev = typename sycl_device::DevMap<Scalar>::type;

/// Batched strided operand: entry i of item b, optionally of right-hand side c.
template <typename D>
struct Operand {
    D* p;
    std::ptrdiff_t inc, stride, ld;
    D& operator()(std::ptrdiff_t i, std::ptrdiff_t b, std::ptrdiff_t c = 0) const { return p[b * stride + c * ld + i * inc]; }
};

template <typename Scalar>
Operand<Dev<Scalar>> operand(const VectorView<Scalar>& v) {
    return {reinterpret_cast<Dev<Scalar>*>(v.data_ptr()), v.inc(), v.stride(), 0};
}
template <typename Scalar>
Operand<Dev<Scalar>> operand(const MatrixView<Scalar, MatrixFormat::Dense>& v) {
    return {reinterpret_cast<Dev<Scalar>*>(v.data_ptr()), 1, v.stride(), v.ld()};
}

/// Rows per pass of a tile: the largest power of two whose tiles take at most half of local memory.
/// Correct for any multiple of the chunk up to kMaxTileRows.
inline int tile_rows(const Queue& q, std::size_t bytes_per_row) {
    const std::size_t budget = q.device().get_property(DeviceProperty::LOCAL_MEM_SIZE) / 2;
    int rows = kMaxTileRows;
    while (rows > 8 && static_cast<std::size_t>(rows) * bytes_per_row * kTileLanes > budget) rows /= 2;
    return rows;
}

inline sycl::nd_range<1> launch_range(int batch) {
    const std::size_t groups = (static_cast<std::size_t>(batch) + kTileLanes - 1) / kTileLanes;
    return {sycl::range<1>(groups * kTileLanes), sycl::range<1>(kTileLanes)};
}

/// The items of one work-group.
struct Items {
    std::ptrdiff_t first;
    int batch;
    const std::uint8_t* mask;
    bool masked;  // a captured null pointer can read as non-null on AdaptiveCpp Metal

    Items(const sycl::nd_item<1>& it, int batch, const std::uint8_t* mask, bool masked)
        : first(static_cast<std::ptrdiff_t>(it.get_group(0)) * kTileLanes), batch(batch), mask(mask), masked(masked) {}
    std::ptrdiff_t clamped(int m) const { return first + m < batch ? first + m : batch - 1; }
    bool live(int m) const { return first + m < batch && (!masked || mask[first + m] != 0); }
};

/// Rows [row0, row0 + rows) of the operand's right-hand side c, to or from window rows 0, 1, ...
template <typename W, typename D>
struct Copy {
    W w;
    Operand<D> a;
    int row0, rows, c = 0;
};
template <typename W, typename D>
Copy(W, Operand<D>, int, int) -> Copy<W, D>;
template <typename W, typename D>
Copy(W, Operand<D>, int, int, int) -> Copy<W, D>;

template <typename F, int... R>
BATCHLAS_DEVICE_INLINE void unrolled(std::integer_sequence<int, R...>, F&& f) {
    (f(R), ...);
}

/// Windows are private arrays that unrolling turns into registers; nothing is shared.
template <int U>
struct Registers {
    std::ptrdiff_t item;
    static constexpr int rows = U;
    static constexpr int max_rhs = 1;  // a MatrixView is never interleaved
    using Rows = std::make_integer_sequence<int, U>;

    void sync() const {}
    template <typename... C>
    BATCHLAS_DEVICE_INLINE void load(const C&... c) const {
        (load_one(c), ...);
    }
    template <typename... C>
    BATCHLAS_DEVICE_INLINE void store(const C&... c) const {
        (unrolled(Rows{}, [&](int r) __attribute__((always_inline)) { if (r < c.rows) c.a(c.row0 + r, item, c.c) = c.w[r]; }), ...);
    }
    template <typename F>
    BATCHLAS_DEVICE_INLINE void down(int cnt, F&& f) const {
        unrolled(Rows{}, [&](int r) __attribute__((always_inline)) { if (r < cnt) f(r); });
    }
    template <typename F>
    BATCHLAS_DEVICE_INLINE void up(int cnt, F&& f) const {
        unrolled(Rows{}, [&](int r) __attribute__((always_inline)) { if (U - 1 - r < cnt) f(U - 1 - r); });
    }

private:
    // Rows past the last repeat it: one straight run of loads, with no branch between them.
    template <typename W, typename D>
    BATCHLAS_DEVICE_INLINE void load_one(const Copy<W, D>& c) const {
        if (c.rows <= 0) return;
        unrolled(Rows{}, [&](int r) __attribute__((always_inline)) { c.w[r] = c.a(c.row0 + sycl::min(r, c.rows - 1), item, c.c); });
    }
};

/// Local-memory window over 32 items. Row r of item m sits in bank (m + r * skew) % 32, so the 32
/// cells of one instruction, in a copy as in the recurrence, never share a bank.
template <typename D>
struct Tile {
    D* p;
    int lane, skew;
    D& at(int r, int m) const { return p[r * kTileLanes + ((m + r * skew) & (kTileLanes - 1))]; }
    D& operator[](int r) const { return at(r, lane); }
};

/// The policy over Tile windows. A cell is always copied by the same lane, so a store may be followed
/// by a load of the same tile without a barrier; copies and recurrence need one between them.
template <int U>
struct TileGroup {
    static constexpr int max_rhs = std::numeric_limits<int>::max();
    const sycl::nd_item<1>& it;
    Items items;
    int rows;

    int lane() const { return static_cast<int>(it.get_local_id(0)); }
    void sync() const { device::sync<device::Scope::Group>(device::RtGroup<>(it), device::Mem::Global); }
    template <typename D>
    Tile<D> tile(D* p) const { return {p, lane(), kTileLanes / rows}; }

    template <typename... C>
    BATCHLAS_DEVICE_INLINE void load(const C&... c) const {
        for (int k = 0; k < rows; k += U) load_chunk(k, c...);
    }
    template <typename... C>
    BATCHLAS_DEVICE_INLINE void store(const C&... c) const {
        for (int k = 0; k < rows; k += U) store_chunk(k, c...);
    }
    template <typename F>
    BATCHLAS_DEVICE_INLINE void down(int cnt, F&& f) const {
        for (int r = 0; r < cnt; ++r) f(r);
    }
    template <typename F>
    BATCHLAS_DEVICE_INLINE void up(int cnt, F&& f) const {
        for (int r = cnt - 1; r >= 0; --r) f(r);
    }

private:
    using Steps = std::make_integer_sequence<int, U>;

    /// f(j, r, m): the cell of the calling lane's copy step k + j. Down the rows of an operand with
    /// inc 1, neighbouring lanes on neighbouring rows; across the items of any other (stride 1).
    template <typename W, typename D, typename F>
    BATCHLAS_DEVICE_INLINE void cells(const Copy<W, D>& c, int k, F&& f) const {
        const bool packed = c.a.inc == 1;
        const int r0 = packed ? lane() & (rows - 1) : 0, dr = packed ? 0 : 1;
        const int m0 = packed ? lane() / rows : lane(), dm = packed ? kTileLanes / rows : 0;
        unrolled(Steps{}, [&](int j) __attribute__((always_inline)) {
            f(j, r0 + (k + j) * dr, m0 + (k + j) * dm);
        });
    }
    void load_chunk(int) const {}
    // Every operand's reads are issued before the first local store waits for one of them. Rows and
    // items past the last repeat it, so no branch separates them.
    template <typename W, typename D, typename... C>
    BATCHLAS_DEVICE_INLINE void load_chunk(int k, const Copy<W, D>& c, const C&... more) const {
        D v[U];
        const bool some = c.rows > 0;
        if (some) cells(c, k, [&](int j, int r, int m) __attribute__((always_inline)) {
            v[j] = c.a(c.row0 + sycl::min(r, c.rows - 1), items.clamped(m), c.c);
        });
        load_chunk(k, more...);
        if (some) cells(c, k, [&](int j, int r, int m) __attribute__((always_inline)) { c.w.at(r, m) = v[j]; });
    }
    template <typename... C>
    BATCHLAS_DEVICE_INLINE void store_chunk(int k, const C&... c) const {
        (cells(c, k, [&](int, int r, int m) __attribute__((always_inline)) {
             if (r < c.rows && items.live(m)) c.a(c.row0 + r, items.first + m, c.c) = c.w.at(r, m);
         }), ...);
    }
};

}  // namespace batchlas::batch_tile
