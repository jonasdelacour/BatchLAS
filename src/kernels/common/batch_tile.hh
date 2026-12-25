// SPDX-License-Identifier: MIT
#pragma once

// One work-group solves kTileLanes batch items, one item per lane, and streams them through a tile
// of local memory a few rows at a time. The recurrences of gtsv and pttrf are serial in the row, so
// the batch is the only parallelism; the tile is what keeps global memory traffic coalesced: between
// barriers the lanes copy rows together, neighbouring lanes on neighbouring addresses, whichever way
// the operand is laid out. evidence: docs/algorithms/gtsv.md#gtsv-tiled-streaming

#include <batchlas/blas/matrix.hh>
#include <batchlas/device/exec.hh>
#include <batchlas/util/sycl-device-queue.hh>

#include <src/queue.hh>
#include <src/sycl/device_scalar.hh>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace batchlas::batch_tile {

inline constexpr int kTileLanes = 32;    // items per work-group: one lane each
inline constexpr int kMaxTileRows = 32;  // gtsv keeps one interchange bit per row in a uint32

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

/// Rows eliminated per pass: the largest power of two whose tiles take at most a quarter of local
/// memory, so several work-groups share a compute unit. Correct for any value; untimed.
inline int tile_rows(const Queue& q, std::size_t bytes_per_row) {
    const std::size_t budget = q.device().get_property(DeviceProperty::LOCAL_MEM_SIZE) / 4;
    int rows = kMaxTileRows;
    while (rows > 4 && static_cast<std::size_t>(rows + 2) * bytes_per_row * kTileLanes > budget) rows /= 2;
    return rows;
}

inline sycl::nd_range<1> launch_range(int batch) {
    const std::size_t groups = (static_cast<std::size_t>(batch) + kTileLanes - 1) / kTileLanes;
    return {sycl::range<1>(groups * kTileLanes), sycl::range<1>(kTileLanes)};
}

/// The items of one work-group and the calling lane's place in it.
struct Lanes {
    const sycl::nd_item<1>& it;
    int batch;
    const std::uint8_t* mask;
    bool masked;  // a captured null pointer can read as non-null on AdaptiveCpp Metal

    int lane() const { return static_cast<int>(it.get_local_id(0)); }
    std::ptrdiff_t item(int m) const { return static_cast<std::ptrdiff_t>(it.get_group(0)) * kTileLanes + m; }
    bool live(int m) const { return item(m) < batch && (!masked || mask[item(m)] != 0); }
    void sync() const { device::sync<device::Scope::Group>(device::RtGroup<>(it), device::Mem::Global); }

    /// f(r, m) for rows r < rows of every live item m, shared out over the lanes. An operand with
    /// inc 1 is walked down its rows; any other (interleaved: stride 1) has each lane take its own item.
    template <typename F>
    void each(int rows, std::ptrdiff_t inc, F&& f) const {
        if (inc != 1) {
            if (live(lane()))
                for (int r = 0; r < rows; ++r) f(r, lane());
            return;
        }
        if (rows <= 0) return;
        const int dr = kTileLanes % rows, dm = kTileLanes / rows;
        for (int r = lane() % rows, m = lane() / rows; m < kTileLanes;) {
            if (live(m)) f(r, m);
            r += dr;
            m += dm;
            if (r >= rows) r -= rows, ++m;
        }
    }
};

/// tile[r, m]: row r of lane m's item.
template <typename D>
struct Tile {
    D* p;
    D& operator()(int r, int m) const { return p[r * kTileLanes + m]; }
};

template <typename D>
void load(const Lanes& g, const Tile<D>& t, const Operand<D>& a, int row0, int rows, int c = 0) {
    g.each(rows, a.inc, [&](int r, int m) { t(r, m) = a(row0 + r, g.item(m), c); });
}
template <typename D>
void store(const Lanes& g, const Tile<D>& t, const Operand<D>& a, int row0, int rows, int c = 0) {
    g.each(rows, a.inc, [&](int r, int m) { a(row0 + r, g.item(m), c) = t(r, m); });
}

}  // namespace batchlas::batch_tile
