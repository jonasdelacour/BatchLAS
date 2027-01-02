// SPDX-License-Identifier: MIT
#pragma once

// Band factorizations and solves touch only the next few columns, so they run on a sliding window.
// Two teams share one kernel body: Team<1>, one lane per item with the window in local memory
// (narrow bands), and Team<32>, the lanes of a work-group on one item, working in place (wide bands,
// whose window does not fit). evidence: docs/algorithms/band.md#band-window

#include <batchlas/util/group-collectives.hh>
#include <src/kernels/common/batch_tile.hh>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace batchlas::band_window {

using namespace batch_tile;

/// LAPACK band storage. Entry i < h of column j is the matrix row (column, for an upper factor held
/// by rows) j + i - shift. Entries i < fill are zero when a factorization starts, whatever AB holds.
template <typename D>
struct Band {
    D* p;
    std::ptrdiff_t stride, ld, inc, off;
    int n, h, shift, fill;
    D* at(std::ptrdiff_t item, int j, int i) const { return p + item * stride + j * ld + off + i * inc; }
    bool inside(int j, int i) const { return j < n && j + i >= shift && j + i - shift < n; }
};

/// put(i, get(i)) for i = lo, lo + step, ... below hi, in runs of U: the reads of a run are independent
/// and issue together, so a run waits for memory once. No get may read what a put of its run writes.
template <int U, typename Get, typename Put>
BATCHLAS_DEVICE_INLINE void runs(int lo, int hi, int step, Get&& get, Put&& put) {
    using Rows = std::make_integer_sequence<int, U>;
    for (int i = lo; i < hi; i += U * step) {
        decltype(get(i)) v[U]{};
        unrolled(Rows{}, [&](int k) __attribute__((always_inline)) { if (i + k * step < hi) v[k] = get(i + k * step); });
        unrolled(Rows{}, [&](int k) __attribute__((always_inline)) { if (i + k * step < hi) put(i + k * step, v[k]); });
    }
}

/// P lanes work on one item.
template <int P>
struct Team {
    static constexpr int lanes = P;
    const sycl::nd_item<1>& it;
    Items items;

    Team(const sycl::nd_item<1>& it, int batch, const std::uint8_t* mask, bool masked)
        : it(it), items(it, batch, mask, masked) {
        if (P > 1) items.first = static_cast<std::ptrdiff_t>(it.get_group(0));
    }
    int lane() const { return static_cast<int>(it.get_local_id(0)); }
    int rank() const { return P == 1 ? 0 : lane(); }
    std::ptrdiff_t item() const { return items.first + (P == 1 ? lane() : 0); }
    bool live() const { return items.live(P == 1 ? lane() : 0); }
    /// Cells per run down a column: in local memory the longer runs cost more than they hide.
    template <typename D>
    static constexpr int run = P == 1 ? 1 : kChunk<D>;
    /// runs() over this lane's share of [lo, hi).
    template <typename Get, typename Put>
    BATCHLAS_DEVICE_INLINE void share(int lo, int hi, Get&& get, Put&& put) const {
        runs<1>(lo + rank(), hi, P, get, put);
    }
    /// x(i) += f a(i) for i in [lo, hi).
    template <typename D, typename X, typename A>
    BATCHLAS_DEVICE_INLINE void axpy(int lo, int hi, D f, A&& a, X&& x) const {
        share(lo, hi, [&](int i) __attribute__((always_inline)) { D v = x(i); sycl_device::fma_acc(v, a(i), f); return v; },
                 [&](int i, D v) __attribute__((always_inline)) { x(i) = v; });
    }
    /// The sum of a(i) x(i) over [lo, hi), on every lane.
    template <typename D, typename X, typename A>
    BATCHLAS_DEVICE_INLINE D dot(int lo, int hi, A&& a, X&& x) const {
        D s{};
        share(lo, hi, [&](int i) __attribute__((always_inline)) { return std::pair<D, D>(a(i), x(i)); },
                 [&](int, const std::pair<D, D>& v) __attribute__((always_inline)) { sycl_device::fma_acc(s, v.first, v.second); });
        return sum(s);
    }
    /// Between the team's lanes; nothing to do for one.
    void sync() const { if (P > 1) group_sync(); }
    void group_sync() const { device::sync<device::Scope::Group>(device::RtGroup<>(it), device::Mem::Global); }

    template <typename Real>
    Real sum(Real x) const { return P == 1 ? x : portable::reduce_over_group(it.get_group(), x, sycl::plus<Real>()); }
    template <typename Real>
    sycl_device::Cx<Real> sum(sycl_device::Cx<Real> x) const { return {sum(x.re), sum(x.im)}; }
    /// The smallest i of the largest v; 0 if no v compares (all NaN). `v == top` needs the exact maximum,
    /// which AdaptiveCpp's own reduce does not return (docs/design/sycl-implementations.md).
    template <typename Real>
    int argmax(Real v, int i) const {
        if (P == 1) return i;
        const Real top = portable::reduce_over_group(it.get_group(), v, sycl::maximum<Real>());
        const int none = std::numeric_limits<int>::max();
        const int at = sycl::reduce_over_group(it.get_group(), v == top ? i : none, sycl::minimum<int>());
        return at == none ? 0 : at;
    }
};

/// Local memory of Team<1>: cell e of 32 items, skewed so that no two lanes of an instruction share a bank.
template <typename T>
struct Cells {
    T* w;
    int lane;
    T& of(int e, int m) const { return w[e * kTileLanes + ((m + e) & (kTileLanes - 1))]; }
    T& operator[](int e) const { return of(e, lane); }
};

/// One lane's share of copying `count` cells of every item: `split` lanes take neighbouring cells of
/// one item. cell(e) gives {address in item 0, exists}. A load writes zero where nothing exists.
template <bool Load, int U, typename T, typename F>
BATCHLAS_DEVICE_INLINE void copy_cells(const Items& items, const Cells<T>& w, int to, int count, int split,
                                       std::ptrdiff_t stride, F&& cell) {
    const int dm = kTileLanes / split, m0 = w.lane / split;
    const int here = static_cast<int>(sycl::min(items.batch - items.first, std::ptrdiff_t(kTileLanes)));
    for (int e = w.lane & (split - 1); e < count; e += split) {
        const std::pair<T*, bool> c = cell(e);
        T* p = c.first + (items.first + m0) * stride;
        const std::ptrdiff_t step = dm * stride;
        for (int k = 0; k < split; k += U) {
            if constexpr (Load) {
                T v[U]{};
                unrolled(std::make_integer_sequence<int, U>{}, [&](int j) __attribute__((always_inline)) {
                    if (c.second && m0 + (k + j) * dm < here) v[j] = *p;
                    p += step;
                });
                unrolled(std::make_integer_sequence<int, U>{}, [&](int j) __attribute__((always_inline)) {
                    w.of(to + e, m0 + (k + j) * dm) = v[j];
                });
            } else {
                unrolled(std::make_integer_sequence<int, U>{}, [&](int j) __attribute__((always_inline)) {
                    const int m = m0 + (k + j) * dm;
                    if (c.second && items.live(m)) *p = w.of(to + e, m);
                    p += step;
                });
            }
        }
    }
}

/// Cells per run of loads in copy_cells. evidence: docs/algorithms/band.md#band-timing
inline constexpr int kCopyRun = 16;

/// Lanes per item in copy_cells: a power of two that covers the cells, at least one run.
inline int copy_split(int count) {
    return std::clamp(static_cast<int>(std::bit_ceil(static_cast<unsigned>(count))), kCopyRun, kTileLanes);
}

/// Shape of the circular window a factorization slides over the band: blocks of nb columns, enough to
/// hold a block and the `reach` columns after it.
struct Ring {
    int nb, blocks, cells, split;
    Ring(int h, int reach) : nb(std::max(1, kTileLanes / h)), blocks((reach + nb - 1) / nb + 1), cells(nb * blocks * h),
                             split(copy_split(nb * h)) {}
};

/// Batch from which one lane per item is the faster team, for `width` off-diagonals: a lane's time per
/// column grows with the width, a team's hardly does, so lanes pay once the teams fill the GPU.
/// evidence: docs/algorithms/band.md#band-timing
inline std::size_t narrow_batch(const Queue& q, int width, std::size_t bytes_per_cell) {
    if (q.device().type != DeviceType::GPU) return 1;
    return 16 * (static_cast<std::size_t>(width) + 1) * q.device().get_property(DeviceProperty::MAX_COMPUTE_UNITS) / bytes_per_cell;
}

/// True for one lane per item: the batch is large enough and 32 windows of `cells` cells and `pivots`
/// pivots leave half of local memory free.
template <typename D>
bool narrow(const Queue& q, int batch, int width, int cells, int pivots = 0) {
    const std::size_t bytes = cells * sizeof(D) + pivots * sizeof(std::int64_t);
    return bytes * kTileLanes <= q.device().get_property(DeviceProperty::LOCAL_MEM_SIZE) / 2 &&
           static_cast<std::size_t>(batch) >= narrow_batch(q, width, sizeof(D));
}

/// at(j, i): band entry i of column j, for columns inside the window.
template <typename D>
struct RingWindow {
    Cells<D> cells;
    int h, width, start;
    D& at(int j, int i) const {
        const int c = j - start;
        return cells[(c >= width ? c - width : c) * h + i];
    }
};
template <typename D>
struct InPlace {
    Band<D> band;
    std::ptrdiff_t item;
    D& at(int j, int i) const { return *band.at(item, j, i); }
};

/// step(window, j) for every column, on Team<1>.
template <typename D, typename F>
BATCHLAS_DEVICE_INLINE void slide(const Team<1>& t, const Band<D>& a, const Ring& ring, D* slm, F&& step) {
    RingWindow<D> w{{slm, t.lane()}, a.h, ring.nb * ring.blocks, 0};
    const auto block = [&](int col) { const int c = col - w.start; return (c >= w.width ? c - w.width : c) * a.h; };
    const auto load = [&](int col) {
        copy_cells<true, kCopyRun>(t.items, w.cells, block(col), ring.nb * a.h, ring.split, a.stride, [&](int e) {
            const int j = col + e / a.h, i = e % a.h;
            const bool in = a.inside(j, i) && i >= a.fill;
            return std::pair<D*, bool>(in ? a.at(0, j, i) : a.p, in);
        });
    };
    for (int k = 0; k + 1 < ring.blocks; ++k) load(k * ring.nb);
    for (int lo = 0; lo < a.n; lo += ring.nb) {
        if (lo - w.start == w.width) w.start = lo;
        load(lo + (ring.blocks - 1) * ring.nb);
        t.group_sync();
        if (t.live())
            for (int j = lo; j < sycl::min(lo + ring.nb, a.n); ++j) step(w, j);
        t.group_sync();
        copy_cells<false, kChunk<D>>(t.items, w.cells, block(lo), ring.nb * a.h, ring.split, a.stride, [&](int e) {
            const int j = lo + e / a.h, i = e % a.h;
            const bool in = a.inside(j, i);
            return std::pair<D*, bool>(in ? a.at(0, j, i) : a.p, in);
        });
    }
}
template <typename D, typename F>
BATCHLAS_DEVICE_INLINE void slide(const Team<kTileLanes>& t, const Band<D>& a, const Ring&, D*, F&& step) {
    if (!t.live()) return;
    const InPlace<D> w{a, t.item()};
    for (int j = t.rank(); j < a.n; j += kTileLanes)
        for (int i = 0; i < a.fill; ++i)
            if (a.inside(j, i)) w.at(j, i) = D{};
    t.sync();
    for (int j = 0; j < a.n; ++j) step(w, j);
}

/// One triangular sweep of a solve: columns up or down, each touching entries [i0, i1) of its band
/// column and right-hand-side rows j - behind to j + ahead.
struct Sweep {
    bool down;
    int i0, i1, behind, ahead;
    int height() const { return std::max(i1 - i0, 1); }
    int columns() const {
        const int nb = std::max(1, kTileLanes / height());
        return nb * std::max(1, (behind + ahead + nb - 1) / nb);
    }
    int rows() const { return columns() + behind + ahead; }
    int split_a, split_b, nc;
    Sweep(bool down, int i0, int i1, int behind, int ahead)
        : down(down), i0(i0), i1(i1), behind(behind), ahead(ahead), split_a(copy_split(columns() * height())),
          split_b(copy_split(rows())), nc(columns()) {}
};

/// Local memory of one sweep in Team<1>.
template <typename D>
struct SweepMemory {
    D *a, *b;
    std::int64_t* piv;
};

/// step(j, A, x, pivot): A(i) band entry i of column j, x(r) right-hand-side row r, pivot() the row
/// interchanged with j, for every column in order and every right-hand side.
template <typename D, typename F>
BATCHLAS_DEVICE_INLINE void sweep(const Team<1>& t, const Sweep& s, const Band<D>& a, const Operand<D>& b, int nrhs,
                                  const std::int64_t* piv, const SweepMemory<D>& slm, F&& step) {
    const int n = a.n, h = s.i1 - s.i0, nc = s.nc, last = (n - 1) / nc * nc;
    const Cells<D> wa{slm.a, t.lane()}, wb{slm.b, t.lane()};
    const Cells<std::int64_t> wp{slm.piv, t.lane()};
    for (int k = 0; k <= last; k += nc) {
        const int lo = s.down ? k : last - k, hi = sycl::min(lo + nc, n);
        const int r0 = sycl::max(lo - s.behind, 0), r1 = sycl::min(hi + s.ahead, n);
        copy_cells<true, kCopyRun>(t.items, wa, 0, nc * h, s.split_a, a.stride, [&](int e) {
            const int j = lo + e / h, i = s.i0 + e % h;
            const bool in = a.inside(j, i);
            return std::pair<D*, bool>(in ? a.at(0, j, i) : a.p, in);
        });
        if (piv)
            copy_cells<true, 8>(t.items, wp, 0, hi - lo, 8, n, [&](int e) {
                return std::pair<std::int64_t*, bool>(const_cast<std::int64_t*>(piv) + lo + e, true);
            });
        for (int c = 0; c < nrhs; ++c) {
            const auto row = [&](int e) { return std::pair<D*, bool>(&b(r0 + e, 0, c), true); };
            copy_cells<true, kCopyRun>(t.items, wb, 0, r1 - r0, s.split_b, b.stride, row);
            t.group_sync();
            if (t.live()) {
                for (int q = 0; q < hi - lo; ++q) {
                    const int j = s.down ? lo + q : hi - 1 - q;
                    step(j, [&](int i) -> D { return wa[(j - lo) * h + i - s.i0]; }, [&](int r) -> D& { return wb[r - r0]; },
                         [&] { return static_cast<int>(wp[j - lo]) - 1; });
                }
            }
            t.group_sync();
            copy_cells<false, kChunk<D>>(t.items, wb, 0, r1 - r0, s.split_b, b.stride, row);
            t.group_sync();
        }
    }
}
template <typename D, typename F>
BATCHLAS_DEVICE_INLINE void sweep(const Team<kTileLanes>& t, const Sweep& s, const Band<D>& a, const Operand<D>& b,
                                  int nrhs, const std::int64_t* piv, const SweepMemory<D>&, F&& step) {
    if (!t.live()) return;
    const std::ptrdiff_t item = t.item();
    for (int c = 0; c < nrhs; ++c)
        for (int k = 0; k < a.n; ++k) {
            const int j = s.down ? k : a.n - 1 - k;
            step(j, [&](int i) -> D { return *a.at(item, j, i); }, [&](int r) -> D& { return b(r, item, c); },
                 [&] { return static_cast<int>(piv[item * a.n + j]) - 1; });
        }
}

/// kernel(Team, slm, pivot slm) over the batch: Team<1> if `narrow`, with `cells` and `pivots` cells
/// of local memory per item.
template <typename Narrow, typename Wide, typename D, typename F>
Event launch(Queue& q, bool narrow, int cells, int pivots, int batch, const std::uint8_t* mask,
             const F& kernel) {
    const bool masked = mask != nullptr;
    q->submit([&](sycl::handler& h) {
        if (narrow) {
            sycl::local_accessor<D, 1> slm(sycl::range<1>(static_cast<std::size_t>(cells) * kTileLanes), h);
            const std::size_t slots = static_cast<std::size_t>(std::max(pivots, 1)) * kTileLanes;
            sycl::local_accessor<std::int64_t, 1> piv(sycl::range<1>(slots), h);
            batchlas::impl::parallel_for<Narrow>(
                h, launch_range(batch), [=](sycl::nd_item<1> it) __attribute__((always_inline)) {
                    kernel(Team<1>(it, batch, mask, masked), &slm[0], &piv[0]);
                });
        } else {
            const sycl::nd_range<1> range{sycl::range<1>(static_cast<std::size_t>(batch) * kTileLanes),
                                          sycl::range<1>(kTileLanes)};
            batchlas::impl::parallel_for<Wide>(h, range, [=](sycl::nd_item<1> it) __attribute__((always_inline)) {
                kernel(Team<kTileLanes>(it, batch, mask, masked), static_cast<D*>(nullptr),
                       static_cast<std::int64_t*>(nullptr));
            });
        }
    });
    return q.get_event();
}

}  // namespace batchlas::band_window
