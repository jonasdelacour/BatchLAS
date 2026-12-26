// SPDX-License-Identifier: MIT
// gtsv: Gaussian elimination with partial pivoting on batched tridiagonal systems, LAPACK ?gtsv, in
// one recurrence for every backend and shape (src/kernels/common/batch_tile.hh). No tuned table and no
// workspace. evidence: docs/algorithms/gtsv.md

#include <batchlas/blas/functions/gtsv.hh>
#include <batchlas/blas/options.hh>

#include <src/kernels/common/batch_tile.hh>
#include <src/kernels/common/info_span.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <string>

namespace batchlas {
namespace ops::gtsv {

using namespace batch_tile;
using namespace sycl_device;

template <typename Scalar>
struct GtsvPacked;
template <typename Scalar, bool Long>
struct GtsvInterleaved;

template <typename D>
struct System {
    Operand<D> dl, d, du, b;
    int n, nrhs;
    std::int32_t* info;
    bool want_info;
};

inline float cabs1(float x) { return sycl::fabs(x); }
inline double cabs1(double x) { return sycl::fabs(x); }
template <typename Real>
Real cabs1(Cx<Real> x) { return sycl::fabs(x.re) + sycl::fabs(x.im); }

template <typename D>
D neg(D x) { return dev_sub(D{}, x); }

template <typename W>
struct Windows {
    W l, d, u, b, f;  // f: the multipliers, kept only for right-hand sides after the first
};

/// The last row after elimination: U's last diagonal entry and the first right-hand side's entry.
template <typename D>
struct Last {
    D d{}, x{};
};

// P A = L U and b := L^-1 P b. U's diagonals replace d, du and dl. The first right-hand side is
// eliminated with the matrix; the others follow through the window while its multipliers are there.
// A lone right-hand side's last window is not stored: back_substitute starts from it.
template <typename Io, typename D, typename W>
BATCHLAS_DEVICE_INLINE Last<D> eliminate(const Io& io, const System<D>& s, const Windows<W>& w, std::ptrdiff_t item,
                                         bool live) {
    const int n = s.n, nrhs = Io::max_rhs == 1 ? 1 : s.nrhs;
    const bool rhs = nrhs > 0, more = nrhs > 1;
    D dc{}, uc{}, x{};  // the pivot row so far: diagonal, superdiagonal, right-hand side
    int info = 0;
    if (live) {
        dc = s.d(0, item);
        if (n > 1) uc = s.du(0, item);
        if (rhs) x = s.b(0, item);
    }
    for (int lo = 0; lo < n - 1; lo += io.rows) {
        const int cnt = sycl::min(int(io.rows), n - 1 - lo), ucnt = sycl::min(cnt, n - 2 - lo), bcnt = rhs ? cnt : 0;
        io.load(Copy{w.l, s.dl, lo, cnt}, Copy{w.d, s.d, lo + 1, cnt}, Copy{w.u, s.du, lo + 1, ucnt},
                Copy{w.b, s.b, lo + 1, bcnt});
        io.sync();
        std::uint32_t swapped = 0;
        if (live) {
            io.down(cnt, [&](int r) __attribute__((always_inline)) {
                const D a = w.l[r], dn = w.d[r], un = r < ucnt ? w.u[r] : D{}, y = rhs ? w.b[r] : D{};
                const bool swap = cabs1(dc) < cabs1(a);
                const D piv = swap ? a : dc, sup = swap ? dn : uc, top = swap ? y : x;
                if (info == 0 && dev_is_zero(piv)) info = lo + r + 1;
                const D fact = dev_div(swap ? dc : a, piv), nf = neg(fact);
                dc = swap ? uc : dn;
                fma_acc(dc, nf, sup);
                x = swap ? x : y;
                fma_acc(x, nf, top);
                uc = swap ? dev_mul(nf, un) : un;
                w.l[r] = swap ? un : D{};
                w.d[r] = piv;
                w.u[r] = sup;
                if (rhs) w.b[r] = top;
                if (more) w.f[r] = nf;
                swapped |= static_cast<std::uint32_t>(swap) << r;
            });
        }
        io.sync();
        io.store(Copy{w.l, s.dl, lo, cnt}, Copy{w.d, s.d, lo, cnt}, Copy{w.u, s.du, lo, cnt},
                 Copy{w.b, s.b, lo, Io::keeps_window && !more && lo + cnt == n - 1 ? 0 : bcnt});
        for (int c = 1; c < nrhs; ++c) {
            D z = live ? s.b(lo, item, c) : D{};
            io.load(Copy{w.b, s.b, lo + 1, cnt, c});
            io.sync();
            if (live) {
                io.down(cnt, [&](int r) __attribute__((always_inline)) {
                    const D y = w.b[r];
                    const bool swap = (swapped >> r) & 1u;
                    const D top = swap ? y : z;
                    z = swap ? z : y;
                    fma_acc(z, w.f[r], top);
                    w.b[r] = top;
                });
            }
            io.sync();
            io.store(Copy{w.b, s.b, lo, cnt, c});
            if (live) s.b(lo + cnt, item, c) = z;
        }
    }
    if (live) {
        s.d(n - 1, item) = dc;
        if (info == 0 && dev_is_zero(dc)) info = n;
        if (s.want_info) s.info[item] = info;
    }
    return {dc, x};
}

// b := U^-1 b, from the last row up, over the same windows as the elimination: the first one still
// holds its rows of U if the policy keeps windows. x1 and x2 are the solution's two entries below the row.
template <typename Io, typename D, typename W>
BATCHLAS_DEVICE_INLINE void back_substitute(const Io& io, const System<D>& s, const Windows<W>& w, std::ptrdiff_t item,
                                            bool live, const Last<D>& last) {
    const int n = s.n, nrhs = Io::max_rhs == 1 ? 1 : s.nrhs;
    const auto solve = [&](int cnt, D& x1, D& x2) __attribute__((always_inline)) {
        io.sync();
        if (live) {
            io.up(cnt, [&](int r) __attribute__((always_inline)) {
                D x = w.b[r];
                fma_acc(x, neg(w.u[r]), x1);
                fma_acc(x, neg(w.l[r]), x2);  // l is 0 in row n - 2
                x = dev_div(x, w.d[r]);
                w.b[r] = x;
                x2 = x1;
                x1 = x;
            });
        }
        io.sync();
    };
    D x1 = dev_div(last.x, last.d), x2{};
    if (live) {
        s.b(n - 1, item) = x1;
        for (int c = 1; c < nrhs; ++c) s.b(n - 1, item, c) = dev_div(s.b(n - 1, item, c), last.d);
    }
    const int top = n > 1 ? (n - 2) / io.rows * io.rows : -1;
    for (int lo = top; lo >= 0; lo -= io.rows) {
        const int hi = sycl::min(lo + int(io.rows), n - 1), cnt = hi - lo;
        const int fresh = Io::keeps_window && lo == top ? 0 : cnt;
        io.load(Copy{w.l, s.dl, lo, fresh}, Copy{w.d, s.d, lo, fresh}, Copy{w.u, s.du, lo, fresh},
                Copy{w.b, s.b, lo, nrhs > 1 ? cnt : fresh});
        solve(cnt, x1, x2);
        io.store(Copy{w.b, s.b, lo, cnt});
        for (int c = 1; c < nrhs; ++c) {
            D z1 = live ? s.b(hi, item, c) : D{}, z2 = live && hi + 1 < n ? s.b(hi + 1, item, c) : D{};
            io.load(Copy{w.b, s.b, lo, cnt, c});
            solve(cnt, z1, z2);
            io.store(Copy{w.b, s.b, lo, cnt, c});
        }
    }
}

// Interleaved throughout, one right-hand side: every lane reads its own item, no local memory.
template <typename Scalar, bool Long>
void launch_interleaved(Queue& q, const System<Dev<Scalar>>& s, int batch, const std::uint8_t* mask) {
    using D = Dev<Scalar>;
    const bool masked = mask != nullptr;
    q->submit([&](sycl::handler& h) {
        batchlas::impl::parallel_for<GtsvInterleaved<Scalar, Long>>(h, launch_range(batch), [=](sycl::nd_item<1> it) __attribute__((always_inline)) {
            const Items items(it, batch, mask, masked);
            const int m = static_cast<int>(it.get_local_id(0));
            if (!items.live(m)) return;
            const Registers<kWindowRows<D, Long>, Long> io{items.first + m};
            D l[io.rows]{}, d[io.rows]{}, u[io.rows]{}, b[io.rows]{};
            const Windows<D*> w{l, d, u, b, nullptr};
            const auto last = eliminate(io, s, w, io.item, true);
            back_substitute(io, s, w, io.item, true, last);
        });
    });
}

template <typename Scalar>
void launch_packed(Queue& q, const System<Dev<Scalar>>& s, int batch, const std::uint8_t* mask) {
    using D = Dev<Scalar>;
    const bool masked = mask != nullptr;
    const std::size_t windows = s.nrhs > 1 ? 5 : 4;
    const int rows = tile_rows(q, s.n, windows * sizeof(D));
    const std::size_t cells = static_cast<std::size_t>(rows) * kTileLanes;
    q->submit([&](sycl::handler& h) {
        sycl::local_accessor<D, 1> slm(sycl::range<1>(windows * cells), h);
        batchlas::impl::parallel_for<GtsvPacked<Scalar>>(h, launch_range(batch), [=](sycl::nd_item<1> it) __attribute__((always_inline)) {
            const TileGroup<kChunk<D>> io{it, Items(it, batch, mask, masked), rows};
            const auto tile = [&](std::size_t i) { return io.tile(&slm[0] + i * cells); };
            const Windows<Tile<D>> w{tile(0), tile(1), tile(2), tile(3), tile(windows - 1)};
            const std::ptrdiff_t item = io.items.first + io.lane();
            const bool live = io.items.live(io.lane());
            const auto last = eliminate(io, s, w, item, live);
            if (s.nrhs > 0) back_substitute(io, s, w, item, live, last);
        });
    });
}

template <Backend Back, typename Scalar, typename Rhs>
Event run(Queue& q, const VectorView<Scalar>& dl, const VectorView<Scalar>& d, const VectorView<Scalar>& du,
          const Rhs& b, int rows, int nrhs, Span<std::int32_t> info) {
    const int n = d.size(), batch = d.batch_size();
    detail::require_same_batch("gtsv", "d", d, "dl", dl);
    detail::require_same_batch("gtsv", "d", d, "du", du);
    detail::require_same_batch("gtsv", "d", d, "B", b);
    if (dl.size() < n - 1 || du.size() < n - 1)
        throw batchlas::invalid_argument("gtsv: dl and du need n - 1 = " + std::to_string(n - 1) + " entries, got " +
                                         std::to_string(dl.size()) + " and " + std::to_string(du.size()));
    if (rows != n)
        throw batchlas::invalid_argument("gtsv: B has " + std::to_string(rows) + " rows, d has " + std::to_string(n));
    detail::require_info_span("gtsv", info.size(), static_cast<std::size_t>(batch));
    const auto mask = detail::call_mask("gtsv", dl, d, du, b);
    detail::require_device_fp64<Scalar>(q, "gtsv");
    if (batch == 0) return q.create_event_after_external_work();
    if (n == 0) {
        detail::info_clear(q, info, batch, mask);
        return q.create_event_after_external_work();
    }
    const System<Dev<Scalar>> s{operand(dl), operand(d), operand(du), operand(b), n, nrhs, info.data(), !info.empty()};
    if (nrhs == 1 && s.dl.inc != 1 && s.d.inc != 1 && s.du.inc != 1 && s.b.inc != 1)
        launch_interleaved<Scalar, kLongWindow<Back>>(q, s, batch, detail::mask_ptr(mask));
    else
        launch_packed<Scalar>(q, s, batch, detail::mask_ptr(mask));
    return q.get_event();
}

}  // namespace ops::gtsv

template <Backend Back, typename Scalar>
Event gtsv(Queue& ctx, const VectorView<Scalar>& dl, const VectorView<Scalar>& d, const VectorView<Scalar>& du,
           const MatrixView<Scalar, MatrixFormat::Dense>& B, Span<int32_t> info) {
    if (B.is_heterogeneous()) throw batchlas::invalid_argument("gtsv: heterogeneous batches are not supported");
    return ops::gtsv::run<Back, Scalar>(ctx, dl, d, du, B, B.rows(), B.cols(), info);
}

template <Backend Back, typename Scalar>
Event gtsv(Queue& ctx, const VectorView<Scalar>& dl, const VectorView<Scalar>& d, const VectorView<Scalar>& du,
           const VectorView<Scalar>& b, Span<int32_t> info) {
    return ops::gtsv::run<Back, Scalar>(ctx, dl, d, du, b, b.size(), 1, info);
}

#define GTSV_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, gtsv) \
    BATCHLAS_INSTANTIATE(sig::gtsv_vector<BATCHLAS_UNPAREN fp>, gtsv, B_, BATCHLAS_UNPAREN fp)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(GTSV_INSTANTIATE)
#undef GTSV_INSTANTIATE

}  // namespace batchlas
