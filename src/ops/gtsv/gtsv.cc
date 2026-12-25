// SPDX-License-Identifier: MIT
// gtsv: Gaussian elimination with partial pivoting on batched tridiagonal systems, LAPACK ?gtsv, in
// one kernel for every backend and shape (src/kernels/common/batch_tile.hh). No kernel selection and
// no workspace. evidence: docs/algorithms/gtsv.md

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
struct GtsvKernel;

template <typename D>
struct System {
    Operand<D> dl, d, du, b;
    int n, nrhs, rows;  // rows: the tile's elimination steps per pass
    std::int32_t* info;
    bool want_info;
};

inline float cabs1(float x) { return sycl::fabs(x); }
inline double cabs1(double x) { return sycl::fabs(x); }
template <typename Real>
Real cabs1(Cx<Real> x) { return sycl::fabs(x.re) + sycl::fabs(x.im); }

template <typename D>
D neg(D x) { return dev_sub(D{}, x); }

// P A = L U and b := L^-1 P b. U's diagonals replace d, du and dl; the multipliers live only in the
// tile, so every right-hand side passes through while its rows are there.
template <typename D>
void eliminate(const Lanes& g, const System<D>& s, const Tile<D>& tl, const Tile<D>& td, const Tile<D>& tu,
               const Tile<D>& tb) {
    const int m = g.lane(), n = s.n;
    const bool live = g.live(m);
    const std::ptrdiff_t item = g.item(m);
    D dc{}, uc{};  // the pivot row's diagonal and superdiagonal so far
    int info = 0;
    if (live) {
        dc = s.d(0, item);
        if (n > 1) uc = s.du(0, item);
    }
    for (int lo = 0; lo < n - 1; lo += s.rows) {
        const int cnt = sycl::min(s.rows, n - 1 - lo);
        const int ucnt = sycl::min(cnt, n - 2 - lo);
        load(g, tl, s.dl, lo, cnt);
        load(g, td, s.d, lo + 1, cnt);
        load(g, tu, s.du, lo + 1, ucnt);
        g.sync();
        std::uint32_t swapped = 0;
        if (live) {
            for (int r = 0; r < cnt; ++r) {
                const D a = tl(r, m), dn = td(r, m), un = r < ucnt ? tu(r, m) : D{};
                const bool swap = cabs1(dc) < cabs1(a);
                const D piv = swap ? a : dc;
                const D sup = swap ? dn : uc;
                const D sup2 = swap ? un : D{};
                if (info == 0 && dev_is_zero(piv)) info = lo + r + 1;
                const D fact = dev_div(swap ? dc : a, piv);
                dc = swap ? uc : dn;
                fma_acc(dc, neg(fact), sup);
                uc = swap ? neg(dev_mul(fact, un)) : un;
                tl(r, m) = fact;
                td(r, m) = piv;
                tu(r, m) = sup;
                tb(r, m) = sup2;
                swapped |= static_cast<std::uint32_t>(swap) << r;
            }
        }
        g.sync();
        store(g, td, s.d, lo, cnt);
        store(g, tu, s.du, lo, cnt);
        store(g, tb, s.dl, lo, cnt);
        for (int c = 0; c < s.nrhs; ++c) {
            g.sync();
            load(g, tb, s.b, lo, cnt + 1, c);
            g.sync();
            if (live) {
                D x = tb(0, m);
                for (int r = 0; r < cnt; ++r) {
                    const D y = tb(r + 1, m);
                    const bool swap = (swapped >> r) & 1u;
                    const D top = swap ? y : x;
                    x = swap ? x : y;
                    fma_acc(x, neg(tl(r, m)), top);
                    tb(r, m) = top;
                }
                tb(cnt, m) = x;
            }
            g.sync();
            store(g, tb, s.b, lo, cnt + 1, c);
        }
        g.sync();
    }
    if (live) {
        s.d(n - 1, item) = dc;
        if (info == 0 && dev_is_zero(dc)) info = n;
        if (s.want_info) s.info[item] = info;
    }
    g.sync();
}

// b := U^-1 b, from the last rows up; the two rows below a pass are the ones it needs.
template <typename D>
void back_substitute(const Lanes& g, const System<D>& s, const Tile<D>& tl, const Tile<D>& td, const Tile<D>& tu,
                     const Tile<D>& tb) {
    const int m = g.lane(), n = s.n;
    const bool live = g.live(m);
    for (int hi = n; hi > 0; hi -= s.rows) {
        const int lo = sycl::max(hi - s.rows, 0), cnt = hi - lo;
        load(g, td, s.d, lo, cnt);
        load(g, tu, s.du, lo, sycl::min(cnt, n - 1 - lo));
        load(g, tl, s.dl, lo, sycl::min(cnt, n - 2 - lo));
        for (int c = 0; c < s.nrhs; ++c) {
            const int below = sycl::min(n - hi, 2);
            load(g, tb, s.b, lo, cnt + below, c);
            g.sync();
            if (live) {
                D x1 = below > 0 ? tb(cnt, m) : D{}, x2 = below > 1 ? tb(cnt + 1, m) : D{};
                for (int r = cnt - 1; r >= 0; --r) {
                    D x = tb(r, m);
                    if (lo + r < n - 1) fma_acc(x, neg(tu(r, m)), x1);
                    if (lo + r < n - 2) fma_acc(x, neg(tl(r, m)), x2);
                    x = dev_div(x, td(r, m));
                    tb(r, m) = x;
                    x2 = x1;
                    x1 = x;
                }
            }
            g.sync();
            store(g, tb, s.b, lo, cnt, c);
            g.sync();
        }
    }
}

template <typename Scalar>
Event launch(Queue& q, System<Dev<Scalar>> s, int batch, Span<const std::uint8_t> mask_span) {
    using D = Dev<Scalar>;
    s.rows = tile_rows(q, 4 * sizeof(D));
    const std::uint8_t* mask = detail::mask_ptr(mask_span);
    const bool masked = mask != nullptr;
    const std::size_t cells = static_cast<std::size_t>(s.rows + 2) * kTileLanes;
    q->submit([&](sycl::handler& h) {
        sycl::local_accessor<D, 1> slm(sycl::range<1>(4 * cells), h);
        batchlas::impl::parallel_for<GtsvKernel<Scalar>>(h, launch_range(batch), [=](sycl::nd_item<1> it) {
            const Lanes g{it, batch, mask, masked};
            D* const p = &slm[0];
            const Tile<D> tl{p}, td{p + cells}, tu{p + 2 * cells}, tb{p + 3 * cells};
            eliminate(g, s, tl, td, tu, tb);
            if (s.nrhs > 0) back_substitute(g, s, tl, td, tu, tb);
        });
    });
    return q.get_event();
}

template <typename Scalar, typename Rhs>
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
    return launch<Scalar>(q, {operand(dl), operand(d), operand(du), operand(b), n, nrhs, 0, info.data(), !info.empty()},
                          batch, mask);
}

}  // namespace ops::gtsv

template <Backend Back, typename Scalar>
Event gtsv(Queue& ctx, const VectorView<Scalar>& dl, const VectorView<Scalar>& d, const VectorView<Scalar>& du,
           const MatrixView<Scalar, MatrixFormat::Dense>& B, Span<int32_t> info) {
    if (B.is_heterogeneous()) throw batchlas::invalid_argument("gtsv: heterogeneous batches are not supported");
    return ops::gtsv::run<Scalar>(ctx, dl, d, du, B, B.rows(), B.cols(), info);
}

template <Backend Back, typename Scalar>
Event gtsv(Queue& ctx, const VectorView<Scalar>& dl, const VectorView<Scalar>& d, const VectorView<Scalar>& du,
           const VectorView<Scalar>& b, Span<int32_t> info) {
    return ops::gtsv::run<Scalar>(ctx, dl, d, du, b, b.size(), 1, info);
}

#define GTSV_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, gtsv) \
    BATCHLAS_INSTANTIATE(sig::gtsv_vector<BATCHLAS_UNPAREN fp>, gtsv, B_, BATCHLAS_UNPAREN fp)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(GTSV_INSTANTIATE)
#undef GTSV_INSTANTIATE

}  // namespace batchlas
