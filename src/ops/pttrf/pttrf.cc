// SPDX-License-Identifier: MIT
// pttrf and pttrs: L D L^H of batched Hermitian positive definite tridiagonals and the solve with it,
// LAPACK ?pttrf and ?pttrs. One kernel each for every backend and shape, on the tile gtsv streams
// through; no kernel selection and no workspace. evidence: docs/algorithms/gtsv.md

#include <batchlas/blas/functions/pttrf.hh>
#include <batchlas/blas/options.hh>

#include <src/kernels/common/batch_tile.hh>
#include <src/kernels/common/info_span.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <string>

namespace batchlas {
namespace ops::pttrf {

using namespace batch_tile;
using namespace sycl_device;

template <typename Scalar>
struct PttrfKernel;
template <typename Scalar>
struct PttrsKernel;

inline float abs2(float x) { return x * x; }
inline double abs2(double x) { return x * x; }
template <typename Real>
Real abs2(Cx<Real> x) { return sycl::fma(x.re, x.re, x.im * x.im); }

template <typename Scalar>
void validate(const char* op, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e) {
    detail::require_same_batch(op, "d", d, "e", e);
    if (e.size() < d.size() - 1)
        throw batchlas::invalid_argument(std::string(op) + ": e needs n - 1 = " + std::to_string(d.size() - 1) +
                                         " entries, got " + std::to_string(e.size()));
}

template <typename Scalar>
Event factor(Queue& q, const VectorView<float_t<Scalar>>& dv, const VectorView<Scalar>& ev, Span<std::int32_t> info_span,
             Span<const std::uint8_t> mask_span) {
    using D = Dev<Scalar>;
    using Real = float_t<Scalar>;
    const int n = dv.size(), batch = dv.batch_size();
    const auto d = operand(dv);
    const auto e = operand(ev);
    const int rows = tile_rows(q, sizeof(Real) + sizeof(D));
    std::int32_t* const info_out = info_span.data();
    const bool want_info = !info_span.empty();
    const std::uint8_t* mask = detail::mask_ptr(mask_span);
    const bool masked = mask != nullptr;
    q->submit([&](sycl::handler& h) {
        const sycl::range<1> cells(static_cast<std::size_t>(rows) * kTileLanes);
        sycl::local_accessor<Real, 1> ds(cells, h);
        sycl::local_accessor<D, 1> es(cells, h);
        batchlas::impl::parallel_for<PttrfKernel<Scalar>>(h, launch_range(batch), [=](sycl::nd_item<1> it) {
            const Lanes g{it, batch, mask, masked};
            const Tile<Real> td{&ds[0]};
            const Tile<D> te{&es[0]};
            const int m = g.lane();
            const bool live = g.live(m);
            Real dc = live ? d(0, g.item(m)) : Real(1);
            int info = 0;
            for (int lo = 0; lo < n - 1; lo += rows) {
                const int cnt = sycl::min(rows, n - 1 - lo);
                load(g, td, d, lo + 1, cnt);
                load(g, te, e, lo, cnt);
                g.sync();
                if (live) {
                    for (int r = 0; r < cnt; ++r) {
                        if (info == 0 && !(dc > Real(0))) info = lo + r + 1;  // a NaN pivot too
                        const D a = te(r, m);
                        const Real next = td(r, m) - abs2(a) / dc;
                        te(r, m) = dev_div_real(a, dc);
                        td(r, m) = dc;
                        dc = next;
                    }
                }
                g.sync();
                store(g, td, d, lo, cnt);
                store(g, te, e, lo, cnt);
                g.sync();
            }
            if (live) {
                d(n - 1, g.item(m)) = dc;
                if (info == 0 && !(dc > Real(0))) info = n;
                if (want_info) info_out[g.item(m)] = info;
            }
        });
    });
    return q.get_event();
}

template <typename Scalar>
Event solve(Queue& q, const VectorView<float_t<Scalar>>& dv, const VectorView<Scalar>& ev, const Operand<Dev<Scalar>>& b,
            int nrhs, Uplo uplo, Span<const std::uint8_t> mask_span) {
    using D = Dev<Scalar>;
    using Real = float_t<Scalar>;
    const int n = dv.size(), batch = dv.batch_size();
    const auto d = operand(dv);
    const auto e = operand(ev);
    const int rows = tile_rows(q, sizeof(Real) + 2 * sizeof(D));
    const bool upper = uplo == Uplo::Upper;
    const std::uint8_t* mask = detail::mask_ptr(mask_span);
    const bool masked = mask != nullptr;
    q->submit([&](sycl::handler& h) {
        const std::size_t cells = static_cast<std::size_t>(rows + 1) * kTileLanes;
        sycl::local_accessor<Real, 1> ds(sycl::range<1>(cells), h);
        sycl::local_accessor<D, 1> xs(sycl::range<1>(2 * cells), h);
        batchlas::impl::parallel_for<PttrsKernel<Scalar>>(h, launch_range(batch), [=](sycl::nd_item<1> it) {
            const Lanes g{it, batch, mask, masked};
            const Tile<Real> td{&ds[0]};
            const Tile<D> te{&xs[0]}, tb{&xs[cells]};
            const int m = g.lane();
            const bool live = g.live(m);
            // L's subdiagonal is e (Lower) or conj(e) (Upper: e is the superdiagonal).
            for (int lo = 0; lo < n - 1; lo += rows) {
                const int cnt = sycl::min(rows, n - 1 - lo);
                load(g, te, e, lo, cnt);
                for (int c = 0; c < nrhs; ++c) {
                    load(g, tb, b, lo, cnt + 1, c);
                    g.sync();
                    if (live) {
                        D x = tb(0, m);
                        for (int r = 0; r < cnt; ++r) {
                            const D l = upper ? dev_conj(te(r, m)) : te(r, m);
                            D y = tb(r + 1, m);
                            fma_acc(y, dev_sub(D{}, l), x);
                            tb(r + 1, m) = y;
                            x = y;
                        }
                    }
                    g.sync();
                    store(g, tb, b, lo, cnt + 1, c);
                    g.sync();
                }
            }
            for (int hi = n; hi > 0; hi -= rows) {
                const int lo = sycl::max(hi - rows, 0), cnt = hi - lo, below = hi < n ? 1 : 0;
                load(g, td, d, lo, cnt);
                load(g, te, e, lo, cnt - 1 + below);
                for (int c = 0; c < nrhs; ++c) {
                    load(g, tb, b, lo, cnt + below, c);
                    g.sync();
                    if (live) {
                        D x1 = below ? tb(cnt, m) : D{};
                        for (int r = cnt - 1; r >= 0; --r) {
                            D x = dev_div_real(tb(r, m), td(r, m));
                            if (lo + r < n - 1) {
                                const D lh = upper ? te(r, m) : dev_conj(te(r, m));
                                fma_acc(x, dev_sub(D{}, lh), x1);
                            }
                            tb(r, m) = x;
                            x1 = x;
                        }
                    }
                    g.sync();
                    store(g, tb, b, lo, cnt, c);
                    g.sync();
                }
            }
        });
    });
    return q.get_event();
}

template <typename Scalar, typename Rhs>
Event run_solve(Queue& q, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e, const Rhs& b, int rows,
                int nrhs, Uplo uplo) {
    validate<Scalar>("pttrs", d, e);
    detail::require_same_batch("pttrs", "d", d, "B", b);
    if (rows != d.size())
        throw batchlas::invalid_argument("pttrs: B has " + std::to_string(rows) + " rows, d has " +
                                         std::to_string(d.size()));
    if (uplo != Uplo::Lower && uplo != Uplo::Upper) throw batchlas::invalid_argument("pttrs: invalid uplo");
    const auto mask = detail::call_mask("pttrs", d, e, b);
    detail::require_device_fp64<Scalar>(q, "pttrs");
    if (d.batch_size() == 0 || d.size() == 0 || nrhs == 0) return q.create_event_after_external_work();
    return solve<Scalar>(q, d, e, operand(b), nrhs, uplo, mask);
}

}  // namespace ops::pttrf

template <Backend Back, typename Scalar>
Event pttrf(Queue& ctx, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e, Span<int32_t> info) {
    ops::pttrf::validate<Scalar>("pttrf", d, e);
    detail::require_info_span("pttrf", info.size(), static_cast<std::size_t>(d.batch_size()));
    const auto mask = detail::call_mask("pttrf", d, e);
    detail::require_device_fp64<Scalar>(ctx, "pttrf");
    if (d.batch_size() == 0) return ctx.create_event_after_external_work();
    if (d.size() == 0) {
        detail::info_clear(ctx, info, d.batch_size(), mask);
        return ctx.create_event_after_external_work();
    }
    return ops::pttrf::factor<Scalar>(ctx, d, e, info, mask);
}

template <Backend Back, typename Scalar>
Event pttrs(Queue& ctx, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e,
            const MatrixView<Scalar, MatrixFormat::Dense>& B, Uplo uplo) {
    if (B.is_heterogeneous()) throw batchlas::invalid_argument("pttrs: heterogeneous batches are not supported");
    return ops::pttrf::run_solve<Scalar>(ctx, d, e, B, B.rows(), B.cols(), uplo);
}

template <Backend Back, typename Scalar>
Event pttrs(Queue& ctx, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e, const VectorView<Scalar>& b,
            Uplo uplo) {
    return ops::pttrf::run_solve<Scalar>(ctx, d, e, b, b.size(), 1, uplo);
}

#define PTTRF_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, pttrf) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, pttrs) \
    BATCHLAS_INSTANTIATE(sig::pttrs_vector<BATCHLAS_UNPAREN fp>, pttrs, B_, BATCHLAS_UNPAREN fp)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(PTTRF_INSTANTIATE)
#undef PTTRF_INSTANTIATE

}  // namespace batchlas
