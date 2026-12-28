// SPDX-License-Identifier: MIT
// pttrf and pttrs: L D L^H of batched Hermitian positive definite tridiagonals and the solve with it,
// LAPACK ?pttrf and ?pttrs, one recurrence each on the windows gtsv uses (batch_tile.hh). No second
// kernel and no workspace. evidence: docs/algorithms/gtsv.md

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
struct PttrfPacked;
template <typename Scalar, bool Long>
struct PttrfInterleaved;
template <typename Scalar>
struct PttrsPacked;
template <typename Scalar, bool Long>
struct PttrsInterleaved;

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

template <typename Real, typename D>
struct System {
    Operand<Real> d;
    Operand<D> e, b;
    int n, nrhs;
    bool upper;
    std::int32_t* info;
    bool want_info;
};

template <typename Io, typename Real, typename D, typename Wd, typename We>
BATCHLAS_DEVICE_INLINE void factor(const Io& io, const System<Real, D>& s, const Wd& wd, const We& we, std::ptrdiff_t item, bool live) {
    const int n = s.n;
    Real dc = live ? s.d(0, item) : Real(1);
    int info = 0;
    for (int lo = 0; lo < n - 1; lo += io.rows) {
        const int cnt = sycl::min(int(io.rows), n - 1 - lo);
        io.load(Copy{wd, s.d, lo + 1, cnt}, Copy{we, s.e, lo, cnt});
        io.sync();
        if (live) {
            io.down(cnt, [&](int r) __attribute__((always_inline)) {
                if (info == 0 && !(dc > Real(0))) info = lo + r + 1;  // a NaN pivot too
                const D a = we[r];
                const Real next = wd[r] - abs2(a) / dc;
                we[r] = dev_div_real(a, dc);
                wd[r] = dc;
                dc = next;
            });
        }
        io.sync();
        io.store(Copy{wd, s.d, lo, cnt}, Copy{we, s.e, lo, cnt});
    }
    if (live) {
        s.d(n - 1, item) = dc;
        if (info == 0 && !(dc > Real(0))) info = n;
        if (s.want_info) s.info[item] = info;
    }
}

// L y = b down, then L^H x = D^-1 y up. L's subdiagonal is e (Lower) or conj(e) (Upper: e is the
// superdiagonal). The first right-hand side's running entry stays in a register, the others' in b.
template <typename Io, typename Real, typename D, typename Wd, typename We>
BATCHLAS_DEVICE_INLINE void solve(const Io& io, const System<Real, D>& s, const Wd& wd, const We& we, const We& wb, std::ptrdiff_t item,
           bool live) {
    const int n = s.n, nrhs = Io::max_rhs == 1 ? 1 : s.nrhs;
    const auto forward = [&](int cnt, D& x) __attribute__((always_inline)) {
        io.sync();
        if (live) {
            io.down(cnt, [&](int r) __attribute__((always_inline)) {
                const D l = s.upper ? dev_conj(we[r]) : we[r];
                D y = wb[r];
                fma_acc(y, dev_sub(D{}, l), x);
                wb[r] = x;
                x = y;
            });
        }
        io.sync();
    };
    const auto backward = [&](int cnt, D& x1) __attribute__((always_inline)) {
        io.sync();
        if (live) {
            io.up(cnt, [&](int r) __attribute__((always_inline)) {
                D x = dev_div_real(wb[r], wd[r]);
                fma_acc(x, dev_sub(D{}, s.upper ? we[r] : dev_conj(we[r])), x1);
                wb[r] = x;
                x1 = x;
            });
        }
        io.sync();
    };
    D x = live ? s.b(0, item) : D{};
    const bool more = nrhs > 1;
    for (int lo = 0; lo < n - 1; lo += io.rows) {
        const int cnt = sycl::min(int(io.rows), n - 1 - lo);
        io.load(Copy{we, s.e, lo, cnt}, Copy{wb, s.b, lo + 1, cnt});
        forward(cnt, x);
        // A lone right-hand side's last window is not stored: the way up starts from it.
        io.store(Copy{wb, s.b, lo, Io::keeps_window && !more && lo + cnt == n - 1 ? 0 : cnt});
        for (int c = 1; c < nrhs; ++c) {
            D z = live ? s.b(lo, item, c) : D{};
            io.load(Copy{wb, s.b, lo + 1, cnt, c});
            forward(cnt, z);
            io.store(Copy{wb, s.b, lo, cnt, c});
            if (live) s.b(lo + cnt, item, c) = z;
        }
    }
    if (live) {
        const Real dn = s.d(n - 1, item);
        x = dev_div_real(x, dn);
        s.b(n - 1, item) = x;
        for (int c = 1; c < nrhs; ++c) s.b(n - 1, item, c) = dev_div_real(s.b(n - 1, item, c), dn);
    }
    const int top = n > 1 ? (n - 2) / io.rows * io.rows : -1;
    for (int lo = top; lo >= 0; lo -= io.rows) {
        const int hi = sycl::min(lo + int(io.rows), n - 1), cnt = hi - lo;
        const int fresh = Io::keeps_window && lo == top ? 0 : cnt;
        io.load(Copy{wd, s.d, lo, cnt}, Copy{we, s.e, lo, fresh}, Copy{wb, s.b, lo, more ? cnt : fresh});
        backward(cnt, x);
        io.store(Copy{wb, s.b, lo, cnt});
        for (int c = 1; c < nrhs; ++c) {
            D z = live ? s.b(hi, item, c) : D{};
            io.load(Copy{wb, s.b, lo, cnt, c});
            backward(cnt, z);
            io.store(Copy{wb, s.b, lo, cnt, c});
        }
    }
}

// Named, not lambdas: one kernel per scalar type however many public overloads launch it.
template <typename Real, typename D>
struct FactorBody {
    System<Real, D> s;
    template <typename Io, typename Wd, typename We>
    BATCHLAS_DEVICE_INLINE void operator()(const Io& io, const Wd& wd, const We& we, const We&, std::ptrdiff_t item, bool live) const {
        factor(io, s, wd, we, item, live);
    }
};
template <typename Real, typename D>
struct SolveBody {
    System<Real, D> s;
    template <typename Io, typename Wd, typename We>
    BATCHLAS_DEVICE_INLINE void operator()(const Io& io, const Wd& wd, const We& we, const We& wb, std::ptrdiff_t item, bool live) const {
        solve(io, s, wd, we, wb, item, live);
    }
};

/// Runs body(io, wd, we, wb, item, live) for every item, on registers: all operands interleaved.
template <typename Kernel, bool Long, typename Real, typename D, typename F>
void launch_interleaved(Queue& q, int batch, const std::uint8_t* mask, const F& body) {
    constexpr int R = kWindowRows<D, Long>;
    const bool masked = mask != nullptr;
    q->submit([&](sycl::handler& h) {
        batchlas::impl::parallel_for<Kernel>(h, launch_range(batch), [=](sycl::nd_item<1> it) __attribute__((always_inline)) {
            const Items items(it, batch, mask, masked);
            const int m = static_cast<int>(it.get_local_id(0));
            if (!items.live(m)) return;
            const Registers<R, Long> io{items.first + m};
            Real d[R]{};
            D e[R]{}, b[R]{};
            body(io, &d[0], &e[0], &b[0], io.item, true);
        });
    });
}

/// The same through a tile. Not a template of the backend: two backends would define Kernel twice.
template <typename Kernel, typename Real, typename D, typename F>
void launch_packed(Queue& q, int batch, const std::uint8_t* mask, const F& body) {
    const bool masked = mask != nullptr;
    const int rows = tile_rows(q, body.s.n, sizeof(Real) + 2 * sizeof(D));
    const std::size_t cells = static_cast<std::size_t>(rows) * kTileLanes;
    q->submit([&](sycl::handler& h) {
        sycl::local_accessor<Real, 1> ds(sycl::range<1>(cells), h);
        sycl::local_accessor<D, 1> xs(sycl::range<1>(2 * cells), h);
        batchlas::impl::parallel_for<Kernel>(h, launch_range(batch), [=](sycl::nd_item<1> it) __attribute__((always_inline)) {
            const TileGroup<kChunk<D>> io{it, Items(it, batch, mask, masked), rows};
            body(io, io.tile(&ds[0]), io.tile(&xs[0]), io.tile(&xs[0] + cells), io.items.first + io.lane(),
                 io.items.live(io.lane()));
        });
    });
}

template <Backend Back, typename Scalar, typename Rhs>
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
    using D = Dev<Scalar>;
    using Real = float_t<Scalar>;
    const System<Real, D> s{operand(d), operand(e), operand(b), d.size(), nrhs, uplo == Uplo::Upper, nullptr, false};
    const bool interleaved = nrhs == 1 && s.d.inc != 1 && s.e.inc != 1 && s.b.inc != 1;
    const SolveBody<Real, D> body{s};
    const std::uint8_t* const live = detail::mask_ptr(mask);
    constexpr bool Long = kLongWindow<Back>;
    if (interleaved)
        launch_interleaved<PttrsInterleaved<Scalar, Long>, Long, Real, D>(q, d.batch_size(), live, body);
    else
        launch_packed<PttrsPacked<Scalar>, Real, D>(q, d.batch_size(), live, body);
    return q.get_event();
}

template <Backend Back, typename Scalar>
Event run_factor(Queue& q, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e, Span<std::int32_t> info) {
    validate<Scalar>("pttrf", d, e);
    const int n = d.size(), batch = d.batch_size();
    detail::require_info_span("pttrf", info.size(), static_cast<std::size_t>(batch));
    const auto mask = detail::call_mask("pttrf", d, e);
    detail::require_device_fp64<Scalar>(q, "pttrf");
    if (batch == 0) return q.create_event_after_external_work();
    if (n == 0) {
        detail::info_clear(q, info, batch, mask);
        return q.create_event_after_external_work();
    }
    using D = Dev<Scalar>;
    using Real = float_t<Scalar>;
    const System<Real, D> s{operand(d), operand(e), {}, n, 0, false, info.data(), !info.empty()};
    const FactorBody<Real, D> body{s};
    const std::uint8_t* const live = detail::mask_ptr(mask);
    constexpr bool Long = kLongWindow<Back>;
    if (s.d.inc != 1 && s.e.inc != 1)
        launch_interleaved<PttrfInterleaved<Scalar, Long>, Long, Real, D>(q, batch, live, body);
    else
        launch_packed<PttrfPacked<Scalar>, Real, D>(q, batch, live, body);
    return q.get_event();
}

}  // namespace ops::pttrf

template <Backend Back, typename Scalar>
Event pttrf(Queue& ctx, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e, Span<int32_t> info) {
    return ops::pttrf::run_factor<Back, Scalar>(ctx, d, e, info);
}

template <Backend Back, typename Scalar>
Event pttrs(Queue& ctx, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e,
            const MatrixView<Scalar, MatrixFormat::Dense>& B, Uplo uplo) {
    if (B.is_heterogeneous()) throw batchlas::invalid_argument("pttrs: heterogeneous batches are not supported");
    return ops::pttrf::run_solve<Back, Scalar>(ctx, d, e, B, B.rows(), B.cols(), uplo);
}

template <Backend Back, typename Scalar>
Event pttrs(Queue& ctx, const VectorView<float_t<Scalar>>& d, const VectorView<Scalar>& e, const VectorView<Scalar>& b,
            Uplo uplo) {
    return ops::pttrf::run_solve<Back, Scalar>(ctx, d, e, b, b.size(), 1, uplo);
}

#define PTTRF_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, pttrf) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, pttrs) \
    BATCHLAS_INSTANTIATE(sig::pttrs_vector<BATCHLAS_UNPAREN fp>, pttrs, B_, BATCHLAS_UNPAREN fp)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(PTTRF_INSTANTIATE)
#undef PTTRF_INSTANTIATE

}  // namespace batchlas
