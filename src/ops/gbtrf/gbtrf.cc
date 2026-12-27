// SPDX-License-Identifier: MIT
// gbtrf and gbtrs: LU with partial pivoting of batched band matrices and the solve with it, LAPACK
// ?gbtrf and ?gbtrs for square matrices, on a sliding window (src/kernels/common/band_window.hh). No
// tuned table and no workspace. evidence: docs/algorithms/band.md

#include <batchlas/blas/functions/gbtrf.hh>
#include <batchlas/blas/options.hh>

#include <src/kernels/common/band_window.hh>
#include <src/kernels/common/info_span.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <string>

namespace batchlas {
namespace ops::gbtrf {

using namespace band_window;
using namespace sycl_device;

template <typename Scalar, bool Wide>
struct FactorKernel;
template <typename Scalar, bool Wide>
struct SolveKernel;

inline float cabs1(float x) { return sycl::fabs(x); }
inline double cabs1(double x) { return sycl::fabs(x); }
template <typename Real>
Real cabs1(Cx<Real> x) { return sycl::fabs(x.re) + sycl::fabs(x.im); }

/// A(i, j) at row kl + ku + i - j of AB; the kl rows on top take the fill of the interchanges.
template <typename Scalar>
Band<Dev<Scalar>> band(const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kl, int ku, bool factored) {
    return {reinterpret_cast<Dev<Scalar>*>(AB.data_ptr()), AB.stride(), AB.ld(), 1, 0, AB.cols(), 2 * kl + ku + 1,
            kl + ku, factored ? 0 : kl};
}

/// Rows j and j + p are interchanged as each column is read. `reach`: the last column the pivot rows so
/// far extend to.
template <typename D, typename T, typename W>
BATCHLAS_DEVICE_INLINE void factor_column(const T& t, const W& w, int n, int kl, int ku, int j, std::int64_t* piv,
                                          int& reach, int& info) {
    constexpr int P = T::lanes;
    const int kv = kl + ku, km = sycl::min(kl, n - 1 - j);
    auto top = cabs1(D{}) - 1;
    int p = 0;
    t.share(0, km + 1, [&](int i) __attribute__((always_inline)) { return cabs1(w.at(j, kv + i)); },
                        [&](int i, auto v) __attribute__((always_inline)) { if (v > top) top = v, p = i; });
    p = t.argmax(top, p);
    const D diag = w.at(j, kv), pivot = w.at(j, kv + p);
    if (t.rank() == 0) piv[j] = j + p + 1;
    if (dev_is_zero(pivot)) {
        if (info == 0) info = j + 1;
        return;
    }
    reach = sycl::max(reach, sycl::min(j + ku + p, n - 1));
    t.sync();
    t.share(
        1, km + 1,
        [&](int i) __attribute__((always_inline)) { return dev_div(i == p ? D(diag) : D(w.at(j, kv + i)), pivot); },
        [&](int i, D v) __attribute__((always_inline)) { w.at(j, kv + i) = v; });
    if (t.rank() == 0) w.at(j, kv) = pivot;
    t.sync();
    for (int q = 1 + t.rank(); q <= reach - j; q += P) {
        const D x = w.at(j + q, kv - q), u = p == 0 ? D(x) : D(w.at(j + q, kv + p - q)), f = dev_sub(D{}, u);
        runs<T::template run<D>>(
            1, km + 1, 1,
            [&](int i) __attribute__((always_inline)) {
                D v = i == p ? D(x) : D(w.at(j + q, kv - q + i));
                fma_acc(v, w.at(j, kv + i), f);
                return v;
            },
            [&](int i, D v) __attribute__((always_inline)) { w.at(j + q, kv - q + i) = v; });
        w.at(j + q, kv - q) = u;
    }
    t.sync();
}

template <typename Scalar>
void validate(const char* op, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kl, int ku, Span<std::int64_t> ipiv) {
    if (AB.is_heterogeneous()) throw batchlas::invalid_argument(std::string(op) + ": heterogeneous batches are not supported");
    if (kl < 0 || ku < 0 || AB.rows() < 2 * kl + ku + 1)
        throw batchlas::invalid_argument(std::string(op) + ": AB has " + std::to_string(AB.rows()) + " rows, kl = " +
                                         std::to_string(kl) + " and ku = " + std::to_string(ku) + " need 2 kl + ku + 1");
    const std::size_t need = static_cast<std::size_t>(AB.cols()) * static_cast<std::size_t>(AB.batch_size());
    if (ipiv.size() < need)
        throw batchlas::invalid_argument(std::string(op) + ": pivots needs n * batch = " + std::to_string(need) +
                                         " entries, got " + std::to_string(ipiv.size()));
}

template <typename Scalar>
Event factor(Queue& q, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kl, int ku, Span<std::int64_t> ipiv,
             Span<std::int32_t> info, Span<const std::uint8_t> mask) {
    using D = Dev<Scalar>;
    const Band<D> a = band(AB, kl, ku, false);
    const Ring ring(a.h, kl + ku);
    std::int64_t* const piv = ipiv.data();
    std::int32_t* const out = info.data();
    const bool want_info = !info.empty();
    return launch<FactorKernel<Scalar, false>, FactorKernel<Scalar, true>, D>(
        q, narrow<D>(q, AB.batch_size(), std::max(kl, ku), ring.cells), ring.cells, 0, AB.batch_size(), detail::mask_ptr(mask),
        [=](const auto& t, D* slm, std::int64_t*) __attribute__((always_inline)) {
            int bad = 0, reach = 0;
            slide(t, a, ring, slm, [&](const auto& w, int j) __attribute__((always_inline)) {
                factor_column<D>(t, w, a.n, kl, ku, j, piv + t.item() * a.n, reach, bad);
            });
            if (want_info && t.rank() == 0 && t.live()) out[t.item()] = bad;
        });
}

template <typename Scalar>
Event solve(Queue& q, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kl, int ku, Span<std::int64_t> ipiv,
            const Operand<Dev<Scalar>>& b, int nrhs, Transpose trans, Span<const std::uint8_t> mask) {
    using D = Dev<Scalar>;
    const Band<D> a = band(AB, kl, ku, true);
    const int n = a.n, kv = kl + ku;
    const std::int64_t* const piv = ipiv.data();
    const bool plain = trans == Transpose::NoTrans, conj = trans == Transpose::ConjTrans;
    const Sweep lower(plain, kv + 1, kv + 1 + kl, 0, kl), upper(!plain, 0, kv + 1, kv, 0);
    const int at_b = std::max(lower.nc * lower.height(), upper.nc * upper.height());
    const int cells = at_b + std::max(lower.rows(), upper.rows());
    return launch<SolveKernel<Scalar, false>, SolveKernel<Scalar, true>, D>(
        q, narrow<D>(q, AB.batch_size(), std::max(kl, ku), cells, lower.nc), cells, lower.nc, AB.batch_size(),
        detail::mask_ptr(mask), [=](const auto& t, D* slm, std::int64_t* slm_piv) __attribute__((always_inline)) {
            constexpr int P = std::remove_cvref_t<decltype(t)>::lanes;
            const SweepMemory<D> mem{slm, slm + at_b * (P == 1 ? kTileLanes : 0), slm_piv};
            const auto op = [=](D x) __attribute__((always_inline)) { return conj ? dev_conj(x) : x; };
            const auto interchange = [&](auto& x, int j, int p) __attribute__((always_inline)) {
                if (p == j) return;
                t.sync();
                if (t.rank() == 0) {
                    const D y = x(j);
                    x(j) = x(p);
                    x(p) = y;
                }
                t.sync();
            };
            if (plain) {
                if (kl > 0)
                    sweep(t, lower, a, b, nrhs, piv, mem, [&](int j, auto A, auto x, auto p) __attribute__((always_inline)) {
                        interchange(x, j, p());
                        const D f = dev_sub(D{}, x(j));
                        t.axpy(1, sycl::min(kl + 1, n - j), f, [&](int i) __attribute__((always_inline)) { return A(kv + i); },
                               [&](int i) __attribute__((always_inline)) -> D& { return x(j + i); });
                        t.sync();
                    });
                sweep(t, upper, a, b, nrhs, nullptr, mem, [&](int j, auto A, auto x, auto) __attribute__((always_inline)) {
                    const D y = dev_div(x(j), A(kv)), f = dev_sub(D{}, y);
                    t.sync();
                    if (t.rank() == 0) x(j) = y;
                    t.axpy(1, sycl::min(kv, j) + 1, f, [&](int i) __attribute__((always_inline)) { return A(kv - i); },
                           [&](int i) __attribute__((always_inline)) -> D& { return x(j - i); });
                    t.sync();
                });
                return;
            }
            sweep(t, upper, a, b, nrhs, nullptr, mem, [&](int j, auto A, auto x, auto) __attribute__((always_inline)) {
                const D s = t.template dot<D>(1, sycl::min(kv, j) + 1,
                                              [&](int i) __attribute__((always_inline)) { return op(A(kv - i)); },
                                              [&](int i) __attribute__((always_inline)) { return x(j - i); });
                if (t.rank() == 0) x(j) = dev_div(dev_sub(x(j), s), op(A(kv)));
                t.sync();
            });
            if (kl > 0)
                sweep(t, lower, a, b, nrhs, piv, mem, [&](int j, auto A, auto x, auto p) __attribute__((always_inline)) {
                    const D s = t.template dot<D>(1, sycl::min(kl + 1, n - j),
                                                  [&](int i) __attribute__((always_inline)) { return op(A(kv + i)); },
                                                  [&](int i) __attribute__((always_inline)) { return x(j + i); });
                    if (t.rank() == 0) x(j) = dev_sub(x(j), s);
                    interchange(x, j, p());
                    t.sync();
                });
        });
}

}  // namespace ops::gbtrf

template <Backend Back, typename Scalar>
Event gbtrf(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kl, int ku, Span<int64_t> pivots,
            Span<int32_t> info) {
    ops::gbtrf::validate("gbtrf", AB, kl, ku, pivots);
    const int batch = AB.batch_size();
    detail::require_info_span("gbtrf", info.size(), static_cast<std::size_t>(batch));
    const auto mask = detail::call_mask("gbtrf", AB);
    detail::require_device_fp64<Scalar>(ctx, "gbtrf");
    if (batch == 0 || AB.cols() == 0) {
        detail::info_clear(ctx, info, batch, mask);
        return ctx.create_event_after_external_work();
    }
    return ops::gbtrf::factor(ctx, AB, kl, ku, pivots, info, mask);
}

template <Backend Back, typename Scalar>
Event gbtrs(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kl, int ku, Span<int64_t> pivots,
            const MatrixView<Scalar, MatrixFormat::Dense>& B, Transpose trans) {
    ops::gbtrf::validate("gbtrs", AB, kl, ku, pivots);
    if (trans != Transpose::NoTrans && trans != Transpose::Trans && trans != Transpose::ConjTrans)
        throw batchlas::invalid_argument("gbtrs: invalid trans");
    if (B.is_heterogeneous()) throw batchlas::invalid_argument("gbtrs: heterogeneous batches are not supported");
    detail::require_same_batch("gbtrs", "AB", AB, "B", B);
    if (B.rows() != AB.cols())
        throw batchlas::invalid_argument("gbtrs: B has " + std::to_string(B.rows()) + " rows, AB has " +
                                         std::to_string(AB.cols()) + " columns");
    const auto mask = detail::call_mask("gbtrs", AB, B);
    detail::require_device_fp64<Scalar>(ctx, "gbtrs");
    if (AB.batch_size() == 0 || AB.cols() == 0 || B.cols() == 0) return ctx.create_event_after_external_work();
    return ops::gbtrf::solve(ctx, AB, kl, ku, pivots, batch_tile::operand(B), B.cols(), trans, mask);
}

#define GBTRF_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, gbtrf) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, gbtrs)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(GBTRF_INSTANTIATE)
#undef GBTRF_INSTANTIATE

}  // namespace batchlas
