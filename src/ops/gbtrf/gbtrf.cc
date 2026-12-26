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

/// `reach`: the last column the pivot rows so far extend to.
template <typename D, typename T, typename W>
BATCHLAS_DEVICE_INLINE void factor_column(const T& t, const W& w, int n, int kl, int ku, int j, std::int64_t* piv,
                                          int& reach, int& info) {
    constexpr int P = T::lanes;
    const int kv = kl + ku, km = sycl::min(kl, n - 1 - j);
    auto top = cabs1(D{}) - 1;
    int p = 0;
    for (int i = t.rank(); i <= km; i += P) {
        const auto v = cabs1(w.at(j, kv + i));
        if (v > top) top = v, p = i;
    }
    p = t.argmax(top, p);
    const D pivot = w.at(j, kv + p);
    if (t.rank() == 0) piv[j] = j + p + 1;
    if (dev_is_zero(pivot)) {
        if (info == 0) info = j + 1;
        return;
    }
    reach = sycl::max(reach, sycl::min(j + ku + p, n - 1));
    t.sync();
    if (p != 0) {
        for (int q = t.rank(); q <= reach - j; q += P) {
            D &a = w.at(j + q, kv - q), &b = w.at(j + q, kv + p - q);
            const D x = a;
            a = b;
            b = x;
        }
        t.sync();
    }
    for (int i = 1 + t.rank(); i <= km; i += P) w.at(j, kv + i) = dev_div(w.at(j, kv + i), pivot);
    t.sync();
    for (int q = 1 + t.rank(); q <= reach - j; q += P) {
        const D f = dev_sub(D{}, w.at(j + q, kv - q));
        for (int i = 1; i <= km; ++i) fma_acc(w.at(j + q, kv - q + i), w.at(j, kv + i), f);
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
        q, fits(q, ring.cells * sizeof(D)), ring.cells, 0, AB.batch_size(), detail::mask_ptr(mask),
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
        q, fits(q, cells * sizeof(D) + lower.nc * sizeof(std::int64_t)), cells, lower.nc, AB.batch_size(),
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
                        for (int i = 1 + t.rank(); i <= kl && j + i < n; i += P) fma_acc(x(j + i), A(kv + i), f);
                        t.sync();
                    });
                sweep(t, upper, a, b, nrhs, nullptr, mem, [&](int j, auto A, auto x, auto) __attribute__((always_inline)) {
                    const D y = dev_div(x(j), A(kv)), f = dev_sub(D{}, y);
                    t.sync();
                    if (t.rank() == 0) x(j) = y;
                    for (int i = 1 + t.rank(); i <= kv && i <= j; i += P) fma_acc(x(j - i), A(kv - i), f);
                    t.sync();
                });
                return;
            }
            sweep(t, upper, a, b, nrhs, nullptr, mem, [&](int j, auto A, auto x, auto) __attribute__((always_inline)) {
                D s{};
                for (int i = 1 + t.rank(); i <= kv && i <= j; i += P) fma_acc(s, op(A(kv - i)), x(j - i));
                s = t.sum(s);
                if (t.rank() == 0) x(j) = dev_div(dev_sub(x(j), s), op(A(kv)));
                t.sync();
            });
            if (kl > 0)
                sweep(t, lower, a, b, nrhs, piv, mem, [&](int j, auto A, auto x, auto p) __attribute__((always_inline)) {
                    D s{};
                    for (int i = 1 + t.rank(); i <= kl && j + i < n; i += P) fma_acc(s, op(A(kv + i)), x(j + i));
                    s = t.sum(s);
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
