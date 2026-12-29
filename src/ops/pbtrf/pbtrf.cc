// SPDX-License-Identifier: MIT
// pbtrf and pbtrs: Cholesky of batched Hermitian positive definite band matrices and the solve with
// it, LAPACK ?pbtrf and ?pbtrs, on a sliding window (src/kernels/common/band_window.hh). No second
// kernel and no workspace. evidence: docs/algorithms/band.md

#include <batchlas/blas/functions/pbtrf.hh>
#include <batchlas/blas/options.hh>

#include <src/kernels/common/band_window.hh>
#include <src/kernels/common/info_span.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <string>

namespace batchlas {
namespace ops::pbtrf {

using namespace band_window;
using namespace sycl_device;

template <typename Scalar, bool Wide>
struct FactorKernel;
template <typename Scalar, bool Wide>
struct SolveKernel;

/// Entry i of column j is L(j + i, j), or U(j, j + i): the recurrence is the same for both, because
/// it is its own conjugate.
template <typename Scalar>
Band<Dev<Scalar>> band(const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kd, Uplo uplo) {
    const bool upper = uplo == Uplo::Upper;
    return {reinterpret_cast<Dev<Scalar>*>(AB.data_ptr()), AB.stride(), AB.ld(), upper ? AB.ld() - 1 : 1,
            upper ? kd : 0, AB.cols(), kd + 1, 0, 0};
}

template <typename T, typename D, typename W>
BATCHLAS_DEVICE_INLINE void factor_column(const T& t, const W& w, int n, int kd, int j, int& info) {
    constexpr int P = T::lanes;
    const int km = sycl::min(kd, n - 1 - j);
    auto d = dev_real(w.at(j, 0));
    if (info == 0 && !(d > 0)) info = j + 1;  // a NaN pivot too
    d = sycl::sqrt(d);
    t.sync();
    if (t.rank() == 0) w.at(j, 0) = dev_from_real<D>(d);
    t.share(1, km + 1, [&](int i) __attribute__((always_inline)) { return dev_div_real(w.at(j, i), d); },
                        [&](int i, D v) __attribute__((always_inline)) { w.at(j, i) = v; });
    t.sync();
    for (int q = 1 + t.rank(); q <= km; q += P) {
        const D f = dev_sub(D{}, dev_conj(w.at(j, q)));
        runs<T::template run<D>>(
            q, km + 1, 1,
            [&](int i) __attribute__((always_inline)) {
                D v = w.at(j + q, i - q);
                fma_acc(v, w.at(j, i), f);
                return v;
            },
            [&](int i, D v) __attribute__((always_inline)) { w.at(j + q, i - q) = v; });
    }
    t.sync();
}

template <typename Scalar>
void validate(const char* op, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kd, Uplo uplo) {
    if (AB.is_heterogeneous()) throw batchlas::invalid_argument(std::string(op) + ": heterogeneous batches are not supported");
    if (uplo != Uplo::Lower && uplo != Uplo::Upper) throw batchlas::invalid_argument(std::string(op) + ": invalid uplo");
    if (kd < 0 || AB.rows() < kd + 1)
        throw batchlas::invalid_argument(std::string(op) + ": AB has " + std::to_string(AB.rows()) + " rows, kd = " +
                                         std::to_string(kd) + " needs kd + 1");
}

template <typename Scalar>
Event factor(Queue& q, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kd, Uplo uplo, Span<std::int32_t> info,
             Span<const std::uint8_t> mask) {
    using D = Dev<Scalar>;
    const Band<D> a = band(AB, kd, uplo);
    const Ring ring(a.h, kd);
    std::int32_t* const out = info.data();
    const bool want_info = !info.empty();
    return launch<FactorKernel<Scalar, false>, FactorKernel<Scalar, true>, D>(
        q, narrow<D>(q, AB.batch_size(), kd, ring.cells), ring.cells, 0, AB.batch_size(), detail::mask_ptr(mask),
        [=](const auto& t, D* slm, std::int64_t*) __attribute__((always_inline)) {
            using T = std::remove_cvref_t<decltype(t)>;
            int bad = 0;
            slide(t, a, ring, slm, [&](const auto& w, int j) __attribute__((always_inline)) {
                factor_column<T, D>(t, w, a.n, kd, j, bad);
            });
            if (want_info && t.rank() == 0 && t.live()) out[t.item()] = bad;
        });
}

template <typename Scalar>
Event solve(Queue& q, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kd, const Operand<Dev<Scalar>>& b, int nrhs,
            Uplo uplo, Span<const std::uint8_t> mask) {
    using D = Dev<Scalar>;
    const Band<D> a = band(AB, kd, uplo);
    const int n = a.n;
    const bool upper = uplo == Uplo::Upper;
    const Sweep down(true, 0, a.h, 0, kd), up(false, 0, a.h, 0, kd);
    const int at_b = down.nc * a.h, cells = at_b + down.rows();
    return launch<SolveKernel<Scalar, false>, SolveKernel<Scalar, true>, D>(
        q, narrow<D>(q, AB.batch_size(), kd, cells), cells, 0, AB.batch_size(), detail::mask_ptr(mask),
        [=](const auto& t, D* slm, std::int64_t* piv) __attribute__((always_inline)) {
            constexpr int P = std::remove_cvref_t<decltype(t)>::lanes;
            const SweepMemory<D> mem{slm, slm + at_b * (P == 1 ? kTileLanes : 0), piv};
            // L y = b, then L^H x = y; an upper factor holds conj(L).
            sweep(t, down, a, b, nrhs, nullptr, mem, [&](int j, auto A, auto x, auto) __attribute__((always_inline)) {
                const D y = dev_div_real(x(j), dev_real(A(0))), f = dev_sub(D{}, y);
                t.sync();
                if (t.rank() == 0) x(j) = y;
                t.axpy(1, sycl::min(kd + 1, n - j), f,
                       [&](int i) __attribute__((always_inline)) { return upper ? dev_conj(A(i)) : A(i); },
                       [&](int i) __attribute__((always_inline)) -> D& { return x(j + i); });
                t.sync();
            });
            sweep(t, up, a, b, nrhs, nullptr, mem, [&](int j, auto A, auto x, auto) __attribute__((always_inline)) {
                const D s = t.template dot<D>(1, sycl::min(kd + 1, n - j),
                                              [&](int i) __attribute__((always_inline)) { return upper ? A(i) : dev_conj(A(i)); },
                                              [&](int i) __attribute__((always_inline)) { return x(j + i); });
                if (t.rank() == 0) x(j) = dev_div_real(dev_sub(x(j), s), dev_real(A(0)));
                t.sync();
            });
        });
}

}  // namespace ops::pbtrf

template <Backend Back, typename Scalar>
Event pbtrf(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kd, Uplo uplo, Span<int32_t> info) {
    ops::pbtrf::validate("pbtrf", AB, kd, uplo);
    const int batch = AB.batch_size();
    detail::require_info_span("pbtrf", info.size(), static_cast<std::size_t>(batch));
    const auto mask = detail::call_mask("pbtrf", AB);
    detail::require_device_fp64<Scalar>(ctx, "pbtrf");
    if (batch == 0 || AB.cols() == 0) {
        detail::info_clear(ctx, info, batch, mask);
        return ctx.create_event_after_external_work();
    }
    return ops::pbtrf::factor(ctx, AB, kd, uplo, info, mask);
}

template <Backend Back, typename Scalar>
Event pbtrs(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kd,
            const MatrixView<Scalar, MatrixFormat::Dense>& B, Uplo uplo) {
    ops::pbtrf::validate("pbtrs", AB, kd, uplo);
    if (B.is_heterogeneous()) throw batchlas::invalid_argument("pbtrs: heterogeneous batches are not supported");
    detail::require_same_batch("pbtrs", "AB", AB, "B", B);
    if (B.rows() != AB.cols())
        throw batchlas::invalid_argument("pbtrs: B has " + std::to_string(B.rows()) + " rows, AB has " +
                                         std::to_string(AB.cols()) + " columns");
    const auto mask = detail::call_mask("pbtrs", AB, B);
    detail::require_device_fp64<Scalar>(ctx, "pbtrs");
    if (AB.batch_size() == 0 || AB.cols() == 0 || B.cols() == 0) return ctx.create_event_after_external_work();
    return ops::pbtrf::solve(ctx, AB, kd, batch_tile::operand(B), B.cols(), uplo, mask);
}

#define PBTRF_INSTANTIATE(B_, fp) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, pbtrf) \
    BATCHLAS_INSTANTIATE_OP(B_, fp, pbtrs)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(PBTRF_INSTANTIATE)
#undef PBTRF_INSTANTIATE

}  // namespace batchlas
