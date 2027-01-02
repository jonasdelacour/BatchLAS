// SPDX-License-Identifier: MIT
// linalg::solve_banded: gtsv for one diagonal on each side, otherwise gbtrf with gbtrs.
#include <batchlas/blas/functions/gbtrf.hh>
#include <batchlas/blas/functions/gtsv.hh>
#include <batchlas/blas/linalg-ops.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-device-queue.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include <src/queue.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

namespace batchlas::linalg {

template <typename Scalar>
struct LoadBandKernel;

namespace {

// Cell (r, j) of item b goes to to[b * to_stride + r * row_stride + j * col_stride]. Cells outside the matrix,
// which the caller may leave unset, are skipped. broken[b] := 1 for an item with a NaN or an infinity.
template <typename Scalar>
void load_band(Queue& q, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int ku, Scalar* to, std::ptrdiff_t row_stride,
               std::ptrdiff_t col_stride, std::ptrdiff_t to_stride, Span<std::int32_t> broken,
               Span<const std::uint8_t> mask) {
    const std::ptrdiff_t ld = AB.ld(), stride = AB.stride(), n = AB.cols();
    const Scalar* from = AB.data_ptr();
    std::int32_t* flags = broken.data();
    const std::uint8_t* mk = ::batchlas::detail::mask_ptr(mask);
    const bool masked = mk != nullptr;
    const sycl::range<3> cells(static_cast<std::size_t>(AB.batch_size()), static_cast<std::size_t>(AB.cols()),
                               static_cast<std::size_t>(AB.rows()));
    q->parallel_for<LoadBandKernel<Scalar>>(cells, [=](sycl::id<3> id) {
        const std::ptrdiff_t b = id[0], j = id[1], r = id[2], i = j + r - ku;
        if (i < 0 || i >= n || (masked && !mk[b])) return;
        const Scalar x = from[b * stride + j * ld + r];
        to[b * to_stride + r * row_stride + j * col_stride] = x;
        bool finite;
        if constexpr (RealScalar<Scalar>) finite = sycl::isfinite(x);
        else finite = sycl::isfinite(x.real()) && sycl::isfinite(x.imag());
        if (!finite)
            sycl::atomic_ref<std::int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(flags[b]).store(1);
    });
}

}  // namespace

template <typename Scalar>
Solve<Scalar> solve_banded(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& AB, int kl, int ku,
                           const MatrixView<Scalar, MatrixFormat::Dense>& B) {
    using Dense = Matrix<Scalar, MatrixFormat::Dense>;
    const int n = AB.cols(), nrhs = B.cols(), batch = AB.batch_size();
    if (kl < 0 || ku < 0 || AB.rows() != std::int64_t{kl} + ku + 1)
        throw batchlas::invalid_argument("linalg::solve_banded: AB has " + std::to_string(AB.rows()) +
                                         " rows; expected kl + ku + 1 for kl = " + std::to_string(kl) +
                                         ", ku = " + std::to_string(ku) + ", both at least 0");
    if (B.rows() != n || B.batch_size() != batch)
        throw batchlas::invalid_argument("linalg::solve_banded: AB has " + std::to_string(n) + " columns (batch " +
                                         std::to_string(batch) + ") but B has " + std::to_string(B.rows()) +
                                         " rows (batch " + std::to_string(B.batch_size()) + ")");
    ::batchlas::detail::require_device_fp64<Scalar>(ctx, "linalg::solve_banded");
    const auto mask = detail::shared_mask("solve_banded", AB, B);
    Dense X(n, nrhs, batch);
    UnifiedVector<std::int32_t> info(static_cast<std::size_t>(batch), 0);
    if (batch == 0 || n == 0) return {std::move(X), std::move(info)};

    const bool tridiagonal = kl == 1 && ku == 1;
    // For gtsv one diagonal per column; for gbtrf LAPACK's band storage, with kl more rows on top for the fill.
    Dense factor = tridiagonal ? Dense(n, 3, batch) : Dense(2 * kl + ku + 1, n, batch);
    UnifiedVector<std::int64_t> pivots(tridiagonal ? 0 : static_cast<std::size_t>(n) * static_cast<std::size_t>(batch));
    UnifiedVector<std::int32_t> broken(static_cast<std::size_t>(batch), 0);
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto F = factor.view().with_batch_mask(mask);
        const auto Xv = detail::result(q, X, mask);
        if (nrhs > 0) (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Xv, B);
        if (tridiagonal) {
            load_band<Scalar>(q, AB, ku, F.data_ptr(), F.ld(), 1, F.stride(), broken.to_span(), mask);
            const auto diagonal = [&](int column, int first, int size) {
                return VectorView<Scalar>(F.data_ptr() + static_cast<std::ptrdiff_t>(column) * F.ld() + first, size, batch,
                                          1, F.stride());
            };
            (void)gtsv(q, diagonal(2, 0, n - 1), diagonal(1, 0, n), diagonal(0, 1, n - 1), Xv, info.to_span());
        } else {
            load_band<Scalar>(q, AB, ku, F.data_ptr() + kl, 1, F.ld(), F.stride(), broken.to_span(), mask);
            (void)gbtrf(q, F, kl, ku, pivots.to_span(), info.to_span());
            if (nrhs > 0) (void)gbtrs(q, F, kl, ku, pivots.to_span(), Xv);
        }
        q.wait();  // the factor, `pivots` and `broken` are freed on return
        return q.get_event();
    });
    for (std::size_t b = 0; b < info.size(); ++b) {
        if (broken[b] != 0) info[b] = -1;
    }
    return {std::move(X), std::move(info)};
}

#define SOLVE_BANDED_INSTANTIATE(fp)                                                                           \
    template Solve<BATCHLAS_UNPAREN fp> solve_banded(Queue&,                                                   \
                                                     const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
                                                     int, int,                                                 \
                                                     const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&);

BATCHLAS_FOR_EACH_SCALAR_TYPE(SOLVE_BANDED_INSTANTIATE)

#undef SOLVE_BANDED_INSTANTIATE

}  // namespace batchlas::linalg
