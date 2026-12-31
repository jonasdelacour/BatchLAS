// SPDX-License-Identifier: MIT
#include <batchlas/blas/functions/geqrf.hh>
#include <batchlas/blas/functions/ormqr.hh>
#include <batchlas/blas/functions/trsm.hh>
#include <batchlas/blas/linalg-ops.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-device-queue.hh>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

#include <src/queue.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

namespace batchlas::linalg {

template <typename Scalar>
struct LstsqAdjointKernel;
template <typename Scalar>
struct LstsqRankKernel;
template <typename Scalar>
struct LstsqResidualKernel;

namespace {

template <typename Scalar>
using View = MatrixView<Scalar, MatrixFormat::Dense>;

template <typename Scalar>
typename base_type<Scalar>::type magnitude(const Scalar& x) {
    if constexpr (std::is_same_v<Scalar, typename base_type<Scalar>::type>) return sycl::fabs(x);
    else return sycl::hypot(x.real(), x.imag());
}

// out := A^H
template <typename Scalar>
void adjoint_into(Queue& q, const View<Scalar>& A, const View<Scalar>& out, Span<const std::uint8_t> mask) {
    const std::ptrdiff_t ld = A.ld(), stride = A.stride(), out_ld = out.ld(), out_stride = out.stride();
    const Scalar* from = A.data_ptr();
    Scalar* to = out.data_ptr();
    const std::uint8_t* mk = ::batchlas::detail::mask_ptr(mask);
    const bool masked = mk != nullptr;
    const sycl::range<3> items(static_cast<std::size_t>(A.batch_size()), static_cast<std::size_t>(A.rows()),
                               static_cast<std::size_t>(A.cols()));
    q->parallel_for<LstsqAdjointKernel<Scalar>>(items, [=](sycl::id<3> id) {
        const std::ptrdiff_t b = id[0], i = id[1], j = id[2];
        if (masked && !mk[b]) return;
        const Scalar x = from[b * stride + j * ld + i];
        if constexpr (std::is_same_v<Scalar, typename base_type<Scalar>::type>) to[b * out_stride + i * out_ld + j] = x;
        else to[b * out_stride + i * out_ld + j] = Scalar(x.real(), -x.imag());
    });
}

// info[b] := the first column of the factored matrix that depends on the ones before it, or 0.
template <typename Scalar>
void find_dependent_column(Queue& q, const View<Scalar>& R, int columns, Span<std::int32_t> info,
                           Span<const std::uint8_t> mask) {
    using Real = typename base_type<Scalar>::type;
    const std::ptrdiff_t ld = R.ld(), stride = R.stride();
    const int rows = R.rows();
    const Scalar* r = R.data_ptr();
    std::int32_t* out = info.data();
    const Real tolerance = std::numeric_limits<Real>::epsilon() * static_cast<Real>(R.rows());
    const std::uint8_t* mk = ::batchlas::detail::mask_ptr(mask);
    const bool masked = mk != nullptr;
    q->parallel_for<LstsqRankKernel<Scalar>>(sycl::range<1>(static_cast<std::size_t>(R.batch_size())), [=](sycl::id<1> id) {
        const std::ptrdiff_t b = id[0];
        if (masked && !mk[b]) return;
        std::int32_t found = 0;
        for (int j = 0; j < columns && found == 0; ++j) {
            const Scalar* column = r + b * stride + j * ld;
            // Against its own column, so that columns of very different scale are no false alarm.
            Real largest(0);
            for (int i = 0; i <= j; ++i) largest = sycl::fmax(largest, magnitude(column[i]));
            bool usable = magnitude(column[j]) > tolerance * largest;
            // LAPACKE leaves a matrix with a NaN unfactored and says nothing, so look for it below R too.
            for (int i = 0; i < rows; ++i) usable = usable && !sycl::isnan(magnitude(column[i]));
            if (!usable) found = j + 1;
        }
        out[b] = found;
    });
}

// out[b * nrhs + j] := the squared length of rows [first, rows) of column j of C
template <typename Scalar>
void residuals_into(Queue& q, const View<Scalar>& C, int first, Span<typename base_type<Scalar>::type> residuals,
                    Span<const std::uint8_t> mask) {
    using Real = typename base_type<Scalar>::type;
    const std::ptrdiff_t ld = C.ld(), stride = C.stride(), nrhs = C.cols();
    const int rows = C.rows();
    const Scalar* c = C.data_ptr();
    Real* out = residuals.data();
    const std::uint8_t* mk = ::batchlas::detail::mask_ptr(mask);
    const bool masked = mk != nullptr;
    const sycl::range<2> items(static_cast<std::size_t>(C.batch_size()), static_cast<std::size_t>(nrhs));
    q->parallel_for<LstsqResidualKernel<Scalar>>(items, [=](sycl::id<2> id) {
        const std::ptrdiff_t b = id[0], j = id[1];
        if (masked && !mk[b]) return;
        Real sum(0);
        for (int i = first; i < rows; ++i) {
            const Real size = magnitude(c[b * stride + j * ld + i]);
            sum += size * size;
        }
        out[b * nrhs + j] = sum;
    });
}

}  // namespace

template <typename Scalar>
Lstsq<Scalar> lstsq(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                    const MatrixView<Scalar, MatrixFormat::Dense>& B) {
    using Real = typename base_type<Scalar>::type;
    using Dense = Matrix<Scalar, MatrixFormat::Dense>;
    const int m = A.rows(), n = A.cols(), nrhs = B.cols(), batch = A.batch_size();
    if (B.rows() != m || B.batch_size() != batch)
        throw batchlas::invalid_argument("linalg::lstsq: A is " + std::to_string(m) + " x " + std::to_string(n) +
                                         " (batch " + std::to_string(batch) + ") but B has " +
                                         std::to_string(B.rows()) + " rows (batch " +
                                         std::to_string(B.batch_size()) + ")");
    const auto mask = detail::shared_mask("lstsq", A, B);
    const bool tall = m >= n;
    const int large = std::max(m, n), small = std::min(m, n);
    Dense X(n, nrhs, batch);
    UnifiedVector<Real> residuals(static_cast<std::size_t>(nrhs) * static_cast<std::size_t>(batch), Real(0));
    UnifiedVector<std::int32_t> info(static_cast<std::size_t>(batch), 0);
    if (batch == 0) return {std::move(X), std::move(residuals), std::move(info)};

    Dense factors(large, small, batch);                   // QR of A, or of A^H when A is wide
    Dense work(m > n ? m : 0, nrhs, batch);               // otherwise X itself has room for B
    UnifiedVector<Scalar> tau(static_cast<std::size_t>(small) * static_cast<std::size_t>(batch));
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto F = factors.view().with_batch_mask(mask);
        const auto Xv = detail::result(q, X, mask);
        const auto C = m > n ? work.view().with_batch_mask(mask) : Xv;
        if (!tall) (void)X.view().fill_zeros(q);
        if (nrhs > 0 && m > 0) (void)View<Scalar>::copy(q, C(Slice(0, m), Slice()), B);
        if (small > 0) {
            if (tall) (void)View<Scalar>::copy(q, F, A);
            else adjoint_into<Scalar>(q, A, F, mask);
            (void)geqrf(q, F, tau.to_span());
            find_dependent_column<Scalar>(q, F, small, info.to_span(), mask);
        }
        if (small > 0 && nrhs > 0) {
            const auto R = F(Slice(0, small), Slice()), top = C(Slice(0, small), Slice());
            if (tall) {
                (void)ormqr(q, F, C, tau.to_span(), {.trans = Transpose::ConjTrans});
                (void)trsm(q, R, top, {.uplo = Uplo::Upper});
                if (m > n) (void)View<Scalar>::copy(q, Xv, top);
            } else {
                (void)trsm(q, R, top, {.uplo = Uplo::Upper, .trans = Transpose::ConjTrans});
                (void)ormqr(q, F, C, tau.to_span(), {.trans = Transpose::NoTrans});
            }
        }
        if (m > n && nrhs > 0) residuals_into<Scalar>(q, C, n, residuals.to_span(), mask);
        q.wait();  // the factors, `work` and `tau` are freed on return
        return q.get_event();
    });
    return {std::move(X), std::move(residuals), std::move(info)};
}

#define LSTSQ_INSTANTIATE(fp)                                                                  \
    template Lstsq<BATCHLAS_UNPAREN fp> lstsq(Queue&,                                          \
                                              const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
                                              const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&);

BATCHLAS_FOR_EACH_SCALAR_TYPE(LSTSQ_INSTANTIATE)

#undef LSTSQ_INSTANTIATE

}  // namespace batchlas::linalg
