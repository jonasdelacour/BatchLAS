// SPDX-License-Identifier: MIT
#include <batchlas/blas/linalg-ops.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-device-queue.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include <src/queue.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

namespace batchlas::linalg {

template <typename Scalar>
struct SlogdetKernel;

template <typename Scalar>
Slogdet<Scalar> slogdet(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    using Real = typename base_type<Scalar>::type;
    ::batchlas::detail::require_square("slogdet", "A", A);
    const int n = A.rows(), batch = A.batch_size();
    const auto mask = A.batch_mask();
    auto sign = detail::per_item<Scalar>(static_cast<std::size_t>(batch), mask);
    auto logabsdet = detail::per_item<Real>(static_cast<std::size_t>(batch), mask);
    if (batch == 0) return {std::move(sign), std::move(logabsdet)};

    const auto factored = lu(ctx, A);
    ctx.wait();
    const Scalar* factors = factored.factors.view().data_ptr();
    const std::ptrdiff_t stride = factored.factors.view().stride(), step = factored.factors.view().ld() + 1;
    const std::int64_t* pivots = factored.pivots.data();
    const std::int32_t* info = factored.info.data();
    Scalar* sign_out = sign.data();
    Real* log_out = logabsdet.data();
    const std::uint8_t* mk = ::batchlas::detail::mask_ptr(mask);
    const bool masked = mk != nullptr;  // a captured null pointer can read as non-null on AdaptiveCpp Metal
    ctx->parallel_for<SlogdetKernel<Scalar>>(sycl::range<1>(static_cast<std::size_t>(batch)), [=](sycl::id<1> id) {
        const std::ptrdiff_t b = static_cast<std::ptrdiff_t>(id[0]);
        if (masked && !mk[b]) return;
        if (info[b] > 0) {  // an exact zero on U's diagonal; what follows it need not be finite
            sign_out[b] = Scalar(0);
            log_out[b] = -std::numeric_limits<Real>::infinity();
            return;
        }
        if (info[b] < 0) {  // a NaN or an infinity in A: the factors mean nothing
            sign_out[b] = Scalar(std::numeric_limits<Real>::quiet_NaN());
            log_out[b] = std::numeric_limits<Real>::quiet_NaN();
            return;
        }
        Scalar s(1);
        Real log_sum(0);
        for (int i = 0; i < n; ++i) {
            const Scalar u = factors[b * stride + i * step];
            if (pivots[b * n + i] != i + 1) s = -s;
            if constexpr (std::is_same_v<Scalar, Real>) {
                const Real size = sycl::fabs(u);
                s *= u / size;
                log_sum += sycl::log(size);
            } else {
                const Real size = sycl::hypot(u.real(), u.imag());
                const Real re = u.real() / size, im = u.imag() / size;
                s = Scalar(s.real() * re - s.imag() * im, s.real() * im + s.imag() * re);
                log_sum += sycl::log(size);
            }
        }
        sign_out[b] = s;
        log_out[b] = log_sum;
    });
    ctx.wait();  // the factors are freed on return
    return {std::move(sign), std::move(logabsdet)};
}

#define SLOGDET_INSTANTIATE(fp)              \
    template Slogdet<BATCHLAS_UNPAREN fp> slogdet( \
        Queue&, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&);

BATCHLAS_FOR_EACH_SCALAR_TYPE(SLOGDET_INSTANTIATE)

#undef SLOGDET_INSTANTIATE

}  // namespace batchlas::linalg
