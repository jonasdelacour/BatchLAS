// SPDX-License-Identifier: MIT
// sygvd's element-wise launches (sygvd_native.hh). No shared or sub-group state.

#include <src/ops/sygvd/sygvd_native.hh>

#include <batchlas/device/arith.hh>
#include <src/select/grid_chunk.hh>
#include <src/sycl/device_scalar.hh>
#include <src/queue.hh>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>

namespace batchlas::ops::sygvd {

namespace {

template <typename Scalar> class SygvdIdentityFailedKernel;
class SygvdMergeInfoKernel;

}  // namespace

template <typename Scalar>
Event sygvd_identity_failed(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& B, Uplo uplo,
                            Span<const int32_t> potrf_info, const std::uint8_t* mask) {
    using D = typename sycl_device::DevMap<Scalar>::type;
    using R = typename base_type<Scalar>::type;
    static_assert(sizeof(D) == sizeof(Scalar), "device scalar must be layout-compatible");
    D* const bp = reinterpret_cast<D*>(B.data_ptr());
    const int n = B.rows();
    const std::ptrdiff_t ldb = B.ld(), stride = B.stride();
    const int32_t* const fail = potrf_info.data();
    const bool lower = uplo == Uplo::Lower;
    const int batch = B.batch_size();
    const std::size_t elems = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);

    // A plain range with the batch in front: past the grid the launch fails (known-defects #21).
    const int part = select::grid_capped_chunk(ctx, batch, batch);
    for (int start = 0; start < batch; start += part) {
        const std::size_t first = static_cast<std::size_t>(start);
        const std::size_t count = static_cast<std::size_t>(std::min(part, batch - start));
        ctx->submit([&](sycl::handler& h) {
            batchlas::impl::parallel_for<SygvdIdentityFailedKernel<Scalar>>(h, sycl::range<2>(count, elems), [=](sycl::item<2> it) {
                const std::size_t b = first + it.get_id(0);
                if (mask && !mask[b]) return;  // I3
                if (fail[b] == 0) return;
                const std::size_t e = it.get_id(1);
                const int r = static_cast<int>(e % static_cast<std::size_t>(n));
                const int c = static_cast<int>(e / static_cast<std::size_t>(n));
                if (lower ? r < c : r > c) return;
                bp[static_cast<std::ptrdiff_t>(b) * stride + static_cast<std::ptrdiff_t>(c) * ldb + r] =
                    batchlas::device::lift<D>(R(r == c ? 1 : 0));
            });
        });
    }
    return ctx.get_event();
}

Event sygvd_merge_info(Queue& ctx, int n, Span<const int32_t> potrf_info, Span<int32_t> info,
                       const std::uint8_t* mask) {
    const int32_t* const fail = potrf_info.data();
    int32_t* const out = info.data();
    ctx->submit([&](sycl::handler& h) {
        batchlas::impl::parallel_for<SygvdMergeInfoKernel>(h, sycl::range<1>(info.size()), [=](sycl::item<1> it) {
            if (mask && !mask[it.get_id(0)]) return;  // I3
            const int32_t f = fail[it.get_id(0)];
            if (f != 0) out[it.get_id(0)] = n + f;
        });
    });
    return ctx.get_event();
}

#define BATCHLAS_SYGVD_INSTANTIATE(T)                                                                          \
    template Event sygvd_identity_failed<T>(Queue&, const MatrixView<T, MatrixFormat::Dense>&, Uplo,                \
                                            Span<const int32_t>, const std::uint8_t*);

BATCHLAS_SYGVD_INSTANTIATE(float)
BATCHLAS_SYGVD_INSTANTIATE(double)
BATCHLAS_SYGVD_INSTANTIATE(std::complex<float>)
BATCHLAS_SYGVD_INSTANTIATE(std::complex<double>)

#undef BATCHLAS_SYGVD_INSTANTIATE

}  // namespace batchlas::ops::sygvd
