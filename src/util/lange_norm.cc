// SPDX-License-Identifier: MIT
#include <src/util/lange_norm.hh>

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <src/util/batch_mask.hh>
#include <src/linalg-impl.hh>
#include <src/queue.hh>
#include <batchlas/device.hh>
#include <batchlas/device/detail/sscp_target.hh>
#include <batchlas/util/group-collectives.hh>

namespace batchlas {
template <typename Scalar, MatrixFormat MF, NormType NT, int WG> struct NormKernel;

// One work-group per item over the device lange (a thin launcher); NT and WG are types,
// so each norm is its own lange body.
template <NormType NT, int WG, typename Scalar, MatrixFormat MF>
void norm_launch(Queue& ctx, const MatrixView<Scalar, MF>& A, const Span<float_t<Scalar>> norms,
                 const std::uint8_t* mk) {
    const bool masked = mk != nullptr;  // a captured null pointer can read as non-null on AdaptiveCpp Metal
    ctx->submit([&](sycl::handler& h) {
        auto [data, batch_size, rows, cols, ld, stride] =
            std::make_tuple(A.data_ptr(), A.batch_size(), A.rows(), A.cols(), A.ld(), A.stride());
        batchlas::impl::parallel_for<NormKernel<Scalar, MF, NT, WG>>(h, sycl::nd_range<1>(size_t(batch_size) * WG, WG), [=](sycl::nd_item<1> it) {
            const auto b = it.get_group_linear_id();
            if (masked && !mk[b]) return;  // I1: uniform per work-group, before any barrier
            const device::WorkGroup<WG> ex{it};
            const auto r = device::lange<NT>(ex, device::mat(data + b * stride, rows, cols, ld));
            if (ex.leader()) norms[b] = r;
        });
    });
}

template <NormType NT, typename Scalar, MatrixFormat MF>
void norm_launch(Queue& ctx, const MatrixView<Scalar, MF>& A, const Span<float_t<Scalar>> norms,
                 const std::uint8_t* mk) {
    const auto max_wg = ctx.device().get_property(DeviceProperty::MAX_WORK_GROUP_SIZE);
    if (static_cast<int64_t>(A.rows()) * A.cols() <= 1024 || max_wg < 256) norm_launch<NT, 32>(ctx, A, norms, mk);
    else norm_launch<NT, 256>(ctx, A, norms, mk);
}

template <typename Scalar, MatrixFormat MF>
Event detail::lange_norm(Queue& ctx,
               const MatrixView<Scalar, MF>& A,
               const NormType norm_type,
               const Span<float_t<Scalar>> norms) {
    detail::require_device_fp64<Scalar>(ctx, "norm");
    const std::uint8_t* mk = detail::mask_ptr(detail::call_mask("norm", A));
    switch (norm_type) {
        case NormType::Frobenius: norm_launch<NormType::Frobenius>(ctx, A, norms, mk); break;
        case NormType::One: norm_launch<NormType::One>(ctx, A, norms, mk); break;
        case NormType::Inf: norm_launch<NormType::Inf>(ctx, A, norms, mk); break;
        case NormType::Max: norm_launch<NormType::Max>(ctx, A, norms, mk); break;
        case NormType::Spectral: throw batchlas::invalid_argument("norm: Spectral is not a lange norm");
    }
    return ctx.get_event();
}

#define LANGE_NORM_INSTANTIATE(fp) \
    template Event detail::lange_norm<fp, MatrixFormat::Dense>( \
        Queue&, const MatrixView<fp, MatrixFormat::Dense>&, NormType, Span<float_t<fp>>);

LANGE_NORM_INSTANTIATE(float)
LANGE_NORM_INSTANTIATE(double)
LANGE_NORM_INSTANTIATE(std::complex<float>)
LANGE_NORM_INSTANTIATE(std::complex<double>)

}  // namespace batchlas
