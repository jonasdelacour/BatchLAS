// SPDX-License-Identifier: MIT
#include <batchlas/blas/extra.hh>
#include <batchlas/blas/functions/syev.hh>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <src/util/batch_mask.hh>
#include <src/linalg-impl.hh>
#include <src/queue.hh>
#include <src/util/lange_norm.hh>
#include <src/util/spectral_values.hh>

namespace batchlas {
template <Backend B, typename Scalar> struct NormSpectralKernel;

template <Backend B, typename Scalar>
Event norm_spectral_vendor_impl(Queue& ctx,
                               const MatrixView<Scalar, MatrixFormat::Dense>& A,
                               const Span<float_t<Scalar>> norms) {
    if (A.rows() != A.cols()) {
        throw batchlas::invalid_argument("norm: Spectral norm requires square matrices");
    }

    using Real = typename base_type<Scalar>::type;
    const int n = A.rows();
    const int batch_size = A.batch_size();

    const auto mask = detail::call_mask("norm", A);
    const std::uint8_t* mk = detail::mask_ptr(mask);
    const bool masked = mk != nullptr;  // a captured null pointer can read as non-null on AdaptiveCpp Metal
    Matrix<Scalar, MatrixFormat::Dense> A_copy_store(A.rows(), A.cols(), A.batch_size(), A.ld(), A.stride());
    // The scratch copy carries the mask, so the copy, the check and the solver skip the same items.
    const auto A_copy = A_copy_store.view().with_batch_mask(mask);
    Event copy_e = MatrixView<Scalar, MatrixFormat::Dense>::copy(ctx, A_copy, A);
    ctx.enqueue(copy_e);
    UnifiedVector<std::int32_t> broken_items(static_cast<size_t>(batch_size));
    const auto broken = broken_items.to_span();
    const bool hermitian = detail::is_hermitian(ctx, A_copy, broken);

    UnifiedVector<Real> eigenvalues(static_cast<size_t>(batch_size) * n);
    auto eigen_span = eigenvalues.to_span();
    UnifiedVector<std::int32_t> statuses(static_cast<size_t>(batch_size));
    const auto info = statuses.to_span();

    auto workspace = ctx.workspace(
        detail::spectral_values_buffer_size<B, Scalar>(ctx, A_copy, eigen_span, hermitian));
    Event e = detail::spectral_values<B, Scalar>(ctx, A_copy, eigen_span, hermitian, workspace.span(),
                                                  info);
    ctx.enqueue(e);

    ctx->parallel_for<NormSpectralKernel<B, Scalar>>(sycl::range<1>(static_cast<size_t>(batch_size)),
                                                     [=](sycl::id<1> idx) {
        const size_t b = idx[0];
        if (masked && !mk[b]) return;
        // Hand-written, not an absrange op: behind any call boundary this loop's blocks are laid out after the
        // body, PTX gets the opposite latch polarity and ptxas unrolls it 4x more (LDG 14 -> 70).
        const Real* eig = eigen_span.data() + b * n;
        Real max_val = Real(0);
        for (int i = 0; i < n; ++i) {
            max_val = sycl::fmax(max_val, sycl::fabs(eig[i]));
        }
        const bool failed = n > 0 && (broken[b] != 0 || info[b] != 0);
        norms[b] = failed ? std::numeric_limits<Real>::quiet_NaN() : max_val;
    });

    // A_copy, eigenvalues, both status arrays and the workspace lease die with this frame: finish before they do.
    ctx.wait();
    return ctx.get_event();
}

template <typename Scalar>
Event norm_spectral_impl(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         const Span<float_t<Scalar>> norms) {
    const auto dev = ctx.device();
    const bool is_gpu = dev.type == DeviceType::GPU;
    const auto vendor = dev.get_vendor();

#if BATCHLAS_HAS_CUDA_BACKEND
    if (is_gpu && vendor == Vendor::NVIDIA) {
        return norm_spectral_vendor_impl<Backend::CUDA>(ctx, A, norms);
    }
#endif

#if BATCHLAS_HAS_ROCM_BACKEND
    if (is_gpu && vendor == Vendor::AMD) {
        return norm_spectral_vendor_impl<Backend::ROCM>(ctx, A, norms);
    }
#endif

#if BATCHLAS_HAS_SYCL_BACKEND
    if (is_gpu && ctx.backend() == Backend::SYCL) {
        if constexpr (detail::is_fp64_scalar_v<Scalar> && !BATCHLAS_HAS_DEVICE_FP64) {
            detail::throw_no_device_fp64(ctx, "norm");
        } else {
            return norm_spectral_vendor_impl<Backend::SYCL>(ctx, A, norms);
        }
    }
#endif

#if BATCHLAS_HAS_HOST_BACKEND
    return norm_spectral_vendor_impl<Backend::NETLIB>(ctx, A, norms);
#else
    throw batchlas::unsupported("norm: Spectral norm requires a vendor backend (CUDA/ROCM/NETLIB)");
#endif
}

template <typename Scalar, MatrixFormat MF>
Event norm(Queue& ctx,
          const MatrixView<Scalar, MF>& A,
          const NormType norm_type,
          const Span<float_t<Scalar>> norms) {
    (void)detail::call_mask("norm", A);
    detail::require_device_fp64<Scalar>(ctx, "norm");
    if (norm_type == NormType::Spectral) {
        if constexpr (MF != MatrixFormat::Dense) {
            throw batchlas::unsupported("norm: Spectral norm only supported for dense matrices");
        } else {
            return norm_spectral_impl(ctx, A, norms);
        }
    }
    return detail::lange_norm(ctx, A, norm_type, norms);
}

template <typename Scalar, MatrixFormat MF>
UnifiedVector<float_t<Scalar>> norm(Queue& ctx,
                      const MatrixView<Scalar, MF>& A,
                      const NormType norm_type) {
    (void)detail::call_mask("norm", A);
    detail::require_device_fp64<Scalar>(ctx, "norm");
    // Allocate memory for the results
    UnifiedVector<float_t<Scalar>> norms(A.batch_size());
    if (norm_type == NormType::Spectral) {
        if constexpr (MF != MatrixFormat::Dense) {
            throw batchlas::unsupported("norm: Spectral norm only supported for dense matrices");
        } else {
            norm_spectral_impl(ctx, A, norms.to_span()).wait();
        }
    } else {
        detail::lange_norm(ctx, A, norm_type, norms.to_span()).wait();
    }
    return norms;
}

#define NORM_INSTANTIATE(fp, fmt) \
template Event norm<fp, fmt>(\
    Queue&, \
    const MatrixView<fp, fmt>&, \
    const NormType, \
    const Span<float_t<fp>>);\
template UnifiedVector<float_t<fp>> norm<fp, fmt>(\
    Queue&, \
    const MatrixView<fp, fmt>&, \
    const NormType);

NORM_INSTANTIATE(float, MatrixFormat::Dense)
NORM_INSTANTIATE(double, MatrixFormat::Dense)
NORM_INSTANTIATE(std::complex<float>, MatrixFormat::Dense)
NORM_INSTANTIATE(std::complex<double>, MatrixFormat::Dense)

}  // namespace batchlas
