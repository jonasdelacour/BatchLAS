// SPDX-License-Identifier: MIT
// cuSOLVER sytrf, the vendor arm of the sytrf op. cuSOLVER 13.2 offers the legacy cusolverDn<t>sytrf
// (int32 ipiv, LAPACK's convention, one matrix per call) and the 64-bit cusolverDnXsytrs (int64 ipiv);
// there is no Xsytrf and no batched sytrf, so this is a per-item loop on one stream with one shared
// work buffer, into int32 scratch widened after (pivot_width.hh). evidence: docs/perf/sytrf.md#sytrf-vendor

#include <src/linalg-impl.hh>
#include <src/queue.hh>
#include <batchlas/util/mempool.hh>
#include <batchlas/blas/functions/sytrf.hh>
#include <src/util/template-instantiations.hh>
#include <src/util/batch_mask.hh>
#include <src/backends/pivot_width.hh>

#include <complex>

namespace batchlas::backend {

namespace {

template <Backend B, typename Scalar>
int sytrf_lwork(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    static LinalgHandle<B> handle;
    handle.setStream(ctx);
    int lwork = 0;
    call_backend<Scalar, BackendLibrary::CUSOLVER, B>(cusolverDnSsytrf_bufferSize, cusolverDnDsytrf_bufferSize,
                                                      cusolverDnCsytrf_bufferSize, cusolverDnZsytrf_bufferSize, handle,
                                                      A.rows(), A.data_ptr(), A.ld(), &lwork);
    return lwork < 1 ? 1 : lwork;
}

template <typename Scalar>
struct SytrfVendorLayout {
    Span<Scalar> work;
    Span<int32_t> info;
    Span<int32_t> piv;
};

template <Backend B, typename Scalar>
SytrfVendorLayout<Scalar> sytrf_vendor_layout(Queue& ctx, BumpAllocator& pool, const MatrixView<Scalar,
                                              MatrixFormat::Dense>& A,
                                              Span<int32_t> info_out) {
    SytrfVendorLayout<Scalar> l;
    l.work = pool.allocate<Scalar>(ctx, static_cast<size_t>(sytrf_lwork<B, Scalar>(ctx, A)));
    const auto batch = static_cast<size_t>(A.batch_size());
    l.info = info_out.size() >= batch ? info_out : pool.allocate<int32_t>(ctx, batch);
    l.piv = ::batchlas::detail::pivot_scratch(ctx, pool, static_cast<size_t>(A.rows()), batch);
    return l;
}

}  // namespace

template <Backend B, typename Scalar>
size_t sytrf_vendor_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo /*uplo*/) {
    return workspace_bytes([&](BumpAllocator& p) { return sytrf_vendor_layout<B, Scalar>(ctx, p, A,
                                                                                         Span<int32_t>{}); });
}

template <Backend B, typename Scalar>
Event sytrf_vendor(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo uplo, Span<int64_t> pivots,
                   Span<std::byte> workspace, Span<int32_t> info_out) {
    ::batchlas::detail::refuse_batch_mask<Scalar>(Op::sytrf, "sytrf_vendor", B, A);
    static LinalgHandle<B> handle;
    BumpAllocator pool(workspace);
    const auto l = sytrf_vendor_layout<B, Scalar>(ctx, pool, A, info_out);
    const int lwork = static_cast<int>(l.work.size());
    int* const piv = l.piv.data();
    const auto view = A;
    impl::run_native<impl::Native::Cuda>(*ctx, [=](auto stream) mutable {
        handle.setStream(stream);
        const int n = view.rows();
        for (int b = 0; b < view.batch_size(); ++b) {
            call_backend<Scalar, BackendLibrary::CUSOLVER, B>(cusolverDnSsytrf, cusolverDnDsytrf, cusolverDnCsytrf,
                                                              cusolverDnZsytrf, handle, uplo, n,
                                                              view.data_ptr() + static_cast<size_t>(b) * view.stride(),
                                                              view.ld(), piv + static_cast<size_t>(b) * n,
                                                              l.work.data(), lwork, l.info.data() + b);
        }
    });
    return ::batchlas::detail::widen_pivots(ctx, l.piv, pivots, static_cast<size_t>(A.rows()),
                                            static_cast<size_t>(A.batch_size()));
}

// ONLY `backend::*_vendor` rows. evidence: docs/design/runtime-internals.md#runtime-internals-vendor-tus-instantiate-only-vendor-symbols
#define CUSOLVER_SYTRF_OPS(B, fp)                                  \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, sytrf_vendor)           \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, sytrf_vendor_buffer_size)
BATCHLAS_FOR_EACH_SCALAR_TYPE_1(CUSOLVER_SYTRF_OPS, Backend::CUDA)
#undef CUSOLVER_SYTRF_OPS

}  // namespace batchlas::backend
