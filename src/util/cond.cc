// SPDX-License-Identifier: MIT
#include <batchlas/blas/extra.hh>
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/extensions.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>
#include <batchlas/util/mempool.hh>
#include <complex>
#include <limits>
#include <type_traits>
#include <src/queue.hh>
namespace batchlas {
template <Backend B, typename Scalar>
struct CondSpectralKernel;

// Sized and run through the same public syev, so the buffer and the call cannot disagree.
template <Backend B, typename Scalar>
size_t cond_syev_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                             const Span<typename base_type<Scalar>::type> eig) {
    // The public syev, so selection decides vendor vs native (a vendor-free build has no vendor).
    return syev_buffer_size<B, Scalar>(ctx, A, eig, JobType::NoEigenVectors, Uplo::Lower);
}

template <Backend B, typename Scalar>
Event cond_spectral_impl(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         const Span<Scalar> conds,
                         const Span<std::byte> workspace) {
                    if (A.rows() != A.cols()) {
                        throw batchlas::invalid_argument("cond: Spectral norm requires square symmetric/Hermitian matrices");
                    }

                    using Real = typename base_type<Scalar>::type;
                    const int n = A.rows();
                    const int batch_size = A.batch_size();

                    const auto mask = detail::call_mask("cond", A);
                    const std::uint8_t* mk = detail::mask_ptr(mask);
                    const bool masked = mk != nullptr;  // a captured null pointer can read as non-null on AdaptiveCpp Metal
                    auto pool = BumpAllocator(workspace);
                    auto A_buf = pool.allocate<Scalar>(ctx, A.data().size());
                    auto A_ptrs = pool.allocate<Scalar*>(ctx, A.batch_size());
                    auto A_copy = MatrixView<Scalar, MatrixFormat::Dense>(A_buf.data(),
                                                                          A.rows(), A.cols(), A.ld(), A.stride(), A.batch_size(),
                                                                          A_ptrs.data())
                                      .with_batch_mask(mask);

                    Event copy_e = MatrixView<Scalar, MatrixFormat::Dense>::copy(ctx, A_copy, A);
                    ctx.enqueue(copy_e);

                    if constexpr (std::is_same_v<Scalar, std::complex<float>> || std::is_same_v<Scalar,
                                  std::complex<double>>) {
                        A_copy.hermitize(ctx, Uplo::Lower).wait();
                    } else {
                        A_copy.symmetrize(ctx, Uplo::Lower).wait();
                    }

                    auto eig = pool.allocate<Real>(ctx, static_cast<size_t>(batch_size) * n);
                    auto eig_span = Span<Real>(eig.data(), eig.size());

                    auto syev_ws = pool.allocate<std::byte>(ctx, cond_syev_buffer_size<B,
                                                            Scalar>(ctx, A_copy, eig_span));
                    Event e = syev<B, Scalar>(ctx, A_copy, eig_span, JobType::NoEigenVectors, Uplo::Lower, syev_ws);
                    ctx.enqueue(e);

                    ctx->parallel_for<CondSpectralKernel<B, Scalar>>(sycl::range<1>(static_cast<size_t>(batch_size)), [=](sycl::id<1> idx) {
                        const size_t b = idx[0];
                        if (masked && !mk[b]) return;
                        if (n == 0) {
                            conds[b] = Scalar(0);  // what the other norms give an empty matrix
                            return;
                        }
                        const Real* ev = eig_span.data() + b * n;
                        Real max_v = sycl::fabs(ev[0]);
                        Real min_v = max_v;
                        for (int i = 1; i < n; ++i) {
                            const Real v = sycl::fabs(ev[i]);
                            max_v = sycl::fmax(max_v, v);
                            min_v = sycl::fmin(min_v, v);
                        }
                        const Real ratio = (min_v == Real(0)) ? std::numeric_limits<Real>::infinity() : (max_v / min_v);
                        conds[b] = static_cast<Scalar>(ratio);
                    });

                    return ctx.get_event();
                }

template <Backend B, typename Real>
Event cond_impl(Queue& ctx,
                const MatrixView<Real, MatrixFormat::Dense>& A,
                const NormType norm_type,
                const Span<Real> conds,
                const Span<std::byte> workspace) {
                    if (norm_type == NormType::Spectral) {
                        return cond_spectral_impl<B>(ctx, A, conds, workspace);
                    }
                    const auto mask = detail::call_mask("cond", A);
                    const std::uint8_t* mk = detail::mask_ptr(mask);
                    const bool masked = mk != nullptr;  // a captured null pointer can read as non-null on AdaptiveCpp Metal
                    auto pool = BumpAllocator(workspace);
                    auto Ainv = MatrixView<Real, MatrixFormat::Dense>(pool.allocate<Real>(ctx, A.data().size()).data(),
                                                                 A.rows(), A.cols(), A.ld(), A.stride(), A.batch_size(),
                                                                 pool.allocate<Real*>(ctx, A.batch_size()).data())
                                    .with_batch_mask(mask);

                    auto inv_workspace = pool.allocate<std::byte>(ctx, inv_buffer_size<B>(ctx, A));
                    auto A_norms = pool.allocate<Real>(ctx, A.batch_size());
                    auto A_inv_norms = pool.allocate<Real>(ctx, A.batch_size());

                    // (void) on an Event: deliberate. This Queue is in-order, so the next submission
                    // is already ordered after this one and the Event carries nothing the caller needs.
                    (void)inv<B>(ctx, A, Ainv, inv_workspace);

                    (void)norm(ctx, Ainv, norm_type, A_inv_norms);
                    (void)norm(ctx, A, norm_type, A_norms);
                    ctx->parallel_for(A.batch_size(), [=](size_t i) {
                        if (masked && !mk[i]) return;
                        conds[i] = A_inv_norms[i] * A_norms[i];
                    });
                    return ctx.get_event();
                }

// Memory passed from outside
template <Backend B, typename Real, MatrixFormat MF>
    requires RealScalar<Real>
Event cond(Queue& ctx,
            const MatrixView<Real, MF>& A,
            const NormType norm_type,
            const Span<Real> conds,
            const Span<std::byte> workspace) {
    (void)detail::call_mask("cond", A);
    return cond_impl<B>(ctx, A, norm_type, conds, workspace);
}

template <Backend B, typename T, MatrixFormat MF>
    requires RealScalar<T>
size_t cond_buffer_size(Queue& ctx,
                        const MatrixView<T, MF>& A,
                        const NormType norm_type) {
    (void)detail::call_mask("cond", A);
    if (norm_type == NormType::Spectral) {
        if constexpr (MF != MatrixFormat::Dense) {
            throw batchlas::unsupported("cond: Spectral norm only supported for dense symmetric/Hermitian matrices");
        } else {
            using Real = typename base_type<T>::type;
            const size_t eig_size = static_cast<size_t>(A.rows()) * A.batch_size();
            const size_t syev_ws = cond_syev_buffer_size<B, T>(ctx, A, Span<Real>(nullptr, eig_size));
            return  BumpAllocator::allocation_size<T>(ctx, A.data().size()) +
                    BumpAllocator::allocation_size<T*>(ctx, A.batch_size()) +
                    BumpAllocator::allocation_size<Real>(ctx, eig_size) +
                    BumpAllocator::allocation_size<std::byte>(ctx, syev_ws) +
                    BumpAllocator::allocation_size<T>(ctx, A.batch_size());
        }
    }
    return  BumpAllocator::allocation_size<std::byte>(ctx, inv_buffer_size<B>(ctx, A)) +
            BumpAllocator::allocation_size<T>(ctx, A.batch_size()) * 2 + // For norms
            BumpAllocator::allocation_size<T>(ctx, A.data().size()) + // For Ainv
            BumpAllocator::allocation_size<T*>(ctx, A.batch_size()) + // For data_ptrs
            BumpAllocator::allocation_size<T>(ctx, A.batch_size()); // For conds
}

// Convenience function which allocates and returns the results stored in an array.
template <Backend B, typename Real, MatrixFormat MF>
    requires RealScalar<Real>
UnifiedVector<Real> cond(Queue& ctx,
                         const MatrixView<Real, MF>& A,
                         const NormType norm_type) {
    (void)detail::call_mask("cond", A);
    UnifiedVector<Real> conds(A.batch_size());
    auto workspace = ctx.workspace(cond_buffer_size<B>(ctx, A, norm_type));
    cond_impl<B>(ctx, A, norm_type, conds.to_span(), workspace.span()).wait();
    return conds;
}

#define COND_INSTANTIATE(back, fp, fmt) \
template Event cond<back, fp, fmt>(\
    Queue&, \
    const MatrixView<fp, fmt>&, \
    const NormType, \
    const Span<fp>, \
    const Span<std::byte>);\
template UnifiedVector<fp> cond<back, fp, fmt>(\
    Queue&, \
    const MatrixView<fp, fmt>&, \
    const NormType);\
template size_t cond_buffer_size<back, fp, fmt>(\
    Queue&, \
    const MatrixView<fp, fmt>&, \
    const NormType);

#define COND_INSTANTIATE_FOR_TYPE(back, fp) \
    COND_INSTANTIATE(back, BATCHLAS_UNPAREN fp, MatrixFormat::Dense)

BATCHLAS_INSTANTIATE_REAL_ALL_BACKENDS(COND_INSTANTIATE_FOR_TYPE)

}  // namespace batchlas
