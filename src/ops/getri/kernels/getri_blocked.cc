// SPDX-License-Identifier: MIT
// Native batched GETRI. With A = F^{-1} L U (F the interchange sequence applied
// FORWARDS), A^-1 = U^-1 L^-1 F: set C := F, then two ROUTED triangular solves.
// F is traced straight into C from ipiv, so there is no permutation kernel, no
// perm[] array and no workspace. Auto takes it only where selection prefers it.
// evidence: docs/perf/lu.md#getri-window-evidence

#include <src/ops/getri/getri_native.hh>
#include <src/kernels/common/launch.hh>

#include <src/select/grid_chunk.hh>
#include <src/sycl/device_scalar.hh>
#include <src/queue.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

#include <batchlas/device.hh>
#include <batchlas/util/mempool.hh>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace batchlas {
namespace ops::getri {

namespace {

template <typename Scalar> class GetriZeroKernel;
template <typename Scalar> class GetriPermKernel;

// C := 0 over the LOGICAL n x n x batch region only: C may be a view into a
// larger buffer, so a stride*batch fill would corrupt padding or a neighbour.
template <typename Scalar>
Event getri_zero_c_launch(Queue& ctx, Scalar* c_ptr, int ldc, int stride_c,
                          int n, int batch, const std::uint8_t* mask) {
    using DM = sycl_device::DevMap<Scalar>;
    using D = typename DM::type;
    static_assert(sizeof(D) == sizeof(Scalar), "device scalar must be layout-compatible");

    D* const cp = reinterpret_cast<D*>(c_ptr);
    const std::size_t elems = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);

    ctx->submit([&](sycl::handler& h) {
        batchlas::impl::parallel_for<GetriZeroKernel<Scalar>>(h,
            sycl::range<2>(static_cast<std::size_t>(batch), elems),
            [=](sycl::item<2> it) {
                const int b = static_cast<int>(it.get_id(0));
                if (mask != nullptr && mask[b] == 0) return;  // I3
                const std::size_t e = it.get_id(1);
                const int r = static_cast<int>(e % static_cast<std::size_t>(n));
                const int c = static_cast<int>(e / static_cast<std::size_t>(n));
                cp[static_cast<std::ptrdiff_t>(b) * stride_c +
                   static_cast<std::ptrdiff_t>(c) * ldc + r] = D{};
            });
    });
    return ctx.get_event();
}

// C := F (the ones of the permutation matrix) and, if requested, info. One
// work-group per matrix, because info is a min-reduction over the diagonal.
template <typename Scalar>
Event getri_perm_launch(Queue& ctx,
                        const Scalar* a_ptr, int lda, int stride_a,
                        Scalar* c_ptr, int ldc, int stride_c,
                        int n, int batch,
                        const int64_t* piv, int piv_stride,
                        int32_t* info_ptr, bool want_info,
                        int wg, const std::uint8_t* mask) {
    using DM = sycl_device::DevMap<Scalar>;
    using D = typename DM::type;
    static_assert(sizeof(D) == sizeof(Scalar), "device scalar must be layout-compatible");

    const D* const ap = reinterpret_cast<const D*>(a_ptr);
    D* const cp = reinterpret_cast<D*>(c_ptr);

    ctx->submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> slot(sycl::range<1>(1), h);
        batchlas::impl::parallel_for<GetriPermKernel<Scalar>>(h,
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(batch) *
                                             static_cast<std::size_t>(wg)),
                              sycl::range<1>(static_cast<std::size_t>(wg))),
            [=](sycl::nd_item<1> it) {
                const int b = static_cast<int>(it.get_group_linear_id());
                if (mask != nullptr && mask[b] == 0) return;  // I1: before the first barrier
                const device::RtGroup<> ex(it);
                const auto info = device::atomic_min_slot(&slot[0]);

                info.reset(ex);
                ex.barrier(device::Mem::Global);

                const auto ipiv = device::vec(piv + static_cast<std::ptrdiff_t>(b) * piv_stride, n);
                const auto a = device::mat_wide(ap + static_cast<std::ptrdiff_t>(b) * stride_a, n, n, lda);
                const auto c = device::mat_wide(cp + static_cast<std::ptrdiff_t>(b) * stride_c, n, n, ldc);

                device::for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
                    // F[i, perm[i]] = 1: i walked back through the interchanges from the LAST to
                    // the first; each is its own inverse, so only the ORDER reverses.
                    c(i, device::laswp_index<device::Direct::Backward>(ipiv, 0, n, i)) = device::Arith<D>::one();
                    // EXACT zero, no epsilon: ?GETRI reports the first U(i,i) that is a true
                    // binary zero, not |u| < eps. 1-BASED, LAPACK info.
                    if (want_info && device::Arith<D>::is_zero(a(i, i))) info.offer(i + 1);
                });

                if (want_info) {
                    ex.barrier(device::Mem::Global);
                    if (ex.leader()) info_ptr[b] = static_cast<int32_t>(info.or_zero());
                }
            });
    });
    return ctx.get_event();
}

}  // namespace

// No workspace. Called from a layout function under mempool's measuring(), so it
// must not dereference A.data_ptr().
template <typename Scalar>
std::size_t getri_blocked_buffer_size(Queue&, const MatrixView<Scalar, MatrixFormat::Dense>&) {
    return 0;
}

template <typename Scalar>
Event getri_blocked_dispatch(Queue& ctx,
                             const MatrixView<Scalar, MatrixFormat::Dense>& A,
                             const MatrixView<Scalar, MatrixFormat::Dense>& C,
                             Span<int64_t> pivots,
                             Span<std::byte> workspace,
                             Span<int32_t> info_out,
                             GetriSolveTrsm<Scalar> solve_trsm) {
    static_cast<void>(workspace);   // this arm needs none

    const int n = static_cast<int>(A.rows());
    const int batch = static_cast<int>(A.batch_size());

    // can_run(Blocked) in src/ops/getri/getri.cc is re-applied, bar its pivot-format
    // (Backend) clause, which this Backend-free driver cannot see: it is reachable
    // without choose(), and R3 requires the two to agree.
    // Sub-group 32: this file's kernels need none; the routed trsm does.
    const auto dev = native::require_launchable(ctx, "getri_blocked", A, {.square = true}, C);

    // Not in can_run: getri's choice is a function of A alone, so C is checked here.
    if (C.rows() != n || C.cols() != n) {
        throw batchlas::invalid_argument("getri_blocked: C must be square of A's order");
    }
    if (C.batch_size() != A.batch_size()) {
        throw batchlas::invalid_argument("getri_blocked: A and C must agree on batch size");
    }
    if (C.data_ptr() == A.data_ptr()) {
        // Aliasing is fatal, not merely unsupported: C is zeroed before the solves
        // read A's triangles.
        throw batchlas::invalid_argument(
            "getri_blocked: in-place (C aliasing A) is not supported, as it is not by "
            "cublas<t>getriBatched");
    }

    if (pivots.size() < static_cast<std::size_t>(n) * static_cast<std::size_t>(batch)) {
        throw batchlas::invalid_argument("getri_blocked: pivot span is shorter than n * batch");
    }
    if (!solve_trsm) {
        throw batchlas::invalid_argument(
            "getri_blocked: the solve seam is empty. Inject the public batchlas::trsm "
            "(the facade does; a direct caller must too) -- this driver deliberately has "
            "no native fallback, so that kernel selection, and not this file, chooses the trsm "
            "candidate.");
    }

    // 1-BASED int64, the format every getrf route writes (vendor adapters widen), so getri
    // routes independently of getrf.

    const bool want_info = info_out.size() >= static_cast<std::size_t>(batch);

    // wg is derived from n for portability, not speed (docs/perf/lu.md#lu-negative-results).
    const int max_wg = static_cast<int>(dev.get_property(DeviceProperty::MAX_WORK_GROUP_SIZE));
    int wg = 32;
    while (wg < n && wg < 256) wg <<= 1;
    while (wg > max_wg && wg > 32) wg >>= 1;

    // Inactive items keep C and info untouched; the solves take the masked A and C.
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(batchlas::detail::call_mask("getri_blocked", A, C));
    // A plain range with the batch in front: past the grid the launch fails (known-defects #21).
    const int part = select::grid_capped_chunk(ctx, batch, batch);
    for (int first = 0; first < batch; first += part) {
        (void)getri_zero_c_launch<Scalar>(ctx, C.data_ptr() + static_cast<std::ptrdiff_t>(first) * C.stride(), C.ld(),
                                          C.stride(), n, std::min(part, batch - first), mask ? mask + first : nullptr);
    }
    // In-order queues give the ordering for free; an out-of-order one does not.
    if (!ctx.in_order()) ctx.wait();

    (void)getri_perm_launch<Scalar>(ctx, A.data_ptr(), A.ld(), A.stride(),
                                    C.data_ptr(), C.ld(), C.stride(),
                                    n, batch, pivots.data(), /*piv_stride=*/n,
                                    want_info ? info_out.data() : nullptr, want_info, wg, mask);
    if (!ctx.in_order()) ctx.wait();

    // C := L^-1 C, then C := U^-1 C. alpha comes THIRD in the public trsm.
    (void)solve_trsm(ctx, A, C, Scalar(1), Side::Left, Uplo::Lower,
                     Transpose::NoTrans, Diag::Unit);
    if (!ctx.in_order()) ctx.wait();
    return solve_trsm(ctx, A, C, Scalar(1), Side::Left, Uplo::Upper,
                      Transpose::NoTrans, Diag::NonUnit);
}

#define BATCHLAS_GETRI_INSTANTIATE(T)                                                      \
    template std::size_t getri_blocked_buffer_size<T>(                                     \
        Queue&, const MatrixView<T, MatrixFormat::Dense>&);                                \
    template Event getri_blocked_dispatch<T>(                                              \
        Queue&, const MatrixView<T, MatrixFormat::Dense>&,                                 \
        const MatrixView<T, MatrixFormat::Dense>&,                                         \
        Span<int64_t>, Span<std::byte>, Span<int32_t>, GetriSolveTrsm<T>);

BATCHLAS_GETRI_INSTANTIATE(float)
BATCHLAS_GETRI_INSTANTIATE(double)
BATCHLAS_GETRI_INSTANTIATE(std::complex<float>)
BATCHLAS_GETRI_INSTANTIATE(std::complex<double>)

#undef BATCHLAS_GETRI_INSTANTIATE

}  // namespace ops::getri
}  // namespace batchlas
