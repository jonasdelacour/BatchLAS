// SPDX-License-Identifier: MIT
// geev's native kernel: hqr.hh's algorithm, one work-group per matrix. The working copy is in local
// memory when it fits; a larger matrix is reduced in place in A, which geev may destroy.
// evidence: docs/algorithms/geev.md

#include <src/ops/geev/geev_native.hh>
#include <src/ops/geev/kernels/hqr.hh>

#include <src/kernels/common/info_span.hh>
#include <src/queue.hh>
#include <src/sycl/local_mem.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

#include <batchlas/error.hh>

#include <algorithm>
#include <cstddef>
#include <string>

namespace batchlas::ops::geev {

template <typename Scalar, device::Mem Where> class GeevWgKernel;

namespace {

constexpr std::size_t kReserve = 2048;  // bytes of local memory the reductions keep for themselves

template <typename Scalar> using Dev = typename sycl_device::DevMap<Scalar>::type;

// AdaptiveCpp builds the kernel (1 to 2 s) for every new local memory size, so nearby orders share one:
// at least 256 elements, powers of two to 512, then four steps per doubling. Elsewhere the exact size.
std::size_t shared_extent(std::size_t need, std::size_t most) {
    if (!BATCHLAS_SYCL_IMPL_ACPP) return need;
    std::size_t p = 256;
    while (p < need) p *= 2;
    const std::size_t step = p <= 512 ? p : p / 8;
    return std::max(need, std::min((need + step - 1) / step * step, most));
}

// Lanes per matrix. Doubles stay narrow: where they are slow, wide groups cost up to 2.3 times, and
// where they are not, narrow ones lose what float loses, 1.4 times. evidence: docs/algorithms/geev.md#geev-timing
template <typename Scalar> constexpr int width_for(int n) {
    if (sizeof(typename base_type<Scalar>::type) == 8) return n <= 128 ? 32 : 64;
    return n <= 48 ? 32 : n < 96 ? 64 : 128;
}

template <typename Scalar, device::Mem Where>
void launch(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
            Cx<typename base_type<Scalar>::type>* w, std::int32_t* info, const std::uint8_t* mask, int wg,
            std::size_t extent) {
    using D = Dev<Scalar>;
    using R = typename base_type<Scalar>::type;
    constexpr bool local = Where == device::Mem::Local;
    const int n = static_cast<int>(A.rows());
    const std::ptrdiff_t lda = A.ld(), stride = A.stride();
    const std::ptrdiff_t lds = n | 1;  // odd: neighbouring lanes along a row or a column hit different banks
    D* const ap = reinterpret_cast<D*>(A.data_ptr());
    const bool masked = mask != nullptr;
    ctx->submit([&](sycl::handler& h) {
        sycl::local_accessor<D, 1> slm(sycl::range<1>(extent), h);
        batchlas::impl::parallel_for<GeevWgKernel<Scalar, Where>>(
            h, sycl::nd_range<1>(static_cast<std::size_t>(A.batch_size()) * wg, wg), [=](sycl::nd_item<1> it) {
                const auto b = static_cast<std::ptrdiff_t>(it.get_group(0));
                if (masked && mask[b] == 0) return;
                const device::RtGroup<> g(it);
                D* const src = ap + b * stride;
                D* work = src;
                if constexpr (local) work = &slm[0];
                const Hqr<D, Where> H{g, g.lid(), g.width(), work, local ? lds : lda, w + b * n, n};
                R norm = 0;
                for (std::ptrdiff_t k = H.lid; k < static_cast<std::ptrdiff_t>(n) * n; k += H.width) {
                    const int i = static_cast<int>(k % n), j = static_cast<int>(k / n);
                    const D x = src[i + j * lda];
                    if constexpr (local) H.S(i, j) = x;
                    norm = dev_isfinite(x) ? sycl::fmax(norm, cabs1(x)) : std::numeric_limits<R>::infinity();
                }
                norm = H.max(norm);
                H.sync();
                const int st = H.run(norm);
                if (H.lid == 0) detail::info_store(info, b, st);
            });
    });
}

}  // namespace

template <typename Scalar>
std::size_t geev_wg_buffer_size(Queue&, const MatrixView<Scalar, MatrixFormat::Dense>&) { return 0; }

template <typename Scalar>
Event geev_wg_dispatch(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                       Span<std::complex<typename base_type<Scalar>::type>> eigenvalues, Span<std::byte>,
                       Span<std::int32_t> info) {
    using R = typename base_type<Scalar>::type;
    const int n = static_cast<int>(A.rows());
    if (n < 1 || A.cols() != n || A.batch_size() < 1)
        throw batchlas::invalid_argument("geev_wg: A must be square with n >= 1 and batch >= 1");
    if (A.is_heterogeneous()) throw batchlas::invalid_argument("geev_wg: heterogeneous batch is not supported");
    const int max_wg = static_cast<int>(ctx.device().get_property(DeviceProperty::MAX_WORK_GROUP_SIZE));
    if (max_wg < kGeevWgMin) throw batchlas::unsupported("geev_wg: needs a work-group of 32");
    const int wg = std::min(max_wg / 32 * 32, width_for<Scalar>(n));
    auto* const w = reinterpret_cast<Cx<R>*>(eigenvalues.data());
    std::int32_t* const st = detail::info_ptr(info, A.batch_size());
    const std::uint8_t* const mask = detail::mask_ptr(detail::call_mask("geev_wg", A));
    const std::size_t need = static_cast<std::size_t>(n | 1) * n;
    const std::size_t bytes = impl::local_mem_bytes(ctx->get_device(), wg);
    const std::size_t most = bytes > kReserve ? (bytes - kReserve) / sizeof(Scalar) : 0;
    if (need <= most) launch<Scalar, device::Mem::Local>(ctx, A, w, st, mask, wg, shared_extent(need, most));
    else launch<Scalar, device::Mem::Global>(ctx, A, w, st, mask, wg, 1);
    return ctx.get_event();
}

#define GEEV_WG_INSTANTIATE(fp)                                                                                    \
    template Event geev_wg_dispatch<BATCHLAS_UNPAREN fp>(                                                          \
        Queue&, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&,                                       \
        Span<std::complex<typename base_type<BATCHLAS_UNPAREN fp>::type>>, Span<std::byte>, Span<std::int32_t>);   \
    template std::size_t geev_wg_buffer_size<BATCHLAS_UNPAREN fp>(                                                 \
        Queue&, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&);
BATCHLAS_FOR_EACH_SCALAR_TYPE(GEEV_WG_INSTANTIATE)
#undef GEEV_WG_INSTANTIATE

}  // namespace batchlas::ops::geev
