// SPDX-License-Identifier: MIT
// Native batched GETRI in one launch, one matrix per work-group, all in local memory; item t solves one
// column alone, so the solves need no barrier. The inverse X takes half a matrix beyond the factors: its
// upper half overwrites L once the forward solves are done, which lets more groups share an SM. With
// A^-1 = U^-1 L^-1 F, item t takes the column of F whose 1 is in row t: L^-1 e_t is zero above row t,
// so a sub-group starts at its own first row. evidence: docs/perf/lu.md#getri-fused

#include <src/ops/getri/getri_native.hh>
#include <src/kernels/common/launch.hh>

#include <src/queue.hh>
#include <src/sycl/device_scalar.hh>
#include <src/util/batch_mask.hh>
#include <src/util/resident_capacity.hh>

#include <batchlas/device.hh>

#include <sycl/sycl.hpp>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>

namespace batchlas {
namespace ops::getri {

namespace {

template <typename Scalar> class GetriFusedKernel;

// Rows solved together: one pass over the solved rows feeds R dots, held in registers.
template <typename Scalar> inline constexpr int kFusedRows = sizeof(typename base_type<Scalar>::type) < 8 ? 8 : 4;

template <typename Scalar> constexpr int fused_padded_rows(int n) {
    return (n + kFusedRows<Scalar> - 1) / kFusedRows<Scalar> * kFusedRows<Scalar>;
}

// The factors, padded rows x n, and the lower half of X, n + 1 rows of an odd width: no bank conflicts.
constexpr int fused_half_width(int n) { return (n + 1) / 2 | 1; }
template <typename Scalar> constexpr std::size_t fused_elems(int n) {
    return static_cast<std::size_t>(fused_padded_rows<Scalar>(n)) * n + static_cast<std::size_t>(n + 1) * fused_half_width(n);
}

}  // namespace

template <typename Scalar>
bool getri_fused_fits(std::int64_t n, std::size_t slm_budget, int max_wg) {
    if (n < 1 || n > 256 || getri_fused_wg(static_cast<int>(n)) > max_wg) return false;
    const int m = static_cast<int>(n);
    return resident::hole_padded(fused_elems<Scalar>(m) * sizeof(Scalar) + (m + 2) * sizeof(int)) <= slm_budget;
}

template <typename Scalar>
Event getri_fused_dispatch(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                           const MatrixView<Scalar, MatrixFormat::Dense>& C, Span<int64_t> pivots, Span<int32_t> info_out) {
    using D = typename sycl_device::DevMap<Scalar>::type;
    using Ar = device::arith_t<device::arith::Fma, D>;
    static_assert(sizeof(D) == sizeof(Scalar), "device scalar must be layout-compatible");
    constexpr int R = kFusedRows<Scalar>;

    const Device dev = native::require_launchable(ctx, "getri_fused", A, {.square = true}, C);
    getri_check_operands<Scalar>("getri_fused", A, C, pivots);
    const int n = A.rows(), batch = A.batch_size(), W = getri_fused_wg(n), nr = fused_padded_rows<Scalar>(n), h = (n + 1) / 2, w = fused_half_width(n);
    const int max_wg = static_cast<int>(dev.get_property(DeviceProperty::MAX_WORK_GROUP_SIZE));
    if (!getri_fused_fits<Scalar>(n, resident::device_slm_budget(device::local_mem_bytes(ctx->get_device(), W)), max_wg))
        throw batchlas::unsupported("getri_fused: order " + std::to_string(n) + " does not fit this device's local memory");

    const D* const ap = reinterpret_cast<const D*>(A.data_ptr());
    D* const cp = reinterpret_cast<D*>(C.data_ptr());
    const std::int64_t* const piv = pivots.data();
    const int lda = A.ld(), ldc = C.ld();
    const std::ptrdiff_t stride_a = A.stride(), stride_c = C.stride();
    std::int32_t* const info_ptr = info_out.size() >= static_cast<std::size_t>(batch) ? info_out.data() : nullptr;
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(batchlas::detail::call_mask("getri_fused", A, C));
    const std::size_t ints = static_cast<std::size_t>(n) + 2;
    const std::size_t elems = (resident::hole_padded(fused_elems<Scalar>(n) * sizeof(D) + ints * sizeof(int)) - ints * sizeof(int)) / sizeof(D);

    (void)ctx->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<D, 1> tile(sycl::range<1>(elems), cgh);
        sycl::local_accessor<int, 1> ints_slm(sycl::range<1>(ints), cgh);  // the columns' items, a division flag, info
        batchlas::impl::parallel_for<GetriFusedKernel<Scalar>>(
            cgh, sycl::nd_range<1>(static_cast<std::size_t>(batch) * W, W), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(32) {
                const int b = static_cast<int>(it.get_group_linear_id());
                if (mask != nullptr && mask[b] == 0) return;  // I1: before the first barrier
                const device::RtGroup<> ex(it);
                const int t = ex.lid();
                const D* const a = ap + b * stride_a;
                const auto LU = tile.template get_multi_ptr<sycl::access::decorated::yes>().get();
                const auto P = LU + static_cast<std::ptrdiff_t>(nr) * n;
                const auto owner = ints_slm.template get_multi_ptr<sycl::access::decorated::yes>().get();
                const auto info = device::atomic_min_slot(&ints_slm[n + 1]);
                // X(i, c), i >= c, folded into P: column c is a strided run of it, or for c >= h a contiguous one.
                const auto lower = [=](int i, int c) BATCHLAS_DEVICE_BODY { return c < h ? P + (i + 1) * w + c : P + (c - h) * w + i - h; };

                if (ex.leader()) owner[n] = 0;
                info.reset(ex);
                ex.barrier(device::Mem::Local);
                // Every W-th element in column order: a sub-group's loads are contiguous.
                const auto each_element = [&](const auto& f) BATCHLAS_DEVICE_BODY {
                    for (int r = t % n, c = t / n; c < n;) {
                        f(r, c);
                        r += W % n, c += W / n;
                        if (r >= n) r -= n, ++c;
                    }
                };
                each_element([&](int r, int c) BATCHLAS_DEVICE_BODY {
                    D v = a[r + static_cast<std::ptrdiff_t>(c) * lda];
                    if (r == c) {
                        const bool zero = Ar::is_zero(v);  // an exact zero, as ?GETRI reports it
                        if (zero) info.offer(r + 1);
                        v = Ar::recip(v);
                        // A reciprocal that overflows: the whole matrix divides instead.
                        if (!zero && !Ar::isfinite(v))
                            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(ints_slm[n]).store(1);
                    }
                    LU[r + c * nr] = v;
                });
                if (t < n)
                    owner[device::laswp_index<device::Direct::Backward>(
                        device::vec(piv + static_cast<std::ptrdiff_t>(b) * n, n), 0, n, t)] = t;
                ex.barrier(device::Mem::Local);

                // acc -= M(i0 : i0 + R, k) x(k) for k in [lo, hi); rows past n hold no data and no result.
                const auto eliminate = [&](D (&acc)[R], int i0, int lo, int hi, const auto& x) BATCHLAS_DEVICE_BODY {
                    for (int k = lo; k < hi; ++k) {
                        const D xk = Ar::neg(x(k));
                        const auto m = LU + i0 + k * nr;
BATCHLAS_UNROLL_FULL
                        for (int r = 0; r < R; ++r) Ar::mac(acc[r], D(m[r]), xk);
                    }
                };
                const int first = t / 32 * 32;  // uniform over the sub-group, and a multiple of R
                const auto y = [&](int k) BATCHLAS_DEVICE_BODY { return k < t ? Ar::zero() : D(*lower(k, t)); };
                if (t < n)
                    for (int i0 = first; i0 < n; i0 += R) {
                        D acc[R];
BATCHLAS_UNROLL_FULL
                        for (int r = 0; r < R; ++r) acc[r] = i0 + r == t ? Ar::one() : Ar::zero();
                        eliminate(acc, i0, first, i0, y);
BATCHLAS_UNROLL_FULL
                        for (int s = 0; s < R; ++s)
                            if (i0 + s < n) {
                                if (i0 + s >= t) *lower(i0 + s, t) = acc[s];
                                const D xs = Ar::neg(acc[s]);
BATCHLAS_UNROLL_FULL
                                for (int r = s + 1; r < R; ++r) Ar::mac(acc[r], D(LU[i0 + r + (i0 + s) * nr]), xs);
                            }
                    }
                ex.barrier(device::Mem::Local);  // L is done with: X above the diagonal takes its place, transposed

                if (t < n) {
                    const bool divide = owner[n] != 0;
                    const auto x = [&](int k) BATCHLAS_DEVICE_BODY { return k < t ? LU + t + k * nr : lower(k, t); };
                    for (int i0 = nr - R; i0 >= 0; i0 -= R) {
                        D acc[R];
BATCHLAS_UNROLL_FULL
                        for (int r = 0; r < R; ++r) acc[r] = i0 + r < n ? y(i0 + r) : Ar::zero();
                        eliminate(acc, i0, sycl::min(i0 + R, n), n, [&](int k) BATCHLAS_DEVICE_BODY { return D(*x(k)); });
BATCHLAS_UNROLL_FULL
                        for (int s = R - 1; s >= 0; --s)
                            if (i0 + s < n) {
                                const int i = i0 + s;
                                acc[s] = divide ? Ar::div(acc[s], D(a[i + static_cast<std::ptrdiff_t>(i) * lda]))
                                                : Ar::mul(acc[s], D(LU[i + i * nr]));
                                *x(i) = acc[s];
                                const D xs = Ar::neg(acc[s]);
BATCHLAS_UNROLL_FULL
                                for (int r = 0; r < s; ++r) Ar::mac(acc[r], D(LU[i0 + r + i * nr]), xs);
                            }
                    }
                }
                ex.barrier(device::Mem::Local);
                D* const c0 = cp + b * stride_c;
                each_element([&](int r, int c) BATCHLAS_DEVICE_BODY {
                    const int s = owner[c];
                    c0[r + static_cast<std::ptrdiff_t>(c) * ldc] = r < s ? LU[s + r * nr] : *lower(r, s);
                });
                if (info_ptr != nullptr && ex.leader()) info_ptr[b] = static_cast<std::int32_t>(info.or_zero());
            });
    });
    return ctx.get_event();
}

#define BATCHLAS_GETRI_FUSED_INSTANTIATE(T)                                                                          \
    template bool getri_fused_fits<T>(std::int64_t, std::size_t, int);                                               \
    template Event getri_fused_dispatch<T>(Queue&, const MatrixView<T, MatrixFormat::Dense>&,                        \
                                           const MatrixView<T, MatrixFormat::Dense>&, Span<int64_t>, Span<int32_t>);
BATCHLAS_GETRI_FUSED_INSTANTIATE(float)
BATCHLAS_GETRI_FUSED_INSTANTIATE(double)
BATCHLAS_GETRI_FUSED_INSTANTIATE(std::complex<float>)
BATCHLAS_GETRI_FUSED_INSTANTIATE(std::complex<double>)
#undef BATCHLAS_GETRI_FUSED_INSTANTIATE

}  // namespace ops::getri
}  // namespace batchlas
