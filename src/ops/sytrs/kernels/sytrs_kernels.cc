// SPDX-License-Identifier: MIT
// Native batched sytrs from Bunch-Kaufman factors, LAPACK ?sytrs2 form
// (batchlas/device/lapack/sytrs.hh): `cta` (one work-group per item, the converted factor in local memory, one sub-group per right-hand
// side) and `blocked` (the converted factor and the gathered B in workspace per chunk of items,
// then two public trsm around a D^-1 kernel, and the scatter). evidence: docs/perf/sytrf.md
//
// Belongs in EXTENSIONS_FACTORIZATION_SOURCES with sytrf_kernels.cc: it shares no device symbol with
// any other cluster.

#include <src/ops/sytrf/sytrf_native.hh>
#include <batchlas/device/lapack/sytrs.hh>

#include <src/queue.hh>
#include <src/select/grid_chunk.hh>
#include <src/select/select.hh>
#include <src/sycl/device_scalar.hh>
#include <batchlas/device/detail/kernel_attrs.hh>
#include <src/util/batch_mask.hh>

#include <batchlas/error.hh>
#include <batchlas/tuning_params.hh>
#include <batchlas/util/mempool.hh>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>

namespace batchlas {
namespace ops::sytrf {

template <typename Scalar, int R> class SytrsCtaKernel;
template <typename Scalar> class SytrsPrepKernel;
template <typename Scalar> class SytrsDiagKernel;
template <typename Scalar> class SytrsScatterKernel;

namespace {

using device::detail::Staged;
template <typename D> using Tile = device::detail::RevMat<D>;
template <typename D> using Vec = device::detail::RevVec<D>;
using device::detail::rev_mat;

template <typename Scalar>
using Dev = typename sycl_device::DevMap<Scalar>::type;

void check_device(Queue& ctx, const char* who) {
    const auto dev = ctx.device();
    // A vendor-free host runs these kernels too (select::kHostNative, the host-native gate).
    if (dev.type != DeviceType::GPU && !select::kHostNative)
        throw batchlas::invalid_argument(std::string(who) + ": GPU queues only");
    if (!dev.supports_sub_group_size(32))
        throw batchlas::unsupported(std::string(who) + ": device does not offer sub-group size 32");
}

template <typename Scalar>
void check_solve_args(const MatrixView<Scalar, MatrixFormat::Dense>& A, const MatrixView<Scalar,
                      MatrixFormat::Dense>& B,
                      Uplo uplo, Span<int64_t> pivots, const char* who) {
    const auto n = A.rows();
    if (n < 1 || A.cols() != n || A.batch_size() < 1)
        throw batchlas::invalid_argument(std::string(who) + ": A must be square with n >= 1 and batch >= 1");
    if (A.is_heterogeneous() || B.is_heterogeneous())
        throw batchlas::invalid_argument(std::string(who) + ": heterogeneous batch is not supported");
    if (B.rows() != n || B.batch_size() != A.batch_size() || B.cols() < 1)
        throw batchlas::invalid_argument(std::string(who) + ": B must be n x nrhs, nrhs >= 1, with A's batch");
    if (uplo != Uplo::Lower && uplo != Uplo::Upper) throw batchlas::invalid_argument(std::string(who) + ": invalid uplo");
    if (pivots.size() < static_cast<std::size_t>(n) * static_cast<std::size_t>(A.batch_size()))
        throw batchlas::invalid_argument(std::string(who) + ": pivot span is shorter than n * batch");
}

template <typename Scalar, int R>
Event cta_launch(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, const MatrixView<Scalar,
                 MatrixFormat::Dense>& B,
                 bool rev, const int64_t* piv, const int32_t* skip, const std::uint8_t* mask, int nsg) {
    using D = Dev<Scalar>;
    const int n = static_cast<int>(A.rows());
    const int batch = static_cast<int>(A.batch_size());
    const int nrhs = static_cast<int>(B.cols());
    const int ldt = n | 1;
    const int wg = 32 * nsg;
    const D* const ap = reinterpret_cast<const D*>(A.data_ptr());
    D* const bp = reinterpret_cast<D*>(B.data_ptr());
    const std::ptrdiff_t lda = A.ld(), stra = A.stride(), ldb = B.ld(), strb = B.stride();
    const std::size_t dbytes = sytrs_cta_slm_bytes<Scalar>(n) - (3 * static_cast<std::size_t>(n) + 1) * sizeof(int);
    ctx->submit([&](sycl::handler& h) {
        sycl::local_accessor<D, 1> lm(sycl::range<1>(dbytes / sizeof(D)), h);
        sycl::local_accessor<int, 1> im(sycl::range<1>(3 * static_cast<std::size_t>(n) + 1), h);
        batchlas::impl::parallel_for<SytrsCtaKernel<Scalar, R>>(h,
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(batch) * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(32) {
                const std::ptrdiff_t b = static_cast<std::ptrdiff_t>(it.get_group(0));
                if (mask != nullptr && mask[b] == 0) return;  // I1: before the first barrier
                if (skip != nullptr && skip[b] != 0) return;
                const auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int sgid = static_cast<int>(sg.get_group_linear_id());
                const Staged<D> S{&lm[0], ldt, n, &lm[static_cast<std::size_t>(n) * ldt], &im[0], &im[n], &im[2 * n]};
                const device::RtGroup<> all(it);
                const Tile<D> G = rev_mat(const_cast<D*>(ap) + b * stra, lda, n, rev);
                device::lacpy<device::Part::Lower, Transpose::NoTrans, device::alg::DivMod>(all, G, S);
                const int64_t* const gp = piv + b * n;  // before nsg: keeps the base closure layout
                device::detail::sytrs_cta_run<R>(all, sg, lane, sgid, nsg, S, gp, rev, &im[3 * n], bp + b * strb, ldb, nrhs);
            });
    });
    return ctx.get_event();
}

// The blocked tier's scratch, one part's worth: the converted factor and B, n x n and n x nrhs per
// item with ld n; the logical ipiv, perm and kind; one pointer array per trsm operand.
template <typename Scalar>
struct BlockedWs {
    Span<Scalar> lw, bw;
    Span<int> ps, perm, kind, sig, inv;
    Span<Scalar*> pl, pb;
};

template <typename Scalar>
BlockedWs<Scalar> blocked_layout(Queue& ctx, BumpAllocator& pool, int n, int nrhs, int part) {
    const auto p = static_cast<std::size_t>(part);
    const auto un = static_cast<std::size_t>(n);
    BlockedWs<Scalar> ws;
    ws.lw = pool.allocate<Scalar>(ctx, p * un * un);
    ws.bw = pool.allocate<Scalar>(ctx, p * un * static_cast<std::size_t>(nrhs));
    ws.ps = pool.allocate<int>(ctx, p * un);
    ws.perm = pool.allocate<int>(ctx, p * un);
    ws.kind = pool.allocate<int>(ctx, p * un);
    ws.sig = pool.allocate<int>(ctx, p * un);
    ws.inv = pool.allocate<int>(ctx, p * un);
    ws.pl = pool.allocate<Scalar*>(ctx, p);
    ws.pb = pool.allocate<Scalar*>(ctx, p);
    return ws;
}

// Items per pass: getrf's L2 rule on the per-item workspace, then capped by one call's scratch
// lease and the grid. The query and the call must agree. Untimed.
template <typename Scalar>
int blocked_chunk(Queue& ctx, int n, int nrhs, int batch) {
    const auto dev = ctx.device();
    const int64_t item = (static_cast<int64_t>(n) * n + static_cast<int64_t>(n) * nrhs) * static_cast<int64_t>(sizeof(Scalar)) +
                         5 * static_cast<int64_t>(n) * static_cast<int64_t>(sizeof(int));
    int64_t chunk = tuning::blocked_chunk_items(
        batch, item, static_cast<int64_t>(dev.get_property(DeviceProperty::GLOBAL_MEM_CACHE_SIZE)),
        static_cast<int64_t>(dev.get_property(DeviceProperty::MAX_COMPUTE_UNITS)));
    const int64_t lease = select::describe(dev, ctx.backend(), false).scratch_budget;
    if (lease > 0) chunk = std::max<int64_t>(1, std::min<int64_t>(chunk, lease / 2 / item));
    return select::grid_capped_chunk(ctx, static_cast<int>(std::min<int64_t>(chunk, batch)), batch);
}

// batch / chunk parts (at least one) of near-equal size, the larger first, none above the old
// remainder-last part. The public trsm and its gemm select by their own batch, so equal parts route
// alike: 1024 items as 224 x 3 + 352 gave items 672 on another gemm's bits (apple_m5_max).
struct BlockedParts {
    int count, base, extra;
    int size(int i) const { return base + (i < extra ? 1 : 0); }
    int largest() const { return base + (extra > 0 ? 1 : 0); }
};
inline BlockedParts blocked_parts(int chunk, int batch) {
    const int count = std::max(1, batch / std::max(1, chunk));
    return {count, batch / count, batch % count};
}

// One work-group per item: stage and convert the factor into lw, gather B into bw (P^T B).
template <typename Scalar>
void prep_launch(Queue& ctx, const Scalar* a, int lda, int stra, const Scalar* b, int ldb, int strb, const int64_t* piv,
                 int n, int nrhs, int cb, bool rev, int wg, const BlockedWs<Scalar>& ws, const int32_t* skip,
                 const std::uint8_t* mask) {
    using D = Dev<Scalar>;
    const D* const ap = reinterpret_cast<const D*>(a);
    const D* const bp = reinterpret_cast<const D*>(b);
    D* const lw = reinterpret_cast<D*>(ws.lw.data());
    D* const bw = reinterpret_cast<D*>(ws.bw.data());
    int* const psw = ws.ps.data();
    int* const pw = ws.perm.data();
    int* const kw = ws.kind.data();
    int* const sw = ws.sig.data();
    int* const iw = ws.inv.data();
    ctx->submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> flag(sycl::range<1>(1), h);
        batchlas::impl::parallel_for<SytrsPrepKernel<Scalar>>(h,
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(cb) * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> it) {
                const std::ptrdiff_t i0 = static_cast<std::ptrdiff_t>(it.get_group(0));
                if (mask != nullptr && mask[i0] == 0) return;
                if (skip != nullptr && skip[i0] != 0) return;
                const int lid = static_cast<int>(it.get_local_id(0));
                const std::ptrdiff_t nn = static_cast<std::ptrdiff_t>(n) * n, nb = static_cast<std::ptrdiff_t>(n) * nrhs;
                const device::RtGroup<> ex(it);
                const Tile<D> G = rev_mat(const_cast<D*>(ap) + i0 * stra, lda, n, rev);
                const Tile<D> W = rev_mat(lw + i0 * nn, n, n, rev);
                int* const ps = psw + i0 * n;
                int* const perm = pw + i0 * n;
                int* const kind = kw + i0 * n;
                device::for_each_owned(ex, n, [&](int k) BATCHLAS_DEVICE_BODY {
                    ps[k] = device::detail::logical_piv(piv[i0 * n + (rev ? n - 1 - k : k)], n, rev);
                });
                device::sync<device::Scope::Group>(ex, device::Mem::Global);
                if (ex.leader()) {
                    const bool valid = device::detail::piv_list_valid(ps, n);
                    flag[0] = valid ? 1 : 0;
                    if (valid) device::detail::build_perm(ps, n, perm, kind);
                }
                device::sync<device::Scope::Group>(ex, device::Mem::Global);
                const bool ok = flag[0] != 0;
                if (ok) {
                    device::syconv_gather<D>(W, G, n, ps, kind, sw + i0 * n, iw + i0 * n, ex);
                } else {  // an invalid list: L as stored, P the identity, every block 1 x 1
                    device::for_each_owned_2d<device::alg::DivMod, std::ptrdiff_t>(ex, n, n, [&](int i, int j) BATCHLAS_DEVICE_BODY {
                        if (i > j) W(i, j) = G(i, j);
                    });
                    device::for_each_owned(ex, n, [&](int t) BATCHLAS_DEVICE_BODY {
                        perm[t] = t;
                        kind[t] = 0;
                    });
                    device::sync<device::Scope::Group>(ex, device::Mem::Global);
                }
                D* const y = bw + i0 * nb;
                const D* const src = bp + i0 * strb;
                for (std::ptrdiff_t idx = lid; idx < nb; idx += wg) {
                    const int t = static_cast<int>(idx % n), c = static_cast<int>(idx / n);
                    const int lt = rev ? n - 1 - t : t;
                    const int s = rev ? n - 1 - perm[lt] : perm[lt];
                    y[idx] = ok ? src[s + static_cast<std::ptrdiff_t>(c) * ldb] : device::qnan<D>();
                }
            });
    });
}

// bw := D^-1 bw, one work-item per (row, rhs, item); the first row of a 2 x 2 block writes both.
template <typename Scalar>
void diag_launch(Queue& ctx, const Scalar* a, int lda, int stra, int n, int nrhs, int cb, bool rev,
                 const BlockedWs<Scalar>& ws,
                 const int32_t* skip, const std::uint8_t* mask) {
    using D = Dev<Scalar>;
    const D* const ap = reinterpret_cast<const D*>(a);
    D* const bw = reinterpret_cast<D*>(ws.bw.data());
    const int* const kw = ws.kind.data();
    const std::size_t total = static_cast<std::size_t>(cb) * nrhs * n;
    constexpr std::size_t kWg = 256;
    ctx->submit([&](sycl::handler& h) {
        batchlas::impl::parallel_for<SytrsDiagKernel<Scalar>>(h,
            sycl::nd_range<1>(sycl::range<1>((total + kWg - 1) / kWg * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) {
                const std::size_t g = it.get_global_id(0);
                if (g >= total) return;
                const int t = static_cast<int>(g % n);
                const std::size_t rest = g / n;
                const std::ptrdiff_t i0 = static_cast<std::ptrdiff_t>(rest / nrhs);
                if (mask != nullptr && mask[i0] == 0) return;
                if (skip != nullptr && skip[i0] != 0) return;
                const int kd = kw[i0 * n + t];
                if (kd == 2) return;
                const Tile<D> G = rev_mat(const_cast<D*>(ap) + i0 * stra, lda, n, rev);
                const Vec<D> x{bw + static_cast<std::ptrdiff_t>(rest) * n, n, rev};
                if (kd == 0) {
                    x(t) = device::detail::ldl_dsolve_row(0, x(t), x(t), G(t, t), G(t, t), G(t, t));
                    return;
                }
                const D x0 = x(t), x1 = x(t + 1), d0 = G(t, t), d1 = G(t + 1, t + 1), off = G(t + 1, t);
                x(t) = device::detail::ldl_dsolve_row(1, x0, x1, d0, d1, off);
                x(t + 1) = device::detail::ldl_dsolve_row(2, x1, x0, d1, d0, off);
            });
    });
}

// B := P bw: row t of the solved system goes back to the row it was gathered from.
template <typename Scalar>
void scatter_launch(Queue& ctx, Scalar* b, int ldb, int strb, int n, int nrhs, int cb, bool rev,
                    const BlockedWs<Scalar>& ws,
                    const int32_t* skip, const std::uint8_t* mask) {
    using D = Dev<Scalar>;
    D* const bp = reinterpret_cast<D*>(b);
    const D* const bw = reinterpret_cast<const D*>(ws.bw.data());
    const int* const pw = ws.perm.data();
    const std::size_t total = static_cast<std::size_t>(cb) * nrhs * n;
    constexpr std::size_t kWg = 256;
    ctx->submit([&](sycl::handler& h) {
        batchlas::impl::parallel_for<SytrsScatterKernel<Scalar>>(h,
            sycl::nd_range<1>(sycl::range<1>((total + kWg - 1) / kWg * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) {
                const std::size_t g = it.get_global_id(0);
                if (g >= total) return;
                const int t = static_cast<int>(g % n);
                const std::size_t rest = g / n;
                const std::ptrdiff_t i0 = static_cast<std::ptrdiff_t>(rest / nrhs);
                const std::ptrdiff_t c = static_cast<std::ptrdiff_t>(rest % nrhs);
                if (mask != nullptr && mask[i0] == 0) return;
                if (skip != nullptr && skip[i0] != 0) return;
                const int lt = rev ? n - 1 - t : t;
                const int s = rev ? n - 1 - pw[i0 * n + lt] : pw[i0 * n + lt];
                bp[i0 * strb + c * ldb + s] = bw[g];
            });
    });
}

}  // namespace

// sytrs.hh's can_run(Cta) mirrors these checks; keep the two in step.
template <typename Scalar>
Event sytrs_cta_dispatch(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         const MatrixView<Scalar, MatrixFormat::Dense>& B, Uplo uplo, Span<int64_t> pivots,
                         const int32_t* skip_info) {
    check_solve_args(A, B, uplo, pivots, "sytrs_cta");
    check_device(ctx, "sytrs_cta");
    const int n = static_cast<int>(A.rows());
    if (n > kSytrsCtaMaxN)
        throw batchlas::unsupported("sytrs_cta: order " + std::to_string(n) + " is above the register tile's 128");
    const auto dev = ctx.device();
    const std::size_t slm = dev.get_property(DeviceProperty::LOCAL_MEM_SIZE);
    if (sytrs_cta_slm_bytes<Scalar>(n) + 4096 > slm)
        throw batchlas::unsupported("sytrs_cta: order " + std::to_string(n) + " does not fit local memory");
    const int max_sg = std::max(1, std::min<int>(kSytrsCtaMaxSg,
        static_cast<int>(dev.get_property(DeviceProperty::MAX_WORK_GROUP_SIZE)) / 32));
    const int nsg = std::min<int>(max_sg, static_cast<int>(B.cols()));
    const bool rev = uplo == Uplo::Upper;
    const int64_t* const piv = pivots.data();
    const std::uint8_t* const mask = detail::mask_ptr(detail::call_mask("sytrs_cta", A, B));
    if (n <= 32) return cta_launch<Scalar, 1>(ctx, A, B, rev, piv, skip_info, mask, nsg);
    if (n <= 64) return cta_launch<Scalar, 2>(ctx, A, B, rev, piv, skip_info, mask, nsg);
    return cta_launch<Scalar, 4>(ctx, A, B, rev, piv, skip_info, mask, nsg);
}

template <typename Scalar>
std::size_t sytrs_blocked_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                      const MatrixView<Scalar, MatrixFormat::Dense>& B) {
    const int n = static_cast<int>(A.rows()), nrhs = static_cast<int>(B.cols());
    const int batch = static_cast<int>(A.batch_size());
    if (n < 1 || nrhs < 1 || batch < 1) return 0;
    const int part = blocked_parts(blocked_chunk<Scalar>(ctx, n, nrhs, batch), batch).largest();
    return workspace_bytes([&](BumpAllocator& p) { return blocked_layout<Scalar>(ctx, p, n, nrhs, part); });
}

// sytrs.hh's can_run(Blocked) mirrors these checks; keep the two in step.
template <typename Scalar>
Event sytrs_blocked_dispatch(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                             const MatrixView<Scalar, MatrixFormat::Dense>& B, Uplo uplo, Span<int64_t> pivots,
                             Span<std::byte> workspace, const int32_t* skip_info, SytrsSolveTrsm<Scalar> solve_trsm) {
    check_solve_args(A, B, uplo, pivots, "sytrs_blocked");
    check_device(ctx, "sytrs_blocked");
    if (!solve_trsm)
        throw batchlas::invalid_argument("sytrs_blocked: the solve seam is empty; inject the public trsm");
    const int n = static_cast<int>(A.rows()), nrhs = static_cast<int>(B.cols());
    const int batch = static_cast<int>(A.batch_size());
    const bool rev = uplo == Uplo::Upper;
    const int max_wg = static_cast<int>(ctx.device().get_property(DeviceProperty::MAX_WORK_GROUP_SIZE));
    const int wg = std::max(32, std::min({kSytrfWgMax, (max_wg / 32) * 32, ((n + 31) / 32) * 32}));
    const BlockedParts parts = blocked_parts(blocked_chunk<Scalar>(ctx, n, nrhs, batch), batch);
    BumpAllocator pool(workspace);
    const auto ws = blocked_layout<Scalar>(ctx, pool, n, nrhs, parts.largest());
    const int64_t* const piv = pivots.data();
    auto sync = [&] { if (!ctx.in_order()) ctx.wait(); };
    using MV = MatrixView<Scalar, MatrixFormat::Dense>;
    const Span<const std::uint8_t> mask = detail::call_mask("sytrs_blocked", A, B);
    const select::race::Parts one_winner(parts.count > 1);
    for (int i = 0, b0 = 0; i < parts.count; b0 += parts.size(i), ++i) {
        const int cb = parts.size(i);
        const Scalar* const a = A.data_ptr() + static_cast<std::ptrdiff_t>(b0) * A.stride();
        Scalar* const bb = B.data_ptr() + static_cast<std::ptrdiff_t>(b0) * B.stride();
        const int32_t* const skip = skip_info ? skip_info + b0 : nullptr;
        // The drop hazard: the kernels and the trsm views are rebuilt per part, so each takes its slice.
        const Span<const std::uint8_t> part_mask = mask.empty() ? mask : mask.subspan(b0, cb);
        const std::uint8_t* const pm = detail::mask_ptr(part_mask);
        prep_launch<Scalar>(ctx, a, A.ld(), A.stride(), bb, B.ld(), B.stride(),
                            piv + static_cast<std::ptrdiff_t>(b0) * n, n, nrhs, cb, rev, wg, ws, skip, pm);
        sync();
        const MV Lv = MV(ws.lw.data(), n, n, n, n * n, cb, ws.pl.data()).with_batch_mask(part_mask);
        const MV Bv = MV(ws.bw.data(), n, nrhs, n, n * nrhs, cb, ws.pb.data()).with_batch_mask(part_mask);
        (void)solve_trsm(ctx, Lv, Bv, Scalar(1), Side::Left, uplo, Transpose::NoTrans, Diag::Unit);
        sync();
        diag_launch<Scalar>(ctx, a, A.ld(), A.stride(), n, nrhs, cb, rev, ws, skip, pm);
        sync();
        (void)solve_trsm(ctx, Lv, Bv, Scalar(1), Side::Left, uplo, Transpose::Trans, Diag::Unit);
        sync();
        scatter_launch<Scalar>(ctx, bb, B.ld(), B.stride(), n, nrhs, cb, rev, ws, skip, pm);
        sync();
    }
    return ctx.get_event();
}

#define BATCHLAS_SYTRS_INSTANTIATE(T)                                                                             \
    template Event sytrs_cta_dispatch<T>(Queue&, const MatrixView<T, MatrixFormat::Dense>&,                       \
                                         const MatrixView<T, MatrixFormat::Dense>&, Uplo, Span<int64_t>,          \
                                         const int32_t*);                                                         \
    template std::size_t sytrs_blocked_buffer_size<T>(Queue&, const MatrixView<T, MatrixFormat::Dense>&,          \
                                                      const MatrixView<T, MatrixFormat::Dense>&);                 \
    template Event sytrs_blocked_dispatch<T>(Queue&, const MatrixView<T, MatrixFormat::Dense>&,                   \
                                             const MatrixView<T, MatrixFormat::Dense>&, Uplo, Span<int64_t>,      \
                                             Span<std::byte>, const int32_t*, SytrsSolveTrsm<T>);

BATCHLAS_SYTRS_INSTANTIATE(float)
BATCHLAS_SYTRS_INSTANTIATE(double)
BATCHLAS_SYTRS_INSTANTIATE(std::complex<float>)
BATCHLAS_SYTRS_INSTANTIATE(std::complex<double>)

#undef BATCHLAS_SYTRS_INSTANTIATE

}  // namespace ops::sytrf
}  // namespace batchlas
