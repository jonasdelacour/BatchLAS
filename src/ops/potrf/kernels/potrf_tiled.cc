// SPDX-License-Identifier: MIT
// Native batched POTRF: the TILED tier, for a few large matrices. Lower only. Two launches per block
// column of NB = 32, each spread over many work-groups:
//   solve   A21 := A21 L11^-H, 32 rows to a group;
//   update  A22 -= L21 L21^H on 32 x 32 tiles of the lower triangle, where the group of the first
//           tile then factors it: the next L11.
// Within a group IB = 8 columns are taken at a time, and every item factors the 8 x 8 corner for
// itself, which costs less than handing each pivot round. evidence: docs/perf/potrf.md#potrf-the-tiled-tier

#include <src/ops/potrf/potrf_native.hh>
#include <src/kernels/common/info_target.hh>
#include <src/kernels/common/launch.hh>
#include <src/sycl/device_scalar.hh>

#include <batchlas/device/arith.hh>
#include <batchlas/device/detail/kernel_attrs.hh>
#include <batchlas/util/mempool.hh>
#include <src/queue.hh>
#include <src/util/batch_mask.hh>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <sycl/sycl.hpp>

namespace batchlas::ops::potrf {

namespace {

constexpr int NB = 32;             // block column, tile order and rows to a solving group
constexpr int IB = 8;              // columns factored at a time
constexpr int kParts = 4;          // sub-groups to a group: each takes every fourth column
constexpr int kWg = NB * kParts;   // item = (row, part)

template <typename Scalar> class PotrfTiledFactorKernel;
template <typename Scalar> class PotrfTiledSolveKernel;
template <typename Scalar> class PotrfTiledUpdateKernel;

template <typename D>
struct Tiled {
    using Ar = device::FmaArith<D>;
    using R = typename Ar::real_t;

    static R real(const D& a) {
        if constexpr (Ar::is_complex) return a.re;
        else return a;
    }
    static D make(R r) {
        if constexpr (Ar::is_complex) return D{r, R(0)};
        else return r;
    }
    static void msub_conj(D& c, const D& a, const D& b) { Ar::mac_conj(c, b, Ar::neg(a)); }  // c -= a conj(b)

    // The lower IB x IB corner at p and the reciprocals of its diagonal. Factor: also factor it, in
    // L alone; from a failing pivot on, inv is 0, so every later column becomes 0 and stays finite.
    template <bool Factor>
    static void corner(const D* p, std::ptrdiff_t ld, int first_col, D (&L)[IB][IB], R (&inv)[IB], int& fail) {
#pragma unroll
        for (int c = 0; c < IB; ++c)
#pragma unroll
            for (int r = c; r < IB; ++r) L[r][c] = p[r + c * ld];
#pragma unroll
        for (int c = 0; c < IB; ++c) {
            if constexpr (Factor) {
#pragma unroll
                for (int k = 0; k < c; ++k)
#pragma unroll
                    for (int r = c; r < IB; ++r) msub_conj(L[r][c], L[r][k], L[c][k]);
                const R d = real(L[c][c]);
                if (fail == 0 && !(d > R(0))) fail = first_col + c + 1;
                inv[c] = fail == 0 ? sycl::rsqrt(d) : R(0);
#pragma unroll
                for (int r = c + 1; r < IB; ++r) L[r][c] = Ar::scale_real(inv[c], L[r][c]);
            } else {
                inv[c] = R(1) / real(L[c][c]);
            }
        }
    }

    // One row x := x L^-H against the corner.
    static void solve_row(D (&x)[IB], const D (&L)[IB][IB], const R (&inv)[IB]) {
#pragma unroll
        for (int i = 0; i < IB; ++i) {
#pragma unroll
            for (int k = 0; k < i; ++k) msub_conj(x[i], x[k], L[i][k]);
            x[i] = Ar::scale_real(inv[i], x[i]);
        }
    }

    // Factor the NB x NB tile s in local memory. Returns the 1-based first failing column (0: none),
    // the same in every item. The group's writes to s are not yet fenced when it returns.
    static int factor(const sycl::nd_item<1>& it, D* s, int r, int part) {
        int fail = 0;
        for (int j = 0; j < NB; j += IB) {
            it.barrier(sycl::access::fence_space::local_space);
            D L[IB][IB], x[IB];
            R inv[IB];
            corner<true>(s + j + j * NB, NB, j, L, inv, fail);
#pragma unroll
            for (int i = 0; i < IB; ++i) x[i] = s[r + (j + i) * NB];
            solve_row(x, L, inv);
            it.barrier(sycl::access::fence_space::local_space);
            if (part == 0) {
#pragma unroll
                for (int i = 0; i < IB; ++i)
                    if (r >= j + i) s[r + (j + i) * NB] = r == j + i ? make(real(x[i])) : x[i];
            }
            it.barrier(sycl::access::fence_space::local_space);
            for (int c = j + IB + part; c <= r; c += kParts) {
                D v = s[r + c * NB];
#pragma unroll
                for (int i = 0; i < IB; ++i) msub_conj(v, x[i], s[c + (j + i) * NB]);
                s[r + c * NB] = v;
            }
        }
        return fail;
    }
};

// info[b] while a group of the same launch may be writing it.
inline auto info_cell(int32_t* p) {
    return sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(*p);
}

template <typename D>
struct Operand {
    D* a;
    int32_t* info;
    const std::uint8_t* mask;
    std::ptrdiff_t stride, ld;
    int n, batch;
    bool inactive(int b) const { return mask != nullptr && mask[b] == 0; }
};

// The first tile: load, factor, store. Writes info[b] whatever it held.
template <typename Scalar, typename D>
void launch_factor(Queue& ctx, const Operand<D>& A) {
    using K = Tiled<D>;
    ctx->submit([&](sycl::handler& h) {
        const sycl::local_accessor<D, 1> slm(sycl::range<1>(NB * NB), h);
        batchlas::impl::parallel_for<PotrfTiledFactorKernel<Scalar>>(h,
            sycl::nd_range<1>(sycl::range<1>(std::size_t(A.batch) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(32) {
                const int b = static_cast<int>(it.get_group_linear_id());
                if (A.inactive(b)) return;
                const int lid = static_cast<int>(it.get_local_linear_id()), r = lid % NB, part = lid / NB;
                D* a = A.a + b * A.stride;
                D* s = &slm[0];
                // Past the order the tile is the identity.
                for (int c = part; c < NB; c += kParts)
                    s[r + c * NB] = r < A.n && c <= r ? a[r + c * A.ld] : K::make(typename K::R(r == c));
                const int fail = K::factor(it, s, r, part);
                it.barrier(sycl::access::fence_space::local_space);
                if (r < A.n)
                    for (int c = part; c <= r; c += kParts) a[r + c * A.ld] = s[r + c * NB];
                if (lid == 0) A.info[b] = fail;
            });
    });
}

// A21 := A21 L11^-H for the block column at j0.
template <typename Scalar, typename D>
void launch_solve(Queue& ctx, const Operand<D>& A, int j0) {
    using K = Tiled<D>;
    const int m = A.n - j0 - NB, tiles = (m + NB - 1) / NB;
    ctx->submit([&](sycl::handler& h) {
        const sycl::local_accessor<D, 1> slm(sycl::range<1>(NB * NB), h);
        batchlas::impl::parallel_for<PotrfTiledSolveKernel<Scalar>>(h,
            sycl::nd_range<1>(sycl::range<1>(std::size_t(A.batch) * tiles * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(32) {
                const int g = static_cast<int>(it.get_group_linear_id()), b = g / tiles, t = g % tiles;
                if (A.inactive(b) || A.info[b] != 0) return;
                const int lid = static_cast<int>(it.get_local_linear_id()), r = lid % NB, part = lid / NB;
                const bool live = t * NB + r < m;
                const D* l = A.a + b * A.stride + j0 + j0 * A.ld;
                D* a = A.a + b * A.stride + j0 + NB + t * NB + j0 * A.ld;
                D* s = &slm[0];
                for (int c = part; c < NB; c += kParts) s[r + c * NB] = live ? a[r + c * A.ld] : D{};
                for (int j = 0; j < NB; j += IB) {
                    it.barrier(sycl::access::fence_space::local_space);
                    D L[IB][IB], x[IB];
                    typename K::R inv[IB];
                    int fail = 0;
                    K::template corner<false>(l + j + j * A.ld, A.ld, j, L, inv, fail);
#pragma unroll
                    for (int i = 0; i < IB; ++i) x[i] = s[r + (j + i) * NB];
                    K::solve_row(x, L, inv);
                    it.barrier(sycl::access::fence_space::local_space);
                    if (part == 0) {
#pragma unroll
                        for (int i = 0; i < IB; ++i) s[r + (j + i) * NB] = x[i];
                    }
                    for (int c = j + IB + part; c < NB; c += kParts) {
                        D v = s[r + c * NB];
#pragma unroll
                        for (int i = 0; i < IB; ++i) K::msub_conj(v, x[i], l[c + (j + i) * A.ld]);
                        s[r + c * NB] = v;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (live)
                    for (int c = part; c < NB; c += kParts) a[r + c * A.ld] = s[r + c * NB];
            });
    });
}

// A22 -= L21 L21^H below the block column at j0, and the factor of its first tile.
template <typename Scalar, typename D>
void launch_update(Queue& ctx, const Operand<D>& A, int j0) {
    using K = Tiled<D>;
    const int m = A.n - j0 - NB, rows_of_tiles = (m + NB - 1) / NB, tiles = rows_of_tiles * (rows_of_tiles + 1) / 2;
    ctx->submit([&](sycl::handler& h) {
        const sycl::local_accessor<D, 1> slm(sycl::range<1>(NB * NB), h);
        batchlas::impl::parallel_for<PotrfTiledUpdateKernel<Scalar>>(h,
            sycl::nd_range<1>(sycl::range<1>(std::size_t(A.batch) * tiles * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(32) {
                const int g = static_cast<int>(it.get_group_linear_id()), b = g / tiles, t = g % tiles;
                if (A.inactive(b)) return;
                // Only a failure of an earlier launch counts: the first tile's group may write one now.
                const int failed = info_cell(A.info + b).load();
                if (failed != 0 && failed <= j0 + NB) return;

                // Tile (I, J), J <= I, counted by rows.
                int I = static_cast<int>((sycl::sqrt(8.0f * static_cast<float>(t) + 1.0f) - 1.0f) * 0.5f);
                while (I * (I + 1) / 2 > t) --I;
                while ((I + 1) * (I + 2) / 2 <= t) ++I;
                const int J = t - I * (I + 1) / 2;

                const int lid = static_cast<int>(it.get_local_linear_id()), r = lid % NB, part = lid / NB;
                const int cols = sycl::min(NB, m - J * NB);
                const bool live = r < m - I * NB, next = t == 0;
                const D* l21 = A.a + b * A.stride + j0 + NB + j0 * A.ld;
                const D *li = l21 + I * NB, *lj = l21 + J * NB;
                D* a = A.a + b * A.stride + j0 + NB + I * NB + (j0 + NB + J * NB) * A.ld;
                D* s = &slm[0];

                constexpr int kCols = NB / kParts;
                constexpr int kAtOnce = sizeof(D) == 4 ? 8 : 4;  // sums one item keeps in registers
                for (int c0 = part * kCols; c0 < (part + 1) * kCols; c0 += kAtOnce) {
                    D v[kAtOnce];
#pragma unroll
                    for (int u = 0; u < kAtOnce; ++u) v[u] = D{};
                    if (live)
                        for (int k = 0; k < NB; ++k) {
                            const D x = li[r + k * A.ld];
#pragma unroll
                            for (int u = 0; u < kAtOnce; ++u)
                                K::msub_conj(v[u], x, lj[sycl::min(c0 + u, cols - 1) + k * A.ld]);
                        }
#pragma unroll
                    for (int u = 0; u < kAtOnce; ++u) {
                        const int c = c0 + u;
                        const bool mine = live && c < cols && (I != J || c <= r);
                        const D w = mine ? K::Ar::add(a[r + c * A.ld], v[u]) : K::make(typename K::R(r == c));
                        if (next) s[r + c * NB] = w;
                        else if (mine) a[r + c * A.ld] = w;
                    }
                }
                if (!next) return;

                const int fail = K::factor(it, s, r, part);
                it.barrier(sycl::access::fence_space::local_space);
                if (live)
                    for (int c = part; c <= r; c += kParts) a[r + c * A.ld] = s[r + c * NB];
                if (lid == 0 && fail != 0) info_cell(A.info + b).store(j0 + NB + fail);
            });
    });
}

}  // namespace

template <typename Scalar>
bool potrf_tiled_fits(std::size_t slm_budget_bytes, int max_wg_size, int n, int batch) {
    const std::int64_t rows = (std::int64_t(n) + NB - 1) / NB - 1;  // rows of tiles in the first update
    const std::int64_t groups = std::max<std::int64_t>(1, rows * (rows + 1) / 2) * batch;
    return max_wg_size >= kWg && NB * NB * sizeof(Scalar) <= slm_budget_bytes &&
           groups <= std::numeric_limits<int>::max() / kWg;
}

template <typename Scalar>
std::size_t potrf_tiled_buffer_size(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    return detail::info_scratch_bytes(ctx, A.batch_size());
}

template <typename Scalar>
Event potrf_tiled_dispatch(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo uplo,
                           Span<std::byte> workspace, Span<int32_t> info_out) {
    using D = typename sycl_device::DevMap<Scalar>::type;
    const auto dev = native::require_launchable(ctx, "potrf_tiled", A, {.square = true, .min_wg = kWg});
    if (uplo != Uplo::Lower) throw batchlas::invalid_argument("potrf_tiled: only Uplo::Lower is implemented");
    const int n = A.rows(), batch = A.batch_size();
    if (!potrf_tiled_fits<Scalar>(resident::device_slm_budget(dev.get_property(DeviceProperty::LOCAL_MEM_SIZE)),
                                  static_cast<int>(dev.get_property(DeviceProperty::MAX_WORK_GROUP_SIZE)), n, batch))
        throw batchlas::invalid_argument("potrf_tiled: the launch does not fit this device");

    BumpAllocator pool(workspace);
    const Span<int32_t> info = detail::info_target(ctx, pool, info_out, static_cast<std::size_t>(batch));
    const Operand<D> op{reinterpret_cast<D*>(A.data_ptr()), info.data(), detail::mask_ptr(detail::call_mask("potrf", A)),
                        A.stride(), A.ld(), n, batch};
    const auto in_turn = [&] { if (!ctx.in_order()) ctx.wait(); };
    launch_factor<Scalar>(ctx, op);
    for (int j = 0; j + NB < n; j += NB) {
        in_turn();
        launch_solve<Scalar>(ctx, op, j);
        in_turn();
        launch_update<Scalar>(ctx, op, j);
    }
    return ctx.get_event();
}

#define BATCHLAS_POTRF_TILED_INSTANTIATE(T)                                                             \
    template bool potrf_tiled_fits<T>(std::size_t, int, int, int);                                      \
    template std::size_t potrf_tiled_buffer_size<T>(Queue&, const MatrixView<T, MatrixFormat::Dense>&); \
    template Event potrf_tiled_dispatch<T>(Queue&, const MatrixView<T, MatrixFormat::Dense>&, Uplo,     \
                                           Span<std::byte>, Span<int32_t>);

BATCHLAS_POTRF_TILED_INSTANTIATE(float)
BATCHLAS_POTRF_TILED_INSTANTIATE(double)
BATCHLAS_POTRF_TILED_INSTANTIATE(std::complex<float>)
BATCHLAS_POTRF_TILED_INSTANTIATE(std::complex<double>)

#undef BATCHLAS_POTRF_TILED_INSTANTIATE

}  // namespace batchlas::ops::potrf
