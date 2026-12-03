// SPDX-License-Identifier: MIT
#pragma once

// Native batched POSV, the fused register-resident tier for order n <= 32, nrhs <= 4:
// potrf_tiny.cc's unblocked Cholesky followed, in the same kernel, by both triangular
// solves with L still in registers. Zero local memory, zero barriers, every cross-lane
// value a sub-group shuffle. evidence: docs/perf/potrf.md#the-fused-posv-tier
//
// THE ASYMMETRY THAT DECIDES THE DESIGN: lane r holds ROW r of L, so `L y = b` is local,
// but `L^H x = y` needs L(i, r) -- COLUMN access no lane has. Hence an on-the-fly
// transpose: at step i, lane i broadcasts rA[0..i-1] and lane r keeps element c == r;
// N(N-1)/2 shuffles, independent of nrhs. evidence: docs/perf/potrf.md#posv-the-backward-solve-costs-a-transpose
//
// The kernel side only, included by the generated shards (posv_tiny_shard.cc.in); the dispatch,
// posv_tiny.cc, sees the declaration in posv_tiny.hh and none of this.

#include <src/ops/posv/kernels/posv_tiny.hh>
#include <src/kernels/common/launch.hh>

#include <src/ops/potrf/potrf_native.hh>
#include <batchlas/device/lapack/potrf.hh>
#include <batchlas/device/sg_partition.hh>
#include <src/kernels/common/tiny_device.hh>

#include <src/queue.hh>
#include <src/util/resident_capacity.hh>
#include <batchlas/device/detail/kernel_attrs.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace batchlas {

// At namespace scope: a kernel name must not name an internal-linkage entity.
template <typename Scalar, int N, int NC, int NR, int MinBlocks, bool Masked>
class PosvTinyKernel;

namespace ops::posv {

// A launch ABORT, not a slowdown, so it is encoded to fail at COMPILE time. Probed worst is
// 255 (cdouble N=16 NR=4), the ISA ceiling, and that cell SPILLS.
// evidence: docs/perf/potrf.md#the-posv-tiny-tier-is-not-register-resident-for-cdouble
constexpr int kWorstRegsPerThread = 255;
// The bound is per SUB-PARTITION: 64 lanes is 2 warps in one of the four, 1 x 32 x 256 =
// 8,192 of its 16,384. evidence: docs/perf/lu.md#the-register-cap-that-binds-is-per-sub-partition
// Probe: scripts/register_probe.sh out.log '' batchlas_extensions_posv (a cta probe has no tiny kernel).
static_assert(resident::sm89_fits(kWorstRegsPerThread, resident::kTinyWgSize),
              "re-run scripts/register_probe.sh before raising the tiny work-group size");

// A FUNCTOR so the launch bound can be spelled (refused on a lambda); see getrf_tiny.cc,
// whose column bucket NC this shares. Slm moves both cross-lane reads that scale with n
// into local memory: the Cholesky column (every lane stores one element) and the
// backward solve's transposed row (lane i stores its row, each lane loads ONE element).
// evidence: docs/perf/potrf.md#the-posv-local-memory-transpose
// Masked: the batch mask folds into `live`, a template so the unmasked instance is the kernel as
// it was (the runtime fold cost 4.3% on complex<float> n = 16, nrhs = 4 at batch 32768).
template <typename Scalar, int N, int NC, int NR, int Mpw, int MinBlocks, bool Slm, bool Masked>
struct PosvTinyBody {
    using DM = sycl_device::DevMap<Scalar>;
    using D = typename DM::type;
    using R = typename DM::real;
    static constexpr bool real_diag = DM::is_complex;
    using R4 = tiny_native::tiny_r4<R>;
    static constexpr int kCpx = static_cast<int>(sizeof(D) / sizeof(R));
    static constexpr int kW = tiny_native::tiny_r4_width<D>();
    static constexpr int kNV = (N + kW - 1) / kW;   // vectors per buffer: one per lane
    D* ap;
    D* bp;
    int lda, stride_a;
    std::ptrdiff_t ldbp, strbp;
    bool upper;
    int n, nrhs, batch;
    int32_t* info_ptr;
    const std::uint8_t* mask;          // the batch mask, null when unmasked
    sycl::local_accessor<R4, 1> slm;   // 2 phases x 2 parities x Mpw; one element when !Slm

    // b into rB (zero past nrhs), rX zeroed. A function, not a loop in operator(): an
    // always_inline call (potf2_lower) right after a loop is spliced into the loop's exit
    // block, which clang places AHEAD of the loop body, and every block of the kernel moves.
    BATCHLAS_DEVICE_INLINE void load_rhs(D (&rB)[NR], D (&rX)[NR], const D* Bg, int lane, bool row_live) const {
BATCHLAS_UNROLL_FULL
        for (int k = 0; k < NR; ++k) {
            // A BRANCH, not a `?:` over a 16-byte aggregate; see tiny_device.hh.
            D v = D{};
            if (row_live && k < nrhs) {
                v = Bg[static_cast<std::ptrdiff_t>(lane) +
                       static_cast<std::ptrdiff_t>(k) * ldbp];
            }
            rB[k] = v;
            rX[k] = D{};
        }
    }

    BATCHLAS_REQD_SG_SIZE(32) BATCHLAS_LAUNCH_BOUNDS(resident::kTinyWgSize, MinBlocks)
    void operator()(sycl::nd_item<1> it) const {
        constexpr int kMpw = Mpw;
        const auto sg = it.get_sub_group();
        const auto part = make_partition<N>(sg);
        const int wg_id = static_cast<int>(it.get_group_linear_id());
        const int lane = static_cast<int>(part.get_local_linear_id());
        const int pidx = tiny_native::tiny_partition_id(sg, part);
        const int prob_id = wg_id * kMpw + pidx;

        // NO EARLY RETURN: tiny_device.hh's third invariant.
        // The batch mask folds into `live` (I2): an inactive item is a dead slot like a tail one.
        const bool in_range = (prob_id < batch);
        bool live = in_range;
        if constexpr (Masked) live = live && mask[prob_id] != 0;
        const bool row_live = live && (lane < n);
        const int b = in_range ? prob_id : 0;

        const D* __restrict Ag = ap + static_cast<std::ptrdiff_t>(b) * stride_a;
        const D* __restrict Bg = bp + static_cast<std::ptrdiff_t>(b) * strbp;

        // Upper is a LOAD TRANSFORM, not a second algorithm: A = U^H U is the
        // same recurrence on S(i,c) = conj(A(c,i)), so everything below reads
        // "lane r holds row r of L" whichever triangle the caller owns.
        device::Frag<D, NC> rA;
        if (upper) {
            device::detail::reg_load_upper<D, NC>(rA.v, Ag, lda, lane, row_live, real_diag);
        } else {
            device::detail::reg_load_lower<D, NC>(rA.v, Ag, lda, lane, row_live, real_diag);
        }

        D rB[NR];   // b, then y
        D rX[NR];   // y on the pivot lane, then x
        load_rhs(rB, rX, Bg, lane, row_live);

        // --- 1. potrf_tiny's recurrence. Columns >= n skip their collectives (OrderGuard::Skip),
        // legal only because n is kernel-uniform (the entry point rejects a heterogeneous
        // batch). Slm: column j of L through local memory, double-buffered by parity.
        int32_t linfo;
        if constexpr (Slm) {
            linfo = device::detail::potf2_reg<D, N, NC, device::detail::OrderGuard::Skip>(
                device::wrap(part), rA, n, live, device::alg::BcastSlm<kMpw, sycl::local_accessor<R4, 1>>{slm, pidx});
        } else {
            linfo = device::detail::potf2_reg<D, N, NC, device::detail::OrderGuard::Skip>(device::wrap(part), rA, n, live,
                                                                                              device::alg::BcastShuffle{});
        }

        // --- 2. forward solve L y = b, right-looking. L(r, i) is rA[i] on lane r,
        // so the only cross-lane traffic is the pivot row's own values.
BATCHLAS_UNROLL_FULL
        for (int i = 0; i < NC; ++i) {
            if (i >= n) continue;
            const D lii = tiny_native::tiny_bcast<D>(part, rA[i], static_cast<uint32_t>(i));
            const bool zero = sycl_device::dev_is_zero(lii);
            const D rc = sycl_device::dev_recip(lii);
            const bool use_mul = !zero && sycl_device::dev_isfinite(rc) && !sycl_device::dev_is_zero(rc);
BATCHLAS_UNROLL_FULL
            for (int k = 0; k < NR; ++k) {
                if (k >= nrhs) continue;   // kernel-uniform
                const D bi = tiny_native::tiny_bcast<D>(part, rB[k], static_cast<uint32_t>(i));
                // A non-positive-definite leading minor is reported through
                // `info` and LAPACK leaves X undefined; zero is chosen over the
                // inf a bare divide would write, so a residual check reports the
                // failure and not a NaN that propagates into every statistic. A
                // BRANCH on partition-uniform flags: a select pays the divide always.
                D yi = D{};
                if (use_mul) {
                    yi = sycl_device::dev_mul(bi, rc);
                } else if (!zero) {
                    yi = sycl_device::dev_div(bi, lii);
                }
                // Lane i writes rX, never rB: it is this step's shuffle source.
                rX[k] = tiny_native::tiny_select(lane == i, yi, rX[k]);
                const D upd = sycl_device::dev_sub(rB[k], sycl_device::dev_mul(rA[i], yi));
                rB[k] = tiny_native::tiny_select(lane > i, upd, rB[k]);
            }
        }

        // --- 3. backward solve L^H x = y. rX now holds y on lane i; rB is reused
        // for x. The transpose read is the header's subject.
BATCHLAS_UNROLL_FULL
        for (int i = NC - 1; i >= 0; --i) {
            if (i >= n) continue;

            // conj(L(i, lane)) for lanes below i, assembled from lane i's row.
            // The collective is OUTSIDE the lane guard, as it must be.
            D lir = D{};
            if constexpr (Slm) {
                R4* const sp = &slm[((2 + (i & 1)) * kMpw + pidx) * kNV];
                if (lane == i) {
BATCHLAS_UNROLL_FULL
                    for (int v = 0; v < kNV; ++v) {
                        if (v * kW >= i) continue;
                        sp[v] = BATCHLAS_TINY_R4_PACK(D, R, NC, rA, v);
                    }
                }
                sycl::group_barrier(sg);
                if (lane < i) {
                    const R* const rp = reinterpret_cast<const R*>(sp);
                    if constexpr (kCpx == 2) {
                        lir = D{rp[2 * lane], rp[2 * lane + 1]};
                    } else {
                        lir = rp[lane];
                    }
                }
            } else {
BATCHLAS_UNROLL_FULL
                for (int c = 0; c < NC; ++c) {
                    if (c >= i) continue;   // compile-time once both loops are unrolled
                    const D v = tiny_native::tiny_bcast<D>(part, rA[c], static_cast<uint32_t>(i));
                    lir = tiny_native::tiny_select(c == lane, v, lir);
                }
            }

            const D lii = tiny_native::tiny_bcast<D>(part, rA[i], static_cast<uint32_t>(i));
            const D dii = sycl_device::dev_conj(lii);   // real in exact arithmetic; not assumed
            const bool zero = sycl_device::dev_is_zero(dii);
            const D rc = sycl_device::dev_recip(dii);
            const bool use_mul = !zero && sycl_device::dev_isfinite(rc) && !sycl_device::dev_is_zero(rc);

BATCHLAS_UNROLL_FULL
            for (int k = 0; k < NR; ++k) {
                if (k >= nrhs) continue;   // kernel-uniform
                const D yi = tiny_native::tiny_bcast<D>(part, rX[k], static_cast<uint32_t>(i));
                D xi = D{};
                if (use_mul) {
                    xi = sycl_device::dev_mul(yi, rc);
                } else if (!zero) {
                    xi = sycl_device::dev_div(yi, dii);
                }
                // Lane i is the source of rX[k] and of every rA read above, and
                // writes only rB; lanes below i update rX in place.
                rB[k] = tiny_native::tiny_select(lane == i, xi, rB[k]);
                const D upd = sycl_device::dev_sub(rX[k], sycl_device::dev_mul(sycl_device::dev_conj(lir), xi));
                rX[k] = tiny_native::tiny_select(lane < i, upd, rX[k]);
            }
        }

        D* __restrict Aout = ap + static_cast<std::ptrdiff_t>(b) * stride_a;
        if (upper) {
            device::detail::reg_store_upper<D, NC>(rA.v, Aout, lda, lane, row_live);
        } else {
            device::detail::reg_store_lower<D, NC>(rA.v, Aout, lda, lane, row_live);
        }

        if (row_live) {
            D* const dstB = bp + static_cast<std::ptrdiff_t>(b) * strbp;
BATCHLAS_UNROLL_FULL
            for (int k = 0; k < NR; ++k) {
                if (k >= nrhs) continue;
                // No permutation: x_i is the i-th unknown and lane i holds it.
                dstB[static_cast<std::ptrdiff_t>(lane) +
                     static_cast<std::ptrdiff_t>(k) * ldbp] = rB[k];
            }
        }
        if (live && part.leader()) info_ptr[b] = linfo;
    }
};

// The local-memory reads are for the 32-bit types at N >= 16, where they were measured.
template <typename Scalar, int N>
constexpr bool posv_tiny_slm() {
    return (std::is_same_v<Scalar, float> || std::is_same_v<Scalar, std::complex<float>>) && N >= 16;
}

template <typename Scalar, int N, int NC, int NR, int MinBlocks, bool Masked>
Event posv_tiny_launch_b(Queue& ctx,
                         Scalar* a_ptr, int lda, int stride_a,
                         Scalar* b_ptr, int ldb, int stride_b,
                         bool upper, int n, int nrhs, int batch, int32_t* info_ptr,
                         const std::uint8_t* mask) {
    using DM = sycl_device::DevMap<Scalar>;
    using D = typename DM::type;
    static_assert(sizeof(D) == sizeof(Scalar), "device scalar must be layout-compatible");
    static_assert(tiny_native::tiny_n_is_legal(N), "the tiny ladder is {8, 16, 32}");
    static_assert(NR == 1 || NR == 2 || NR == kPosvTinyMaxRhs, "the RHS ladder is {1, 2, 4}");
    static_assert(NC <= N && NC % 2 == 0, "the column bucket is even and within the lanes");

    constexpr int kMpw = resident::pack_matrices_per_wg(
        /*bytes_per_matrix=*/1u, N, /*wg_slm_budget_bytes=*/~std::size_t(0),
        resident::kTinyWgSize, resident::kTinyWgSize, /*max_pack=*/resident::kTinyWgSize / N);
    static_assert(kMpw * N == resident::kTinyWgSize, "the tiny launch must fill its work-group exactly");
    constexpr bool kSlm = posv_tiny_slm<Scalar, N>();
    using Body = PosvTinyBody<Scalar, N, NC, NR, kMpw, MinBlocks, kSlm, Masked>;

    const int num_wg = (batch + kMpw - 1) / kMpw;
    const std::size_t slm_elems = kSlm ? std::size_t(4 * kMpw * Body::kNV) : 1;

    ctx->submit([&](sycl::handler& h) {
        const Body body{
            reinterpret_cast<D*>(a_ptr), reinterpret_cast<D*>(b_ptr), lda, stride_a,
            static_cast<std::ptrdiff_t>(ldb), static_cast<std::ptrdiff_t>(stride_b),
            upper, n, nrhs, batch, info_ptr, mask,
            sycl::local_accessor<typename Body::R4, 1>(sycl::range<1>(slm_elems), h)};
        batchlas::impl::parallel_for<PosvTinyKernel<Scalar, N, NC, NR, MinBlocks, Masked>>(h,
            sycl::nd_range<1>(sycl::range<1>(static_cast<std::size_t>(num_wg) *
                                             static_cast<std::size_t>(resident::kTinyWgSize)),
                              sycl::range<1>(static_cast<std::size_t>(resident::kTinyWgSize))),
            body);
    });
    return ctx.get_event();
}

// The column bucket: {12, 16} under N = 16 and {20, 24, 28, 32} under N = 32.
template <typename Scalar, int N>
constexpr bool posv_nc_legal(int nc) {
    if constexpr (!posv_tiny_slm<Scalar, N>()) return nc == N;
    return N == 16 ? (nc == 12 || nc == 16) : (nc == 20 || nc == 24 || nc == 28 || nc == 32);
}
inline int posv_nc_of(int n, int N) {
    if (N == 16) return n <= 12 ? 12 : 16;
    if (N == 32) return n <= 20 ? 20 : tiny_native::tiny_col_bucket(n, 4);
    return N;
}

// The launch bound per (type, N, NC, NR), each the argmin of a batch-32768 sweep over
// {8, 12, 16}; float is flat within 2% and takes 16 throughout. N = 8 keeps the earlier
// table. evidence: docs/perf/potrf.md#the-posv-local-memory-transpose
template <typename Scalar, int N, int NC, int NR>
constexpr int posv_tiny_min_blocks() {
    if constexpr (std::is_same_v<Scalar, float>) {
        if constexpr (N == 8) return NR == 1 ? 1 : 16;
        return 16;
    } else if constexpr (std::is_same_v<Scalar, std::complex<float>>) {
        if constexpr (N == 8) return NR == 1 ? 16 : 1;
        if constexpr (N == 16) return (NR == 4 || (NR == 2 && NC == 16)) ? 12 : 16;
        if constexpr (NC >= 28 || (NC == 24 && NR == 4)) return 8;
        return 12;
    } else {
        return 1;
    }
}

template <typename Scalar, int N, int NC, int NR, bool Masked>
Event posv_tiny_launch_nc(Queue& ctx, Scalar* a_ptr, int lda, int stride_a, Scalar* b_ptr, int ldb,
                          int stride_b, bool upper, int n, int nrhs, int batch,
                          int32_t* info_ptr, const std::uint8_t* mask) {
    return posv_tiny_launch_b<Scalar, N, NC, NR, posv_tiny_min_blocks<Scalar, N, NC, NR>(), Masked>(
        ctx, a_ptr, lda, stride_a, b_ptr, ldb, stride_b, upper, n, nrhs, batch, info_ptr, mask);
}

template <typename T, int N, int NR, bool Masked>
Event posv_tiny_launch(Queue& ctx,
                       T* a_ptr, int lda, int stride_a,
                       T* b_ptr, int ldb, int stride_b,
                       bool upper, int n, int nrhs, int batch, int32_t* info_ptr,
                         const std::uint8_t* mask) {
    switch (posv_nc_of(n, N)) {
#define BATCHLAS_POSV_TINY_NC(NCC)                                                           \
        case NCC:                                                                            \
            if constexpr (NCC <= N && posv_nc_legal<T, N>(NCC)) {                            \
                return posv_tiny_launch_nc<T, N, NCC, NR, Masked>(ctx, a_ptr, lda, stride_a, b_ptr,  \
                                                          ldb, stride_b, upper, n, nrhs,     \
                                                          batch, info_ptr, mask);            \
            }                                                                                \
            break;
        BATCHLAS_POSV_TINY_NC(8) BATCHLAS_POSV_TINY_NC(12) BATCHLAS_POSV_TINY_NC(16)
        BATCHLAS_POSV_TINY_NC(20) BATCHLAS_POSV_TINY_NC(24) BATCHLAS_POSV_TINY_NC(28)
        BATCHLAS_POSV_TINY_NC(32)
#undef BATCHLAS_POSV_TINY_NC
        default:
            break;
    }
    return posv_tiny_launch_nc<T, N, N, NR, Masked>(ctx, a_ptr, lda, stride_a, b_ptr, ldb, stride_b,
                                            upper, n, nrhs, batch, info_ptr, mask);
}

}  // namespace ops::posv
}  // namespace batchlas

// One <T, N, NR> row of the shards, both mask arms: what posv_tiny.cc's BATCHLAS_POSV_TINY_ARM
// names. A row above the type's ceiling would be a kernel nothing launches.
#define BATCHLAS_POSV_TINY_ROW(T, NN, RR)                                                          \
    static_assert(tiny_cap<T>() >= (NN), "posv_tiny: a shard row above the type's ceiling");    \
    template Event posv_tiny_launch<T, NN, RR, true>(Queue&, T*, int, int, T*, int, int, bool, int,  \
                                                     int, int, int32_t*, const std::uint8_t*);   \
    template Event posv_tiny_launch<T, NN, RR, false>(Queue&, T*, int, int, T*, int, int, bool, int, \
                                                      int, int, int32_t*, const std::uint8_t*);
