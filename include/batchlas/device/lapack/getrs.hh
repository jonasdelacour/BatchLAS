// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @ingroup api_device_lapack_lu
/// @brief ?GETRS in a kernel: the solve \f$\mathrm{op}(A) X = B\f$ for one matrix from getrf()'s
/// factor and pivots, X overwriting B.
///
/// The routine is getrs(); its routine tag is routine::getrs. The tiers are `tier::Reg<8>`,
/// `tier::Reg<16>`, `tier::Reg<32>` (not for `std::complex<double>`) and `tier::Blocked<32>`, each with
/// getrf()'s executor and local workspace plan.
// ?GETRS's device steps (the fused and composed host tiers run them), in detail until core
// Level 3 / lapack_aux has SASS-identical forms of them. Everything else comes from core
// (RtGroup, for_each_owned, lacpy, laswp, lapmr, conj_if, op_view, shift_reduce, select, arith::Fma):
//   trsm_lane          op(A)^{-1} Y, one sub-group, lane i owns row i: core trsv<LanePerRow> per column
//   gemm_nr            C -= op(A) X with X.cols() <= NR accumulators
// Arithmetic is arith::Fma: sycl_device::dev_mul / fma_acc / dev_div bit for bit.
// The public op getrs<TR, Tier>(ex, A, ipiv, B, ws): tier::Blocked (any n, nrhs) is LAPACK's
// ?GETRS on the in-group trsm, with the LU family's executor and local plan (lapack/getrf.hh).

#include <sycl/sycl.hpp>

#include <batchlas/device.hh>
#include <batchlas/util/group-collectives.hh>
#include <batchlas/device/arith.hh>
#include <batchlas/device/detail/kernel_attrs.hh>
#include <batchlas/device/lapack/getrf.hh>
#include <batchlas/device/lapack/solve_reg.hh>
#include <batchlas/device/level3/group.hh>

namespace batchlas::device::detail {

// Y(:, c) := op(A)^{-1} Y(:, c) for c = c0, c0 + cs, ... < Y.cols(), lane i owning row i (rows
// >= A.rows() idle), sub of mul. Collective.
template <Uplo UL, Diag DG, int SG, class MA, class MY>
BATCHLAS_DEVICE_INLINE void trsm_lane(const SubGroup<SG>& ex, const MA& a, const MY& y, int c0, int cs) {
    using T = typename MY::value_type;
    using Ar = arith_t<arith::Fma, T>;
    const int lane = ex.lid();
    const int jb = a.rows();
    for (int c = c0; c < y.cols(); c += cs) {
        T v = (lane < jb) ? y(lane, c) : Ar::zero();
        trsv<UL, Transpose::NoTrans, DG, alg::Div, alg::LanePerRow, arith::Fma, alg::Unfused>(ex, a, v, jb);
        if (lane < jb) y(lane, c) = v;
    }
}

// C := C - op(A) X; X.cols() <= NR is read at run time, accumulators past it are never stored.
// NoTrans: item per row of C, k serial (coalesced down A's columns), the NR columns expanded at
// compile time by static_for. Columns past nrhs re-read column nrhs - 1 into an accumulator that
// is never stored: no branch per column, which a complex mac kept (GetrsFusedN<complex<float>,
// 4>: 1.02-1.03x slower than the hand body), and LLVM still runtime-unrolls k for a real T. Trans:
// sub-group per row of C, lanes stride k, a leader-only shift_reduce, lane 0 writes. ConjTrans
// is Trans of conj_if(A, true).
template <Transpose TA, int NR, class Ex, class MA, class MX, class MC>
BATCHLAS_DEVICE_INLINE void gemm_nr(const Ex& ex, NegOne, const MA& a, const MX& x, One, const MC& c) {
    using T = typename MC::value_type;
    using Ar = arith_t<arith::Fma, T>;
    const int nrhs = x.cols();
    if constexpr (TA == Transpose::NoTrans) {
        const int k = a.cols();
        for_each_owned(ex, c.rows(), [&](int i) BATCHLAS_DEVICE_BODY {
            T acc[NR];
            static_for<NR>([&](auto r) BATCHLAS_DEVICE_BODY { acc[r] = Ar::zero(); });
            for (int kk = 0; kk < k; ++kk) {
                const T av = a(i, kk);
                static_for<NR>([&](auto r) BATCHLAS_DEVICE_BODY {
                    Ar::mac(acc[r], av, x(kk, r < nrhs ? static_cast<int>(r) : nrhs - 1));
                });
            }
            static_for<NR>([&](auto r) BATCHLAS_DEVICE_BODY {
                if (r < nrhs) c(i, r) = Ar::sub(c(i, r), acc[r]);
            });
        });
    } else {
        static_assert(TA == Transpose::Trans, "getrs: gemm_nr ConjTrans is Trans of conj_if(A, true)");
        constexpr int SG = Ex::sg_size;
        const int m = c.rows(), k = a.rows();
        const int lane = ex.lane();
        const auto add = [](T u, T v) { return Ar::add(u, v); };
        for (int t = ex.team(); t < m; t += detail::nteams_of(ex)) {
            T acc[NR];
BATCHLAS_UNROLL_FULL
            for (int r = 0; r < NR; ++r) acc[r] = Ar::zero();
            for (int i = lane; i < k; i += SG) {
                const T av = a(i, t);
BATCHLAS_UNROLL_FULL
                for (int r = 0; r < NR; ++r)
                    if (r < nrhs) Ar::mac(acc[r], av, x(i, r));
            }
BATCHLAS_UNROLL_FULL
            for (int r = 0; r < NR; ++r)
                if (r < nrhs) {
                    const T s = shift_reduce<SG>(ex.sub(), acc[r], add);
                    if (lane == 0) c(t, r) = Ar::sub(c(t, r), s);
                }
        }
    }
}

}  // namespace batchlas::device::detail

// ==== the public op: getrs<TR, Tier>(ex, A, ipiv, B, ws [, live]) ================================
namespace batchlas::device {

namespace routine {
/// @ingroup api_device_lapack_lu
/// @brief The routine tag of getrs() for op(A) = `TR`: names the routine to `with_tier`, `launch`,
/// `tier_info`, `tiers_t` and `buffer_size`.
template <Transpose TR> struct getrs {
    static constexpr const char* name = "getrs";  ///< The routine's name, "getrs".
    static constexpr Transpose trans = TR;        ///< op(A): NoTrans, Trans or ConjTrans.
};
}  // namespace routine

namespace detail {

// getrs's trailing-update configurations, from the tier's Cfg (getrf's) by width and type, not by
// which preset the caller named. A C tile's empty columns cost the same arithmetic as full ones, so
// for FP64, where that arithmetic is the bound, nrhs <= getrs_narrow_nrhs runs on a 16-column tile
// of the same width (stage no larger, so buffer_size is getrf's). FP32 measured no gain, and real
// double at W = 256 keeps main's code (slower narrow at n <= 32). Complex runs on arith::Fma: a
// complex mac in four fma, Explicit's in six operations.
inline constexpr int getrs_narrow_nrhs = 16;
template <class Scalar, int W> struct getrs_narrow_tile {
    static constexpr bool cf = Arith<Scalar>::is_complex && sizeof(Scalar) == 8;
    static constexpr int tm = W == 256 || (cf && W == 32) ? 16 : 32;
    static constexpr int tk = W == 256 ? 16 : 8;
    static constexpr int tc = W == 32 ? 4 : W == 256 ? 1 : 2;
    static constexpr int tr = tm * 16 / (W * tc);
};
template <class Cfg> struct getrs_cfgs {
    using T = typename Cfg::value_type;
    static constexpr int W = Cfg::threads;
    using ops = std::conditional_t<Arith<T>::is_complex, arith::Fma, typename Cfg::ops>;
    using wide = l3::cfg::RegTiled<T, Cfg::TileM, Cfg::TileN, Cfg::TileK, Cfg::ThreadTileRows, Cfg::ThreadTileCols, Cfg::Stages, Cfg::UnrollK, ops>;
    using nt = getrs_narrow_tile<T, (W == 32 || W == 64 || W == 128) ? W : 256>;
    using narrow = l3::cfg::RegTiled<T, nt::tm, 16, nt::tk, nt::tr, nt::tc, 1, 1, ops>;
    static constexpr bool fp64 = sizeof(typename Arith<T>::real_t) == 8;
    static constexpr bool narrows = Cfg::TileN > 16 && fp64 && !(W == 256 && !Arith<T>::is_complex) && narrow::threads == W &&
                                    narrow::smem_elems <= Cfg::smem_elems;
};

// B := U^-1 L^-1 B (NoTrans), or op(L)^-1 op(U)^-1 B (Trans, ConjTrans): the two triangles of
// getrf's factor on the in-group trsm (NB-wide diagonal blocks); each solve ends on a global barrier.
template <Transpose TR, int NB, class Cfg, class Ex, class GA, class GB>
BATCHLAS_DEVICE_INLINE void lu_trsm_pair(const Ex& ex, const GA& a, const GB& b, const Workspace& sm) {
    if constexpr (TR == Transpose::NoTrans) {
        trsm<Side::Left, Uplo::Lower, TR, Diag::Unit, Cfg, NB>(ex, One{}, a, b, sm);
        trsm<Side::Left, Uplo::Upper, TR, Diag::NonUnit, Cfg, NB>(ex, One{}, a, b, sm);
    } else {
        trsm<Side::Left, Uplo::Upper, TR, Diag::NonUnit, Cfg, NB>(ex, One{}, a, b, sm);
        trsm<Side::Left, Uplo::Lower, TR, Diag::Unit, Cfg, NB>(ex, One{}, a, b, sm);
    }
}

// The Blocked tier: ?GETRS as LAPACK spells it. NoTrans: laswp forward on B, then L and U;
// Trans / ConjTrans: op(U), op(L), then laswp backward.
template <Transpose TR, int NB, class Cfg, class Ex, class MA, class PV, class MB>
BATCHLAS_DEVICE_INLINE void solve_blocked(const Ex& ex, const MA& a_in, const PV& piv, const MB& b_in, const Workspace& w) {
    using D = typename Cfg::value_type;
    const auto a = l3::global_of(a_in);
    const auto b = l3::global_of(b_in);
    const auto bw = mat_wide(b.p, b.m, b.n, b.ld);
    constexpr auto pl = detail::lu_blocked_plan<D, Cfg>();
    const Workspace sm = sub_workspace(w, pl.smem);
    if constexpr (TR == Transpose::NoTrans) {
        laswp(ex, bw, piv, 0, a.n);
        ex.barrier(Mem::Global);
    }
    using C = getrs_cfgs<Cfg>;
    if constexpr (C::narrows) {
        if (b.n <= getrs_narrow_nrhs) lu_trsm_pair<TR, NB, typename C::narrow>(ex, a, b, sm);
        else lu_trsm_pair<TR, NB, typename C::wide>(ex, a, b, sm);
    } else {
        lu_trsm_pair<TR, NB, typename C::wide>(ex, a, b, sm);
    }
    if constexpr (TR != Transpose::NoTrans) {
        laswp<Direct::Backward>(ex, bw, piv, 0, a.n);
        ex.barrier(Mem::Global);
    }
}

// The register tier's solve: lane r holds row r of the factor (NoTrans) or its column r (Trans,
// ConjTrans). `row` is the row of B that the interchanges bring to row r, found by undoing them.
template <Transpose TR, int N, class Ex, class MA, class PV, class MB>
BATCHLAS_DEVICE_INLINE void getrs_reg_solve(const Ex& ex, const MA& a, const PV& piv, const MB& b, bool live) {
    using D = lu_value_t<MA>;
    using A = arith_t<arith::Fma, D>;
    const int n = a.rows(), lane = ex.lid();
    const bool mine = live && lane < n;
    const int p = mine ? static_cast<int>(piv(lane)) - 1 : lane;
    int row = lane;
BATCHLAS_UNROLL_FULL
    for (int j = N - 1; j >= 0; --j) {
        if (j >= n) continue;
        const int pj = ex.bcast(p, static_cast<std::uint32_t>(j));
        row = row == j ? pj : row == pj ? j : row;
    }
    const auto entry = [&](int c) BATCHLAS_DEVICE_BODY -> D {
        if constexpr (TR == Transpose::NoTrans) return a(lane, c);
        else if constexpr (TR == Transpose::Trans) return a(c, lane);
        else return A::conj(a(c, lane));
    };
    Frag<D, N> r;
BATCHLAS_UNROLL_FULL
    for (int c = 0; c < N; ++c) {
        D v = A::zero();
        if (mine && c < n) v = entry(c);
        r[c] = v;
    }
    const DivideBy<D> u{SafeRecip<D>::make(mine ? entry(lane) : A::one())};
    if constexpr (TR == Transpose::NoTrans) solve_reg<N>(ex, r, None{}, u, b, n, row, lane, live, true);
    else solve_reg<N>(ex, r, u, None{}, b, n, lane, row, live, true);
}

}  // namespace detail

/// @ingroup api_device_lapack_lu
/// @brief getrs()'s blocked tier `tier::Blocked<NB>`: any n and nrhs; getrf()'s Blocked executor
/// and local plan, no global workspace.
///
/// `buffer_size(n)` and `buffer_size(n, nrhs)` are the same: nrhs does not enter it.
template <Transpose TR, int NB, class Alg, class Scalar>
struct tier_info<routine::getrs<TR>, tier::Blocked<NB, Alg>, Scalar> : tier_info<routine::getrf, tier::Blocked<NB, Alg>, Scalar> {
    using tier_info<routine::getrf, tier::Blocked<NB, Alg>, Scalar>::buffer_size;
    static constexpr WorkspaceSize buffer_size(int n, int) { return buffer_size(n); }
};
/// @ingroup api_device_lapack_lu
/// @brief getrs()'s register tier `tier::Reg<N>`: getrf()'s, one matrix of order n <= N per
/// partition, any nrhs, no workspace.
template <Transpose TR, int N, bool Exact, class Scalar>
    requires(N <= detail::reg_cap<Scalar>())
struct tier_info<routine::getrs<TR>, tier::Reg<N, Exact>, Scalar> : tier_info<routine::getrf, tier::Reg<N, Exact>, Scalar> {
    static constexpr bool repeats_last = true;  // as potrs()'s
    static constexpr WorkspaceSize buffer_size(int, int = 1) { return {}; }
};
/// @ingroup api_device_lapack_lu
/// @brief getrs()'s tiers for `Scalar`, smallest first: `Reg<8>`, `Reg<16>`, `Reg<32>` (not for
/// `std::complex<double>`), `Blocked<32>`.
template <Transpose TR, class Scalar> struct tiers<routine::getrs<TR>, Scalar> {
    using type = std::conditional_t<(detail::reg_cap<Scalar>() >= 32),
                                    tier::list<tier::Reg<8>, tier::Reg<16>, tier::Reg<32>, tier::Blocked<32>>,
                                    tier::list<tier::Reg<8>, tier::Reg<16>, tier::Blocked<32>>>;
};

/// @ingroup api_device_lapack_lu
/// @brief ?GETRS in a kernel: \f$\mathrm{op}(A) X = B\f$ from getrf's factor, B overwritten by X.
///
/// No argument is checked. A zero U(k, k) gives Inf / NaN, as LAPACK does (getrf's info reports
/// it).
/// - `tier::Reg<N>`: `ex` a Partition<P> (P >= N); n <= N, any nrhs (the same n and nrhs for every
///   matrix of the launch); no workspace.
/// - `tier::Blocked<NB, Alg>`: `ex` a WorkGroup<tier_info::wg_size, 32> (256, or W for
///   `Alg = l3::cfg::ForWidth<T, W>`, W in {32, 64, 128, 256}); A n x n and B n x nrhs of
///   any size in global memory; `ws.local` >= buffer_size<routine::getrs<TR>, Tier, T>(n) bytes,
///   no global workspace. The trailing updates take their tile from the width and type, not from
///   `Alg`'s geometry: for double and complex<double>, nrhs <= 16 runs on a 16-column tile (not
///   real double at W = 256); complex runs on fma chains (`arith::Fma`). X differs from the
///   32-column tile's by rounding.
/// - `tier::upto<N>`: the first tier of `tiers_t<routine::getrs<TR>, T>` that admits N.
///
/// @pre Collective as getrf(): every item calls with the same arguments; A, B and ipiv visible to
/// all items on entry; B visible to all on return.
/// @tparam TR    op(A): NoTrans, Trans or ConjTrans (the host's run-time transA)
/// @tparam Tier  `tier::Reg<N>`, `tier::Blocked<NB>` or `tier::upto<N>`
/// @param[in]     ex    the executor
/// @param[in]     a     getrf's L and U of this matrix
/// @param[in]     ipiv  getrf's n pivots, 1-based (a Vec of int or std::int64_t, such as the host getrf's span)
/// @param[in,out] b     this matrix's right-hand sides; overwritten with X
/// @param[in]     ws    this matrix's workspace slice
/// @param[in]     live  false: a dead matrix of the launch (executor-uniform), as in potrs()
/// @retval 0  always (the host getrs has no info)
template <Transpose TR, class Tier, class Ex, class MA, class PV, class MB>
BATCHLAS_DEVICE_INLINE int getrs(const Ex& ex, const MA& a, const PV& ipiv, const MB& b, const Workspace& ws = {}, bool live = true) {
    using D = detail::lu_value_t<MA>;
    using Tr = resolve_tier_t<routine::getrs<TR>, D, Tier>;
    static_assert(HasTier<routine::getrs<TR>, Tr, D>, "getrs: this tier is not offered for this scalar type");
    static_assert(std::is_same_v<D, detail::lu_value_t<MB>>, "getrs: A and B hold one scalar type");
    if constexpr (tier::is_reg_v<Tr>) {
        static_assert(Tr::n_max <= Ex::size, "getrs: tier::Reg<N> needs a Partition of at least N lanes");
        detail::getrs_reg_solve<TR, Tr::n_max>(ex, a, ipiv, b, live);
    } else {
        using Cfg = detail::lu_blocked_cfg_t<D, Tr>;
        static_assert(Ex::size == Cfg::threads, "getrs: tier::Blocked runs on a WorkGroup of tier_info::wg_size items");
        if (live) detail::solve_blocked<TR, Tr::nb, Cfg>(ex, a, ipiv, b, ws);
    }
    return 0;
}

}  // namespace batchlas::device
