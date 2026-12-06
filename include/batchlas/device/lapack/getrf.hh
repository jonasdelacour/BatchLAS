// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @ingroup api_device_lapack_lu
/// @brief ?GETRF in a kernel: the LU factorization with partial pivoting of one matrix per
/// executor, in place, in a register, local-memory or blocked tier.
///
/// The routine is getrf(); its routine tag is routine::getrf. The tiers, smallest first, are
/// `tier::Reg<8>`, `tier::Reg<16>`, `tier::Reg<32>` (not for `std::complex<double>`),
/// `tier::Cta<64>`, `tier::Cta<96>`, `tier::Cta<128>` and `tier::Blocked<32>`. Pivots are 1-based
/// int32, as in LAPACK. The unblocked panel kernels getf2(), getf2_panel_device() and
/// getf2_relabel() are in @ref api_device_lowlevel.
// ?GETF2 pivots by row interchanges (getf2) or lazy relabel (getf2_relabel), with a fused pivot
// search (one butterfly, one slot barrier); arith::Fma. detail: the policies and the steps core
// has no SASS-identical form of yet. evidence: docs/perf/lu.md#the-shape-of-the-getrf-device-code
// Reg and Cta are the host tiny and cta routes' bodies; Blocked (any n) is ?GETRF's panel loop on
// the in-group Level 3. detail: the plans, sinks, tier bodies, and the Blocked configuration and
// plan getrs, gesv, getri and inv share.

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <batchlas/device/arith.hh>
#include <batchlas/device/core.hh>
#include <batchlas/device/detail/kernel_attrs.hh>
#include <batchlas/device/exec.hh>
#include <batchlas/device/lapack_aux.hh>
#include <batchlas/device/level1.hh>
#include <batchlas/device/level3/group.hh>
#include <batchlas/device/operand.hh>
#include <batchlas/device/tier.hh>
#include <batchlas/device/workspace.hh>
#include <batchlas/util/group-collectives.hh>

namespace batchlas::device {

namespace detail {

// The pivot key of the tiny tiers: ORDERING field high (lowest wins), winner's LANE low. Every
// ordering field must stay distinct in a partition. evidence: docs/perf/lu.md#the-pivot-key-encoding
inline constexpr int kPivotKeyLaneBits = 8;
inline constexpr int pivot_key(int order_field, int lane) { return (order_field << kPivotKeyLaneBits) | lane; }
inline constexpr int pivot_key_order(int key) { return key >> kPivotKeyLaneBits; }
inline constexpr std::uint32_t pivot_key_lane(int key) {
    return static_cast<std::uint32_t>(key) & ((1u << kPivotKeyLaneBits) - 1u);
}

// ---- level 1/2 steps of ?GETF2 ------------------------------------------------------------------
// A(r0:m-1, c) /= d with ?GETF2's arms (SafeRecip: one reciprocal and a multiply when 1/d is
// finite and nonzero, else a division per element, the sfmin arm), the arm chosen OUTSIDE the
// loop (core rscl selects per element). d != 0 is the caller's test.
template <class Ex, class MA>
BATCHLAS_DEVICE_INLINE void rscl_col(const Ex& ex, typename MA::value_type d, const MA& a, int r0, int c) {
    using T = typename MA::value_type;
    using Ar = arith_t<arith::Fma, T>;
    const auto s = SafeRecip<T>::make(d);
    const Range rows{r0, a.rows()};
    if (s.use_mul) for_each_owned(ex, rows, [&](int i) BATCHLAS_DEVICE_BODY { a(i, c) = Ar::mul(a(i, c), s.r); });
    else for_each_owned(ex, rows, [&](int i) BATCHLAS_DEVICE_BODY { a(i, c) = Ar::div(a(i, c), s.d); });
}

// A(k+1:, k+1:) -= A(k+1:, k) A(k, k+1:), flattened (docs/perf/lu.md#lu-negative-results), two
// roundings (sub of mul); written out, not a for_each_owned_2d lambda: through the lambda the
// panels drift a VOTE, +4 REG (sm_89).
template <class Ex, class MA> BATCHLAS_DEVICE_INLINE void ger_trailing(const Ex& ex, const MA& a, int k) {
    using Ar = arith_t<arith::Fma, typename MA::value_type>;
    const int mm = a.rows() - k - 1;
    const int nn = a.cols() - k - 1;
    if (mm > 0 && nn > 0) {
        const int total = mm * nn;
        const int w = detail::size_of(ex);
        for (int e = ex.lid(); e < total; e += w) {
            const int i = k + 1 + (e % mm);
            const int j = k + 1 + (e / mm);
            a(i, j) = Ar::sub(a(i, j), Ar::mul(a(i, k), a(k, j)));
        }
    }
}

// ---- getf2_relabel policies -------------------------------------------------------------------
struct PivotWinner {
    int row;  // winning logical row
    int src;  // the lane that holds it (policies that broadcast by lane)
};

// Piv over a Scope::Group executor: candidates are rows >= j (a pad item carries rowid -1), a NaN
// magnitude maps to -1 or the lanes disagree on the winner, a non-candidate carries `m`; then
// argmax_allreduce (B1). The leader writes ipiv and keeps info (global, 1-based, sticky).
// evidence: docs/perf/lu.md#pad-rows-and-the-argmax-corrected
template <class Ex, class VS, class IS, class P = int> struct PivotRowsGroup {
    const Ex& ex;
    VS vs;
    IS is;
    int m;
    int lanes;
    IpivSink<P> ipiv;
    int& info;
    template <class Real> BATCHLAS_DEVICE_INLINE PivotWinner argmax(int j, Real mag, int rowid) const {
        const bool cand = (rowid >= j);
        const ArgMax<Real> a = argmax_allreduce(ex, ArgMax<Real>{cand ? rowid : m, (cand && (mag == mag)) ? mag : Real(-1)}, alg::TieLowest{},
                                                argmax_slots(vs, is), m, Real(-1), lanes);
        return {a.index >= m ? j : a.index, 0};  // >= m: unreachable, logical row j exists
    }
    BATCHLAS_DEVICE_INLINE void record(int j, PivotWinner w) const {
        if (ex.leader()) ipiv.set(j, w.row);
    }
    BATCHLAS_DEVICE_INLINE void on_zero(bool zero, int j) const {
        if (zero && ex.leader() && info == 0) info = static_cast<int>(ipiv.base + j + 1);
    }
};
template <class Ex, class VS, class IS, class P>
BATCHLAS_DEVICE_INLINE PivotRowsGroup<Ex, VS, IS, P> pivot_rows_group(const Ex& ex, VS vs, IS is, int m, IpivSink<P> ipiv,
                                                                int& info) {
    return {ex, vs, is, m, detail::team_size_of(ex), ipiv, info};
}

// Piv for one matrix per N-lane Partition (the Reg tier): the (magnitude, key) pair argmax,
// XorUp. A pad row is kept out by the tie-break DIRECTION (`rowid + N` sorts every
// non-candidate below every candidate), not by the `rowid < n` mask; the `mag == mag` map IS
// load-bearing. Lane j keeps ipiv[j]; info is partition-uniform (the pivot is broadcast).
// evidence: docs/perf/lu.md#pad-rows-and-the-argmax-corrected
template <int N, class Px> struct PivotPartition {
    const Px& px;
    int n;
    int lane;
    int& my_piv;
    int& linfo;
    template <class Real> BATCHLAS_DEVICE_INLINE PivotWinner argmax(int j, Real mag, int rowid) const {
        const bool cand = (rowid >= j) && (rowid < n);
        const ArgMax<Real> a = argmax_allreduce(px, ArgMax<Real>{pivot_key(cand ? rowid : (rowid + N), lane), (cand && (mag == mag)) ? mag : Real(-1)},
                                                alg::TieLowest{}, None{}, 0, Real(-1));
        return {pivot_key_order(a.index), static_cast<int>(pivot_key_lane(a.index))};
    }
    BATCHLAS_DEVICE_INLINE void record(int j, PivotWinner w) const {
        if (lane == j) my_piv = w.row;
    }
    BATCHLAS_DEVICE_INLINE void on_zero(bool zero, int j) const {
        if (zero && linfo == 0) linfo = static_cast<int>(j + 1);
    }
};

// Bc through a local-memory row sx (>= NC elements): the item whose rowid is j writes the row,
// one barrier (B2); everyone reads it. No third barrier: docs/perf/lu.md#two-barriers-per-column
template <class Ex, class SX> struct BcastRowLocal {
    const Ex& ex;
    SX sx;
    template <int NC, class Scalar> BATCHLAS_DEVICE_INLINE void publish(int j, const Frag<Scalar, NC>& rA, int rowid, PivotWinner) const {
        if (rowid == j) {
BATCHLAS_UNROLL_FULL
            for (int k = j; k < NC; ++k) sx[static_cast<std::size_t>(k)] = rA[k];
        }
        ex.barrier(Mem::Local);  // B2
    }
    template <int NC, class Scalar> BATCHLAS_DEVICE_INLINE Scalar pivot(int j, const Frag<Scalar, NC>&,
                                                                        PivotWinner) const {
        return sx[static_cast<std::size_t>(j)];
    }
    template <int NC, class Scalar, class F>
    BATCHLAS_DEVICE_INLINE void for_right(int j, int ncols, const Frag<Scalar, NC>&, PivotWinner, F&& f) const {
BATCHLAS_UNROLL_FULL
        for (int k = j + 1; k < NC; ++k) {
            if (k >= ncols) continue;
            f(k, static_cast<Scalar>(sx[static_cast<std::size_t>(k)]));
        }
    }
};
template <class Ex, class SX> BATCHLAS_DEVICE_INLINE BcastRowLocal<Ex, SX> bcast_row_local(const Ex& ex, SX sx) {
    return {ex, sx};
}

// Bc by shuffles from the winner's lane (w.src) of a Partition: no memory, no barrier, one
// select per element (two per complex).
template <class Px> struct BcastShuffle {
    const Px& px;
    template <int NC, class Scalar> BATCHLAS_DEVICE_INLINE void publish(int, const Frag<Scalar, NC>&, int,
                                                                        PivotWinner) const {}
    template <int NC, class Scalar> BATCHLAS_DEVICE_INLINE Scalar pivot(int j, const Frag<Scalar, NC>& rA,
                                                                        PivotWinner w) const {
        return px.bcast(rA[j], static_cast<std::uint32_t>(w.src));
    }
    template <int NC, class Scalar, class F>
    BATCHLAS_DEVICE_INLINE void for_right(int j, int ncols, const Frag<Scalar, NC>& rA, PivotWinner w, F&& f) const {
BATCHLAS_UNROLL_FULL
        for (int k = j + 1; k < NC; ++k) {
            if (k >= ncols) continue;
            f(k, px.bcast(rA[k], static_cast<std::uint32_t>(w.src)));
        }
    }
};
template <class Px> BATCHLAS_DEVICE_INLINE BcastShuffle<Px> bcast_shuffle(const Px& px) { return {px}; }

}  // namespace detail

// ---- ?GETF2, explicit row interchanges ----------------------------------------------------------
/// @ingroup api_device_lowlevel
/// @brief ?GETF2 by explicit row interchanges: `kmax` steps of the unblocked LU of `a`, in place.
///
/// Not covered by the compatibility promise: this is the panel kernel of the host LU routes.
/// Each step k runs the pivot search, records the pivot, swaps the whole rows, scales the column
/// and applies the rank-1 update. The first exactly zero pivot (no epsilon) leaves its column
/// unscaled and is recorded in info. Every item of `ex` calls it with the same arguments.
/// @param[in]     ex    the executor, a `RtGroup<Scope::Sub>` or `RtGroup<Scope::Group>`
/// @param[in,out] a     the panel (a `mat_wide` operand: 64-bit addressing)
/// @param[in]     kmax  the number of steps (not min(m, n))
/// @param[out]    ipiv  step k's pivot row, 1-based, plus `base`
/// @param[in]     info  the running info: the leader's first failure so far, global and 1-based
/// @param[in]     vs    local slots for the pivot exchange (values), one per team
/// @param[in]     is    local slots for the pivot exchange (indices), one per team
/// @param[in]     base  the panel's first global row, added to `ipiv` and info
/// @return the updated info (meaningful on the leader)
// ipiv's base is the panel's global row (no fix-up pass); swapping only columns >= k is the
// classic silently wrong LU.
template <class Ex, class MA, class PV, class VS, class IS>
BATCHLAS_DEVICE_INLINE int getf2(const Ex& ex, const MA& a, int kmax, const PV& ipiv, int info, const VS& vs, const IS& is,
                                 int base = 0) {
    using D = typename MA::value_type;
    constexpr Mem fence = MA::mem == Mem::Local ? Mem::Local : Mem::Global;
    const int m = a.rows();
    const int lanes = detail::team_size_of(ex);  // read once, as the hand kernel did
    for (int k = 0; k < kmax; ++k) {
        int p = iamax<alg::NanSkip>(ex, [&](int i) -> D { return a(i, k); }, Range{k, m}, alg::TieLowest{}, argmax_slots(vs, is), None{}, m,
                                    lanes)
                    .index;
        if (p >= m) p = k;  // unreachable: k < m, so column k always has a row
        if (ex.leader()) ipiv(k) = base + p + 1;
        if (p != k) swap(ex, a.row(k), a.row(p));
        ex.barrier(fence);  // B2
        const D d = a(k, k);
        if (Arith<D>::is_zero(d)) {
            if (ex.leader() && info == 0) info = base + k + 1;
        } else {
            detail::rscl_col(ex, d, a, k + 1, k);
        }
        ex.barrier(fence);  // B3
        detail::ger_trailing(ex, a, k);
        ex.barrier(fence);  // B4
    }
    return info;
}

/// @ingroup api_device_lowlevel
/// @brief getf2() on a panel `A` with the pivots and info in raw memory: the entry of both
/// residencies of the host LU panel kernels.
///
/// Not covered by the compatibility promise. `info_item` is read too (the first failure wins),
/// so a launcher zeroes it first.
/// @param[in]     ex         the executor
/// @param[in,out] A          the panel
/// @param[in]     kmax       the number of steps
/// @param[out]    piv_item   `kmax` pivots, 1-based, plus `piv_base` (int or int64_t)
/// @param[in]     piv_base   added to every pivot and to info
/// @param[in,out] info_item  the info cell (the leader reads and writes it)
/// @param[in]     rval       local slots for the pivot exchange (values)
/// @param[in]     ridx       local slots for the pivot exchange (indices)
template <class Ex, class MA, class ValAcc, class IdxAcc, class P>
inline void getf2_panel_device(const Ex& ex, const MA& A, int kmax, P* piv_item, int piv_base, int* info_item, ValAcc rval,
                               IdxAcc ridx) {
    int info = ex.leader() ? *info_item : 0;
    info = getf2(ex, A, kmax, vec(piv_item, kmax), info, rval, ridx, piv_base);
    if (ex.leader()) *info_item = info;
}

// ---- ?GETF2 on a RowFrag, pivoting by lazy relabel -------------------------------------------------
/// @ingroup api_device_lowlevel
/// @brief ?GETF2 by lazy relabel on rows held in registers: `kmax` steps of the unblocked LU, one
/// matrix row per item.
///
/// Not covered by the compatibility promise: this is the register panel leaf of the LU tiers.
/// Each item holds one row in `rA` and its logical row index in `rowid`; an interchange swaps two
/// labels and moves no data. After the relabel the winner of column j is the item with
/// `rowid` == j. The policies:
/// - `Piv`: `argmax(j, mag, rowid)` -> the winner, `record(j, w)` (ipiv), `on_zero(zero, j)` (info).
/// - `Bc`: `publish(j, rA, rowid, w)` makes the pivot row readable, `pivot(j, rA, w)` returns the
///   pivot, `for_right(j, ncols, rA, w, f)` calls f(k, u_k) for the pivot row's j < k < `ncols`.
/// @param[in,out] rA     this item's row
/// @param[in,out] rowid  this item's logical row index
/// @param[in]     kmax   the number of steps, uniform over the items
/// @param[in]     ncols  the number of columns
/// @param[in,out] piv    the pivot policy
/// @param[in,out] bc     the broadcast policy
// `act = rowid > j` keeps the winner from writing rA while others read its row.
// THREE SPELLINGS ARE SILENT WRONG ANSWERS OR SILENT SPILLS: the j loop's COMPILE-TIME bound with
// `continue` (never `break`; kmax must be uniform, collectives are skipped), publishing the pivot
// row AFTER the relabel, and selecting a complex scalar by if/else, never `?:`.
// evidence: docs/perf/lu.md#the-register-panel-leaf
template <int NC, class Scalar, class Piv, class Bc>
BATCHLAS_DEVICE_INLINE void getf2_relabel(Frag<Scalar, NC>& rA, int& rowid, int kmax, int ncols, Piv& piv, Bc& bc) {
    using Ar = arith_t<arith::Fma, Scalar>;
BATCHLAS_UNROLL_FULL
    for (int j = 0; j < NC; ++j) {
        if (j >= kmax) continue;
        const detail::PivotWinner w = piv.argmax(j, abs1<Scalar>(rA[j]), rowid);  // ?IAMAX
        piv.record(j, w);
        if (rowid == w.row) rowid = j;  // ?SWAP as two labels
        else if (rowid == j) rowid = w.row;
        bc.publish(j, rA, rowid, w);
        const auto sr = SafeRecip<Scalar>::make(bc.pivot(j, rA, w));  // zero: EXACT, no epsilon
        piv.on_zero(sr.zero, j);
        const bool act = (rowid > j);
        if (act) {  // the arms written out: apply()'s value form adds a spill (cfloat n = 24)
            if (sr.use_mul) rA[j] = Ar::mul(rA[j], sr.r);
            else if (!sr.zero) rA[j] = Ar::div(rA[j], sr.d);  // ?GETF2's sfmin arm
        }
        // `k = j + 1` is a COMPILE-TIME lower bound once j is unrolled; unguarded by `zero`: a
        // zero pivot WAS the argmax, so every multiplier is 0 (?GER as a no-op).
        bc.for_right(j, ncols, rA, w, [&](int k, Scalar u) {
            if (act) rA[k] = Ar::sub(rA[k], Ar::mul(rA[j], u));
        });
    }
}

// ==== the public op: getrf<Tier>(ex, A, ipiv, ws [, live]) ======================================
namespace routine {
/// @ingroup api_device_lapack_lu
/// @brief The routine tag of getrf(): names the routine to `with_tier`, `launch`, `tier_info`,
/// `tiers_t` and `buffer_size`.
struct getrf {
    static constexpr const char* name = "getrf";  ///< The routine's name, "getrf".
};
}  // namespace routine

namespace detail {

inline constexpr int kRedSlots = 32;  // pivot-search slots: one per sub-group, WG <= 1024 at SG 32

// The Reg tier's ceiling: complex<double> stops at 16 (32 rows of a 16-byte scalar is 128
// registers before anything else). evidence: docs/perf/lu.md#d3-why-cdouble-stops-at-n16
template <class Scalar> constexpr int reg_cap() { return (Arith<Scalar>::is_complex && std::is_same_v<real_t<Scalar>, double>) ? 16 : 32; }
constexpr int reg_lanes(int n) { return n <= 4 ? 4 : n <= 8 ? 8 : n <= 16 ? 16 : 32; }

// The Cta tier's work-group: about four columns' worth of rows in [64, 512] (getrf_cta.cc's
// leaf width at an unlimited device maximum). evidence: docs/perf/lu.md#lu-negative-results
constexpr int leaf_wg(int n) {
    const int cols = n >= 4 ? 4 : (n < 1 ? 1 : n);
    const long long target = static_cast<long long>(n) * cols;
    int wg = 32;
    while (wg < target && wg < 512) wg <<= 1;
    return wg < 64 ? 64 : wg;
}

// The Cta tier's local memory: the tile at an ODD ld (the row interchange walks a row at
// stride ld; an even ld puts the whole walk in one bank), then the pivot-search slots.
template <class Scalar> struct GetrfCtaPlan {
    WsSlot<Scalar> tile;
    WsSlot<real_t<Scalar>> vs;
    WsSlot<int> is;
    int ld;
    WorkspaceSize size;
};
template <class Scalar> constexpr GetrfCtaPlan<Scalar> getrf_cta_plan(int m, int n) {
    Plan p;
    const int ld = m | 1;
    const auto tile = p.take<Scalar>(WsSpace::Local, static_cast<std::size_t>(ld) * static_cast<std::size_t>(n));
    const auto vs = p.take<real_t<Scalar>>(WsSpace::Local, kRedSlots);
    const auto is = p.take<int>(WsSpace::Local, kRedSlots);
    return {tile, vs, is, ld, p.size()};
}

// An operand's scalar: its value_type, or what its (i, j) names (l3::Global has no value_type).
template <class M> struct lu_value {
    using type = std::remove_cvref_t<decltype(std::declval<const M&>()(0, 0))>;
};
template <class M>
    requires requires { typename M::value_type; }
struct lu_value<M> {
    using type = typename M::value_type;
};
template <class M> using lu_value_t = typename lu_value<M>::type;

// The LU family's Blocked Level 3 configuration: the tier's Alg when it is an l3 preset, else
// 32 x 32 tiles of 2 x 2 per item (256 items, device_lapack_l3_tests' shape).
template <class Scalar, class Tier>
using lu_blocked_cfg_t = std::conditional_t<l3::Config<typename Tier::alg_type>, typename Tier::alg_type,
                                            l3::cfg::RegTiled<Scalar, 32, 32, 8, 2, 2>>;

// The LU family's Blocked local memory: the L3 stages, then getf2's pivot-search slots. No
// global workspace (A is factored in place). lu_blocked_take extends a caller's plan (inv's).
template <class Scalar> struct LuBlockedPlan {
    WsSlot<Scalar> smem;
    WsSlot<real_t<Scalar>> vs;
    WsSlot<int> is;
    WorkspaceSize size;
};
template <class Scalar, class Cfg> constexpr LuBlockedPlan<Scalar> lu_blocked_take(Plan& p) {
    const auto smem = p.take<Scalar>(WsSpace::Local, static_cast<std::size_t>(Cfg::smem_elems));
    const auto vs = p.take<real_t<Scalar>>(WsSpace::Local, kRedSlots);
    const auto is = p.take<int>(WsSpace::Local, kRedSlots);
    return {smem, vs, is, p.size()};
}
template <class Scalar, class Cfg> constexpr LuBlockedPlan<Scalar> lu_blocked_plan() {
    Plan p;
    return lu_blocked_take<Scalar, Cfg>(p);
}

// Where the Reg tier's info goes besides the return value: nowhere (the public op), or the
// launcher's slot (host routes, inside the same `live` branch as the factor store).
struct NoInfo {
    template <class Px> BATCHLAS_DEVICE_INLINE void operator()(const Px&, int) const {}
};

// ONE ELEMENT of the padded tile, per element DELIBERATELY: the one spelling that cannot take
// the address of the caller's register array. Pad rows and columns carry the IDENTITY.
template <class D, class MA> inline D load_pad_identity(const MA& a, int r, int c, int n, bool live) {
    if (live && r < n && c < n) return a(r, c);
    return (r == c) ? Arith<D>::one() : D{};
}

// The Reg tier: lane r of an N-lane Partition owns row r of a compile-time Frag<D, NC>, ?GETF2
// by lazy relabel, the pivot row through Bc (detail::bcast_shuffle, or a launcher's local
// memory policy). THREE INVARIANTS, each breaking SILENTLY: rA is never dynamically indexed;
// N divides the sub-group; every lane of the SUB-GROUP reaches every collective (a dead
// partition passes live = false and factors an identity; n is sub-group uniform).
// The factor is stored at row `rowid` (rows are relabelled, never moved); ipiv 1-based.
// `lane` is px.lid(), read by the caller before it builds the operands (the host route's order).
// evidence: docs/perf/lu.md#lu-the-tiny-tier
template <int NC, class Px, class MA, class PV, class Bc, class Sink>
BATCHLAS_DEVICE_INLINE int getrf_reg_run(const Px& px, int lane, const MA& a, const PV& ipiv, int n, bool live, const Bc& bc,
                                         const Sink& sink) {
    using D = typename MA::value_type;
    Frag<D, NC> rA;
BATCHLAS_UNROLL_FULL
    for (int c = 0; c < NC; ++c) rA[c] = load_pad_identity<D>(a, lane, c, n, live);
    int rowid = lane;   // WHICH matrix row this lane currently owns
    int my_piv = lane;  // lane j accumulates ipiv[j]
    int linfo = 0;
    const detail::PivotPartition<Px::size, Px> piv{px, n, lane, my_piv, linfo};
    getf2_relabel(rA, rowid, n, n, piv, bc);
    if (live) {
BATCHLAS_UNROLL_FULL
        for (int k = 0; k < NC; ++k) {
            if (k >= n) continue;
            if (lane < n) a(rowid, k) = rA[k];  // not `rowid < n`: equivalent, and loop-invariant
        }
        if (lane < n) ipiv(lane) = my_piv + 1;
        sink(px, linfo);
    }
    return linfo;
}

// The Cta tier: stage A into the padded local tile, ?GETF2, store back; info at the leader
// (getf2_panel_device's contract: *info_item is read, first failure wins).
template <class Ex, class MG, class MT, class VS, class IS, class P>
BATCHLAS_DEVICE_INLINE void getrf_cta_run(const Ex& ex, const MG& ag, const MT& at, int kmax, P* piv_item, int piv_base,
                                          int* info_item, const VS& vs, const IS& is) {
    lacpy<Part::Full, Transpose::NoTrans, alg::DivMod>(ex, ag, at);  // stage into the padded ld
    ex.barrier();                                                    // B0
    getf2_panel_device(ex, at, kmax, piv_item, piv_base, info_item, vs, is);
    ex.barrier();                                                    // B5
    lacpy<Part::Full, Transpose::NoTrans, alg::DivMod>(ex, at, ag);  // store
}

// The Blocked tier: ?GETRF's right-looking loop over NB-wide panels of A in global memory. The
// panel is ?GETF2 in place (the host blocked route's global leaf), its interchanges go to the
// columns left and right of it (laswp), then U12 := L11^-1 A12 (in-group trsm, Unit) and
// A22 -= L21 U12 (in-group gemm). getf2 ends on a global barrier (ipiv and the panel are
// visible), one global barrier follows the interchanges, trsm and gemm end on their own. info:
// the leader's first exact zero pivot (global, 1-based, sticky), made uniform at the end.
template <int NB, class Cfg, class Ex, class MA, class PV>
BATCHLAS_DEVICE_INLINE int factor_blocked(const Ex& ex, const MA& a_in, const PV& ipiv, const Workspace& w) {
    using D = typename Cfg::value_type;
    const auto g = l3::global_of(a_in);
    const int m = g.m, n = g.n, mn = m < n ? m : n;
    const auto a = mat_wide(g.p, m, n, g.ld);
    constexpr auto pl = lu_blocked_plan<D, Cfg>();
    const Workspace sm = sub_workspace(w, pl.smem);
    const auto vs = carve_local(w, pl.vs);
    const auto is = carve_local(w, pl.is);
    int info = 0;
    for (int j = 0; j < mn; j += NB) {
        const int jb = mn - j < NB ? mn - j : NB;
        const int j2 = j + jb;
        info = getf2(ex, a.sub(j, j, m - j, jb), jb, vec(&ipiv(j), jb), info, vs, is, j);
        laswp(ex, a.sub(0, 0, m, j), ipiv, j, j2);
        laswp(ex, a.sub(0, j2, m, n - j2), ipiv, j, j2);
        ex.barrier(Mem::Global);
        if (j2 >= n) continue;
        const auto u12 = l3::global_of(a.sub(j, j2, jb, n - j2));
        trsm<Side::Left, Uplo::Lower, Transpose::NoTrans, Diag::Unit, Cfg, NB>(ex, One{}, l3::global_of(a.sub(j, j, jb, jb)), u12, sm);
        if (j2 < m)
            gemm<Transpose::NoTrans, Transpose::NoTrans, Cfg>(ex, NegOne{}, l3::global_of(a.sub(j2, j, m - j2, jb)),
                                                              u12, One{}, l3::global_of(a.sub(j2, j2, m - j2, n - j2)), sm);
    }
    return ex.uniform(info);
}

}  // namespace detail

/// @ingroup api_device_lapack_lu
/// @brief getrf()'s register tier `tier::Reg<N>`: one square matrix of order n <= N per
/// partition of a 32-wide sub-group, no workspace.
///
/// The executor is `Partition<part_size>`, at least N lanes; a 32-item work-group holds
/// 32 / `part_size` matrices (`per_group`). `admits(n)` is 1 <= n <= N (n == N for
/// `tier::Reg<N, true>`). Offered for N <= 32 (16 for `std::complex<double>`). `buffer_size` is
/// empty.
template <int N, bool Exact, class Scalar>
    requires(N <= detail::reg_cap<Scalar>())
struct tier_info<routine::getrf, tier::Reg<N, Exact>, Scalar> {
    static constexpr int part_size = detail::reg_lanes(N);
    static constexpr int wg_size = 32, sg_size = 32;
    using executor = Partition<part_size>;
    static constexpr int per_group = wg_size / part_size;
    static constexpr bool admits(int n) { return n >= 1 && (Exact ? n == N : n <= N); }
    static constexpr WorkspaceSize buffer_size(int) { return {}; }
};
/// @ingroup api_device_lapack_lu
/// @brief getrf()'s local-memory tier `tier::Cta<N>`: one matrix per work-group, copied into local
/// memory, factored there and written back.
///
/// The executor is `WorkGroup<wg_size, 32>` (or a `RtGroup`); `wg_size` is about four columns'
/// worth of rows, 64 to 512. `admits(n)` is 1 <= n <= N. `buffer_size(n)` is local memory only:
/// the n x n tile at an odd leading dimension and 32 pivot-search slots.
template <int N, class Scalar> struct tier_info<routine::getrf, tier::Cta<N>, Scalar> {
    static constexpr int wg_size = detail::leaf_wg(N), sg_size = 32;
    using executor = WorkGroup<wg_size, sg_size>;
    static constexpr int per_group = 1;
    static constexpr bool admits(int n) { return n >= 1 && n <= N; }
    static constexpr WorkspaceSize buffer_size(int n) { return detail::getrf_cta_plan<Scalar>(n, n).size; }
};
/// @ingroup api_device_lapack_lu
/// @brief getrf()'s blocked tier `tier::Blocked<NB>`: any m x n, one matrix per work-group, the
/// matrix left in global memory.
///
/// The executor is `WorkGroup<wg_size, 32>`, `wg_size` the level 3 configuration's item count
/// (256 by default; `Alg` may name an `l3::cfg` preset for the trailing updates, e.g.
/// `l3::cfg::ForWidth<Scalar, W>` for a `WorkGroup<W>`, W in {32, 64, 128, 256}). `admits(n)` is
/// n >= 1. `buffer_size(n)` does not depend on n and is local memory only (the level 3 stages and
/// 32 pivot-search slots); no global workspace.
template <int NB, class Alg, class Scalar> struct tier_info<routine::getrf, tier::Blocked<NB, Alg>, Scalar> {
    using cfg = detail::lu_blocked_cfg_t<Scalar, tier::Blocked<NB, Alg>>;
    static_assert(std::is_same_v<typename cfg::value_type, Scalar>, "getrf: tier::Blocked's l3 configuration is for another scalar type");
    static constexpr int wg_size = cfg::threads, sg_size = 32;
    using executor = WorkGroup<wg_size, sg_size>;
    static constexpr int per_group = 1;
    static constexpr bool admits(int n) { return n >= 1; }
    static constexpr WorkspaceSize buffer_size(int) { return detail::lu_blocked_plan<Scalar, cfg>().size; }
};
/// @ingroup api_device_lapack_lu
/// @brief getrf()'s tiers for `Scalar`, smallest first: `Reg<8>`, `Reg<16>`, `Reg<32>`, `Cta<64>`,
/// `Cta<96>`, `Cta<128>`, `Blocked<32>`; `Reg<32>` is left out for `std::complex<double>`.
template <class Scalar> struct tiers<routine::getrf, Scalar> {
    using type = std::conditional_t<
        (detail::reg_cap<Scalar>() >= 32),
        tier::list<tier::Reg<8>, tier::Reg<16>, tier::Reg<32>, tier::Cta<64>, tier::Cta<96>, tier::Cta<128>, tier::Blocked<32>>,
        tier::list<tier::Reg<8>, tier::Reg<16>, tier::Cta<64>, tier::Cta<96>, tier::Cta<128>, tier::Blocked<32>>>;
};

/// @ingroup api_device_lapack_lu
/// @brief ?GETRF in a kernel: \f$A = PLU\f$ in place for one matrix, by the executor `ex`.
///
/// `a` is overwritten with the unit lower L (diagonal not stored) and U; at step i (0-based) row
/// i + 1 was interchanged with row `ipiv(i)`, both 1-based as in LAPACK. No argument is checked:
/// there is no negative info. A kernel compiles one tier
/// (choose it on the host with `with_tier<routine::getrf, T>`, never by a run-time branch between
/// two tiers).
/// - `tier::Reg<N>`: `ex` a Partition<P> (P >= N, P divides the sub-group); A square, n <= N,
///   n uniform across the sub-group; a dead partition passes `live = false` (it factors an
///   identity and stores nothing; every lane still calls). `ws` unused.
/// - `tier::Cta<N>`: `ex` a WorkGroup<WG, SG> or RtGroup; A m x n with
///   `ws.local` >= buffer_size<routine::getrf, Tier, T>(max(m, n)) bytes; `live` executor-uniform.
/// - `tier::Blocked<NB>`: `ex` a WorkGroup<tier_info::wg_size, 32>; A m x n of any size in
///   global memory (Mat over T*, ItemMat or l3::Global), factored in place by NB-wide panels;
///   ipiv in memory every item reads; `ws.local` >= buffer_size<routine::getrf, Tier, T>(n) bytes, no
///   global workspace; `live` executor-uniform. Alg: an l3::cfg preset for the trailing updates,
///   whose `threads` is the work-group size (`l3::cfg::ForWidth<T, W>`: W items).
/// - `tier::upto<N>`: the first tier of tiers_t<routine::getrf, T> that admits N.
///
/// Workspace: `ws` is this matrix's slice of `buffer_size<routine::getrf, Tier, T>(n)`, local
/// memory only (none for `tier::Reg`).
///
/// @pre Collective: every item of `ex` calls it with the same arguments; `a` must be visible to
/// all items on entry, and `a` and `ipiv` are visible to all on return.
/// @tparam Tier  `tier::Reg<N>`, `tier::Cta<N>`, `tier::Blocked<NB>` or `tier::upto<N>`
/// @param[in]     ex    the executor
/// @param[in,out] a     this matrix (any operand: Mat, ItemMat, ...); overwritten with L and U
/// @param[out]    ipiv  this matrix's min(m, n) pivots, 1-based (a Vec of int or std::int64_t: vec(ipiv + b * n, n))
/// @param[in]     ws    this matrix's workspace slice
/// @param[in]     live  false: a dead matrix of the launch (see the tiers)
/// @return LAPACK's info, uniform across `ex`:
/// @retval 0  success, or `live` false
/// @retval k  (k > 0) \f$U_{kk}\f$ is exactly zero (the first such k); the factorization is
///            complete, but U is singular and a solve with it divides by zero
template <class Tier, class Ex, class MA, class PV>
BATCHLAS_DEVICE_INLINE int getrf(const Ex& ex, const MA& a, const PV& ipiv, const Workspace& ws = {}, bool live = true) {
    using D = detail::lu_value_t<MA>;
    using Tr = resolve_tier_t<routine::getrf, D, Tier>;
    static_assert(HasTier<routine::getrf, Tr, D>, "getrf: this tier is not offered for this scalar type");
    if constexpr (tier::is_reg_v<Tr>) {
        static_assert(Tr::n_max <= Ex::size, "getrf: tier::Reg<N> needs a Partition of at least N lanes");
        return detail::getrf_reg_run<Tr::n_max>(ex, ex.lid(), a, ipiv, a.cols(), live,
                                                detail::bcast_shuffle(ex), detail::NoInfo{});
    } else if constexpr (tier::is_cta_v<Tr>) {
        if (!live) return 0;
        const int m = a.rows(), n = a.cols();
        const auto pl = detail::getrf_cta_plan<D>(m, n);
        const auto at = mat_wide<Mem::Local>(carve_local(ws, pl.tile).get_raw(), m, n, pl.ld);
        int info = 0;
        detail::getrf_cta_run(ex, a, at, m < n ? m : n, &ipiv(0), 0, &info, carve_local(ws, pl.vs), carve_local(ws, pl.is));
        return ex.uniform(info);
    } else {
        using Cfg = detail::lu_blocked_cfg_t<D, Tr>;
        static_assert(Ex::size == Cfg::threads, "getrf: tier::Blocked runs on a WorkGroup of tier_info::wg_size items");
        if (!live) return 0;
        return detail::factor_blocked<Tr::nb, Cfg>(ex, a, ipiv, ws);
    }
}

}  // namespace batchlas::device
