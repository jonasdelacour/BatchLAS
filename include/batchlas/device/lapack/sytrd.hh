// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @brief Reduction of a symmetric or Hermitian matrix to real tridiagonal form, `sytrd`
/// (xSYTRD / xHETRD), inside a kernel.
///
/// `sytrd<UL, Tier>` leaves the diagonal d, the off-diagonal e and the reflector scalars tau of
/// \f$A = Q T Q^H\f$, with the reflectors in A in LAPACK's packing. Two tiers:
/// - `tier::Cta<N>`, N in {4, 8, 16, 32}: the unblocked xSYTD2 on a tile in local memory, n <= N,
///   one matrix per `SgpPartition<N>`, either triangle.
/// - `tier::Blocked<NB, Alg>`: `Uplo::Lower` only, any n, one matrix per `WorkGroup<256>` with A
///   in global memory (xLATRD panels and the in-group her2k trailing update);
///   `Alg = l3::cfg::ForWidth<T, W>` runs it on a `WorkGroup<W>`, W in {32, 64, 128, 256}.
///
/// Both tiers need 32-wide sub-groups (`tier_info::sg_size` is 32). The tile-level `sytd2` the
/// Cta tier runs is in @ref api_device_lowlevel.
/// @ingroup api_device_lapack_eig
// Strict port: arith::Native and the replaced kernels' expression shapes. detail holds the CTA
// body (sytrd_cta_run, the host sytrd_cta kernel's too), the xLATRD lower panel (latrd_lower_run,
// the host latrd kernel's too) and the forms core does not reproduce bit for bit yet: Fit gemv /
// her2.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <batchlas/device.hh>
#include <batchlas/device/level3/group.hh>
#include <batchlas/device/sg_partition.hh>
#include <batchlas/util/group-collectives.hh>

namespace batchlas::device {

namespace detail {

// x1 conj(y1) + x2 conj(y2): one term of a rank-2 Hermitian update. Real: one expression, so
// it contracts to fma(x1, y1, x2 * y2) as the hand kernel's did.
template <class Ops, class Scalar> BATCHLAS_DEVICE_INLINE Scalar her2_term(const Scalar& x1, const Scalar& y1,
                                                                           const Scalar& x2, const Scalar& y2) {
    using Ar = arith_t<Ops, Scalar>;
    if constexpr (Ar::is_complex) return Ar::add(Ar::mul(x1, Ar::conj(y1)), Ar::mul(x2, Ar::conj(y2)));
    else return x1 * y1 + x2 * y2;
}

// y(r) := (A x)(r) * alpha with item r computing output row r (core gemv's RowOwner without
// the loop); x is read across owners. alpha multiplies on the right, as `y *= tau` did.
template <class Ops, class Ex, class Scalar, class MA, class X, class Y>
BATCHLAS_DEVICE_INLINE void gemv_rows(const Fit<Ex>& ex, const Scalar& alpha, const MA& a, const Published<X>& xp, const Y& y) {
    using Ar = arith_t<Ops, Scalar>;
    const auto& x = xp.v;
    const int m = a.rows(), n = a.cols(), r = ex.lid();
    if (r >= 0 && r < m) {
        Scalar acc = Ar::zero();
        for (int c = 0; c < n; ++c) Ar::mac(acc, a(r, c), x(c));
        y(r) = Ar::mul(acc, alpha);
    }
}

// A := A - (x y^H + y x^H) on the FULL square A (both triangles), one row per item.
template <class Ops, class Ex, class X, class Y, class MA>
BATCHLAS_DEVICE_INLINE void her2_full_sub(const Fit<Ex>& ex, const Published<X>& xp, const Published<Y>& yp, const MA& a) {
    using T = typename MA::value_type;
    using Ar = arith_t<Ops, T>;
    const auto& x = xp.v;
    const auto& y = yp.v;
    const int m = a.rows(), n = a.cols(), r = ex.lid();
    if (r >= 0 && r < m) {
        const T xr = x(r), yr = y(r);
        for (int c = 0; c < n; ++c) {
            const T xc = x(c), yc = y(c);
            a(r, c) = Ar::sub(static_cast<T>(a(r, c)), her2_term<Ops>(xr, yc, yr, xc));
        }
    }
}

// One sytd2 step on the active block blk: [alpha; x] = col one element per item (alpha on item
// ar), row is col's conjugate mirror. Reflector; mirrored write-back; then, unless tau == 0,
// v := reflector, w := A v tau, w += (-tau/2)(v^H w) v, A -= v w^H + w v^H.
template <Uplo UL, class Ops, class Ex, class Blk, class Col, class Row, class V, class W, class T, class F>
BATCHLAS_DEVICE_INLINE void sytd2_step(const Ex& ex, int i, int m, int ar, const Blk& blk, const Col& col, const Row& row,
                                    const V& v, const W& w, bool x_active, T& tau_lane, F& on_step) {
    using Ar = arith_t<Ops, T>;
    const Fit<Ex> fx{ex};
    const int lane = ex.lid();
    const auto vm = v.head(m);
    const auto wm = w.head(m);
    const bool is_alpha = lane == ar;
    T alpha = Ar::zero(), x = Ar::zero();
    if (lane < m) {
        const T e = col(lane);
        if (is_alpha) alpha = e;
        else x = e;
    }
    const T taui = larfg_lanes<alg::Phase, Ops>(ex, m, ar, alpha, x, x_active);
    if (x_active) {  // both triangles: the block update reads the full block
        col(lane) = x;
        row(lane) = Ar::conj(x);
    }
    if (is_alpha) {
        col(ar) = alpha;
        row(ar) = Ar::conj(alpha);
        if constexpr (UL == Uplo::Upper) tau_lane = taui;
        on_step(i, alpha, taui);
    }
    if (taui != Ar::zero()) {
        copy(fx, unit_head<Refl::QR, DiagFill::Keep>(col, ar), vm);
        sync<Scope::Own>(ex);
        if (is_alpha) {  // LAPACK's temporary unit; the block ops read v, not the column
            col(ar) = Ar::one();
            row(ar) = Ar::one();
        }
        sync<Scope::Own>(ex);
        detail::gemv_rows<Ops>(fx, taui, blk, assume_published(vm), wm);
        sync<Scope::Own>(ex);
        const T alpha2 = T(-0.5) * taui * dotc<Scope::Own, Ops>(fx, vm, wm);
        axpy<Ops>(fx, Scalar<T>{alpha2}, vm, wm);
        sync<Scope::Own>(ex);
        detail::her2_full_sub<Ops>(fx, assume_published(vm), assume_published(wm), blk);
        sync<Scope::Own>(ex);
        if (is_alpha) {
            col(ar) = alpha;
            row(ar) = Ar::conj(alpha);
        }
        sync<Scope::Own>(ex);
    } else if constexpr (UL == Uplo::Upper) {
        if (is_alpha) row(ar) = Ar::conj(alpha);
    }
}

}  // namespace detail

/// @brief xSYTD2 / xHETD2 on the n x n leading block of a resident tile held in full storage
/// (both triangles, real diagonal), one row per item.
///
/// Leaves LAPACK's packing with every element's conjugate mirror kept: d(i) = A(i,i), and
/// - `Uplo::Upper`: e(i) = A(i,i+1), reflector i in A(0:i-1, i+1) with its unit at row i;
/// - `Uplo::Lower`: e(i) = A(i+1,i), reflector i in A(i+2:n-1, i) with its unit at row i+1.
///
/// Step k touches only its active block, so column k is final once step k has run. COLLECTIVE
/// over `ex`.
/// @tparam UL  the packing to leave (both triangles are read)
/// @param[in]     ex       the executor, one row per item (n <= `Ex::size`)
/// @param[in,out] a        the tile, full storage
/// @param         v        scratch of at least n elements
/// @param         w        scratch of at least n elements
/// @param[in]     n        the order of the leading block
/// @param[in]     on_step  `on_step(i, beta, tau)` runs on the item holding reflector i's alpha
///                         right after the reflector is formed
/// @return `Uplo::Upper`: tau(lid) on item lid (0 past n - 2); `Uplo::Lower`: 0 (tau reaches the
///         caller through `on_step`)
/// @ingroup api_device_lowlevel
template <Uplo UL, class Ops = arith::Native, class Ex, class MA, class V, class W, class F = NoOp>
BATCHLAS_DEVICE_INLINE typename MA::value_type sytd2(const Ex& ex, const MA& a, const V& v, const W& w, int n, F&& on_step = {}) {
    using T = typename MA::value_type;
    const int lane = ex.lid();
    T tau_lane = arith_t<Ops, T>::zero();
    if constexpr (UL == Uplo::Upper) {
        for (int k = n - 1; k >= 1; --k) {  // annihilate A(0:k-2, k); alpha = A(k-1, k)
            detail::sytd2_step<UL, Ops>(ex, k - 1, k, k - 1, a.sub(0, 0, k, k), a.col(k).head(k), a.row(k).head(k), v, w,
                                              lane < k - 1, tau_lane, on_step);
            sync<Scope::Own>(ex);
        }
    } else {
        for (int i = 0; i <= n - 2; ++i) {  // annihilate A(i+2:n-1, i); alpha = A(i+1, i) on item 0
            const int s = i + 1, m = n - s;
            detail::sytd2_step<UL, Ops>(ex, i, m, 0, a.sub(s, s, m, m), a.col(i).tail(s).head(m), a.row(i).tail(s).head(m),
                                              v, w, lane >= 1 && lane < m, tau_lane, on_step);
        }
    }
    return tau_lane;
}

namespace detail {

// Local memory as the decorated pointer the Upper tile views take (never &acc[off]: generic).
template <class T> BATCHLAS_DEVICE_INLINE typename local_mptr<T>::pointer decorated_ptr(const sycl::local_accessor<T, 1>& a) {
    return a.template get_multi_ptr<sycl::access::decorated::yes>().get();
}
template <class T> BATCHLAS_DEVICE_INLINE T* decorated_ptr(T* p) { return p; }

// sytd2<Upper> on the full Hermitian tile (ld LDA, zero past n) at A_local[base_a]; returns
// tau(lane), 0 for lane >= n-1. The inliner declines this body for complex Scalar, so the call
// carries decorated local pointers by value: an accessor taken by reference is copied to the
// stack (cf/cd Upper STACK 0->344).
template <typename Scalar, int32_t LDA, size_t P, bool M>
inline Scalar sytd2_upper_tile(const SubGroupPartition<P, M>& part, typename local_mptr<Scalar>::pointer A_local,
                               int32_t base_a,
                               typename local_mptr<Scalar>::pointer V_local, int32_t base_v, typename local_mptr<Scalar>::pointer W_local,
                               int32_t base_w, int32_t n) {
    using LP = typename local_mptr<Scalar>::pointer;
    using Tile = Mat<Scalar, Dyn, Dyn, Ext<LDA>, Mem::Local, Cyclic, LP>;
    using Col = Vec<Scalar, Dyn, Unit, Mem::Local, Cyclic, LP>;
    return sytd2<Uplo::Upper>(wrap(part), Tile{A_local, Dyn{n}, Dyn{n}, {}, base_a}, Col{V_local, Dyn{n}, {}, base_v},
                              Col{W_local, Dyn{n}, {}, base_w}, n);
}

// The CTA tier's one body (P x P tile, ld P): the Hermitian tile from A's UL triangle, sytd2,
// d / e / tau out, the reduced tile back to A. Buf is the local memory's base (a
// sycl::local_accessor<Scalar, 1>, or a decorated pointer) and base_* the element offsets of this
// problem's tile, v and w. live == false (a masked-off item) reduces a zero tile and stores
// nothing. The host sytrd_cta kernel and device::sytrd<UL, tier::Cta<P>> both run it.
template <Uplo UL, class Scalar, size_t P, bool M, class Buf, class MA, class DV, class EV, class TV>
BATCHLAS_DEVICE_INLINE void sytrd_cta_run(const SubGroupPartition<P, M>& part, const Buf& A_local, int32_t base_a,
                                       const Buf& V_local, int32_t base_v, const Buf& W_local, int32_t base_w,
                                       const MA& A, DV D_prob, EV E_prob, TV TAU_prob, int32_t n, bool live) {
    constexpr int kP = static_cast<int>(P);
    const auto ex = wrap(part);
    const int32_t lane = static_cast<int32_t>(part.get_local_linear_id());
    // Views with the local base itself: the uniform base keeps [R.X4+UR] addressing.
    using Tile = Mat<Scalar, Ext<kP>, Ext<kP>, Ext<kP>, Mem::Local, Cyclic, Buf>;
    using Col = Vec<Scalar, Dyn, Unit, Mem::Local, Cyclic, Buf>;
    const Tile tile{A_local, {}, {}, {}, base_a};

    // Item r loads row r of the named triangle (coalesced); Im(diag) dropped; zero past n.
    lacpy<UL == Uplo::Upper ? Part::Upper : Part::Lower, Transpose::NoTrans, alg::RowMirror, alg::EdgeZeroPad, DiagFill::Real>(Fit{ex}, A, tile, live);
    group_barrier(part);

    if constexpr (UL == Uplo::Upper) {
        const Scalar tau_lane = sytd2_upper_tile<Scalar, kP>(part, decorated_ptr(A_local), base_a,
                                                             decorated_ptr(V_local), base_v,
                                                             decorated_ptr(W_local), base_w, n);
        // The tridiagonal straight off the reduced tile.
        if (live && lane < n) {
            D_prob(lane) = A_local[base_a + lane + lane * kP];
        }
        if (live && lane < (n - 1)) {
            E_prob(lane) = A_local[base_a + lane + (lane + 1) * kP];
            TAU_prob(lane) = tau_lane;
        }
    } else {
        // d(i), e(i), tau(i) leave as reflector i is formed (d(i) is final by then). live by
        // value: a flag the nested lambda takes by reference can land in local memory.
        sytd2<Uplo::Lower>(ex, tile, Col{V_local, Dyn{n}, Unit{}, base_v}, Col{W_local, Dyn{n}, Unit{}, base_w}, n,
                           [&, live](int32_t i, const Scalar& beta, const Scalar& taui) {
                               if (live) {
                                   E_prob(i) = beta;
                                   TAU_prob(i) = taui;
                                   D_prob(i) = tile(i, i);
                               }
                           });
        if (live && lane == 0) {
            D_prob(n - 1) = A_local[base_a + (n - 1) + (n - 1) * kP];
        }
    }

    group_barrier(part);

    // Write back A, one row per lane.
    if (live) lacpy<Part::Full, Transpose::NoTrans, alg::RowOwner>(Fit{ex}, tile.sub(0, 0, n, n), A);
}

// The CTA tier's workspace: the N x N tile (ld N), then v and w (N each), all local.
template <int N, class Scalar> struct sytrd_cta_plan {
    Plan plan{};
    WsSlot<Scalar> a{}, v{}, w{};
    constexpr sytrd_cta_plan()
        : a(plan.take<Scalar>(WsSpace::Local, static_cast<std::size_t>(N) * N)), v(plan.take<Scalar>(WsSpace::Local,
                                                                                                     N)),
          w(plan.take<Scalar>(WsSpace::Local, N)) {}
};

// ---- xLATRD, Lower: one work-group, A in global memory ------------------------------------------
// xLATRD's column update of panel column i: A(r, i) -= V(r, :i) W(i, :i)^H + W(r, :i) V(i, :i)^H,
// each term subtracted from the running value (not a gemv: beta = 1 sums first), for A(i, i) on
// the item with `diag` and rows r in [r0, r1) as lid, lid + stride, ... V is the unit-head panel
// in Ab; vip / wip hold V(i, :i) and W(i, :i). The one body of latrd_lower_run and of the host
// grid kernel (whose work-groups split the rows).
template <class AB, class WB, class Loc>
BATCHLAS_DEVICE_INLINE void latrd_col_update_run(const AB& Ab, const WB& Wb, const Loc& vip_local, const Loc& wip_local, int i, bool diag,
                                              int r0, int r1, int lid, int stride) {
    using T = std::remove_cvref_t<decltype(Ab(0, 0))>;
    if (diag) {
        T aii = Ab(i, i);
        for (int p = 0; p < i; ++p) {
            const T vip = vip_local[p];
            const T wip = wip_local[p];
            aii -= vip * ::batchlas::device::conj(wip) + wip * ::batchlas::device::conj(vip);
        }
        Ab(i, i) = aii;
    }
    for (int r = r0 + lid; r < r1; r += stride) {
        T val = Ab(r, i);
        for (int p = 0; p < i; ++p) {
            const T wip = wip_local[p];
            const T vip = vip_local[p];
            const T vrp = (r == p + 1) ? T(1) : ((r > p + 1) ? T(Ab(r, p)) : T(0));
            const T wrp = Wb(r, p);
            val -= vrp * ::batchlas::device::conj(wip) + wrp * ::batchlas::device::conj(vip);
        }
        Ab(r, i) = val;
    }
}

// w -= V (W^H v) + W (V^H v) over rows i + 1 .. n - 1, the panel's first i columns: the 2 i dot
// products at once, G items each on every G-th row, then each row's update. No collective (one
// group reduction per panel column was 29% of syevd: float, n = 240).
// part: latrd_dot_slots elements of local memory. COLLECTIVE, ends without a barrier.
constexpr std::size_t latrd_dot_slots(int wg, int nb) { return static_cast<std::size_t>(std::max(wg, 2 * nb) + 2 * nb); }
template <int WG, class Scalar, class AB, class WB, class Loc>
BATCHLAS_DEVICE_INLINE void latrd_wy_update(const WorkGroup<WG>& ex, const AB& Ab, const WB& Wb, int n, int i, int ib, const Scalar* v,
                                         Scalar* w, const Loc& part) {
    using Ar = arith_t<arith::ExplicitInline, Scalar>;
    const int lid = ex.lid(), nd = 2 * i, base = std::max(WG, 2 * ib);
    if (nd == 0) return;
    const int G = sycl::clamp(WG / nd, 1, 8);
    for (int e = lid; e < nd * G; e += WG) {
        const int q = e / G;
        const Scalar* const x = q < i ? &Ab(0, q) : &Wb(0, q - i);
        Scalar acc = Ar::zero();
#pragma unroll 4
        for (int r = i + 1 + e % G; r < n; r += G) Ar::mac_conj(acc, x[r], v[r]);
        part[e] = acc;
    }
    ex.barrier(Mem::Local);
    for (int q = lid; q < nd; q += WG) {
        Scalar acc = part[q * G];
        for (int t = 1; t < G; ++t) acc = Ar::add(acc, Scalar(part[q * G + t]));
        part[base + q] = acc;
    }
    ex.barrier(Mem::Local);
    for (int r = i + 1 + lid; r < n; r += WG) {
        Scalar wr = w[r];
#pragma unroll 4
        for (int p = 0; p < i; ++p) {
            Ar::msub(wr, Ab(r, p), Scalar(part[base + i + p]));
            Ar::msub(wr, Wb(r, p), Scalar(part[base + p]));
        }
        w[r] = wr;
    }
}

// w(i0:) := A(i0:, i0:) v(i0:) from the lower triangle (stored diagonal), each element read once,
// where a hemv reads it twice. Sub-group s takes every S-th block of B columns, the order reversed
// on every other round to balance the triangle; its lane l takes rows l, l + 32, ... and adds
// A x into the sub-group's own accumulator. The block's B dot products A^H x leave by one recursive
// halving over the lanes. work: latrd_symv_slots(WG, m) elements of local memory; v visible.
// COLLECTIVE over 32-wide sub-groups; ends on a local barrier.
constexpr std::size_t latrd_symv_slots(int wg, int m) { return static_cast<std::size_t>(wg / 32 + 1) * static_cast<std::size_t>(m); }
template <int WG, class Scalar, class AB, class Loc>
BATCHLAS_DEVICE_INLINE void latrd_symv(const WorkGroup<WG>& ex, const AB& Ab, int n, int i0, const Scalar* v, Scalar* w, const Loc& work) {
    using Ar = arith_t<arith::ExplicitInline, Scalar>;
    constexpr int SG = 32, S = WG / SG, B = 8;
    static_assert(WG % SG == 0);
    const auto sub = ex.it.get_sub_group();
    const int m = n - i0, sg = static_cast<int>(sub.get_group_linear_id()), lane = static_cast<int>(sub.get_local_linear_id());
    const std::ptrdiff_t lda = Ab.ld();
    const Scalar* const x = v + i0;
    const auto y = work + sg * m, t = work + S * m;
    for (int r = lane; r < m; r += SG) y[r] = Ar::zero();
    for (int round = 0; B * round * S < m; ++round) {
        const int c0 = B * (round * S + (round % 2 == 0 ? sg : S - 1 - sg));
        if (c0 >= m) continue;
        const Scalar* const a0 = &Ab(i0, i0 + c0);
        Scalar vc[B], tc[B];
BATCHLAS_UNROLL_FULL
        for (int j = 0; j < B; ++j) {
            vc[j] = c0 + j < m ? x[c0 + j] : Ar::zero();
            tc[j] = Ar::zero();
        }
        // One row of the block, its B loads issued together. corner: the row may cross the diagonal
        // (c0 <= r < c0 + B); it reads the diagonal again for the elements above it, and drops them.
        const auto row = [&](int r, auto corner) BATCHLAS_DEVICE_BODY {
            Scalar e[B];
BATCHLAS_UNROLL_FULL
            for (int j = 0; j < B; ++j) e[j] = a0[r + (corner.value ? sycl::min(j, r - c0) : j) * lda];
            const Scalar xr = x[r];
            Scalar acc = y[r];
BATCHLAS_UNROLL_FULL
            for (int j = 0; j < B; ++j) {
                Ar::mac(acc, corner.value && r < c0 + j ? Ar::zero() : e[j], vc[j]);
                Ar::mac_conj(tc[j], corner.value && r <= c0 + j ? Ar::zero() : e[j], xr);
            }
            y[r] = acc;
        };
        int r = lane + ((sycl::max(c0 - lane, 0) + SG - 1) / SG) * SG;
        if (r < m) row(r, std::true_type{});
        for (r += SG; r < m; r += SG) row(r, std::false_type{});
        const auto halve = [&](auto h, int bit) BATCHLAS_DEVICE_BODY {
            const bool up = (lane & bit) != 0;
BATCHLAS_UNROLL_FULL
            for (int j = 0; j < h.value; ++j) {
                const Scalar got = shuffle_xor(sub, up ? tc[j] : tc[j + h.value], static_cast<std::uint32_t>(bit));
                tc[j] = Ar::add(up ? tc[j + h.value] : tc[j], got);
            }
        };
        halve(std::integral_constant<int, 4>{}, 1);
        halve(std::integral_constant<int, 2>{}, 2);
        halve(std::integral_constant<int, 1>{}, 4);
BATCHLAS_UNROLL_FULL
        for (int bit = B; bit < SG; bit *= 2) tc[0] = Ar::add(tc[0], shuffle_xor(sub, tc[0], static_cast<std::uint32_t>(bit)));
        // Lane l holds column c0 + bitreverse3(l), read from a nibble table: the bit-by-bit form
        // became llvm.bitreverse.i3, an integer width the Metal emitter rejects.
        const int c = c0 + static_cast<int>((0x73516240u >> (4 * (lane & 7))) & 7u);
        if (lane < B && c < m) t[c] = tc[0];
    }
    ex.barrier(Mem::Local);
    for (int r = ex.lid(); r < m; r += WG) {
        Scalar sum = t[r];
BATCHLAS_UNROLL_FULL
        for (int g = 0; g < S; ++g) sum = Ar::add(sum, Scalar(work[g * m + r]));
        w[i0 + r] = sum;
    }
    ex.barrier(Mem::Local);
}

// The lower panel's one body (the host LatrdLowerPanelKernelLegacy's too): reduces columns 0 ..
// ib-1 of the n x n matrix Ab (lower triangle read; ib <= n - 1) and forms W (n x ib), as xLATRD
// UPLO = 'L'. Reflector i leaves in Ab(i+2:, i) with its unit Ab(i+1, i) := 1 (the trailing update
// reads it; the caller writes e back afterwards); on_reflector(i, beta, tau) runs on item 0 as it
// is formed. Ab / Wb: (r, c), data(), ld(). v / wcol: n elements each in memory VM, shared by the
// work-group; vip / wip: ib elements of local memory. The hand kernel's expressions (std::complex
// operators, Native and ExplicitInline policies). Ends on a global barrier. COLLECTIVE.
// dots: latrd_wy_update's local memory, or NoDots: one group reduction per panel column (the host
// kernel's bits). symv: A v by latrd_symv in that memory, on 256 items in 32-wide sub-groups.
struct NoDots {};
template <int WG, Mem VM = Mem::Local, class Scalar, class AB, class WB, class Loc, class F, class Dots = NoDots>
BATCHLAS_DEVICE_INLINE void latrd_lower_run(const WorkGroup<WG>& ex, const AB& Ab, const WB& Wb, int n, int ib, Scalar* v_ptr, Scalar* wcol_ptr,
                                         const Loc& vip_local, const Loc& wip_local, F&& on_reflector, const Dots& dots = {}, bool symv = false) {
    using Real = real_t<Scalar>;
    using arith::Native;
    const int lid = ex.lid();
    const sycl::group<1> g = ex.it.get_group();
    const auto A = mat(Ab.data(), n, n, Ab.ld());
    const auto W = mat(Wb.data(), n, ib, Wb.ld());
    const auto vfull = vec<VM>(v_ptr, n);
    const auto wfull = vec<VM>(wcol_ptr, n);

    for (int i = 0; i < ib; ++i) {
        if (i >= n - 1) break;

        if (lid < i) {
            const int p = lid;
            vip_local[p] = (i == p + 1) ? Scalar(1) : Ab(i, p);
            wip_local[p] = Wb(i, p);
        }
        ex.barrier(Mem::Local);

        latrd_col_update_run(Ab, Wb, vip_local, wip_local, i, lid == 0, i + 1, n, lid, WG);
        ex.barrier(Mem::Global);

        // Householder reflector of A(i+1:, i); |x|^2 as re*re + im*im of the element in place, each
        // part scaled by 2^-e, e the exponent of max |x| (larfg_lanes' scaling), so no square
        // under- or overflows (float entries near 2^-70 lost 3e-4 of the spectrum unscaled). A
        // power of two scales exactly: without under- or overflow the bits are the unscaled sum's.
        const auto x = A.col(i).tail(i + 2);
        Real mag = Real(0);
        for_each_owned(ex, x.size(), [&](int k) {
            const Scalar& xk = x(k);
            if constexpr (Arith<Scalar>::is_complex) mag = sycl::fmax(mag, sycl::fmax(sycl::fabs(xk.real()), sycl::fabs(xk.imag())));
            else mag = sycl::fmax(mag, sycl::fabs(xk));
        });
        const Real xmax = detail::scope_reduce<Scope::Group>(ex, mag, sycl::maximum<Real>());
        const int xexp = detail::pow2_exponent(xmax);
        const Real sc = sycl::ldexp(Real(1), -xexp);
        const Real sumsq = reduce<Scope::Group>(ex, x.size(), [&](int k) {
            const Scalar& xk = x(k);
            if constexpr (Arith<Scalar>::is_complex) {
                const Real re = xk.real() * sc;
                const Real im = xk.imag() * sc;
                return re * re + im * im;
            } else {
                const Real xs = xk * sc;
                return xs * xs;
            }
        });
        Scalar alpha = Scalar(0);
        if (lid == 0 && i + 1 < n) {
            alpha = Ab(i + 1, i);
        }
        alpha = ::batchlas::portable::group_broadcast(g, alpha);

        Scalar tau_i = Scalar(0);
        Scalar scale = Scalar(0);

        if (lid == 0) {
            // xLARFG scalars, alg::PhaseN1: a complex alpha reflects at the last column too.
            const auto h = larfg_scalars<alg::PhaseN1>(alpha, sycl::sqrt(sumsq) * sycl::ldexp(Real(1), xexp), x.size() + 1);
            tau_i = h.tau;
            scale = h.scale;
            on_reflector(i, h.beta, tau_i);
            Ab(i + 1, i) = Scalar(1);
        }

        tau_i = ::batchlas::portable::group_broadcast(g, tau_i);
        scale = ::batchlas::portable::group_broadcast(g, scale);

        if (tau_i != Scalar(0)) scal<Native>(ex, scale, x);
        ex.barrier(Mem::Global);

        // w = tau (A v - V W^H v - W V^H v), w -= tau/2 (v^H w) v.
        const auto v = vfull.tail(i + 1);
        const auto w = wfull.tail(i + 1);
        // i by value: on AdaptiveCpp (Metal and its CPU device) a by-reference capture of this
        // barrier loop's counter gives NaN eigenvalues (syev_blocked Upper n = 96).
        for_each_owned(ex, i + 1, n, [&, i](int r) { vfull(r) = (r == i + 1) ? Scalar(1) : A(r, i); });
        bool done = false;
        if constexpr (!std::is_same_v<Dots, NoDots> && WG == 256) {
            if (symv) {
                ex.barrier(Mem::Global);
                latrd_symv(ex, Ab, n, i + 1, v_ptr, wcol_ptr, dots);
                done = true;
            }
        }
        if (!done)
            hemv<Uplo::Lower, alg::RowOwnerSplitStoredDiag, arith::ExplicitInline>(
                ex, One{}, trailing(Ab, i + 1, n), ex.publish(trailing(vfull, i + 1)), Zero{}, trailing(wfull, i + 1));

        if constexpr (!std::is_same_v<Dots, NoDots>) latrd_wy_update(ex, Ab, Wb, n, i, ib, v_ptr, wcol_ptr, dots);
        else for (int p = 0; p < i; ++p) {
            const auto vcol = unit_head(A.col(p), p + 1).tail(i + 1);
            const auto wcol = W.col(p).tail(i + 1);
            const auto gd = dot_many<Transpose::ConjTrans, Scope::Group, Native>(ex, v, wcol, vcol);
            const Scalar gamma = gd[0], delta = gd[1];
            map(ex, w, [&](Scalar wr, Scalar vrp, Scalar wrp) { return wr - (vrp * gamma + wrp * delta); }, w, vcol,
                wcol);
        }

        scal<Native>(ex, tau_i, w);
        const Scalar dot = dotc<Scope::Group, Native>(ex, v, w);
        axpy<Native>(ex, Scalar(-0.5) * tau_i * dot, v, w);
        copy(ex, w, W.col(i).tail(i + 1));
        ex.barrier(Mem::Global);
    }
}

// ---- the Blocked tier ---------------------------------------------------------------------------
// A column-major matrix in global memory as latrd_lower_run reads it.
template <class Scalar> struct ColView {
    Scalar* p;
    int ld_;
    BATCHLAS_DEVICE_INLINE Scalar& operator()(int r, int c) const { return p[r + c * ld_]; }
    BATCHLAS_DEVICE_INLINE Scalar* data() const { return p; }
    BATCHLAS_DEVICE_INLINE int ld() const { return ld_; }
};

// The trailing update's tile: the tier's Alg when it is an l3 preset (its threads are the
// work-group), else the preset the device_lapack_l3 tests cover (256 items).
template <class Scalar, class Alg> struct sytrd_cfg_of {
    using type = l3::cfg::RegTiled<Scalar, 32, 32, 8, 2, 2>;
};
template <class Scalar, l3::Config Alg> struct sytrd_cfg_of<Scalar, Alg> {
    static_assert(std::is_same_v<typename Alg::value_type, Scalar>, "sytrd: the tier's l3 Cfg is for another scalar type");
    using type = Alg;
};
template <class Scalar, class Alg = alg::Default> using blocked_cfg = typename sytrd_cfg_of<Scalar, Alg>::type;

// xSYTD2 UPLO = 'L' with the whole matrix in local memory, 256 items: the Blocked tier's path for a
// small n. Each step splits its m x m block over 2^k rows times P columns-mod-P, so the items stay busy as m
// shrinks, and sums through local memory (a group reduction costs more than the step's arithmetic).
// Leaves a, d, e and tau as sytrd_blocked_run does. t: sytrd_resident_slots elements of local memory.
#if BATCHLAS_SYCL_IMPL_ACPP
inline constexpr std::size_t kSytrdResidentBytes = 28 * 1024;  // Metal: 32 KB, 2 KB of it the launch's own
#else
inline constexpr std::size_t kSytrdResidentBytes = 46 * 1024;  // sm_89 refuses some launches just above
#endif
constexpr std::size_t sytrd_resident_slots(int n) { return static_cast<std::size_t>(n) * (n + 2) + 256; }
template <class Scalar, class DV, class EV, class TV, class Loc>
BATCHLAS_DEVICE_INLINE void sytrd_resident_run(const WorkGroup<256>& ex, const l3::Global<Scalar>& a, const DV& d, const EV& e, const TV& tau,
                                            const Loc& t) {
    using Ar = Arith<Scalar>;
    using R = real_t<Scalar>;
    const int n = a.m, lid = ex.lid();
    const Loc v = t + n * n, w = v + n, part = w + n;
    const auto rows_log2 = [](int m) BATCHLAS_DEVICE_BODY {  // 2^k >= m, 16 <= 2^k <= 256
        int k = 4;
        while ((1 << k) < m) ++k;
        return k;
    };
    {
        const int k = rows_log2(n), r = lid & ((1 << k) - 1), P = 256 >> k;
        if (r < n)
            for (int c = lid >> k; c < n; c += P) {
                const Scalar x = r >= c ? a(r, c) : Ar::conj(a(c, r));
                t[r + c * n] = r == c ? Ar::make(Ar::re(x), R(0)) : x;
            }
    }
    ex.barrier(Mem::Local);
    constexpr int G = 8;  // the items that sum one dot product
    const auto sum_parts = [&]() BATCHLAS_DEVICE_BODY {
        ex.barrier(Mem::Local);
        Scalar acc = part[0];
        for (int g = 1; g < G; ++g) acc += part[g];
        return acc;
    };
    for (int i = 0; i < n - 1; ++i) {
        const int s = i + 1, m = n - s;
        const Loc x = t + s + i * n, blk = t + s + s * n;
        const auto norm2 = [&, m](R sc) BATCHLAS_DEVICE_BODY {
            if (lid < G) {
                R acc = R(0);
                for (int k = 1 + lid; k < m; k += G) {
                    const Scalar xk = x[k];
                    const R re = Ar::re(xk) * sc, im = Ar::im(xk) * sc;
                    acc += Ar::is_complex ? re * re + im * im : re * re;
                }
                part[lid] = Ar::make(acc, R(0));
            }
            return Ar::re(sum_parts());
        };
        // ||x||; only a sum near under- or overflow (or 0) takes larfg_lanes' scaling by 2^-e.
        using L = std::numeric_limits<R>;
        constexpr R lo = L::min() / (L::epsilon() * L::epsilon()), hi = L::max() * L::epsilon();
        const R ssq = norm2(R(1));
        R xnorm;
        if (ssq > lo && ssq < hi) {
            xnorm = sycl::sqrt(ssq);
        } else {
            ex.barrier(Mem::Local);
            if (lid < G) {
                R mag = R(0);
                for (int k = 1 + lid; k < m; k += G) mag = sycl::fmax(mag, sycl::fmax(sycl::fabs(Ar::re(x[k])), sycl::fabs(Ar::im(x[k]))));
                part[lid] = Ar::make(mag, R(0));
            }
            ex.barrier(Mem::Local);
            R xmax = R(0);
            for (int g = 0; g < G; ++g) xmax = sycl::fmax(xmax, Ar::re(part[g]));
            const int xexp = pow2_exponent(xmax);
            ex.barrier(Mem::Local);
            xnorm = sycl::sqrt(norm2(sycl::ldexp(R(1), -xexp))) * sycl::ldexp(R(1), xexp);
        }
        const Scalar alpha = x[0];
        const auto h = larfg_scalars<alg::PhaseN1>(alpha, xnorm, m);
        const bool live = !(h.tau == Scalar(0));
        ex.barrier(Mem::Local);
        if (lid == 0) {
            e(i) = h.beta;
            tau(i) = h.tau;
            v[0] = Scalar(1);
        } else if (lid < m) {
            const Scalar vk = live ? Ar::mul(x[lid], h.scale) : Scalar(x[lid]);
            v[lid] = vk;
            x[lid] = vk;
        }
        ex.barrier(Mem::Local);
        if (!live) continue;
        // w := tau A v, w -= tau/2 (v^H w) v, A -= v w^H + w v^H (both triangles).
        const int k = rows_log2(m), r = lid & ((1 << k) - 1), P = 256 >> k, c0 = lid >> k;
        if (r < m) {
            Scalar acc = Ar::zero();
#pragma unroll 4
            for (int c = c0; c < m; c += P) Ar::mac(acc, blk[r + c * n], v[c]);
            part[lid] = acc;
        }
        ex.barrier(Mem::Local);
        if (lid < m) {
            Scalar acc = part[lid];
            for (int p = 1; p < P; ++p) acc += part[lid + (p << k)];
            w[lid] = Ar::mul(acc, h.tau);
        }
        ex.barrier(Mem::Local);
        if (lid < G) {
            Scalar acc = Ar::zero();
            for (int q = lid; q < m; q += G) Ar::mac_conj(acc, v[q], w[q]);
            part[lid] = acc;
        }
        const Scalar a2 = Ar::mul(Scalar(R(-0.5)) * h.tau, sum_parts());
        if (lid < m) w[lid] = w[lid] + Ar::mul(a2, v[lid]);
        ex.barrier(Mem::Local);
        if (r < m) {
            const Scalar vr = v[r], wr = w[r];
#pragma unroll 4
            for (int c = c0; c < m; c += P) {
                const Scalar y = blk[r + c * n] - her2_term<arith::Native>(vr, Scalar(w[c]), wr, Scalar(v[c]));
                blk[r + c * n] = Ar::is_complex && r == c ? Ar::make(Ar::re(y), R(0)) : y;
            }
        }
        ex.barrier(Mem::Local);
    }
    ex.barrier(Mem::Global);
    const int k = rows_log2(n), r = lid & ((1 << k) - 1), P = 256 >> k;
    if (r < n)
        for (int c = lid >> k; c < n; c += P) {
            if (r == c + 1) a(r, c) = e(c);
            else if (r + 1 == c) a(r, c) = Ar::conj(e(r));
            else if (r >= c) a(r, c) = t[r + c * n];
            if (r == c) d(r) = t[r + c * n];
        }
    ex.barrier(Mem::Global);
}

// The Blocked tier's workspace: W (n x NB, ld n), v and wcol (n each) in global memory; in local
// memory one slot, which the panel (vip and wip, NB each, then its dot products or latrd_symv's
// accumulators) and the L3 stage take in turn. latrd_symv runs on 256 items while that slot is at most 16 KB
// (float to n = 448, double to 220; double gains nothing from it), 24 KB for complex (complex<float>
// to 334); past it local memory is O(NB), so any n fits.
template <int NB, class Scalar, class Cfg = blocked_cfg<Scalar>> struct sytrd_blocked_plan {
    Plan plan{};
    WsSlot<Scalar> w{}, v{}, wc{}, smem{};
    bool symv, resident;
    constexpr explicit sytrd_blocked_plan(int n)
        : w(plan.take<Scalar>(WsSpace::Global, static_cast<std::size_t>(n) * NB)), v(plan.take<Scalar>(WsSpace::Global,
                                                                                                       n)),
          wc(plan.take<Scalar>(WsSpace::Global, n)),
          symv(Cfg::threads == 256 && (2 * NB + latrd_symv_slots(Cfg::threads, n)) * sizeof(Scalar) <= (Arith<Scalar>::is_complex ? 24 : 16) * 1024),
          resident(Cfg::threads == 256 && sytrd_resident_slots(n) * sizeof(Scalar) <= kSytrdResidentBytes) {
        const std::size_t panel = std::max(latrd_dot_slots(Cfg::threads, NB), symv ? latrd_symv_slots(Cfg::threads, n) : 0);
        smem = plan.take<Scalar>(WsSpace::Local, std::max<std::size_t>(resident ? sytrd_resident_slots(n) : l3::smem_elems<Cfg>(), 2 * NB + panel));
    }
};

// xSYTRD UPLO = 'L' on one n x n matrix per work-group (the host sytrd_blocked's panel loop): per
// NB-column panel, latrd_lower_run on A(j0:, j0:) with W(j0:, :ib), then A22 -= V W^H + W V^H by
// the in-group her2k (Lower triangle only, Im(diag) := 0); finally d(i) = A(i,i) and e(i) back
// into A(i+1, i) and A(i, i+1) = conj(e(i)) (the host restore_tridiag_lower). Im(diag) of the
// input is dropped first. The strictly upper triangle past the superdiagonal is not referenced.
template <int NB, class Cfg, int WG, class Scalar, class DV, class EV, class TV>
BATCHLAS_DEVICE_INLINE void sytrd_blocked_run(const WorkGroup<WG>& ex, const l3::Global<Scalar>& a, const DV& d, const EV& e, const TV& tau,
                                           const Workspace& ws) {
    static_assert(WG == Cfg::threads, "sytrd: tier::Blocked runs on a WorkGroup of its l3 Cfg's threads");
    static_assert(NB <= WG, "sytrd: tier::Blocked<NB> needs NB <= the work-group size (latrd's vip / wip load)");
    using Ar = Arith<Scalar>;
    const int n = a.m, lda = a.ld;
    const sytrd_blocked_plan<NB, Scalar, Cfg> plan(n);
    if constexpr (Cfg::threads == 256)
        if (plan.resident) {
            sytrd_resident_run(ex, a, d, e, tau, carve_local(ws, plan.smem).get());
            return;
        }
    Scalar* const wp = carve_global(ws, plan.w);
    Scalar* const vp = carve_global(ws, plan.v);
    Scalar* const wcp = carve_global(ws, plan.wc);
    const auto vip = carve_local(ws, plan.smem).get();
    const auto wip = vip + NB, dots = wip + NB;
    const Workspace sm = sub_workspace(ws, plan.smem);
    const bool symv = plan.symv && ex.it.get_sub_group().get_max_local_range()[0] == 32;

    if constexpr (Ar::is_complex) {
        for_each_owned(ex, n,
                       [&](int i) BATCHLAS_DEVICE_BODY { a(i, i) = Ar::make(Ar::re(a(i, i)), real_t<Scalar>(0)); });
        ex.barrier(Mem::Global);
    }
    const int k = n - 1;
    for (int j0 = 0; j0 < k; j0 += NB) {
        const int ib = std::min(NB, k - j0);
        const int j2 = j0 + ib, n2 = n - j2;
        const ColView<Scalar> ap{a.p + j0 + j0 * lda, lda};
        const ColView<Scalar> wv{wp + j0, n};
        latrd_lower_run<WG, Mem::Global>(ex, ap, wv, n - j0, ib, vp, wcp, vip, wip,
                                         [&, j0](int i, const Scalar& beta, const Scalar& t) BATCHLAS_DEVICE_BODY {  // j0 by value: see the latrd i
                                             e(j0 + i) = beta;
                                             tau(j0 + i) = t;
                                         }, dots, symv);
        if (n2 > 0)
            her2k<Uplo::Lower, Transpose::NoTrans, Cfg>(ex, NegOne{},
                                                        l3::Global<Scalar>{a.p + j2 + j0 * lda, lda, n2, ib},
                                                         l3::Global<Scalar>{wp + j2, n, n2, ib}, One{}, l3::Global<Scalar>{a.p + j2 + j2 * lda, lda, n2, n2}, sm);
    }
    for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
        d(i) = a(i, i);
        if (i < n - 1) {
            const Scalar ei = e(i);
            a(i + 1, i) = ei;
            a(i, i + 1) = ::batchlas::device::conj(ei);
        }
    });
    ex.barrier(Mem::Global);
}

}  // namespace detail

/// @brief The elements of local memory `tier::Blocked` holds a whole n x n matrix in, or 0 past the
/// order it does so for.
/// @tparam Scalar the matrix's scalar type
/// @param n the order
/// @ingroup api_device_lowlevel
template <class Scalar> constexpr std::size_t sytrd_resident_elems(int n) {
    const std::size_t k = detail::sytrd_resident_slots(n);
    return k * sizeof(Scalar) <= detail::kSytrdResidentBytes ? k : 0;
}

namespace routine {
/// @brief The routine tag of `sytrd` (xSYTRD / xHETRD) for `with_tier`, `launch` and
/// `buffer_size`.
/// @tparam UL  the triangle of A that is read
/// @ingroup api_device_lapack_eig
template <Uplo UL> struct sytrd {
    /// The name `with_tier` puts in its error message.
    static constexpr const char* name = "sytrd";
};
}  // namespace routine

/// @brief The `tier::Cta<N>` tier of `sytrd`: n <= N, N in {4, 8, 16, 32}, one matrix per
/// `SgpPartition<N>`, `wg_size` 32, `sg_size` 32, 32 / N matrices per work-group, local workspace
/// only.
/// @ingroup api_device_lapack_eig
template <Uplo UL, int N, class Alg, class Scalar> struct tier_info<routine::sytrd<UL>, tier::Cta<N, Alg>, Scalar> {
    static_assert(N == 4 || N == 8 || N == 16 || N == 32, "sytrd: tier::Cta<N> has N in {4, 8, 16, 32}");
    static constexpr int wg_size = 32;  // the smallest launch: one sub-group, 32 / N problems
    static constexpr int sg_size = 32;
    using executor = SgpPartition<N>;
    static constexpr int per_group = wg_size / N;
    static constexpr bool admits(int n) { return n >= 1 && n <= N; }
    static constexpr WorkspaceSize buffer_size(int) { return detail::sytrd_cta_plan<N, Scalar>{}.plan.size(); }
};
/// @brief The `tier::Blocked<NB, Alg>` tier of `sytrd`, `Uplo::Lower` only: any n >= 1, one
/// matrix per `WorkGroup<wg_size>` (`sg_size` 32), global and local workspace.
///
/// `wg_size` is `Alg::threads` when `Alg` is an `l3::cfg` preset for `Scalar` (e.g.
/// `l3::cfg::ForWidth<Scalar, W>`, W in {32, 64, 128, 256}), else 256. NB <= `wg_size`.
///
/// Mirror an Upper input into the lower triangle first, with
/// `mirror<Uplo::Upper, Transpose::ConjTrans>`, as the Blocked tier of `syev` does.
/// @ingroup api_device_lapack_eig
// The host sytrd_blocked's restriction.
template <int NB, class Alg, class Scalar> struct tier_info<routine::sytrd<Uplo::Lower>, tier::Blocked<NB, Alg>, Scalar> {
    using cfg = detail::blocked_cfg<Scalar, Alg>;
    static constexpr int wg_size = cfg::threads;  // the her2k tile's items
    static constexpr int sg_size = 32;
    using executor = WorkGroup<wg_size, sg_size>;
    static constexpr int per_group = 1;
    static constexpr bool admits(int n) { return n >= 1; }
    static constexpr WorkspaceSize buffer_size(int n) { return detail::sytrd_blocked_plan<NB, Scalar, cfg>(n).plan.size(); }
};
/// @brief The tiers `with_tier` tries for `sytrd`, smallest first: `tier::Cta<4>` to
/// `tier::Cta<32>`, then `tier::Blocked<32>` for `Uplo::Lower` only.
/// @ingroup api_device_lapack_eig
template <Uplo UL, class Scalar> struct tiers<routine::sytrd<UL>, Scalar> {
    using cta = tier::list<tier::Cta<4>, tier::Cta<8>, tier::Cta<16>, tier::Cta<32>>;
    using type = std::conditional_t<UL == Uplo::Lower, tier::list<tier::Cta<4>, tier::Cta<8>, tier::Cta<16>, tier::Cta<32>, tier::Blocked<32>>, cta>;
};

/// @brief xSYTRD / xHETRD on one n x n symmetric or Hermitian matrix A inside a kernel:
/// \f$A = Q T Q^H\f$ with T real tridiagonal.
///
/// Only the UL triangle of A is read, and the imaginary part of its diagonal is ignored. d(i) =
/// T(i,i), e(i) the off-diagonal and tau(i), i < n - 1, the reflector scalars, all of A's scalar
/// type.
/// - `tier::Cta<N>` (unblocked, xSYTD2): n <= N, one matrix per `SgpPartition<N>`. A leaves in
///   LAPACK's packing with both triangles written: the reflectors in UL and the conjugate mirror
///   in the other. Local workspace only.
/// - `tier::Blocked<NB, Alg>`: `Uplo::Lower`, any n, one matrix in global memory per
///   `WorkGroup<tier_info::wg_size>` (256, or `Alg::threads` for an `l3::cfg` preset). A leaves in LAPACK's lower packing plus A(i, i+1) = conj(e(i)); the rest of
///   the upper triangle is not referenced. `ws.global` is this matrix's slice.
///
/// COLLECTIVE over the executor; both tiers run at sub-group size 32.
/// @tparam UL    the triangle of A that is read (`tier::Blocked<NB>`: `Uplo::Lower`)
/// @tparam Tier  `tier::Cta<N>` or `tier::Blocked<NB>`, from `with_tier`
/// @param[in]     ex    the executor the tier names (`launch<R, Tier, T>::exec(it)`)
/// @param[in,out] A     the n x n matrix (a `Mat`); the reflectors on return
/// @param[out]    d     n elements, the diagonal of T
/// @param[out]    e     n - 1 elements, the off-diagonal of T
/// @param[out]    tau   n - 1 elements, the reflector scalars
/// @param         ws    this matrix's slices of `buffer_size<routine::sytrd<UL>, Tier, T>(n)`
/// @param[in]     live  false for a dead slot of a packed launch (same n): A, d, e and tau are
///                      neither read nor written, `ws` is used as scratch and every collective is
///                      reached
/// @retval 0   success, and always when `live` is false
/// @retval -2  A is not square, or n < 1 (or n > N for `tier::Cta<N>`)
/// @ingroup api_device_lapack_eig
template <Uplo UL, class Tier, class Ex, class MA, class DV, class EV, class TV>
BATCHLAS_DEVICE_INLINE int sytrd(const Ex& ex, const MA& A, const DV& d, const EV& e, const TV& tau, const Workspace& ws,
                                 bool live = true) {
    using T = std::remove_cv_t<typename MA::value_type>;
    using R = routine::sytrd<UL>;
    using Tr = resolve_tier_t<R, T, Tier>;
    static_assert(HasTier<R, Tr, T>, "sytrd: the routine has no such tier (tier::Cta<N>; tier::Blocked<NB> for Uplo::Lower)");
    if constexpr (tier::is_blocked_v<Tr>) {
        constexpr int WG = tier_info<R, Tr, T>::wg_size;
        static_assert(std::is_same_v<Ex, WorkGroup<WG>>, "sytrd: tier::Blocked<NB> runs on device::WorkGroup<tier_info::wg_size> (one matrix per work-group)");
        if (!live) return 0;  // one matrix per work-group: the whole group is dead
        const auto a = l3::global_of(A);
        if (a.m < 1 || a.n != a.m) return -2;
        detail::sytrd_blocked_run<Tr::nb, typename tier_info<R, Tr, T>::cfg>(ex, a, d, e, tau, ws);
        return 0;
    } else {
        constexpr int N = Tr::n_max;
        static_assert(std::is_same_v<Ex, SgpPartition<N, false>> || std::is_same_v<Ex, SgpPartition<N, true>>,
                      "sytrd: tier::Cta<N> runs on device::SgpPartition<N> (device::make_partition<N>(sg))");
        const int n = A.rows();
        if (n < 1 || n > N || A.cols() != n) return -2;
        const detail::sytrd_cta_plan<N, T> plan{};
        const auto a = carve_local(ws, plan.a).get();
        const auto v = carve_local(ws, plan.v).get();
        const auto w = carve_local(ws, plan.w).get();
        detail::sytrd_cta_run<UL, T, static_cast<size_t>(N)>(ex.part, a, 0, v, 0, w, 0, A, d, e, tau, n, live);
        return 0;
    }
}

}  // namespace batchlas::device
