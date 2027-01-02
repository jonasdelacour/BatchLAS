// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @brief The symmetric and Hermitian eigensolver driver `syev` (xSYEV / xHEEV) inside a kernel:
/// all eigenvalues of one matrix, ascending, and optionally its eigenvectors.
///
/// Two tiers, picked on the host with `with_tier<routine::syev<J, UL>, T>`:
/// - `tier::Cta<N>`, N in {4, 8, 16, 32}: n <= N, one matrix per `SgpPartition<N>` (32 / N
///   matrices per 32-item work-group) from load to store: the unblocked tridiagonal reduction,
///   steqr and the QL back-transform, with the tile in local memory only.
/// - `tier::Blocked<NB, Alg>`: any n, one matrix per `WorkGroup<256>` with A in global memory:
///   `sytrd<Uplo::Lower, tier::Blocked<NB, Alg>>`, the tridiagonal solver and `ormqr` on this
///   matrix's global workspace slice (an Upper input is mirrored into the lower triangle first).
///   The solver is `stedc` for eigenvectors, as in `syevd`, and `steqr` for values only.
///   `Alg = l3::cfg::ForWidth<T, W>` runs all three on a `WorkGroup<W>`, W in {32, 64, 128, 256};
///   below 256 the solver is always `steqr`.
///
/// Both tiers need 32-wide sub-groups (`tier_info::sg_size` is 32): launch the kernel with
/// `BATCHLAS_REQD_SG_SIZE(L::sg_size)`; `with_tier` skips a tier the device cannot run. The
/// column-owner `org2l` and `orm2l` defined here are in @ref api_device_lowlevel. Example:
/// `examples/device/syev_any_n.cc`.
/// @ingroup api_device_lapack_eig
// The host syev_cta_fused kernel is the Cta tier's thin launcher. detail also holds the steps and
// the flat 2-D glue the host syev drivers share.
// evidence: docs/perf/syev.md#syev-the-fused-cta-kernel-design

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <batchlas/blas/enums.hh>  // SteqrShiftStrategy
#include <batchlas/device.hh>
#include <batchlas/device/launch.hh>
#include <batchlas/device/lapack/ormqr.hh>
#include <batchlas/device/lapack/stedc.hh>
#include <batchlas/device/lapack/steqr.hh>
#include <batchlas/device/lapack/sytrd.hh>
#include <batchlas/device/sg_partition.hh>

namespace batchlas::device {

/// @brief Run-time options of `syev`: the knobs of its tridiagonal QL/QR solve.
///
/// The fields mean what the host SteqrParams fields of the same name mean; the defaults are the
/// host syev_cta route's (a larger sweep cap and the Wilkinson shift, against SteqrParams{}).
/// `tier::Blocked<NB>` reads `max_sweeps` only, and only where it runs `steqr`, which keeps its own
/// shift there.
/// @tparam Real  the matrix's real type (`float` for `std::complex<float>`)
/// @ingroup api_device_lapack_eig
template <class Real> struct SyevOptions {
    /// Sweep cap per unreduced block; a block still coupled after it makes `info` positive.
    int max_sweeps = 400;
    /// The shift of each QL/QR sweep (`tier::Cta<N>` only).
    SteqrShiftStrategy shift = SteqrShiftStrategy::Wilkinson;
};

namespace detail {

// SubGroupPartition's own chunk barrier (core Partition::barrier is a whole-sub-group barrier).
template <class Ex> BATCHLAS_DEVICE_INLINE void chunk_barrier(const Ex& ex) {
    if constexpr (sycl::is_group_v<std::remove_cvref_t<decltype(ex.part)>>) sycl::group_barrier(ex.part);
    else group_barrier(ex.part);  // ADL: SubGroupPartition
}

// Hermitian tridiagonal (d, e) -> real symmetric (dr, er = |e|) by T' = S^H T S:
// S(0) = 1, S(i+1) = S(i) * f(e_i) / |e_i| (S(i) when e_i == 0), f = identity when e is the
// subdiagonal (Uplo::Lower) and conj when it is the superdiagonal. want_s == false writes
// dr and er only. Every step reads S(i) back from s. A real T is the +-1 similarity:
// S(i+1) = S(i) sign(e_i) (+1 for e_i >= 0), er = |e| by fabs (dr / er may alias d / e).
template <class Ops = arith::Native, class Dv, class Ev, class Drv, class Erv, class Sv>
BATCHLAS_DEVICE_INLINE void phase_similarity(const Thread&, int n, const Dv& d, const Ev& e, const Drv& dr, const Erv& er, const Sv& s,
                                          Uplo uplo, bool want_s) {
    using T = std::remove_cvref_t<decltype(e(0))>;
    using AR = arith_t<Ops, T>;
    using R = real_t<T>;
    if (want_s) s(0) = AR::make(R(1), R(0));
    for (int i = 0; i < n; ++i) dr(i) = AR::re(d(i));
    if constexpr (!AR::is_complex) {
        for (int i = 0; i < n - 1; ++i) {
            const T ei = e(i);
            if (want_s) s(i + 1) = s(i) * ((ei >= T(0)) ? T(1) : T(-1));
            er(i) = sycl::fabs(ei);
        }
    } else {
        for (int i = 0; i < n - 1; ++i) {
            const T ei = e(i);
            const R abs_e = sycl::hypot(AR::re(ei), AR::im(ei));
            er(i) = abs_e;
            if (!want_s) continue;
            if (abs_e == R(0)) {
                s(i + 1) = s(i);
            } else {
                const T sub = (uplo == Uplo::Lower) ? ei : AR::make(AR::re(ei), -AR::im(ei));
                const T f = AR::div_real(sub, abs_e);  // before s(i) is read, as `S(i) * (sub / |e|)` does
                s(i + 1) = AR::mul(s(i), f);
            }
        }
    }
}

// The same phase chain replayed per lane on a Partition (no scratch): lane l returns S(l) of
// the superdiagonal form, S(i+1) = S(i) * conj(e_i) / |e_i|, from e_lane / abs_lane held by
// lane i. 2 (n - 1) broadcasts; the lane-local product order is the serial one.
template <class Ops = arith::Native, class Ex, class Scalar, class Real> BATCHLAS_DEVICE_INLINE Scalar phase_replay(const Ex& ex, Scalar e_lane, Real abs_lane, int n) {
    using AR = arith_t<Ops, Scalar>;
    const int lane = ex.lid();
    Scalar phase = AR::one();
    for (int i = 0; i < n - 1; ++i) {
        const Scalar e_i = ex.bcast(e_lane, static_cast<std::uint32_t>(i));
        const Real abs_i = ex.bcast(abs_lane, static_cast<std::uint32_t>(i));
        if (lane > i && abs_i != Real(0)) phase = AR::mul(phase, AR::div_real(AR::conj(e_i), abs_i));
    }
    return phase;
}

// ---- column-owner Householder (lane l holds column l in a ColPerLane Frag) -------------------
// c(r) = d(r) * z(r) for r < n (z real, core lift): the dgmm Left lift on a register column.
template <class Ops = arith::Native, class Scalar, int N, class L, class Dv, class Zv>
BATCHLAS_DEVICE_INLINE void dgmm_lift(Frag<Scalar, N, L>& c, const Dv& d, const Zv& z, const int& n) {
    using AR = arith_t<Ops, Scalar>;
#pragma unroll
    for (int r = 0; r < N; ++r) {
        if (r < n) c[r] = AR::mul(d(r), lift<Scalar>(z(r)));
    }
}

// c := H e_k = e_k - tau v for the QL vector v (v(k) = 1, v(r > k) = 0): column k of xORG2L.
template <class Ops = arith::Native, class Scalar, int N, class L, class V>
BATCHLAS_DEVICE_INLINE void larf_unit_col(Frag<Scalar, N, L>& c, const Published<V>& v, Scalar tau, int k) {
    using AR = arith_t<Ops, Scalar>;
#pragma unroll
    for (int r = 0; r < N; ++r) c[r] = (r < k) ? AR::mul(AR::neg(tau), v(r)) : ((r == k) ? AR::sub(AR::one(), tau) : AR::zero());
}

// n - 1 QL reflectors: k in column k + 1 of `refl` (rows < k, unit at k), tau(k) on lane k;
// lane l owns column l; vs is the chunk's P-long scratch. Stage reflector k, zero-padded:
template <class Ex, class Vs, class Rm> BATCHLAS_DEVICE_INLINE void stage_ql_reflector(const Ex& ex, const Vs& vs, const Rm& refl, int k) {
    const int lane = ex.lid();
    vs(lane) = unit_head<Refl::QL>(refl.col(k + 1), k)(lane);
}

}  // namespace detail

/// @brief xORG2L in column-owner form: lane l of a partition forms column l of
/// \f$Q = H(n-2) \cdots H(0)\f$ from the n - 1 QL reflectors of the Upper tridiagonal reduction.
///
/// No column shift: lane l < n - 1 ends with column l of Q, and columns n - 1 and up are the
/// caller's. Column k is generated at step k, so the reflector store may overlap the columns of
/// Q not yet generated. COLLECTIVE over `ex`, with a barrier per reflector.
/// @param[in]  ex        the partition executor; lane l owns column l
/// @param[out] q         this lane's column of Q, in registers
/// @param      vs        scratch of the partition's width in local memory, shared by its lanes
/// @param[in]  refl      the reflector store: reflector k in column k + 1 (rows < k, unit at row k)
/// @param[in]  tau_lane  tau(k) on lane k
/// @param[in]  n         the order of the matrix
/// @ingroup api_device_lowlevel
template <class Ops = arith::Native, class Ex, class Scalar, int N, class L, class Vs, class Rm>
BATCHLAS_DEVICE_INLINE void org2l(const Ex& ex, Frag<Scalar, N, L>& q, const Vs& vs, const Rm& refl, Scalar tau_lane, const int& n) {
    const int lane = ex.lid();
    fill(q, arith_t<Ops, Scalar>::zero());
    for (int k = 0; k < n - 1; ++k) {
        const Scalar tau_k = ex.bcast(tau_lane, static_cast<std::uint32_t>(k));
        detail::stage_ql_reflector(ex, vs, refl, k);
        detail::chunk_barrier(ex);
        if (lane < k) larf<Side::Left, Ops>(q, assume_published(vs), tau_k);
        else if (lane == k) detail::larf_unit_col<Ops>(q, assume_published(vs), tau_k, k);
        detail::chunk_barrier(ex);  // every lane is done reading vs before it is rebuilt
    }
}

/// @brief xORM2L with `Side::Left` and `Transpose::NoTrans` in column-owner form:
/// \f$C := H(n-2) \cdots H(0)\, C\f$ on the columns held by lanes < n.
///
/// A reflector with tau = 0 is skipped. COLLECTIVE over `ex`, with a barrier per reflector.
/// @param[in]     ex        the partition executor; lane l owns column l of C
/// @param[in,out] c         this lane's column of C, in registers
/// @param         vs        scratch of the partition's width in local memory, shared by its lanes
/// @param[in]     refl      the reflector store, laid out as for org2l()
/// @param[in]     tau_lane  tau(k) on lane k
/// @param[in]     n         the order of the matrix
/// @ingroup api_device_lowlevel
template <class Ops = arith::Native, class Ex, class Scalar, int N, class L, class Vs, class Rm>
BATCHLAS_DEVICE_INLINE void orm2l(const Ex& ex, Frag<Scalar, N, L>& c, const Vs& vs, const Rm& refl, Scalar tau_lane, const int& n) {
    const int lane = ex.lid();
    for (int k = 0; k < n - 1; ++k) {
        const Scalar tau_k = ex.bcast(tau_lane, static_cast<std::uint32_t>(k));
        detail::stage_ql_reflector(ex, vs, refl, k);
        detail::chunk_barrier(ex);
        if (lane < n && tau_k != arith_t<Ops, Scalar>::zero()) larf<Side::Left, Ops>(c, assume_published(vs), tau_k);
        detail::chunk_barrier(ex);
    }
}

namespace detail {

// ---- tier::Cta<N>: one problem per partition, load to store -------------------------------------
// The tile layout: real eigenvector input reduces, accumulates and reads out on ONE tile, so it
// carries the accumulator's P + 1 padding (read by column on write-out: LD == 32 serializes 32
// ways on bank conflicts); Hermitian input with vectors adds a separate real accumulator.
template <bool V, int P, class Scalar> struct cta_layout {
    static constexpr bool fused_orgql = V && !Arith<Scalar>::is_complex;
    static constexpr bool separate_q = V && !fused_orgql;
    static constexpr int ldq = P + 1;
    static constexpr int lda = fused_orgql ? ldq : P;
};
// The Cta tier's workspace: the tile (lda x N), v and w (N each), the real accumulator (ldq x N
// for Hermitian input with vectors), all local.
template <bool V, int N, class Scalar> struct syev_cta_plan {
    using L = cta_layout<V, N, Scalar>;
    Plan plan{};
    WsSlot<Scalar> a{}, v{}, w{};
    WsSlot<real_t<Scalar>> q{};
    constexpr syev_cta_plan()
        : a(plan.take<Scalar>(WsSpace::Local,
                              static_cast<std::size_t>(L::lda) * N)), v(plan.take<Scalar>(WsSpace::Local, N)),
          w(plan.take<Scalar>(WsSpace::Local, N)),
          q(plan.take<real_t<Scalar>>(WsSpace::Local, L::separate_q ? static_cast<std::size_t>(L::ldq) * N : 0)) {}
};

struct cta_opts {  // the host SteqrParams fields of the same meaning
    std::int32_t max_sweeps;
    SteqrShiftStrategy shift;
    bool sort;
    bool ascending;
};

// The Cta tier's one body (the host syev_cta_fused kernel's and device::syev<J, UL, Cta<P>>'s):
// stage 0 loads the Hermitian completion of A_in's `is_upper` triangle into the tile at
// A_local[base_a]; stage 1 sytd2 Upper; stage 2 the steqr sweeps on solve_part (real vectors
// seeded with Q_house in place, DSYEV's route; Hermitian vectors on the separate accumulator at
// Q_local[base_q]); stage 3 the Hermitian back-transform. W(rank) := eigenvalue (W a Real* or a
// vector operand), column rank of A_out := its vector; on_solved(failed) runs between the solve
// and the stores. live == false (a dead chunk or a masked item) runs every stage on a zero
// matrix and stores nothing. Buf / QBuf: a sycl::local_accessor or a decorated local pointer.
template <class Scalar, std::size_t P, bool V, std::int32_t LDA, std::int32_t LDQ, bool M, class SP, class Buf, class QBuf, class MA,
          class MO, class WV, class F>
BATCHLAS_DEVICE_INLINE void syev_cta_run(const SubGroupPartition<P, M>& part, const SP& solve_part, const Buf& A_local, std::int32_t base_a,
                                      const Buf& V_local, std::int32_t base_v, const Buf& W_local, std::int32_t base_w,
                                      const QBuf& Q_local, std::int32_t base_q, const MA& A_in, const MO& A_out, const WV& W,
                                      std::int32_t nn, bool is_upper, bool live, const cta_opts& o, F&& on_solved) {
    using Real = real_t<Scalar>;
    constexpr bool kComplex = Arith<Scalar>::is_complex;
    constexpr bool kFusedOrgql = cta_layout<V, static_cast<int>(P), Scalar>::fused_orgql;
    constexpr int kP = static_cast<int>(P);
    const std::int32_t lane = static_cast<std::int32_t>(part.get_local_linear_id());
    using Ops = arith::Native;  // the std::complex operators (strict port)
    const auto pex = wrap(part);
    using ATile = Mat<Scalar, Ext<kP>, Ext<kP>, Ext<LDA>, Mem::Local, Cyclic, Buf>;
    const auto store_w = [&](std::int32_t dst, Real x) BATCHLAS_DEVICE_BODY {
        if constexpr (std::is_pointer_v<WV>) W[dst] = x;
        else W(dst) = x;
    };

    // ---- Stage 0: load the Hermitian completion of the stored triangle. ----
    const auto Ah = herm_view<alg::ThreeLoads, Ops>(A_in, is_upper ? Uplo::Upper : Uplo::Lower);
    for (std::int32_t c = 0; c < kP; ++c) {
        Scalar v = Scalar(0);
        if (live && lane < nn && c < nn) v = Ah(lane, c);
        A_local[base_a + lane + c * LDA] = v;
    }
    group_barrier(part);
    const ATile tile{A_local, {}, {}, {}, base_a};
    [[maybe_unused]] const Vec<Scalar, Dyn, Unit, Mem::Local, Cyclic, Buf> vs{V_local, Dyn{kP}, Unit{}, base_v};

    // ---- Stage 1: tridiagonal reduction (SYTD2, upper path). ----
    const Scalar tau_lane = detail::sytd2_upper_tile<Scalar, LDA>(part, detail::decorated_ptr(A_local), base_a,
                                                                        detail::decorated_ptr(V_local), base_v,
                                                                        detail::decorated_ptr(W_local), base_w, nn);

    // The tridiagonal off the tile; above the superdiagonal is the packed reflector store.
    const Scalar d_c = (lane < nn) ? A_local[base_a + lane + lane * LDA] : Scalar(0);
    const Scalar e_c = (lane < (nn - 1)) ? A_local[base_a + lane + (lane + 1) * LDA] : Scalar(0);

    Real diag = re(d_c);
    Real offdiag = Real(0);
    Scalar phase = Scalar(1);

    if constexpr (kComplex) {
        // Hermitian -> real tridiagonal (T' = S^H T S); each lane replays S itself.
        offdiag = (lane < (nn - 1)) ? sycl::hypot(e_c.real(), e_c.imag()) : Real(0);
        phase = phase_replay<Ops>(pex, e_c, offdiag, nn);
    } else {
        offdiag = re(e_c);
    }

    // ---- Ordering: each lane writes its eigenvalue to its rank slot. ----
    const auto slot_of = [&](Real wj) BATCHLAS_DEVICE_BODY {
        if (!o.sort) return lane;
        std::int32_t rank = 0;
        for (std::int32_t k = 0; k < nn; ++k) {
            const Real wk = select_from_group(part, wj, static_cast<std::uint32_t>(k));
            // Strict total order (NaN last, ties on index): a bijection even for NaN.
            const bool nan_j = sycl::isnan(wj), nan_k = sycl::isnan(wk);
            const bool before = (nan_j != nan_k) ? nan_j : (nan_j || wk == wj) ? (k < lane) : (o.ascending ? wk < wj : wk > wj);
            if (before) ++rank;
        }
        return rank;
    };

    if constexpr (!V) {
        // ---- Stage 2: eigenvalues only, no accumulator. ----
        detail::QSharedCache<Real, P, LDQ, false, QBuf> qcache(Q_local, base_q, lane, nn);
        const bool failed = detail::steqr_cta_solve<Real, P>(solve_part, diag, offdiag, qcache, nn, o.max_sweeps, o.shift);
        on_solved(failed);

        const std::int32_t dst = slot_of(diag);
        if (live && lane < nn) store_w(dst, diag);
    } else if constexpr (kFusedOrgql) {
        // ---- Stage 2a: Q_house in place (DSYEV: DORGTR seeds DSTEQR, no back-transform).
        // org2l generates column k at step k, so the reflectors it has not reached stay intact.
        Frag<Real, kP, ColPerLane> Qc;
        org2l<Ops>(pex, Qc, vs, tile, tau_lane, nn);

        // Identity outside the leading (n-1)^2 block; pad columns defined (sweeps run on all P lanes).
        if (lane >= nn) fill(Qc, Real(0));
        else if (lane == nn - 1) laset(Qc, Zero{}, One{}, nn - 1);

        // Hand the tile over: from here it is the accumulator.
        group_barrier(part);
        store(Qc, tile.col(lane));
        group_barrier(part);

        // ---- Stage 2b: sweeps, accumulating onto Q_house. ----
        detail::QSharedCache<Real, P, LDQ, true, Buf> qcache(A_local, base_a, lane, nn);
        const bool failed = detail::steqr_cta_solve<Real, P>(solve_part, diag, offdiag, qcache, nn, o.max_sweeps, o.shift);
        on_solved(failed);

        // The sweeps wrote the tile by row (lane == row); the readout reads it by column.
        group_barrier(part);
        const std::int32_t dst = slot_of(diag);
        if (live && lane < nn) {
            store_w(dst, diag);
            copy(Thread{}, tile.col(lane), A_out.col(dst));
        }
    } else {
        // ---- Stage 2: sweeps on a separate real accumulator (Hermitian input; the reflectors
        // are applied afterwards, in stage 3). ----
        detail::QSharedCache<Real, P, LDQ, true, QBuf> qcache(Q_local, base_q, lane, nn);
        const Mat<Real, Ext<kP>, Ext<kP>, Ext<LDQ>, Mem::Local, Cyclic, QBuf> qtile{Q_local, {}, {}, {}, base_q};

        // The identity on the leading n x n block, zero elsewhere; this lane's row.
        const Real q_diag = lane < nn ? Real(1) : Real(0);
        for (std::int32_t c = 0; c < kP; ++c) {
            laset(ElemAt{lane, c}, Zero{}, q_diag, qtile);
        }
        group_barrier(part);

        const bool failed = detail::steqr_cta_solve<Real, P>(solve_part, diag, offdiag, qcache, nn, o.max_sweeps, o.shift);
        on_solved(failed);

        const std::int32_t dst = slot_of(diag);
        if (live && lane < nn) store_w(dst, diag);

        // ---- Stage 3: back-transform, Z := Q_house * S * Z. ----
        Frag<Scalar, kP, ColPerLane> C_col;
        fill(C_col, Scalar(0));

        // Zc = diag(S) Z (dgmm Left), staged before vs is reused for the reflectors.
        V_local[base_v + lane] = phase;
        group_barrier(part);
        if (lane < nn) dgmm_lift<Ops>(C_col, vs, qtile.col(lane), nn);
        group_barrier(part);

        // Upper-path SYTD2 reflectors form a QL factorization: xORM2L, Left, NoTrans.
        orm2l<Ops>(pex, C_col, vs, tile, tau_lane, nn);

        if (live && lane < nn) store(C_col, A_out.col(dst), nn);
    }
}

// ---- tier::Blocked<NB>: one problem per work-group, A in global memory --------------------------

template <class Scalar> constexpr int ormqr_nb = larfb_default_nb<Scalar>();
template <class Scalar, class Alg = alg::Default> using ormqr_tier = tier::Blocked<ormqr_nb<Scalar>, Alg>;

// The tridiagonal step of syev_blocked_run, xSYEV's: steqr<J, Blocked<1>> on Z = I (the real
// rotations apply to a complex Z directly); StedcStep is the divide-and-conquer one. A step
// names its workspace, whether it writes a real Z the driver lifts (real_z), and run(), which
// leaves the eigenvalues in d (any order) and the vectors of the tridiagonal in z.
template <bool V, class R, class Alg = alg::Default> struct SteqrStep {
    static constexpr JobType J = V ? JobType::EigenVectors : JobType::NoEigenVectors;
    static constexpr bool real_z = false;
    SteqrOptions opts;
    static constexpr WorkspaceSize buffer_size(int n) { return device::buffer_size<routine::steqr<J>, tier::Blocked<1, Alg>, R>(n); }
    template <int WG, class D, class E, class Z>
    BATCHLAS_DEVICE_INLINE int run(const WorkGroup<WG>& ex, const D& d, const E& e, const Z& z, const Workspace& ws) const {
        using S = std::remove_cv_t<typename Z::value_type>;
        if constexpr (V) {
            for (int j = 0; j < d.size(); ++j)
                for_each_owned(ex, d.size(), [&](int i) BATCHLAS_DEVICE_BODY { z(i, j) = i == j ? Arith<S>::one() : Arith<S>::zero(); });
            ex.barrier(Mem::Global);
        }
        return steqr<J, tier::Blocked<1, Alg>>(ex, d, e, z, ws, opts);
    }
};

// sytrd's and ormqr's level 3 configuration: for a real type stedc's 64 x 64 x 16 tile (4 x 4 per
// item), whose stage the work-group already holds; a complex 4 x 4 register tile is 2x slower.
template <class Scalar> using syevd_alg = std::conditional_t<Arith<Scalar>::is_complex, alg::Default, gemm_cfg<real_t<Scalar>>>;

// The divide-and-conquer step of syev_blocked_run: stedc's body writes the eigenvalues over d (it
// reads d only before it writes w) and the vectors into a real Z, unsorted: syev_blocked_run sorts
// the pairs itself. The work-group must be stedc's, 256 items.
template <class R> struct StedcStep {
    static constexpr bool real_z = true;
    std::int32_t max_sec_iter;
    static constexpr WorkspaceSize buffer_size(int n) {
        return device::buffer_size<routine::stedc<JobType::EigenVectors>, tier::Blocked<1>, R>(n);
    }
    template <int WG, class D, class E, class Z>
    BATCHLAS_DEVICE_INLINE int run(const WorkGroup<WG>& ex, const D& d, const E& e, const Z& z, const Workspace& ws) const {
        static_assert(WG == wg_size, "syev: the divide-and-conquer step runs on stedc's WorkGroup<256> (width-generic tiers are open)");
        const int n = d.size();
        return dc_run<false>(ex, d, e, d, l3::global_of(z), ptrs(ws, dc_layout<R>(n, false)), max_sec_iter);
    }
};

// The Blocked tier's workspace: d, e, tau (A's scalar type), the real tridiagonal and the phase
// chain S (complex), Z (n x n, vectors), a real Z for a step that writes one (complex), the rank
// of each eigenvalue, then ONE slice the stages take in turn (sytrd, the step, ormqr: max of
// their global and of their local bytes).
template <bool V, int NB, class Alg, class Scalar, class Step = SteqrStep<V, real_t<Scalar>, Alg>> struct syev_blocked_plan {
    using R = real_t<Scalar>;
    static constexpr bool kCplx = Arith<Scalar>::is_complex;
    Plan plan{};
    WsSlot<Scalar> d{}, e{}, tau{}, s{}, z{};
    WsSlot<R> dr{}, er{}, zr{};
    WsSlot<int> rank{};
    WsSlot<std::byte> sub_g{}, sub_l{};
    static constexpr std::size_t mx(std::size_t a, std::size_t b) { return a > b ? a : b; }
    constexpr explicit syev_blocked_plan(int n) {
        const std::size_t un = static_cast<std::size_t>(n), um = n > 1 ? un - 1 : 1;
        d = plan.take<Scalar>(WsSpace::Global, un);
        e = plan.take<Scalar>(WsSpace::Global, um);
        tau = plan.take<Scalar>(WsSpace::Global, um);
        dr = plan.take<R>(WsSpace::Global, kCplx ? un : 0);
        er = plan.take<R>(WsSpace::Global, kCplx ? um : 0);
        s = plan.take<Scalar>(WsSpace::Global, kCplx && V ? un : 0);
        z = plan.take<Scalar>(WsSpace::Global, V ? un * un : 0);
        zr = plan.take<R>(WsSpace::Global, kCplx && V && Step::real_z ? un * un : 0);
        rank = plan.take<int>(WsSpace::Global, un);
        const WorkspaceSize s1 = buffer_size<routine::sytrd<Uplo::Lower>, tier::Blocked<NB, Alg>, Scalar>(n);
        const WorkspaceSize s2 = Step::buffer_size(n);
        const WorkspaceSize s3 = V && n > 1 ? buffer_size<routine::ormqr<Side::Left, Transpose::NoTrans>, ormqr_tier<Scalar, Alg>, Scalar>(n - 1, n) : WorkspaceSize{};
        sub_g = plan.take<std::byte>(WsSpace::Global, mx(s1.global_bytes, mx(s2.global_bytes, s3.global_bytes)));
        sub_l = plan.take<std::byte>(WsSpace::Local, mx(s1.local_bytes, mx(s2.local_bytes, s3.local_bytes)));
    }
};

// syev's step and level 3 configuration: with vectors on 256 items (stedc's width) syevd's, else the
// QL sweep. evidence: docs/perf/stedc.md#stedc-the-in-group-device-stedc-and-syevd
template <bool V, class Alg, class Scalar> struct syev_method {
    static constexpr bool divides = V && blocked_cfg<Scalar, Alg>::threads == wg_size;
    using alg = std::conditional_t<divides, syevd_alg<Scalar>, Alg>;
    using step = std::conditional_t<divides, StedcStep<real_t<Scalar>>, SteqrStep<V, real_t<Scalar>, Alg>>;
};

// xSYEV (xSYEVD with the divide-and-conquer step) on one n x n matrix per work-group. Upper input
// is mirrored into the lower triangle (conj), then sytrd<Lower, Blocked<NB>>; a Hermitian
// tridiagonal becomes real by the phase similarity S (item 0); the step solves it into Z; Z := S Z;
// Z(1:, :) := Q Z by ormqr on sytrd's reflectors A(1:, 0:n-1). The eigenvalues leave ascending
// (NaN last, ties by index) in W, column j of Z in column rank(j) of A. Returns the step's info
// (uniform).
template <bool V, Uplo UL, int NB, class Alg, int WG, class Scalar, class WV, class Step>
BATCHLAS_DEVICE_INLINE int syev_blocked_run(const WorkGroup<WG>& ex, const l3::Global<Scalar>& a, const WV& W, const Workspace& ws,
                                         const Step& step) {
    using R = real_t<Scalar>;
    using Ar = Arith<Scalar>;
    const int n = a.m, nm1 = n - 1, lda = a.ld;
    const syev_blocked_plan<V, NB, Alg, Scalar, Step> plan(n);
    Scalar* const dp = carve_global(ws, plan.d);
    Scalar* const ep = carve_global(ws, plan.e);
    Scalar* const tp = carve_global(ws, plan.tau);
    Scalar* const zp = carve_global(ws, plan.z);
    int* const rk = carve_global(ws, plan.rank);
    const Workspace sub{carve_local(ws, plan.sub_l), carve_global(ws, plan.sub_g)};

    // xSYEVD's scaling of a tiny matrix (max |a| below sqrt(safmin)), by a power of two, on the
    // bits: sytrd's arithmetic rounds subnormal entries, and Metal's fp32 flushes them to zero.
    using U = fp_bits_t<R>;
    const auto stored = [&](int i, int j) { return UL == Uplo::Upper ? i <= j : i >= j; };
    U amax = 0;
    for (int j = 0; j < n; ++j)
        for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
            if (stored(i, j)) amax = sycl::max(amax, sycl::max(abs_bits(Ar::re(a(i, j))), abs_bits(Ar::im(a(i, j)))));
        });
    amax = allreduce(ex, amax, sycl::maximum<U>());
    const int lg = amax != U(0) && amax < abs_bits(std::numeric_limits<R>::infinity()) ? static_cast<int>(sycl::ilogb(sycl::bit_cast<R>(amax))) : 0;
    const int sx = lg < std::numeric_limits<R>::min_exponent / 2 ? -lg : 0;
    if (sx != 0) {
        for (int j = 0; j < n; ++j)
            for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
                if (stored(i, j)) a(i, j) = Ar::make(ldexp_bits(Ar::re(a(i, j)), sx), ldexp_bits(Ar::im(a(i, j)), sx));
            });
        ex.barrier(Mem::Global);
    }

    if constexpr (UL == Uplo::Upper) {
        for (int j = 0; j < n; ++j)
            for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
                if (i > j) a(i, j) = ::batchlas::device::conj(a(j, i));
            });
        ex.barrier(Mem::Global);
    }
    (void)sytrd<Uplo::Lower, tier::Blocked<NB, Alg>>(ex, mat(a.p, n, n, lda), vec(dp, n), vec(ep, nm1), vec(tp, nm1), sub);

    R* drp;
    R* erp;
    if constexpr (Ar::is_complex) {
        drp = carve_global(ws, plan.dr);
        erp = carve_global(ws, plan.er);
        if (ex.leader())
            phase_similarity(Thread{}, n, vec(dp, n), vec(ep, nm1), vec(drp, n), vec(erp, nm1), vec(carve_global(ws, plan.s), n),
                             Uplo::Lower, V);
        ex.barrier(Mem::Global);
    } else {
        drp = dp;
        erp = ep;
    }
    const auto z = mat(zp, n, n, n);
    R* const zrp = carve_global(ws, plan.zr);
    int info;
    if constexpr (Ar::is_complex && V && Step::real_z) info = step.run(ex, vec(drp, n), vec(erp, nm1), mat(zrp, n, n, n), sub);
    else info = step.run(ex, vec(drp, n), vec(erp, nm1), z, sub);
    ex.barrier(Mem::Global);
    if constexpr (V) {
        if constexpr (Ar::is_complex) {
            const Scalar* const sp = carve_global(ws, plan.s);
            for (int j = 0; j < n; ++j)
                for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
                    if constexpr (Step::real_z) z(i, j) = sp[i] * Scalar(zrp[i + static_cast<std::ptrdiff_t>(j) * n]);
                    else z(i, j) = sp[i] * z(i, j);
                });
            ex.barrier(Mem::Global);
        }
        if (n > 1)
            (void)ormqr<Side::Left, Transpose::NoTrans, ormqr_tier<Scalar, Alg>>(ex, mat(a.p + 1, nm1, nm1, lda), vec(tp, nm1), mat(zp + 1, nm1, n, n), sub);
        ex.barrier(Mem::Global);
    }
    for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
        const R wi = drp[i];
        const bool nan_i = sycl::isnan(wi);
        int r = 0;
        for (int k = 0; k < n; ++k) {
            const R wk = drp[k];
            const bool nan_k = sycl::isnan(wk);
            r += ((nan_i != nan_k) ? nan_i : (nan_i || wk == wi) ? (k < i) : (wk < wi)) ? 1 : 0;
        }
        rk[i] = r;
    });
    ex.barrier(Mem::Global);
    for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY {
        const R wi = sx != 0 ? ldexp_bits(drp[i], -sx) : drp[i];
        if constexpr (std::is_pointer_v<WV>) W[rk[i]] = wi;
        else W(rk[i]) = wi;
    });
    if constexpr (V) {
        for (int j = 0; j < n; ++j) {
            const int dst = rk[j];
            for_each_owned(ex, n, [&](int i) BATCHLAS_DEVICE_BODY { a(i, dst) = z(i, j); });
        }
    }
    ex.barrier(Mem::Global);
    return info;
}

// ---- the host syev drivers' flat 2-D glue (syev_blocked.cc, syev_cta.cc) ----------------------
// Flat id over batch x n x n (column-major per item): the item first, so a masked item leaves early.
struct RowCol {
    std::int32_t r, c;
};
BATCHLAS_DEVICE_INLINE std::int32_t batched_item(std::int64_t idx, std::int32_t n) {
    return static_cast<std::int32_t>(idx / (static_cast<std::int64_t>(n) * n));
}
BATCHLAS_DEVICE_INLINE RowCol batched_rc(std::int64_t idx, std::int32_t b, std::int32_t n) {
    const std::int64_t rem = idx - static_cast<std::int64_t>(b) * n * n;
    return {static_cast<std::int32_t>(rem % n), static_cast<std::int32_t>(rem / n)};
}

// ---- element kernels -----------------------------------------------------------------------------
// C(i, j) := d(i) * B(i, j); a real B is lifted to C's scalar type. C may alias B.
template <class Ops = device::arith::Native, class Dv, class Bm, class Cm>
BATCHLAS_DEVICE_INLINE void dgmm_left_at(const Dv& d, const Bm& B, const Cm& C, int i, int j) {
    using T = std::remove_cvref_t<decltype(C(0, 0))>;
    using AR = device::arith_t<Ops, T>;
    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(B(i, j))>, T>) C(i, j) = AR::mul(d(i), B(i, j));
    else C(i, j) = AR::mul(d(i), device::lift<T>(B(i, j)));
}

// Element (r, c) of the QR/QL layout ormqx expects, from a SYTRD output A (n x n):
// Uplo::Lower -> QR reflectors in columns 1..n-1 (AQ(r, c) = A(r, c-1), r > c);
// Uplo::Upper -> QL reflectors in columns 0..n-2 (AQ(r, c) = A(r, c+1), r < c); 0 elsewhere.
// With a TAU / TAUQ pair (not NoTau), row 0 also writes TAUQ(c): tau shifted the same way.
struct NoTau {};
template <class Am, class AQm, class Tv = NoTau, class TQv = NoTau>
BATCHLAS_DEVICE_INLINE void sytrd_reflector_pack_at(const Am& A, const AQm& AQ, Uplo uplo, int n, int r, int c, const Tv& tau = {},
                                                 const TQv& tauq = {}) {
    using T = std::remove_cvref_t<decltype(AQ(0, 0))>;
    constexpr bool kTau = !std::is_same_v<Tv, NoTau>;
    AQ(r, c) = T(0);
    if (uplo == Uplo::Lower) {
        if (c >= 1) {
            const int i = c - 1;
            if (r >= (c + 1) && r < n) AQ(r, c) = A(r, i);
        }
        if constexpr (kTau) {
            if (r == 0) tauq(c) = (c >= 1 && (c - 1) < (n - 1)) ? tau(c - 1) : T(0);
        }
    } else {
        if (c <= n - 2) {
            const int k = c + 1;
            if (r < c) AQ(r, c) = A(r, k);
        }
        if constexpr (kTau) {
            if (r == 0) tauq(c) = (c < (n - 1)) ? tau(c) : T(0);
        }
    }
}
// TAUQ(j) of the same repack as a separate pass.
template <class Tv, class TQv> BATCHLAS_DEVICE_INLINE void sytrd_tau_pack_at(const Tv& tau, const TQv& tauq, Uplo uplo, int n, int j) {
    using T = std::remove_cvref_t<decltype(tauq(0))>;
    if (uplo == Uplo::Lower) {
        if (j == 0) tauq(j) = T(0);
        else tauq(j) = (j - 1 < (n - 1)) ? tau(j - 1) : T(0);
    } else {
        if (j < (n - 1)) tauq(j) = tau(j);
        else tauq(j) = T(0);
    }
}

}  // namespace detail

namespace routine {
/// @brief The routine tag of `syev` (xSYEV / xHEEV) for `with_tier`, `launch` and `buffer_size`.
/// @tparam J   `JobType::EigenVectors` or `JobType::NoEigenVectors` (LAPACK's jobz)
/// @tparam UL  the triangle of A that is read
/// @ingroup api_device_lapack_eig
template <JobType J, Uplo UL> struct syev {
    /// The name `with_tier` puts in its error message.
    static constexpr const char* name = "syev";
};
}  // namespace routine

/// @brief The `tier::Cta<N>` tier of `syev`: n <= N, N in {4, 8, 16, 32}, one matrix per
/// `SgpPartition<N>`, `wg_size` 32, `sg_size` 32, 32 / N matrices per work-group, local workspace
/// only.
/// @ingroup api_device_lapack_eig
template <JobType J, Uplo UL, int N, class Alg, class Scalar> struct tier_info<routine::syev<J, UL>, tier::Cta<N, Alg>, Scalar> {
    static_assert(N == 4 || N == 8 || N == 16 || N == 32, "syev: tier::Cta<N> has N in {4, 8, 16, 32}");
    static constexpr int wg_size = 32;  // the smallest launch: one sub-group, 32 / N problems
    static constexpr int sg_size = 32;
    using executor = SgpPartition<N>;
    static constexpr int per_group = wg_size / N;
    static constexpr bool admits(int n) { return n >= 1 && n <= N; }
    static constexpr WorkspaceSize buffer_size(int) { return detail::syev_cta_plan<J == JobType::EigenVectors, N, Scalar>{}.plan.size(); }
};
/// @brief The `tier::Blocked<NB, Alg>` tier of `syev`: any n >= 1, one matrix per
/// `WorkGroup<wg_size>` (`sg_size` 32), global and local workspace.
///
/// `wg_size` is `Alg::threads` when `Alg` is an `l3::cfg` preset for `Scalar`
/// (`l3::cfg::ForWidth<Scalar, W>`, W in {32, 64, 128, 256}), else 256; all stages run at
/// it. With vectors at 256 the global workspace is about 3 n^2 elements, else about 1.2 n^2.
/// `buffer_size(n)` holds the preset's level 3 stage, so it is the same for every W of
/// a real `ForWidth` and smaller for the complex 16-wide tiles (W = 32; `complex<float>` at 64).
/// @ingroup api_device_lapack_eig
template <JobType J, Uplo UL, int NB, class Alg, class Scalar> struct tier_info<routine::syev<J, UL>, tier::Blocked<NB, Alg>, Scalar> {
    static constexpr int wg_size = detail::blocked_cfg<Scalar, Alg>::threads;  // sytrd's, steqr's and ormqr's
    static constexpr int sg_size = 32;
    using executor = WorkGroup<wg_size, sg_size>;
    static constexpr int per_group = 1;
    static constexpr bool admits(int n) { return n >= 1; }
    static constexpr WorkspaceSize buffer_size(int n) {
        constexpr bool V = J == JobType::EigenVectors;
        using M = detail::syev_method<V, Alg, Scalar>;
        return detail::syev_blocked_plan<V, NB, typename M::alg, Scalar, typename M::step>(n).plan.size();
    }
};
/// @brief The tiers `with_tier` tries for `syev`, smallest first: `tier::Cta<4>`, `<8>`, `<16>`,
/// `<32>`, then `tier::Blocked<32>`.
/// @ingroup api_device_lapack_eig
template <JobType J, Uplo UL, class Scalar> struct tiers<routine::syev<J, UL>, Scalar> {
    using type = tier::list<tier::Cta<4>, tier::Cta<8>, tier::Cta<16>, tier::Cta<32>, tier::Blocked<32>>;
};

/// @brief xSYEV / xHEEV on one n x n symmetric or Hermitian matrix A inside a kernel: the
/// eigenvalues in W, ascending, and with `JobType::EigenVectors` the eigenvectors over A.
///
/// Only the UL triangle of A is read, and the imaginary part of its diagonal is ignored. With
/// `JobType::EigenVectors`, column j of A leaves as the unit eigenvector of W(j). With
/// `JobType::NoEigenVectors`, `tier::Blocked<NB>` overwrites A and `tier::Cta<N>` leaves it
/// untouched. Eigenvalues sort with NaN last and ties by index.
///
/// - `tier::Cta<N>`: n <= N, one matrix per `SgpPartition<N>`. COLLECTIVE over the whole
///   sub-group: every lane calls, each with its own partition's matrix. Local workspace only.
/// - `tier::Blocked<NB, Alg>`: any n, one matrix per `WorkGroup<tier_info::wg_size>`, COLLECTIVE over the
///   work-group. `ws.global` is this matrix's slice; only `opts.max_sweeps` is read, by `steqr`.
///
/// Both tiers run at sub-group size 32 (`BATCHLAS_REQD_SG_SIZE(L::sg_size)` on the kernel).
/// @tparam J     `JobType::EigenVectors` or `JobType::NoEigenVectors`
/// @tparam UL    the triangle of A that is read
/// @tparam Tier  `tier::Cta<N>` or `tier::Blocked<NB>`, from `with_tier`
/// @param[in]     ex    the executor the tier names (`launch<R, Tier, T>::exec(it)`)
/// @param[in,out] A     the n x n matrix (a `Mat`); the eigenvectors on return, as above
/// @param[out]    W     n reals, the eigenvalues ascending (a vector operand or a `Real*`)
/// @param         ws    this matrix's slices of `buffer_size<routine::syev<J, UL>, Tier, T>(n)`
///                      (`launch<R, Tier, T>::workspace(...)`)
/// @param[in]     opts  the sweep cap and the shift
/// @param[in]     live  false for a dead slot of a packed launch (same n): A and W are neither
///                      read nor written, `ws` is used as scratch and every collective is reached
/// @retval 0   success, and always when `live` is false
/// @retval k   (k > 0) not converged: 1, or for a `tier::Blocked<NB>` that runs `steqr` the number
///             of off-diagonal entries left nonzero
/// @retval -2  A is not square, or n < 1 (or n > N for `tier::Cta<N>`)
/// @return     The value is uniform over the executor.
/// @ingroup api_device_lapack_eig
template <JobType J, Uplo UL, class Tier, class Ex, class MA, class WV,
          class Re = real_t<std::remove_cv_t<typename MA::value_type>>>
BATCHLAS_DEVICE_INLINE int syev(const Ex& ex, const MA& A, const WV& W, const Workspace& ws,
                                const SyevOptions<Re>& opts = SyevOptions<Re>{}, bool live = true) {
    using T = std::remove_cv_t<typename MA::value_type>;
    using R = routine::syev<J, UL>;
    using Tr = resolve_tier_t<R, T, Tier>;
    static_assert(HasTier<R, Tr, T>, "syev: the routine has no such tier (tier::Cta<N>, tier::Blocked<NB>)");
    static_assert(std::is_same_v<Re, real_t<T>>, "syev: options of the matrix's real type");
    constexpr bool kVecs = J == JobType::EigenVectors;
    if constexpr (tier::is_blocked_v<Tr>) {
        constexpr int WG = tier_info<R, Tr, T>::wg_size;
        static_assert(std::is_same_v<Ex, WorkGroup<WG>>, "syev: tier::Blocked<NB> runs on device::WorkGroup<tier_info::wg_size> (one matrix per work-group)");
        if (!live) return 0;  // one matrix per work-group: the whole group is dead
        const auto a = l3::global_of(A);
        if (a.m < 1 || a.n != a.m) return -2;
        using M = detail::syev_method<kVecs, typename Tr::alg_type, T>;
        typename M::step step{};
        if constexpr (M::divides) step.max_sec_iter = StedcOptions<Re>{}.max_sec_iter;
        else step.opts = SteqrOptions{opts.max_sweeps, opts.shift};
        return detail::syev_blocked_run<kVecs, UL, Tr::nb, typename M::alg>(ex, a, W, ws, step);
    } else {
        constexpr int N = Tr::n_max;
        constexpr std::size_t P = N;
        static_assert(std::is_same_v<Ex, SgpPartition<N, false>> || std::is_same_v<Ex, SgpPartition<N, true>>,
                      "syev: tier::Cta<N> runs on device::SgpPartition<N> (device::make_partition<N>(sg))");
        const int n = A.rows();
        if (n < 1 || n > N || A.cols() != n) return -2;
        using Lay = detail::cta_layout<kVecs, N, T>;
        const detail::syev_cta_plan<kVecs, N, T> plan{};
        const auto a = carve_local(ws, plan.a).get();
        const auto v = carve_local(ws, plan.v).get();
        const auto w = carve_local(ws, plan.w).get();
        const auto q = carve_local(ws, plan.q).get();
        // The solve runs maskless over the whole sub-group: every lane reaches it (the contract).
        const auto solve = batchlas::make_partition<P, false>(ex.part.sg);
        const detail::cta_opts o{opts.max_sweeps, opts.shift, true, true};
        bool failed = false;
        detail::syev_cta_run<T, P, kVecs, Lay::lda, Lay::ldq>(ex.part, solve, a, 0, v, 0, w, 0, q, 0, A, A, W, n, UL == Uplo::Upper,
                                                                   live, o, [&](bool f) BATCHLAS_DEVICE_BODY { failed = f; });
        return live && failed ? 1 : 0;
    }
}

}  // namespace batchlas::device
