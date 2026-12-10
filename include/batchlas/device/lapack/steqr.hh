// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @brief The implicit QL/QR tridiagonal eigensolver `steqr` (xSTEQR) inside a kernel: the
/// eigenvalues of a real symmetric tridiagonal (d, e) and optionally the rotations applied to Z.
///
/// e(i) couples d(i) and d(i+1). Two tiers:
/// - `tier::Cta<N>`, N in {4, 8, 16, 32}: n <= N, one problem per `SgpPartition<N>`; lane i holds
///   d(i), e(i) and row i of Q, with Q in local memory.
/// - `tier::Blocked<1, Alg>`: any n, one problem per `WorkGroup<256>` (the host steqr_wg
///   algorithm), the rotations and the block table in global memory; an `l3::cfg` preset `Alg`
///   (`l3::cfg::ForWidth<T, W>`) runs it on a `WorkGroup<Alg::threads>`.
///
/// Both tiers need 32-wide sub-groups (`tier_info::sg_size` is 32).
/// @ingroup api_device_lapack_eig
// detail: the split test and bulge-chase similarity, the CTA solver (nested / flat /
// lockstep over one implicit QL step) the host steqr_cta and syev_cta_fused kernels share, and
// the form core does not reproduce bit for bit yet (the two-window reversal).
// evidence: docs/perf/steqr.md#cta-steqr-chase-micro-structure-decisions

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <batchlas/blas/enums.hh>  // SteqrShiftStrategy
#include <batchlas/device.hh>
#include <batchlas/device/sg_partition.hh>
#include <batchlas/device/detail/sg_partition/sg_partition.hh>
#include <batchlas/device/level3/cfg.hh>

namespace batchlas::device {

namespace detail {

// dsteqr's split tolerances: e(i) is negligible when |e(i)|^2 <= eps2 |d(i)| |d(i+1)| + safmin.
template <class Real> struct SplitTol {
    Real eps2;
    Real safmin;
};

// e(j) := 0 for each negligible j < e.size(), serial; true when one was (or already was) zero.
template <class D, class E, class Real> BATCHLAS_DEVICE_INLINE bool tridiag_split(const Thread& th, const D& d, const E& e, SplitTol<Real> tol) {
    bool any = false;
    for_each_owned(th, e.size(), [&](int j) {
        if (sycl::fabs(e(j)) * sycl::fabs(e(j)) <= tol.eps2 * sycl::fabs(d(j)) * sycl::fabs(d(j + 1)) + tol.safmin) {
            e(j) = Real(0);
            any = true;
        }
    });
    return any;
}

// Lane-register form: d is this item's d(lid); e's window must end before the last valid d
// (d(lid + 1) is read from the next item). An e already zero is left untouched.
template <class Ex, class Real> BATCHLAS_DEVICE_INLINE void tridiag_split(const Ex& ex, const Real& d, const LaneVec<Real>& e, SplitTol<Real> tol) {
    const Real d_next = ex.shift(d, 1);  // every item shuffles; the last one's value is unused
    if (e.owns(ex)) {
        if (e.v != Real(0)) {
            const Real rhs = tol.eps2 * sycl::fabs(d) * sycl::fabs(d_next) + tol.safmin;
            if (sycl::fabs(e.v) * sycl::fabs(e.v) <= rhs) e.v = Real(0);
        }
    }
}

// Both windows reversed when `on`: the two sources first, then the two shuffles, so the
// shuffles share one convergence check (the T := J T J of a tridiagonal block, d and e).
template <class Ex, class T, class U> BATCHLAS_DEVICE_INLINE void reverse(const Ex& ex, const LaneVec<T>& x, const LaneVec<U>& y, bool on) {
    const int l = ex.lid();
    const int src_x = (on && l >= x.lo && l < x.hi) ? (x.lo + x.hi - 1 - l) : l;
    const int src_y = (on && l >= y.lo && l < y.hi) ? (y.lo + y.hi - 1 - l) : l;
    x.v = ex.shuffle(static_cast<std::remove_cv_t<T>>(x.v), src_x);
    y.v = ex.shuffle(static_cast<std::remove_cv_t<U>>(y.v), src_y);
}

// Memory form, serial: x(lo..hi-1) := x(hi-1..lo).
template <class X> BATCHLAS_DEVICE_INLINE void reverse(const Thread&, int lo, int hi, const X& x) {
    for (int a = lo, b = hi - 1; a < b; ++a, --b) {
        const auto t = x(a);
        x(a) = x(b);
        x(b) = t;
    }
}

// v(idx) in a sweep's virtual indexing: v(n - Off - idx) when !forward (QL). Plain inline: an
// always_inline form moved the Steqr*Francis SASS; kernels call this, not a local lambda.
template <class T, int Off, class V, class N> T virt_get(const V& v, bool forward, N n, std::size_t idx) {
    return forward ? v(idx) : v(n - Off - idx);
}

// One bulge-chase step on (d, e): T := G^T T G on rows/cols (i, i+1), prev_bulge the fill at
// (i-1, i+1); returns the fill at (i, i+2). forward == false indexes bottom-up (QL).
template <class D, class E, class Real, class I>
BATCHLAS_DEVICE_INLINE Real tridiag_rot(const Thread&, const D& d, const E& e, const Real& prev_bulge, I i, I j, Givens<Real> g, bool forward) {
    const Real c = g.c;
    const Real s = g.s;
    const I n = d.size();
    const I ne = e.size();
    auto d_get = [&](I k) -> Real { return forward ? d(k) : d(n - 1 - k); };
    auto d_set = [&](I k, Real val) {
        if (forward) d(k) = val;
        else d(n - 1 - k) = val;
    };
    auto e_get = [&](I k) -> Real { return forward ? e(k) : e(ne - 1 - k); };
    auto e_set = [&](I k, Real val) {
        if (forward) e(k) = val;
        else e(ne - 1 - k) = val;
    };

    const Real di = d_get(i);
    const Real dj = d_get(j);
    const Real ei = e_get(i);
    const Real ej = (j < ne) ? e_get(j) : Real(0);

    // Explicit fma in the shape -ffp-contract=on gives (left product fused), so the x86 SIMD
    // paths cannot contract differently from NVPTX: c(c di - ei s) - s(ei c - s dj), etc.
    d_set(i, sycl::fma(c, sycl::fma(c, di, -(ei * s)), -(s * sycl::fma(ei, c, -(s * dj)))));
    d_set(j, sycl::fma(c, sycl::fma(c, dj, ei * s), s * sycl::fma(ei, c, s * di)));
    if (i > 0) e_set(i - 1, sycl::fma(e_get(i - 1), c, -(prev_bulge * s)));
    e_set(i, sycl::fma(c, sycl::fma(c, ei, s * di), -(s * sycl::fma(c, dj, s * ei))));
    if (j < ne) e_set(j, c * ej);
    return -ej * s;
}

// ssfmin / ssfmax / eps2, block_scale and eig2x2_nearest: scalar.hh.

// ---- the work-group solver's sweep (host steqr_wg / steqr_legacy, steqr<J, tier::Blocked<1>>) ----
// {c, -s} of lartg(a, b): the work-group chase's rotation convention.
template <class Real> inline Givens<Real> wg_givens(const Real& a, const Real& b) {
    const auto g = lartg(a, b);
    return {g.c, -g.s};
}

// An unreduced 2 x 2 block (n_local == 2) in closed form, e(0) := 0. With vectors, rot(g) takes
// the rotation {c, -s} of laev2's eigenvector (applied as rotation 0, forward order).
template <class Real, class D, class E, class Rot> BATCHLAS_DEVICE_INLINE void wg_solve_2x2(const D& d_, const E& e_, bool vecs, Rot&& rot) {
    if (vecs) {
        auto [rt1, rt2, c, s] = laev2(d_(0), e_(0), d_(1));
        d_(0) = rt1;
        d_(1) = rt2;
        e_(0) = Real(0);
        rot(Givens<Real>{c, -s});
    } else {
        auto [rt1, rt2] = lae2(d_(0), e_(0), d_(1));
        d_(0) = rt1;
        d_(1) = rt2;
        e_(0) = Real(0);
    }
}

// The sweep converges the end the shift is taken from (virtual index n_local - 1), so orient
// that end at the SMALLER |d|, as dsteqr does: true = QR (forward), false = QL.
template <class D, class N> BATCHLAS_DEVICE_INLINE bool wg_forward(const D& d_, N n_local) { return std::abs(d_(n_local - 1)) < std::abs(d_(0)); }

// One implicit QR (QL when !QR) sweep of an unreduced block (d_, e_), n_local >= 3: scale into
// [ssfmin, ssfmax], Wilkinson shift from the far end, chase the bulge with lartg rotations
// (rot(j, g) receives rotation j), the split test, unscale. True when an e(j) became negligible.
template <class Real, class D, class E, class N, class Rot>
BATCHLAS_DEVICE_INLINE bool wg_sweep(const D& d_, const E& e_, N n_local, bool QR, Rot&& rot) {
    const Thread th{};
    const SplitTol<Real> tol{eps2<Real>(), safmin<Real>()};
    const Real anorm = lanst<NormType::Max>(th, d_, e_);
    // dlascl(anorm, bound) both ways; block_scale caps the factor of a subnormal block.
    const auto bs = block_scale<alg::UnscaleRatio>(anorm);
    if (bs.s != Real(1)) {
        scal(th, bs.s, d_);
        scal(th, bs.s, e_);
    }

    const auto shift = eig2x2_nearest<alg::TieHighest>(virt_get<Real, 1>(d_, QR, n_local, n_local - 2),
                                                       virt_get<Real, 2>(e_, QR, n_local, n_local - 2),
                                                       virt_get<Real, 1>(d_, QR, n_local, n_local - 1));

    const Givens<Real> g0 = wg_givens(virt_get<Real, 1>(d_, QR, n_local, 0) - shift, virt_get<Real,
                                      2>(e_, QR, n_local, 0));
    rot(std::size_t{0}, g0);
    auto bulge = tridiag_rot(th, d_, e_, Real(0), std::size_t{0}, std::size_t{1}, g0, QR);
    for (std::size_t j = 1; j < n_local - 1; ++j) {
        const Givens<Real> gj = wg_givens(virt_get<Real, 2>(e_, QR, n_local, j - 1), bulge);
        rot(j, gj);
        bulge = tridiag_rot(th, d_, e_, bulge, j, j + 1, gj, QR);
    }

    const bool deflatable = tridiag_split(th, d_, e_, tol);

    if (bs.s != Real(1)) {
        scal(th, bs.inv, d_);
        scal(th, bs.inv, e_);
    }
    return deflatable;
}

// ---- the CTA solver --------------------------------------------------------------------------
// Compile-time selectable shared-memory cache for Q, column-major:
// Q_local[base_q + row + col*LDQ] = Q(row, col). LDQ == P suits row-indexed use;
// a consumer that reads the tile by column (fused SYEV) needs LDQ == P+1 (banks).
template <typename Real, size_t P, size_t LDQ, bool ComputeVecs, typename LocalAcc>
struct QSharedCache;

template <typename Real, size_t P, size_t LDQ, typename LocalAcc>
struct QSharedCache<Real, P, LDQ, true, LocalAcc> {
    LocalAcc Q_local;
    int32_t base_q;
    int32_t lane;
    int32_t n;
    int32_t idx{};
    Real carry{};

    QSharedCache(LocalAcc q, int32_t bq, int32_t ln, int32_t n_)
        : Q_local(q), base_q(bq), lane(ln), n(n_) {}

    template <typename QProb>
    inline void load(const QProb& Q_prob) {
        const int32_t pN = static_cast<int32_t>(LDQ);
        // Zero, not skip, the padding rows (lane >= n): the chase then runs unguarded
        // on all P lanes, and `store` reads back only the first n rows.
        if (lane < n) {
            for (int32_t c = 0; c < n; ++c) {
                Q_local[base_q + lane + c * pN] = Q_prob(lane, c);
            }
        } else {
            for (int32_t c = 0; c < n; ++c) {
                Q_local[base_q + lane + c * pN] = Real(0);
            }
        }
    }

    template <typename QProb>
    inline void store(QProb& Q_prob) const {
        if (lane >= n) return;
        const int32_t pN = static_cast<int32_t>(LDQ);
        for (int32_t c = 0; c < n; ++c) {
            Q_prob(lane, c) = Q_local[base_q + lane + c * pN];
        }
    }

    inline void apply(int32_t col0, int32_t col1, Real c, Real s) {
        const int32_t pN = static_cast<int32_t>(LDQ);
        device::rot<device::alg::RotTransposed, device::arith::Explicit, Real, Real, Real>(device::Givens<Real>{c, s}, Q_local[base_q + lane + col0 * pN],
                        Q_local[base_q + lane + col1 * pN]);
    }

    // Streaming form of `apply` for a bulge chase: successive rotations share a
    // column, so it stays in a register, and the element index moves by +/-P, so it
    // advances by a compile-time constant (partner via the immediate offset).
    // evidence: docs/perf/steqr.md#cta-steqr-chase-micro-structure-decisions
    inline void chase_begin(int32_t col) {
        idx = base_q + lane + col * static_cast<int32_t>(LDQ);
        carry = Q_local[idx];
    }

    // Dir is +1 when the chase walks toward higher column indices and -1 when it
    // walks toward lower ones; the written column is the current one and the read
    // column is the neighbour in that direction.
    template <int32_t Dir>
    inline void chase_step(Real c, Real s) {
        const int32_t next = idx + Dir * static_cast<int32_t>(LDQ);
        Real q0 = carry;
        Real q1 = Q_local[next];
        device::rot<device::alg::RotTransposed>(device::Givens<Real>{c, s}, q0, q1);
        Q_local[idx] = q0;
        carry = q1;
        idx = next;
    }

    // Padded form for a chunk that idles through a lockstep chase: an idle
    // step reads its own current word and writes nothing, so the index never
    // leaves the lane's own row, even in a tile shared with other chunks.
    template <int32_t Dir>
    inline void chase_step_masked(Real c, Real s, bool act) {
        const int32_t next = act ? idx + Dir * static_cast<int32_t>(LDQ) : idx;
        Real q0 = carry;
        Real q1 = Q_local[next];
        device::rot<device::alg::RotTransposed>(device::Givens<Real>{c, s}, q0, q1);
        if (act) Q_local[idx] = q0;
        carry = act ? q1 : carry;
        idx = next;
    }

    inline void chase_end(int32_t) {
        Q_local[idx] = carry;
    }

    inline void apply_if(bool pred, int32_t col0, int32_t col1, Real c, Real s) {
        if (pred) apply(col0, col1, c, s);
    }

    // Q := Q*J on columns [bb, be]; lane-private (own row), so no barrier.
    inline void reverse_columns(int32_t bb, int32_t be, bool rev) {
        if (!rev) return;
        const int32_t pN = static_cast<int32_t>(LDQ);
        device::detail::reverse(device::Thread{}, bb, be + 1,
                          [&](int32_t col) -> Real& { return Q_local[base_q + lane + col * pN]; });
    }
};

template <typename Real, size_t P, size_t LDQ, typename LocalAcc>
struct QSharedCache<Real, P, LDQ, false, LocalAcc> {
    QSharedCache(LocalAcc, int32_t, int32_t, int32_t) {}

    template <typename QProb>
    inline void load(const QProb&) {}

    template <typename QProb>
    inline void store(QProb&) const {}

    inline void apply(int32_t, int32_t, Real, Real) {}
    inline void chase_begin(int32_t) {}
    template <int32_t Dir>
    inline void chase_step(Real, Real) {}
    template <int32_t Dir>
    inline void chase_step_masked(Real, Real, bool) {}
    inline void chase_end(int32_t) {}
    inline void apply_if(bool, int32_t, int32_t, Real, Real) {}
    inline void reverse_columns(int32_t, int32_t, bool) {}
};

// dsteqr's relative split test (no absolute threshold).
// evidence: docs/algorithms/steqr.md#steqr-the-relative-deflation-criterion
template <typename Real>
inline SplitTol<Real> steqr_split_tol() {
    return {eps2<Real>(), safmin<Real>()};
}

// T := J*T*J and Q := Q*J on [bb, be] when `rev` (J the reversal): a QR sweep is a QL
// sweep on J*T*J. d mirrors about bb+be, e about bb+be-1; e(bb-1) and e(be) stay.
// evidence: docs/algorithms/steqr.md#steqr-choosing-qr-versus-ql
template <size_t P, typename Real, typename Partition, typename QCache>
inline void reverse_block(const Partition& partition,
                          Real& diag,
                          Real& offdiag,
                          QCache& qcache,
                          int32_t bb,
                          int32_t be,
                          bool rev) {
    const auto ex = device::wrap(partition);
    detail::reverse(ex, device::lane_vec(diag, bb, be + 1), device::lane_vec(offdiag, bb, be), rev);
    qcache.reverse_columns(bb, be, rev);
}

template <typename Real, size_t P, typename Partition, typename QCache>
inline void solve_2x2_and_update(Partition partition,
                                 Real& diag,
                                 Real& offdiag,
                                 int32_t l0,
                                 QCache& qcache,
                                 bool pred = true) {
    // `pred` false: shuffles still run (l0 must be in [0, P-2]), nothing is written.
    const Real a = select_from_group(partition, diag, l0);
    const Real b = select_from_group(partition, offdiag, l0);
    const Real c2 = select_from_group(partition, diag, l0 + 1);

    // Every input is already partition-uniform, so evaluate laev2 redundantly on
    // all lanes instead of computing on the leader and broadcasting four values.
    const auto [rt1, rt2, cs, sn] = device::laev2(a, b, c2);
    const int32_t lane = static_cast<int32_t>(partition.get_local_linear_id());
    if (pred && lane == l0) {
        diag = rt1;
        offdiag = Real(0);
    }
    if (pred && lane == (l0 + 1)) {
        diag = rt2;
    }

    // QL eigenvector update: apply (cs, sn) on columns (l0+1, l0).
    qcache.apply_if(pred, l0 + 1, l0, cs, sn);
}

// One shifted QL sweep on [l, m]. Pad: the chunks of the lockstep domain share one trip count,
// and a chunk with `active` false or a shorter chase idles through identity rotations. Idle state
// is never multiplied by a mask, only discarded by selects, so a failed chunk's NaNs cannot reach
// d, e or Q.
// evidence: docs/algorithms/steqr.md#steqr-the-cta-ql-step
template <typename Real, size_t P, bool Pad = false, typename Partition, typename QCache>
inline void implicit_ql_step(const Partition& partition,
                             Real& diag,
                             Real& offdiag,
                             QCache& qcache,
                             int32_t n,
                             int32_t l,
                             int32_t m,
                             SteqrShiftStrategy shift_strategy,
                             bool active = true) {
    const int32_t lane = static_cast<int32_t>(partition.get_local_linear_id());
    // An idle chunk's l and m are stale: clamp every shuffle source into the chunk.
    const int32_t ls = Pad ? sycl::clamp(l, int32_t(0), static_cast<int32_t>(P) - 2) : l;
    const int32_t ms = Pad ? sycl::clamp(m, int32_t(0), static_cast<int32_t>(P) - 1) : m;

    // QL as a QR-style bulge chase in *virtual reversed* indexing inside [l..m] (EXP).
    // The only chase: QR sweeps run it on a mirrored block (reverse_block).
    const auto explicit_ql_step_exp = [&]() {
        // Preload shift inputs.
        Real p0  = select_from_group(partition, diag, ls);
        Real e0  = select_from_group(partition, offdiag, ls);
        Real dlp1 = select_from_group(partition, diag, ls + 1);
        if constexpr (Pad) {
            // A benign 2x2 keeps an idle chunk's shift finite (e0 == 0 divides by 0).
            p0 = active ? p0 : Real(0);
            e0 = active ? e0 : Real(1);
            dlp1 = active ? dlp1 : Real(0);
        }

        // Partition-uniform scalar state for the virtual QR bulge chase.
        // Every lane evaluates it redundantly: the inputs are broadcast values, so
        // the results agree bit-for-bit and no result broadcast is needed.
        Real mu = Real(0);

        if (shift_strategy == SteqrShiftStrategy::Wilkinson) {
            // For QL, the shift is formed from the leading 2x2 of the physical block (l,l+1).
            // eig2x2_nearest picks the eigenvalue nearest its 3rd argument; we want nearest D(l).
            mu = eig2x2_nearest<alg::TieHighest>(dlp1, e0, p0);
        } else {
            mu = device::lapack_shift(p0, e0, dlp1);
        }

        const int32_t nrot = Pad ? lockstep_max(partition, active ? m - l : 0) : m - l;
        // Virtual index v in [0..m-l-1] maps to physical indices:
        //   d_v(v)   = d( m - v )
        //   d_v(v+1) = d( m - v - 1 )
        //   e_v(v)   = e( m - v - 1 )  (couples the two diags above)
        //   e_v(v+1) = e( m - v - 2 )
        // Iteration v+1's (di, ei) is the (dj_new, ej_new) this one produced, so it
        // is carried in registers. Shuffles run UNCONDITIONALLY with a clamped source:
        // a non-uniform condition costs a MATCH/VOTE/BRA.DIV wrapper and lockstep.
        Real di = select_from_group(partition, diag, ms);
        Real ei = select_from_group(partition, offdiag, std::max(ms - 1, 0));
        ei = (ms >= 1) ? ei : Real(0);
        Real e_own = Real(0);

        // Snapshot the tridiagonal before the chase. The chase writes lane `hi` but only
        // reads lanes below it, so broadcasts see pre-chase values; immutable
        // snapshots let the compiler hoist the shuffles off the lartg dependency path.
        // evidence: docs/perf/steqr.md#cta-steqr-chase-micro-structure-decisions
        const Real diag_snap = diag;
        const Real offdiag_snap = offdiag;

        // Seed the running (eprev, bulge) pair with (d(m) - mu, e(m-1)) so the first
        // rotation needs no special case in the hottest loop.
        Real eprev = di - mu;
        Real bulge = ei;

        // e(hi) is written only for v > 0 (the bulge has to have moved past it) and
        // only when hi indexes a real offdiagonal.  For v > 0 <=> hi < m, so both
        // conditions collapse into a single compare against this limit.
        const int32_t e_hi_limit = std::min(m, n - 1);

        qcache.chase_begin(ms);

        for (int32_t v = 0; v < nrot; ++v) {
            const int32_t hi = m - v;
            const int32_t lo = m - v - 1;
            const bool act = !Pad || (active && v < m - l);

            const Real dj = select_from_group(partition, diag_snap, Pad ? std::max(lo, 0) : lo);

            // Next virtual offdiag (toward physical l). It is safe to read outside the block because
            // deflation boundaries force those couplings to zero.
            const Real ej_raw = select_from_group(partition, offdiag_snap, std::max(lo - 1, 0));
            const Real ej = (lo >= 1) ? ej_raw : Real(0);

            const auto upd = [&]() {
                // Idle: (1, 0) is the exact identity rotation c = 1, s = 0.
                const Real x = act ? eprev : Real(1);
                const Real y = act ? bulge : Real(0);

                const auto [c1, s1, r1] = device::lartg<device::alg::LartgFast>(x, y);
                const Real sigma = -s1; // match steqr.cc / saved-rotation convention

                // Update the offdiagonal to the *higher* physical index (virtual e(v-1) -> physical e(hi)).
                // This corresponds to LAPACK's QL inner-loop assignment E(i+1)=r.
                const Real e_hi_new = x * c1 - y * sigma; // only meaningful when !first

                // Explicit similarity update (detail::tridiag_rot), virtual order.
                const Real di_new = c1 * (c1 * di - ei * sigma) - sigma * (ei * c1 - sigma * dj);
                const Real dj_new = c1 * (c1 * dj + ei * sigma) + sigma * (ei * c1 + sigma * di);
                const Real ei_new = c1 * (c1 * ei + sigma * di) - sigma * (c1 * dj + sigma * ei);

                const Real ej_new = c1 * ej;
                const Real bulge_new = -ej * sigma;

                // Advance the (uniform) chase state.
                eprev = act ? ei_new : eprev;
                bulge = act ? bulge_new : bulge;

                // Return {c, sigma, di_new, dj_new, ei_new, ej_new, e_hi_new}
                return std::array<Real, 7>{c1, sigma, di_new, dj_new, ei_new, ej_new, e_hi_new};
            }();

            const Real c1 = upd[0];
            const Real sigma = upd[1];

            // d(hi), e(hi) are final once the bulge passes; d(lo), e(lo), e(lo-1) are
            // recomputed next rotation, so they are carried and written once after
            // the chase. Selects, not `if`s: one target lane means an `if` diverges
            // on every rotation.
            const bool owns_hi = act && (lane == hi);
            diag = owns_hi ? upd[2] : diag;
            offdiag = (owns_hi && hi < e_hi_limit) ? upd[6] : offdiag;

            // QL eigenvector update: columns are reversed in physical ordering.
            // In your existing PG path you do apply(i+1, i, c, -s); here the physical pair is (hi, lo).
            if constexpr (Pad) {
                qcache.template chase_step_masked<-1>(c1, sigma, act);
            } else {
                qcache.template chase_step<-1>(c1, sigma);
            }

            // Carry the values the next iteration would otherwise re-shuffle:
            // d(lo) and e(lo-1) are exactly what was just written.
            di = act ? upd[3] : di;
            ei = act ? upd[5] : ei;
            e_own = act ? upd[4] : e_own;
        }

        // Flush the carried tail values (lo == l on the final iteration).
        if (active && lane == l) {
            diag = di;
            offdiag = e_own;
        }
        if (active && l >= 1 && lane == (l - 1)) {
            offdiag = ei;
        }

        if (active) qcache.chase_end(l);
    };

    explicit_ql_step_exp();
}

// One problem's STEQR outer loop: split at zero offdiagonals, then shifted QL sweeps
// per block (QR as QL on the mirrored block). Lane i owns d(i), e(i); `qcache`
// accumulates rotations (no-op without vectors). True if any block failed.
template <typename Real, size_t P, typename Partition, typename QCache>
inline bool steqr_cta_solve_nested(const Partition& partition,
                                   Real& diag,
                                   Real& offdiag,
                                   QCache& qcache,
                                   int32_t n,
                                   int32_t max_sweeps,
                                   SteqrShiftStrategy cta_shift_strategy) {
    const auto ex = device::wrap(partition);
    const auto tol = steqr_split_tol<Real>();
    const auto is_zero = [](Real x) { return x == Real(0); };
    const int32_t lane = static_cast<int32_t>(partition.get_local_linear_id());

    // Defensive budget against unbounded looping: one unit per implicit step.
    int32_t sweep_budget = max_sweeps * n;
    bool failed = false;

    for (int32_t next_block_begin = 0; next_block_begin < n;) {  // blocks split at E == 0
        const int32_t block_begin = next_block_begin;

        // Mark the split explicitly as LAPACK does: E(block_begin-1)=0.
        if (block_begin > 0 && lane == (block_begin - 1) && lane < (n - 1)) {
            offdiag = Real(0);
        }

        // Split the tail, then the block ends at its first zero E (n-1 if none).
        const auto tail_e = device::lane_vec(offdiag, block_begin, n - 1);
        detail::tridiag_split(ex, diag, tail_e, tol);
        const int32_t block_end = device::find_first(ex, tail_e, is_zero, n - 1);
        next_block_begin = block_end + 1;
        if (block_end <= block_begin) {
            continue;  // size-0/1 block
        }

        // dlascl: bring the block norm into the safe range (overflow/underflow).
        const auto blk_d = device::lane_vec(diag, block_begin, block_end + 1);
        const auto blk_e = device::lane_vec(offdiag, block_begin, block_end);
        const Real anorm = device::lanst<NormType::Max>(ex, blk_d, blk_e);

        const auto bs = detail::block_scale(anorm);
        const Real scale = bs.s, inv_scale = bs.inv;

        if (scale != Real(1)) {
            scal<arith::Native>(ex, scale, blk_d);
            scal<arith::Native>(ex, scale, blk_e);
        }

        // QL if |D(l)| <= |D(lend)|, QR otherwise (as dsteqr: the graded small end
        // converges first; the inverted rule loses relative accuracy). QR runs as QL
        // on the mirrored block so chunks share one loop nest; mirrored back even on
        // failure. evidence: docs/perf/steqr.md#cta-steqr-chase-micro-structure-decisions
        const Real d_first = sycl::fabs(select_from_group(partition, diag, block_begin));
        const Real d_last = sycl::fabs(select_from_group(partition, diag, block_end));
        const bool rev = d_last < d_first;
        reverse_block<P>(partition, diag, offdiag, qcache, block_begin, block_end, rev);

        // QL iteration: converge from the top (l grows).
        for (int32_t l = block_begin; l <= block_end && !failed;) {
            if (l == block_end) {
                l += 1;
                continue;
            }

            bool advanced = false;
            for (int32_t sweep = 0; sweep < max_sweeps; ++sweep) {
                // Split the active subproblem [l..lend]; m = its first zero E, else lend.
                const auto act_e = device::lane_vec(offdiag, l, block_end);
                detail::tridiag_split(ex, diag, act_e, tol);
                const int32_t m = device::find_first(ex, act_e, is_zero, block_end);

                if (m == l) {
                    l += 1;
                    advanced = true;
                    break;
                }

                if (m == l + 1) {
                    solve_2x2_and_update<Real, P>(partition, diag, offdiag, l, qcache);
                    l += 2;
                    advanced = true;
                    break;
                }

                if (sweep_budget <= 0) {
                    failed = true;
                    break;
                }
                sweep_budget -= 1;

                implicit_ql_step<Real, P>(partition, diag, offdiag, qcache, n, l, m, cta_shift_strategy);
            }

            if (!advanced) {
                failed = true;
            }
        }

        reverse_block<P>(partition, diag, offdiag, qcache, block_begin, block_end, rev);

        // Rescale converged block back to the original magnitude.
        if (scale != Real(1)) {
            scal<arith::Native>(ex, inv_scale, blk_d);
            scal<arith::Native>(ex, inv_scale, blk_e);
        }

        if (failed) break;
    }

    return failed;
}

// steqr_cta_solve_nested with the sweep hoisted out of the loop nest, for a partition
// whose collectives are chunk-local (a masked SubGroupPartition): each chunk settles
// until it has a sweep or is done, then every chunk with a sweep chases in the same
// pass. Same per-chunk operation sequence as the nested solver: bitwise equal.
// evidence: docs/perf/steqr.md#lockstep-flat-solver
template <typename Real, size_t P, typename Partition, typename QCache>
inline bool steqr_cta_solve_flat(const Partition& partition,
                                 Real& diag,
                                 Real& offdiag,
                                 QCache& qcache,
                                 int32_t n,
                                 int32_t max_sweeps,
                                 SteqrShiftStrategy cta_shift_strategy) {
    const auto ex = device::wrap(partition);
    const auto tol = steqr_split_tol<Real>();
    const auto is_zero = [](Real x) { return x == Real(0); };
    const int32_t lane = static_cast<int32_t>(partition.get_local_linear_id());
    int32_t sweep_budget = max_sweeps * n;
    int32_t next_block_begin = 0;
    int32_t block_begin = 0;
    int32_t block_end = 0;
    int32_t l = 0;
    int32_t m = 0;
    int32_t sweeps_at_l = 0;
    bool rev = false;
    Real scale = Real(1);
    Real inv_scale = Real(1);
    bool need_block = true;
    bool done = false;
    bool failed = false;

    while (!done) {
        // Settle: every exit of this loop is either "sweep [l, m] next" or done,
        // so the chunks of a warp reconverge right before the chase.
        for (;;) {
            if (need_block) {
                // ---- Open the next block (nested: top of the split loop). ----
                const int32_t bb = next_block_begin;
                if (bb > 0 && lane == (bb - 1) && lane < (n - 1)) {
                    offdiag = Real(0);
                }
                const auto tail_e = device::lane_vec(offdiag, bb, n - 1);
                detail::tridiag_split(ex, diag, tail_e, tol);
                const int32_t be = device::find_first(ex, tail_e, is_zero, n - 1);
                next_block_begin = be + 1;
                if (be <= bb) {
                    if (next_block_begin >= n) {
                        done = true;
                        break;
                    }
                    continue;
                }

                const auto blk_d = device::lane_vec(diag, bb, be + 1);
                const auto blk_e = device::lane_vec(offdiag, bb, be);
                const Real anorm = device::lanst<NormType::Max>(ex, blk_d, blk_e);
                const auto bs = detail::block_scale(anorm);
                scale = bs.s;
                inv_scale = bs.inv;
                if (scale != Real(1)) {
                    scal<arith::Native>(ex, scale, blk_d);
                    scal<arith::Native>(ex, scale, blk_e);
                }

                const Real d_first = sycl::fabs(select_from_group(partition, diag, bb));
                const Real d_last = sycl::fabs(select_from_group(partition, diag, be));
                rev = d_last < d_first;
                reverse_block<P>(partition, diag, offdiag, qcache, bb, be, rev);
                block_begin = bb;
                block_end = be;
                l = bb;
                sweeps_at_l = 0;
                need_block = false;
            }

            // ---- Test [l, block_end] (nested: sweep loop top). ----
            // The sweep cap comes first: the nested loop gives up after its last
            // sweep without deflating or searching for m again.
            bool closing = false;
            if (sweeps_at_l >= max_sweeps) {
                failed = true;
                closing = true;
            } else {
                const auto act_e = device::lane_vec(offdiag, l, block_end);
                detail::tridiag_split(ex, diag, act_e, tol);
                m = device::find_first(ex, act_e, is_zero, block_end);
                if (m == l) {
                    l += 1;
                } else if (m == l + 1) {
                    solve_2x2_and_update<Real, P>(partition, diag, offdiag, l, qcache);
                    l += 2;
                } else if (sweep_budget <= 0) {
                    failed = true;
                } else {
                    break;
                }
                sweeps_at_l = 0;
                closing = failed || l >= block_end;
            }

            // ---- Close the block: mirror back and rescale, even on failure. ----
            if (closing) {
                reverse_block<P>(partition, diag, offdiag, qcache, block_begin, block_end, rev);
                if (scale != Real(1)) {
                    scal<arith::Native>(ex, inv_scale, device::lane_vec(diag, block_begin, block_end + 1));
                    scal<arith::Native>(ex, inv_scale, device::lane_vec(offdiag, block_begin, block_end));
                }
                need_block = true;
                if (failed || next_block_begin >= n) {
                    done = true;
                    break;
                }
            }
        }
        if (done) break;

        implicit_ql_step<Real, P>(partition, diag, offdiag, qcache, n, l, m, cta_shift_strategy);
        sweep_budget -= 1;
        sweeps_at_l += 1;
    }
    return failed;
}

// The same state machine when the lockstep domain is the whole sub-group: every branch
// guarding a collective runs under a sub-group vote with per-chunk gated updates, and
// a chunk outside a phase feeds in-range sources and discards the results.
template <typename Real, size_t P, typename Partition, typename QCache>
inline bool steqr_cta_solve_lockstep(const Partition& partition,
                                     Real& diag,
                                     Real& offdiag,
                                     QCache& qcache,
                                     int32_t n,
                                     int32_t max_sweeps,
                                     SteqrShiftStrategy cta_shift_strategy) {
    const auto ex = device::wrap(partition);
    const auto tol = steqr_split_tol<Real>();
    const int32_t lane = static_cast<int32_t>(partition.get_local_linear_id());

    int32_t sweep_budget = max_sweeps * n;
    int32_t next_block_begin = 0;
    int32_t block_begin = 0;
    int32_t block_end = 0;
    int32_t l = 0;
    int32_t m = 0;
    int32_t sweeps_at_l = 0;
    bool rev = false;
    Real scale = Real(1);
    Real inv_scale = Real(1);
    bool need_block = true;
    bool ready = false;  // a sweep on [l, m] is pending
    bool done = false;
    bool failed = false;

    while (lockstep_any(partition, !done)) {
        while (lockstep_any(partition, !done && !ready)) {
            // ---- Open the next block (nested: top of the split loop). ----
            const bool opening = !done && !ready && need_block;
            if (lockstep_any(partition, opening)) {
                const int32_t bb = opening ? next_block_begin : 0;
                if (opening && bb > 0 && lane == (bb - 1) && lane < (n - 1)) {
                    offdiag = Real(0);
                }
                detail::tridiag_split(ex, diag, device::lane_vec(offdiag, opening ? bb : n, n - 1), tol);
                const int32_t be = device::find_first(ex, device::lane_vec(offdiag, bb, n - 1),
                                                  [&](Real x) { return opening && x == Real(0); }, n - 1);
                const bool opened = opening && be > bb;

                const auto blk_d = device::lane_vec(diag, bb, opened ? be + 1 : bb);  // empty unless opened
                const auto blk_e = device::lane_vec(offdiag, bb, opened ? be : bb);
                const Real anorm = device::lanst<NormType::Max>(ex, blk_d, blk_e);
                const Real sc = detail::block_scale(anorm).s;
                if (opened && sc != Real(1)) {
                    scal<arith::Native>(ex, sc, blk_d);
                    scal<arith::Native>(ex, sc, blk_e);
                }

                const Real d_first = sycl::fabs(select_from_group(partition, diag, bb));
                const Real d_last = sycl::fabs(select_from_group(partition, diag, be));
                const bool rv = opened && (d_last < d_first);
                reverse_block<P>(partition, diag, offdiag, qcache, bb, be, rv);

                // A size-0/1 block is skipped: stay in `need_block` for the next one.
                next_block_begin = opening ? be + 1 : next_block_begin;
                if (opened) {
                    block_begin = bb;
                    block_end = be;
                    l = bb;
                    sweeps_at_l = 0;
                    rev = rv;
                    scale = sc;
                    inv_scale = Real(1) / sc;
                    need_block = false;
                }
                done = done || (opening && !opened && be + 1 >= n);
            }

            // ---- Test the active subproblem [l, block_end] (nested: sweep loop top). ----
            const bool testing = !done && !ready && !need_block;
            // The sweep cap comes first: the nested loop gives up after its last
            // sweep without deflating or searching for m again.
            const bool cap = testing && sweeps_at_l >= max_sweeps;
            const bool active = testing && !cap;
            if (lockstep_any(partition, active)) {
                detail::tridiag_split(ex, diag, device::lane_vec(offdiag, active ? l : n, block_end), tol);
                const int32_t mm = device::find_first(ex, device::lane_vec(offdiag, l, block_end),
                                                  [&](Real x) { return active && x == Real(0); }, block_end);
                const bool adv1 = active && mm == l;
                const bool adv2 = active && mm == l + 1;
                const bool want = active && !adv1 && !adv2;
                failed = failed || (want && sweep_budget <= 0);
                m = (want && sweep_budget > 0) ? mm : m;
                ready = ready || (want && sweep_budget > 0);

                if (lockstep_any(partition, adv2)) {
                    const int32_t l0 = sycl::clamp(l, int32_t(0), static_cast<int32_t>(P) - 2);
                    solve_2x2_and_update<Real, P>(partition, diag, offdiag, l0, qcache, adv2);
                }
                l += adv1 ? 1 : (adv2 ? 2 : 0);
                sweeps_at_l = (adv1 || adv2) ? 0 : sweeps_at_l;
            }
            failed = failed || cap;

            // ---- Close the block: mirror back and rescale, even on failure. ----
            const bool closing = testing && (l >= block_end || failed);
            if (lockstep_any(partition, closing)) {
                reverse_block<P>(partition, diag, offdiag, qcache, block_begin, block_end, closing && rev);
                if (closing && scale != Real(1)) {
                    scal<arith::Native>(ex, inv_scale, device::lane_vec(diag, block_begin, block_end + 1));
                    scal<arith::Native>(ex, inv_scale, device::lane_vec(offdiag, block_begin, block_end));
                }
                need_block = need_block || closing;
                done = done || (closing && (failed || next_block_begin >= n));
            }
        }

        // ---- Every chunk with a pending sweep chases in the same pass. ----
        if (lockstep_any(partition, ready)) {
            implicit_ql_step<Real, P, true>(partition, diag, offdiag, qcache, n, l, m, cta_shift_strategy, ready);
        }
        sweep_budget -= ready ? 1 : 0;
        sweeps_at_l += ready ? 1 : 0;
        ready = false;
    }

    return failed;
}

// Where the hoisted sweep pays for its bookkeeping. It does not at P == 32
// (one chunk per warp) or P == 4, whose 1-3 rotation sweeps are too short for
// realignment to beat the extra per-pass work; float P == 8 breaks even.
// evidence: docs/perf/steqr.md#lockstep-flat-solver
template <typename Real, size_t P>
inline constexpr bool kSteqrCtaFlatPays = (P == 16) || (P == 8 && std::is_same_v<Real, double>);

// Returns true if any block failed to converge within budget.
//
// A full-sub-group (emulated) partition promises every lane of the sub-group runs
// this. P == 32 runs the nested loops maskless; smaller chunks on a masking backend take the
// chunk-masked partition and the flat or nested form (every maskless form measured slower on
// NVPTX); the generic backend runs the lockstep solver. Judge changes by real-kernel A/B.
// evidence: docs/perf/steqr.md#full-warp-partition
template <typename Real, size_t P, typename Partition, typename QCache>
inline bool steqr_cta_solve(const Partition& partition,
                            Real& diag,
                            Real& offdiag,
                            QCache& qcache,
                            int32_t n,
                            int32_t max_sweeps,
                            SteqrShiftStrategy cta_shift_strategy) {
    if constexpr (lockstep_spans_subgroup_v<Partition> && P < 32) {
        if constexpr (batchlas::sgp::kMaskedByDefault) {
            const auto chunk = batchlas::make_partition<P, true>(partition.sg);
            return steqr_cta_solve<Real, P>(chunk, diag, offdiag, qcache, n, max_sweeps, cta_shift_strategy);
        } else {
            return steqr_cta_solve_lockstep<Real, P>(partition, diag, offdiag, qcache, n, max_sweeps,
                                                     cta_shift_strategy);
        }
    } else if constexpr (kSteqrCtaFlatPays<Real, P>) {
        return steqr_cta_solve_flat<Real, P>(partition, diag, offdiag, qcache, n, max_sweeps, cta_shift_strategy);
    }
    return steqr_cta_solve_nested<Real, P>(partition, diag, offdiag, qcache, n, max_sweeps, cta_shift_strategy);
}

// No report between the solve and the stores (the device op returns the flag instead).
struct NoReport {
    BATCHLAS_DEVICE_INLINE void operator()(bool) const {}
};

// The CTA tier's one body (the host steqr_cta kernel's too): load Q, d, e; solve; report(failed);
// store. live == false (a dead chunk, a masked-off item) solves zeros, so every lane reaches every
// collective, and writes nothing. True when a block did not converge within max_sweeps.
// Lockstep (a full-warp partition): the lockstep solver, the same bits.
template <typename Real, size_t P, bool ComputeVecs, bool Lockstep = false, typename Partition, typename D, typename E, typename Z,
          typename QCache, typename Report = NoReport>
BATCHLAS_DEVICE_INLINE bool steqr_cta_run(const Partition& partition, D d, E e, Z z, QCache& qcache, int32_t n,
                                       int32_t max_sweeps, SteqrShiftStrategy shift, bool live,
                                       Report report = {}) {
    const int32_t lane = static_cast<int32_t>(partition.get_local_linear_id());
    if constexpr (ComputeVecs) {
        if (live) qcache.load(z);  // lane-private; a dead tile is never read
    }
    Real diag = (live && lane < n) ? d(lane) : Real(0);
    Real offdiag = (live && lane < (n - 1)) ? e(lane) : Real(0);
    bool failed;
    if constexpr (Lockstep) failed = steqr_cta_solve_lockstep<Real, P>(partition, diag, offdiag, qcache, n, max_sweeps, shift);
    else failed = steqr_cta_solve<Real, P>(partition, diag, offdiag, qcache, n, max_sweeps, shift);
    report(failed);
    if (live && lane < n) d(lane) = diag;
    if (live && lane < (n - 1)) e(lane) = offdiag;
    if constexpr (ComputeVecs) {
        if (live) qcache.store(z);
    }
    return failed;
}

// The CTA tier's workspace: Q (N x N, ld N) in local memory with vectors, nothing otherwise.
template <bool Vecs, int N, class Real> struct steqr_cta_plan {
    Plan plan{};
    WsSlot<Real> q{};
    constexpr steqr_cta_plan() : q(plan.take<Real>(WsSpace::Local, Vecs ? static_cast<std::size_t>(N) * N : 0)) {}
};

// ---- the Blocked tier: one problem per work-group, any n ------------------------------------------
// One unreduced block [lo, hi) of a pass: its orientation (qr: 1 forward), run (still sweeping)
// and rot (rotations produced in the current sweep, rotation j of it at rot[lo + j]).
struct WgBlock {
    std::int32_t lo, hi, qr, run, rot;
};

// The Blocked tier's work-group: an l3 preset Alg's threads (the width syev's sytrd runs at), else 256.
template <class Alg> inline constexpr int steqr_blocked_wg = 256;
template <l3::Config Alg> inline constexpr int steqr_blocked_wg<Alg> = Alg::threads;

// The Blocked tier's workspace, all global: one sweep's rotations (n - 1, with vectors) and the
// block table (at most n / 2 + 1 blocks of length >= 2).
template <bool Vecs, class Real> struct wg_plan {
    Plan plan{};
    WsSlot<Givens<Real>> rot{};
    WsSlot<WgBlock> blk{};
    constexpr explicit wg_plan(int n)
        : rot(plan.take<Givens<Real>>(WsSpace::Global, Vecs && n > 1 ? static_cast<std::size_t>(n - 1) : 0)),
          blk(plan.take<WgBlock>(WsSpace::Global, static_cast<std::size_t>(n / 2 + 1))) {}
};

// The host steqr_wg algorithm inside one work-group: n - 1 passes (none after one that finds no
// unreduced block: later passes would find none either); each pass lists the blocks split at
// e(j) == 0 (the leader, serially), then every block sweeps (wg_sweep / wg_solve_2x2, one item
// per block) until its first deflation or max_sweeps. With vectors the blocks sweep in lockstep:
// after each sweep every item applies that sweep's rotations to its rows of z (core lasr, the
// host rotation kernel's), so z sees each block's rotations in the host's order. Returns the
// number of e(j) != 0 left (LAPACK's info), uniform.
template <bool Vecs, int WG, class Real, class D, class E, class Z>
BATCHLAS_DEVICE_INLINE int steqr_wg_run(const WorkGroup<WG>& ex, const D& d, const E& e, const Z& z, int n, int max_sweeps, const Workspace& ws) {
    const wg_plan<Vecs, Real> plan(n);
    Givens<Real>* const rot = carve_global(ws, plan.rot);
    WgBlock* const blk = carve_global(ws, plan.blk);
    const int lid = ex.lid();
    for (int pass = 0; pass < n - 1; ++pass) {
        int nblk = 0;
        if (ex.leader()) {
            int ix = 0;
            while (ix < n - 1) {
                const int start = ix;
                if (e(ix) != Real(0)) {
                    for (ix = ix + 1; ix < n - 1; ++ix)
                        if (e(ix) == Real(0)) break;
                } else {
                    ++ix;
                    continue;
                }
                blk[nblk++] = WgBlock{start, ix + 1, 1, 1, 0};
            }
        }
        nblk = ex.bcast(nblk, 0);
        ex.barrier(Mem::Global);
        if (nblk == 0) break;
        for (int s = lid; s < nblk; s += WG) {
            WgBlock& b = blk[s];
            const int len = b.hi - b.lo;
            if (len > 2) b.qr = wg_forward(d.tail(b.lo).head(len), len) ? 1 : 0;
        }
        if constexpr (!Vecs) {
            const auto noop = [](auto&&...) BATCHLAS_DEVICE_BODY {};
            for (int s = lid; s < nblk; s += WG) {
                const WgBlock b = blk[s];
                const int len = b.hi - b.lo;
                const auto d_ = d.tail(b.lo).head(len);
                const auto e_ = e.tail(b.lo).head(len - 1);
                if (len == 2) {
                    wg_solve_2x2<Real>(d_, e_, false, noop);
                    continue;
                }
                for (int k = 0; k < max_sweeps; ++k)
                    if (wg_sweep<Real>(d_, e_, len, b.qr != 0, noop)) break;
            }
            ex.barrier(Mem::Global);
        } else {
            for (int k = 0; k < max_sweeps; ++k) {
                int live = 0;
                for (int s = lid; s < nblk; s += WG) {
                    WgBlock& b = blk[s];
                    b.rot = 0;
                    if (!b.run) continue;
                    const int len = b.hi - b.lo;
                    const auto d_ = d.tail(b.lo).head(len);
                    const auto e_ = e.tail(b.lo).head(len - 1);
                    Givens<Real>* const r = rot + b.lo;
                    if (len == 2) {
                        wg_solve_2x2<Real>(d_, e_, true, [&](const Givens<Real>& g) BATCHLAS_DEVICE_BODY { r[0] = g; });
                        b.run = 0;
                    } else if (wg_sweep<Real>(d_, e_, len, b.qr != 0, [&](std::size_t j, const Givens<Real>& g) BATCHLAS_DEVICE_BODY { r[j] = g; })) {
                        b.run = 0;
                    }
                    b.rot = 1;
                    live += b.run;
                }
                ex.barrier(Mem::Global);
                for (int s = 0; s < nblk; ++s) {
                    const WgBlock b = blk[s];
                    if (!b.rot) continue;
                    const int ncols = b.hi - b.lo;
                    const bool fwd = b.qr != 0;
                    for (int row = lid; row < z.rows(); row += WG) {
                        // Row `row` of z in the sweep's virtual column order (dlasr SIDE = R).
                        const auto q_row = [&](int v) -> decltype(auto) { return z(row, b.lo + (fwd ? v : ncols - 1 - v)); };
                        const auto rots = [&](int j) { return rot[b.lo + j]; };
                        lasr<alg::RotTransposed>(Thread{}, ncols, rots, q_row);
                    }
                }
                live = ex.group_reduce(live);
                ex.barrier(Mem::Global);
                if (live == 0) break;
            }
        }
    }
    int left = 0;
    for (int j = lid; j < n - 1; j += WG) left += e(j) != Real(0) ? 1 : 0;
    return ex.group_reduce(left);
}

}  // namespace detail

namespace routine {
/// @brief The routine tag of `steqr` (xSTEQR) for `with_tier`, `launch` and `buffer_size`.
/// @tparam J  `JobType::EigenVectors` (Z := Z times the rotations, LAPACK's compz = 'V') or
///            `JobType::NoEigenVectors`
/// @ingroup api_device_lapack_eig
template <JobType J> struct steqr {
    /// The name `with_tier` puts in its error message.
    static constexpr const char* name = "steqr";
};
}  // namespace routine

/// @brief Run-time options of `steqr`: the knobs of the solve.
///
/// The fields mean what the host SteqrParams fields of the same name mean. `tier::Blocked<1>`
/// reads `max_sweeps` only: it keeps the host steqr_wg's own shift.
/// @ingroup api_device_lapack_eig
struct SteqrOptions {
    /// Sweep cap per unreduced block; a block still coupled after it makes `info` positive.
    int max_sweeps = 50;
    /// The shift of each QL/QR sweep (`tier::Cta<N>` only).
    SteqrShiftStrategy shift = SteqrShiftStrategy::Lapack;
};

/// @brief The `tier::Cta<N>` tier of `steqr`: real data, n <= N, N in {4, 8, 16, 32}, one problem
/// per `SgpPartition<N>`, `wg_size` 32, `sg_size` 32, 32 / N problems per work-group, local
/// workspace only (Q, with vectors).
/// @ingroup api_device_lapack_eig
template <JobType J, int N, class Alg, class Real> struct tier_info<routine::steqr<J>, tier::Cta<N, Alg>, Real> {
    static_assert(N == 4 || N == 8 || N == 16 || N == 32, "steqr: tier::Cta<N> has N in {4, 8, 16, 32}");
    static_assert(!Arith<Real>::is_complex, "steqr: d and e are real");
    static constexpr int wg_size = 32;  // the smallest launch: one sub-group, 32 / N problems
    static constexpr int sg_size = 32;
    using executor = SgpPartition<N>;
    static constexpr int per_group = wg_size / N;
    static constexpr bool admits(int n) { return n >= 1 && n <= N; }
    static constexpr WorkspaceSize buffer_size(int) {
        return detail::steqr_cta_plan<J == JobType::EigenVectors, N, Real>{}.plan.size();
    }
};
/// @brief The `tier::Blocked<1, Alg>` tier of `steqr`: real data, any n >= 1, one problem per
/// `WorkGroup<wg_size>` (`sg_size` 32), global workspace.
///
/// `wg_size` is `Alg::threads` when `Alg` is an `l3::cfg` preset (`l3::cfg::ForWidth<T, W>`; its
/// scalar may be the complex type whose tridiagonal this is), else 256. NB must be 1: the chase is serial per block, with the rows of Z updated in parallel, so there
/// is no panel.
/// @ingroup api_device_lapack_eig
template <JobType J, int NB, class Alg, class Real> struct tier_info<routine::steqr<J>, tier::Blocked<NB, Alg>, Real> {
    static_assert(NB == 1, "steqr: tier::Blocked<1> (the work-group solver has no panel width)");
    static_assert(!Arith<Real>::is_complex, "steqr: d and e are real");
    static constexpr int wg_size = detail::steqr_blocked_wg<Alg>;  // the size sytrd's Blocked tier runs at
    static constexpr int sg_size = 32;
    using executor = WorkGroup<wg_size, sg_size>;
    static constexpr int per_group = 1;
    static constexpr bool admits(int n) { return n >= 1; }
    static constexpr WorkspaceSize buffer_size(int n) { return detail::wg_plan<J == JobType::EigenVectors, Real>(n).plan.size(); }
};
/// @brief The tiers `with_tier` tries for `steqr`, smallest first: `tier::Cta<4>` to
/// `tier::Cta<32>`, then `tier::Blocked<1>`.
/// @ingroup api_device_lapack_eig
template <JobType J, class Real> struct tiers<routine::steqr<J>, Real> {
    using type = tier::list<tier::Cta<4>, tier::Cta<8>, tier::Cta<16>, tier::Cta<32>, tier::Blocked<1>>;
};

/// @brief xSTEQR on one real symmetric tridiagonal (d, e) inside a kernel: the eigenvalues in d,
/// unsorted, and with `JobType::EigenVectors` the rotations accumulated into z.
///
/// n = `d.size()`. d, e and, with `JobType::EigenVectors`, z are overwritten. z is the matrix the
/// rotations accumulate into: the identity, or the Q of `sytrd`. The eigenvalues are not sorted
/// (`syev` sorts them; so does the host route, in a separate pass).
/// - `tier::Cta<N>`: n <= N, one problem per `SgpPartition<N>`. COLLECTIVE over the whole
///   sub-group: every lane calls, each with its own partition's problem. Local workspace.
/// - `tier::Blocked<1>`: any n, one problem per `WorkGroup<tier_info::wg_size>`, COLLECTIVE over the
///   work-group; the host steqr_wg algorithm (same sweep body, same pass order). z may be complex
///   (the rotations are real). Global workspace.
///
/// Both tiers run at sub-group size 32 (`BATCHLAS_REQD_SG_SIZE(L::sg_size)` on the kernel).
/// @tparam J     `JobType::EigenVectors` or `JobType::NoEigenVectors`
/// @tparam Tier  `tier::Cta<N>` or `tier::Blocked<1>`, from `with_tier`
/// @param[in]     ex    the executor the tier names (`launch<R, Tier, T>::exec(it)`)
/// @param[in,out] d     n reals, the diagonal; the eigenvalues on return
/// @param[in,out] e     n - 1 reals, the off-diagonal; overwritten
/// @param[in,out] z     n x n, read and written only with `JobType::EigenVectors`
/// @param         ws    this problem's slices of `buffer_size<routine::steqr<J>, Tier, T>(n)`
/// @param[in]     opts  the sweep cap and the shift
/// @param[in]     live  false for a dead slot of a packed launch (same n): d, e and z are neither
///                      read nor written, `ws` is used as scratch and every collective is reached
/// @retval 0   success, and always when `live` is false
/// @retval k   (k > 0) not converged within `opts.max_sweeps`: 1 for `tier::Cta<N>`; for
///             `tier::Blocked<1>` the number of e(j) left nonzero, LAPACK's info
/// @retval -2  n < 1, or n > N for `tier::Cta<N>`
/// @return     The value is uniform over the executor.
/// @ingroup api_device_lapack_eig
template <JobType J, class Tier, class Ex, class D, class E, class Z>
BATCHLAS_DEVICE_INLINE int steqr(const Ex& ex, const D& d, const E& e, const Z& z, const Workspace& ws,
                                 const SteqrOptions& opts = {}, bool live = true) {
    using T = std::remove_cv_t<elem_t<D>>;
    using R = routine::steqr<J>;
    using Tr = resolve_tier_t<R, T, Tier>;
    static_assert(HasTier<R, Tr, T>, "steqr: the routine has no such tier (tier::Cta<N>, tier::Blocked<1>)");
    constexpr bool kVecs = J == JobType::EigenVectors;
    if constexpr (tier::is_blocked_v<Tr>) {
        constexpr int WG = tier_info<R, Tr, T>::wg_size;
        static_assert(std::is_same_v<Ex, WorkGroup<WG>>, "steqr: tier::Blocked<1> runs on device::WorkGroup<tier_info::wg_size> (one problem per work-group)");
        if (!live) return 0;  // one problem per work-group: the whole group is dead
        const int n = d.size();
        if (n < 1) return -2;
        return detail::steqr_wg_run<kVecs, WG, T>(ex, d, e, z, n, opts.max_sweeps, ws);
    } else {
        constexpr int N = Tr::n_max;
        constexpr std::size_t P = N;
        static_assert(std::is_same_v<Ex, SgpPartition<N, false>> || std::is_same_v<Ex, SgpPartition<N, true>>,
                      "steqr: tier::Cta<N> runs on device::SgpPartition<N> (device::make_partition<N>(sg))");
        const int n = d.size();
        if (n < 1 || n > N) return -2;
        using LP = typename local_mptr<T>::pointer;  // decorated: a generic pointer costs generic LD/ST
        const detail::steqr_cta_plan<kVecs, N, T> plan{};
        detail::QSharedCache<T, P, P, kVecs, LP> qcache(carve_local(ws, plan.q).get(), 0, ex.lid(), n);
        // The nested solver's early exits took the last of a large caller's 12 convergence barriers,
        // and ptxas 12.x spilled one wrongly. The lockstep solver leaves 10 live, one spare after
        // the division. An unmasked partition only (stedc's leaf): the default runs the nested one.
        // evidence: docs/perf/steqr.md#the-sub-group-wide-form-steqr_cta_solve_lockstep
        constexpr bool kLockstep = P == 32 && batchlas::lockstep_spans_subgroup_v<decltype(ex.part)>;
        const bool failed = detail::steqr_cta_run<T, P, kVecs, kLockstep>(ex.part, d, e, z, qcache, n, opts.max_sweeps,
                                                                          opts.shift, live);
        return live && failed ? 1 : 0;
    }
}

}  // namespace batchlas::device
