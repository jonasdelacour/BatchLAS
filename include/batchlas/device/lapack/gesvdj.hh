// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @brief The one-sided Jacobi SVD of one small matrix in local memory: the body shared by the
/// `tier::Cta<N>` tiers of `device::gesvd` and the host `gesvdj_cta` kernel.
///
/// Everything here is in `batchlas::device::detail` and is not API.
/// @ingroup api_device_lowlevel
// One-sided (Hestenes) Jacobi. One partition of P lanes owns one problem; lane l holds rows l,
// l + P, .. of the C x C tiles A and V for the whole solve. sigma is a column norm of the rotated
// A, never sqrt(lambda) of B^T B, which is what keeps relative accuracy (Demmel-Veselic; LAWN 169/170).
// evidence: docs/design/gesvd.md#gesvd-design-why-one-sided-jacobi
// evidence: docs/design/gesvd.md#gesvdj_cta-the-lane-equals-row-mapping-decision

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <batchlas/device/arith.hh>
#include <batchlas/device/core.hh>
#include <batchlas/device/detail/kernel_attrs.hh>
#include <batchlas/device/lapack/jacobi.hh>
#include <batchlas/device/lapack_aux.hh>
#include <batchlas/device/level1.hh>
#include <batchlas/device/operand.hh>
#include <batchlas/device/scalar.hh>
#include <batchlas/device/sg_partition.hh>

namespace batchlas::device::detail {

// The sizes of a tile of capacity C: rotations per round, and the packed pair table of all rounds.
// LD = C + 1 is odd, so the V^H writeback is free of bank conflicts.
// evidence: docs/design/gesvd.md#gesvdj_cta-local-memory-budget-formula
template <int C> struct gesvdj_sizes {
    static_assert(C >= 4 && C <= 64, "int16 pair packing p|(q<<8) overflows above C=127; 64 is the tested cap");
    static constexpr int ld = C + 1;
    static constexpr int rot_slots = C / 2;
    static constexpr int pair_slots = (C - 1) * rot_slots;
};

// Entries first, first + step, .. of the round-robin pair table for CC columns. Row stride is
// rot_slots, not the CC / 2 pairs of a round; unused slots hold a sentinel failing `< CC`.
template <int C, class PR> BATCHLAS_DEVICE_INLINE void gesvdj_pairs_run(const PR& pairs, int CC, int first, int step) {
    constexpr int kRotSlots = gesvdj_sizes<C>::rot_slots;
    const int mp = CC + (CC & 1);
    for (int idx = first; idx < (mp - 1) * kRotSlots; idx += step) {
        const int t = idx / kRotSlots;
        const int k = idx - t * kRotSlots;
        pairs(idx) = pack_pair(k < mp / 2 ? round_robin_pair(mp, t, k) : PivotPair{C, C});
    }
}

// The SVD of the RR x CC matrix A_in (RR >= CC; A_in^H when `transposed`) on the partition ex.
// A, V: C x C local tiles (V: None without ComputeV); nrm, inv: C; coefs, phases: rot_slots
// (phases: None for a real Scalar); pairs: gesvdj_pairs_run's table. S receives CC values,
// descending. The left factor (LC columns, RR or CC) lands in U, or in Vh when `transposed`.
// live == false (a dead chunk or a masked item) solves a zero tile and stores nothing.
// max_sweeps, tol_mult, zero_mult: GesvdjParams' fields, 30, 1 and 1 by default.
// on_solved(sweeps, converged) runs on every lane between the solve and the stores.
template <class Scalar, int C, bool ComputeV, int P, bool M, class TA, class TV, class RV, class IV, class CS, class PH, class PR,
          class MA, class SV, class MU, class MV, class F>
BATCHLAS_DEVICE_INLINE void gesvdj_run(const SgpPartition<P, M>& ex, const TA& A, const TV& V, const RV& nrm, const IV& inv, const CS& coefs,
                                       const PH& phases, const PR& pairs, const MA& A_in, const SV& S, const MU& U, const MV& Vh, int32_t RR,
                                       int32_t CC, int32_t LC, bool want_left, bool want_right, bool transposed, bool live,
                                       int32_t max_sweeps, real_t<Scalar> tol_mult, real_t<Scalar> zero_mult,
                                       F&& on_solved) {
    using Real = real_t<Scalar>;
    static_assert(C % P == 0, "tile capacity must be a whole number of partition widths");
    constexpr int kP = P;
    constexpr int kC = C;
    constexpr int kRPL = C / P;  // rows per lane
    static_assert(kRPL == 1 || P == 32, "multi-row lanes are only defined on a full 32-wide partition");
    constexpr int kRotSlots = gesvdj_sizes<C>::rot_slots;
    constexpr int K = kRotSlots < P / 2 ? kRotSlots : P / 2;
    constexpr int kChunks = kRotSlots / K;
    static_assert(kChunks * K == kRotSlots, "round must split evenly into Gram chunks");
    constexpr bool kPhase = Arith<Scalar>::is_complex;
    using Rows = Frag<Scalar, kRPL>;
    const int32_t lane = ex.lid();
    // Padded to even for the round-robin; pairs touching >= CC are skipped.
    const int32_t mp = CC + (CC & 1);
    const int32_t pairs_per_round = mp / 2;
    const int32_t rounds = mp - 1;
    // Relative (LAWN 169 Remark 2.2): an absolute test forfeits the relative accuracy.
    const auto thr = JacobiThreshold<Real>::relative(tol_mult, CC);

    // ---- Load: a lane is a row. The zero pad keeps a padded pair below any threshold. ----
    for (int32_t rr = 0; rr < kRPL; ++rr) {
        const int32_t row = lane + rr * kP;
        for (int32_t c = 0; c < kC; ++c) {
            Scalar v = Scalar(0);
            if (live && row < RR && c < CC) {
                // A^H, not A^T.
                // evidence: docs/design/gesvd.md#gesvdj_cta-rank-deficiency-thin-and-m--n
                v = transposed ? conj(A_in(c, row)) : A_in(row, c);
            }
            A(row, c) = v;
            if constexpr (ComputeV) V(row, c) = (row == c && row < CC) ? Scalar(1) : Scalar(0);
        }
    }
    group_barrier(ex.part);

    // ---- Exact column norms, P columns per pass. ----
    auto exact_norms = [&]() {
        for (int32_t h = 0; h < kRPL; ++h) {
            nrm(h * kP + lane) = col_sumsq(ex, A.sub(0, h * kP, Ext<kC>{}, Ext<kP>{}));
        }
    };

    exact_norms();
    group_barrier(ex.part);

    // ---- One power-of-two rescale; only columns < P feed nmax / nmin. Zero input: beta = 1.
    // evidence: docs/design/gesvd.md#gesvdj_cta-global-power-of-two-scaling
    const Real my_n2 = (lane < CC) ? nrm(lane) : Real(0);
    const Real nmax = allreduce(ex, my_n2, reduce_op::FMax{});
    const Real nmin = allreduce(ex, (lane < CC && my_n2 > Real(0)) ? my_n2 : std::numeric_limits<Real>::max(),
                                     reduce_op::FMin{});
    Real beta = Real(1);
    if (nmax > Real(0) && nmin <= nmax) {
        const Real e = sycl::round(Real(0.25) * (sycl::log2(nmax) + sycl::log2(nmin)));
        beta = sycl::exp2(-e);
    }
    const Real inv_beta = Real(1) / beta;

    // No de Rijk pre-ordering, even behind a flag: an untaken branch cost 13%.
    // evidence: docs/perf/gesvd.md#gesvdj_cta-tier-2-preconditioning-tested-and-rejected
    if (beta != Real(1)) {
        for (int32_t rr = 0; rr < kRPL; ++rr) {
            const int32_t row = lane + rr * kP;
            for (int32_t c = 0; c < kC; ++c) A(row, c) = A(row, c) * Scalar(beta);
        }
        group_barrier(ex.part);
        exact_norms();
        group_barrier(ex.part);
    }

    // ---- Sweeps, until TWO in a row rotate nothing: one can be a drifted threshold.
    // evidence: docs/design/gesvd.md#gesvdj_cta-sweep-convergence-and-extraction-rules
    int32_t zero_sweeps = 0;
    int32_t sweeps_used = 0;
    for (int32_t sweep = 0; sweep < max_sweeps; ++sweep) {
        sweeps_used = sweep + 1;
        if (sweep > 0) {
            exact_norms();
            group_barrier(ex.part);
        }

        int32_t rot_count = 0;

        for (int32_t t = 0; t < rounds; ++t) {
            // A round is a perfect matching, so its chunks of K pairs touch disjoint columns.
            for (int32_t ch = 0; ch < kChunks; ++ch) {
            // Real Scalar never names `phases`, so the host kernel does not capture it.
            const auto rd = [&]() BATCHLAS_DEVICE_BODY {
                if constexpr (kPhase) return phases.tail(ch * K);
                else return None{};
            }();
            const auto rnd = rot_round<Scalar>(coefs.tail(ch * K),
                                                               rd,
                                              pairs.tail(t * kRotSlots + ch * K));

            // Gram entries A_p^H A_q on this lane's rows. Plain arrays, one fused loop and only
            // compile-time indices into pk, qk, ap, aq and g, or they spill.
            int32_t pk[K];
            int32_t qk[K];
            Scalar ap[K][kRPL];
            Scalar aq[K][kRPL];
            Frag<Scalar, K> g;
BATCHLAS_UNROLL_FULL
            for (int32_t k = 0; k < K; ++k) {
                const PivotPair pqk = rnd.pair(k);
                pk[k] = pqk.p;
                qk[k] = pqk.q;
                const bool ok = (pk[k] < CC) && (qk[k] < CC);
                const Scalar acc = load_dotc_owned<static_cast<int>(kRPL)>(ex,
                                                                                   A.col(ok ? pk[k] : 0),
                                                                         A.col(ok ? qk[k] : 0), ap[k], aq[k]);
                g[k] = ok ? acc : Scalar(0);
            }

            // Lane l ends with a_{p q} of pair l >> 1.
            // evidence: docs/design/gesvd.md#gesvdj_cta-the-reduce-scatter-g3-trap
            const Scalar apq = reduce_scatter<K>(ex, g);

            const int32_t k_of_lane = lane >> 1;
            const int32_t slot = ch * K + k_of_lane;
            // Re-read from local memory: a run-time index into pk[] would spill it.
            const PivotPair kpq = rnd.pair(k_of_lane);

            bool active = (slot < pairs_per_round) && (kpq.p < CC) && (kpq.q < CC);
            Real app = Real(0);
            Real aqq = Real(0);
            JacobiRotation<Scalar> jr = identity_rotation<Scalar>();
            if (active) {
                app = nrm(kpq.p);
                aqq = nrm(kpq.q);
                // An identity rotation must not count, or every problem burns all max_sweeps.
                jr = sym_schur2<Scalar>(app, aqq, apq, thr);
            }
            active = jr.active;

            // The recurrence of ?GESVJ's SVA; clamped, since a negative side NaNs the rank sort.
            if (active && (lane % 2 == 0)) {
                const auto n2 = rotated_norms2(jr, app, aqq);
                nrm(kpq.p) = n2.p;
                nrm(kpq.q) = n2.q;
            }
            if (lane % 2 == 0 && slot < kRotSlots) rnd.store(k_of_lane, jr);
            group_barrier(ex.part);

            // Every lane must take part in the count.
            const int32_t round_active = allreduce(ex, (active && (lane % 2 == 0)) ? 1 : 0);
            rot_count += round_active;
            if (round_active == 0) continue;

            // ---- A <- A U, V <- V U. ----
BATCHLAS_UNROLL_FULL
            for (int32_t k = 0; k < K; ++k) {
                const sycl::vec<Real, 2> cs = rnd.coef(k);
                if (cs[1] == Real(0)) continue;
                const Rot2<Scalar> u = rnd.template rot<false>(k, cs[0], cs[1]);
                for_each_owned_frag<kC>(ex, [&](int rr, int row) {
                    const Pair2<Scalar> r = rot_right(u, ap[k][rr],
                                                                                      aq[k][rr]);
                    A(row, pk[k]) = r.x;
                    A(row, qk[k]) = r.y;
                    if constexpr (ComputeV) rot_right_inplace(u, V(row, pk[k]), V(row, qk[k]));
                });
            }
            group_barrier(ex.part);
            }
        }

        if (rot_count == 0) {
            if (++zero_sweeps >= 2) break;
        } else {
            zero_sweeps = 0;
        }
    }

    // ---- sigma comes from A, never from the incremental norms (the normal-equations defect). ----
    exact_norms();
    group_barrier(ex.part);

    // Converged means `zero_sweeps >= 2`, not `sweeps_used < max_sweeps`; partition-uniform.
    on_solved(sweeps_used, zero_sweeps >= 2);

    // Rank sort, descending, ties on index; a lane is a column here. The identity seed makes a
    // rank collision a wrong permutation, not a garbage index. Plain loops: see the writeback.
    for (int32_t cc = 0; cc < kRPL; ++cc) {
        const int32_t col = lane + cc * kP;
        inv(col) = static_cast<int16_t>(col);
    }
    group_barrier(ex.part);

    for (int32_t cc = 0; cc < kRPL; ++cc) {
        const int32_t col = lane + cc * kP;
        const Real sigma_col = (col < CC) ? (inv_beta * sycl::sqrt(nrm(col))) : Real(0);
        if (col < CC) {
            int32_t rank = 0;
            for (int32_t j = 0; j < CC; ++j) {
                const Real sj = inv_beta * sycl::sqrt(nrm(j));
                const bool before = (sj > sigma_col) || (sj == sigma_col && j < col);
                if (before) ++rank;
            }
            inv(rank) = static_cast<int16_t>(col);
        }
        // Left columns CC..RR-1 park on the zero pad columns.
        if (col >= CC && col < RR) {
            inv(col) = static_cast<int16_t>(col);
        }
    }
    group_barrier(ex.part);

    const Real sigma_max = (CC > 0) ? (inv_beta * sycl::sqrt(nrm(int32_t(inv(0))))) : Real(0);
    // Relative to sigma_max only, for a uniformly small input.
    const Real tol_zero = zero_mult * std::numeric_limits<Real>::epsilon() * sigma_max;

    for (int32_t cc = 0; cc < kRPL; ++cc) {
        const int32_t col = lane + cc * kP;
        if (live && col < CC) {
            const int32_t src = int32_t(inv(col));
            S(col) = inv_beta * sycl::sqrt(nrm(src));
        }
    }

    // ---- Left factor: U_c = A_c / sigma_c ----
    if (want_left) {
        for (int32_t cc = 0; cc < kRPL; ++cc) {
            const int32_t col = lane + cc * kP;
            if (col >= CC) continue;
            const Real n2_c = nrm(col);
            const Real s_c = inv_beta * sycl::sqrt(n2_c);
            if (s_c > tol_zero && n2_c > Real(0)) {
                const Real inv_s = Real(1) / sycl::sqrt(n2_c);
                for (int32_t r = 0; r < kC; ++r) A(r, col) = A(r, col) * Scalar(inv_s);
            }
        }
        group_barrier(ex.part);

        // Completion of columns CC..RR-1 and of any sigma <= tol_zero.
        int32_t deficient_here = 0;
        for (int32_t cc = 0; cc < kRPL; ++cc) {
            const int32_t col = lane + cc * kP;
            if (col < CC && inv_beta * sycl::sqrt(nrm(col)) <= tol_zero) {
                ++deficient_here;
            }
        }
        const int32_t any_def = allreduce(ex, deficient_here);

        if (any_def > 0 || LC > CC) {
            // The trial cursor is never reset, and 1/(2 RR) is always reachable: it terminates.
            // evidence: docs/design/gesvd.md#gesvdj_cta-rank-deficiency-thin-and-m--n
            const Real accept_tol = Real(1) / (Real(2) * static_cast<Real>(RR));
            int32_t jcur = 0;

            for (int32_t dst = 0; dst < LC; ++dst) {
                const int32_t cdst = int32_t(inv(dst));
                bool needs = (dst >= CC);
                if (!needs) {
                    needs = (inv_beta * sycl::sqrt(nrm(cdst))) <= tol_zero;
                }
                if (!needs) continue;

                bool filled = false;
                while (jcur < RR && !filled) {
                    const int32_t j = jcur++;
                    Rows v;
                    set_unit_owned(ex, j, v);
                    // Two CGS passes: one loses orthogonality in exactly this case.
                    for (int32_t pass = 0; pass < 2; ++pass) {
                        for (int32_t d2 = 0; d2 < dst; ++d2) {
                            Rows qv;
                            load_owned_masked(ex, A.col(int32_t(inv(d2))), RR, qv);
                            const Scalar dot = allreduce(ex, dotc_owned(qv, v));
                            sub_mul(v, qv, dot);
                        }
                    }
                    const Real nrm2 = allreduce(ex, sumsq_owned(ex, v, RR));
                    if (nrm2 > accept_tol) {
                        const Real inv_nr = inv_sqrt(nrm2);
                        for_each_owned_frag<kC>(ex, [&](int rr, int row) {
                            A(row, cdst) = v[rr] * Scalar(inv_nr);
                        });
                        filled = true;
                    }
                }
                group_barrier(ex.part);
            }
        }
        group_barrier(ex.part);

        // Writeback. Plain loops: copy / map over row sub-views changed the unrolling.
        if (!transposed) {
            // dst is the output column.
            for (int32_t rr = 0; rr < kRPL; ++rr) {
                const int32_t row = lane + rr * kP;
                if (!live || row >= RR) continue;
                for (int32_t dst = 0; dst < LC; ++dst) U(row, dst) = A(row, int32_t(inv(dst)));
            }
        } else {
            // The lane is the output row, so Thin bounds `dst`, never `r`.
            for (int32_t cc = 0; cc < kRPL; ++cc) {
                const int32_t dst = lane + cc * kP;
                if (!live || dst >= LC) continue;
                const int32_t c = int32_t(inv(dst));
                for (int32_t r = 0; r < RR; ++r) Vh(dst, r) = conj(A(r, c));
            }
        }
    }

    // ---- Right factor: the accumulated rotation matrix ----
    if constexpr (ComputeV) {
        if (!want_right) return;
        if (!transposed) {
            for (int32_t cc = 0; cc < kRPL; ++cc) {
                const int32_t dst = lane + cc * kP;
                if (!live || dst >= CC) continue;
                const int32_t c = int32_t(inv(dst));
                for (int32_t r = 0; r < CC; ++r) Vh(dst, r) = conj(V(r, c));
            }
        } else {
            // The lane is the output row.
            for (int32_t rr = 0; rr < kRPL; ++rr) {
                const int32_t row = lane + rr * kP;
                if (!live || row >= CC) continue;
                for (int32_t dst = 0; dst < CC; ++dst) U(row, dst) = V(row, int32_t(inv(dst)));
            }
        }
    }
}

}  // namespace batchlas::device::detail
