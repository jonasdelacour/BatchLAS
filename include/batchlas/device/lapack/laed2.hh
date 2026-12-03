// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @brief `laed2` (xLAED2): the deflation step of a divide-and-conquer merge, as `stedc` and the
/// host merges run it. Not covered by the compatibility promise: its signature follows those
/// callers (callable operands, an int64 n).
/// @ingroup api_device_lowlevel
// xLAED2: the deflation of a divide-and-conquer merge diag(D) + rho z z^T (D sorted):
//   laed2                    a Givens rotation merges a pole into the last kept one when
//                            |gap c s| is below the tolerance (xLAED2's test: z(pj) -> 0, the
//                            two columns rotated, both poles to their Rayleigh quotients), then
//                            every |rho z_k| below it deflates; returns the gather order, kept first
//   detail::laed2_merge_vector  z = [last row of Q1, sign(rho) first row of Q2] / sqrt(2)
//                            (xLAED1's z of the rank-one tear)
//   detail::fold       a work-group reduction over a contiguous operand (joint_reduce)
// The host merge's StedcComputeV / StedcDeflation kernels and device::stedc run these bodies.
// Every operand an op writes is a callable (i) -> T&: the host passes its batched views'
// element expressions, device::stedc its workspace vectors.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <batchlas/device.hh>
#include <batchlas/device/lapack/laed4.hh>
#include <batchlas/util/group-collectives.hh>

namespace batchlas::device {

namespace detail {
// portable::joint_reduce over a contiguous x (core allreduce folds in another order); empty: T{}.
template <class Ex, class X, class Op> BATCHLAS_DEVICE_INLINE auto fold(const Ex& ex, const X& x, Op op) {
    static_assert(detail::is_group_v<Ex>, "laed2_detail::fold: a work-group executor");
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(x.inc)>, Unit>, "laed2_detail::fold: x must be contiguous");
    const auto first = x.p + x.off;
    return batchlas::portable::joint_reduce(ex.it.get_group(), first, first + x.size(), op);
}

/// z(0..m) = row1 / sqrt(2), z(m..) = sign * row2 / sqrt(2): the rank-one term of the tear is
/// |rho| u u^T with u = e_{m-1} + sign(rho) e_m (the diagonal corrections are -|rho|), so the
/// Q2 half carries sign(rho); without it the merged vectors mix Q1 and Q2 with inconsistent
/// signs. COLLECTIVE over ex; no trailing barrier.
template <class Ex, class Z, class R1, class R2, class Real>
BATCHLAS_DEVICE_HELPER void laed2_merge_vector(const Ex& ex, const Z& z, int m, const R1& row1, const R2& row2, Real sign) {
    map(ex, z.head(m), [](Real q) { return q / std::sqrt(Real(2)); }, row1);
    map(ex, z.tail(m), [=](Real q) { return sign * q / std::sqrt(Real(2)); }, row2);
}
}  // namespace detail

/// @brief xLAED2: the deflation of the n-pole merge \f$\mathrm{diag}(D) + \rho z z^T\f$, D sorted,
/// on a work-group.
///
/// Each pole with \f$|\rho z_k| / \|z\|\f$ above the tolerance meets the last such pole before
/// it: when \f$|t c s|\f$ (t the gap, c and s the %Givens rotation that zeroes the earlier weight)
/// is within the tolerance, the rotation merges them, the two eigenvector columns are rotated and
/// both poles take their Rayleigh quotients (xLAED2). Then every pole with \f$|\rho z_k| /
/// \|z\|\f$ within it deflates. The tolerance is LAPACK's absolute \f$8 \epsilon
/// \max(\|D\|_\infty, \|z\|_\infty / \|z\|_2)\f$, one for both tests. COLLECTIVE over `ex`, with no trailing barrier:
/// the caller syncs before it reads the outputs. Every operand it writes is a callable
/// `(i) -> T&`.
/// @param[in]     ex            the work-group executor
/// @param[in]     n             the number of poles
/// @param[in,out] d             the sorted poles, an operand; a merged pair is updated
/// @param[in,out] z             the weights, rotated in place
/// @param[in,out] Qb            the merge's eigenvector columns, addressed through perm_map
/// @param         absx          scratch operand of n elements
/// @param[in]     d_at          the sorted poles, as a callable on d's storage
/// @param[in]     rho_at        `rho_at()` returns the tear's rho
/// @param[out]    keep          keep(k) = 1 for a kept pole
/// @param[in]     keep_ptr      `keep_ptr()` returns keep's first element (contiguous)
/// @param[out]    permutation   permutation(i), the gather order: kept poles ascending, then the
///                              deflated ones in reverse
/// @param[in]     perm_map      logical to physical column of Qb
/// @param         perm_local    scratch of n elements
/// @param         scan_inc      scratch of n elements, the inclusive scan
/// @param[in]     scan_inc_ptr  `scan_inc_ptr()` returns scan_inc's first element (contiguous)
/// @param         scan_exc      scratch of n elements, the exclusive scan
/// @param[in]     scan_exc_ptr  `scan_exc_ptr()` returns scan_exc's first element (contiguous)
/// @param[in]     set_reduced   `set_reduced(count)` runs on the leader with the kept count
/// @ingroup api_device_lowlevel
// A relative tolerance under-deflates clustered small eigenvalues.
// evidence: docs/perf/stedc.md#stedc-the-absolute-deflation-tolerance
template <class Ex, class D, class Z, class Q, class AbsX, class DAt, class RhoAt, class KeepAt, class KeepPtr, class PermAt, class MapAt,
          class PermLocal, class ScanInc, class ScanIncPtr, class ScanExc, class ScanExcPtr, class SetReduced>
BATCHLAS_DEVICE_INLINE void laed2(const Ex& ex, std::int64_t n, const D& d, const Z& z, const Q& Qb, const AbsX& absx, const DAt& d_at,
                               const RhoAt& rho_at, const KeepAt& keep, const KeepPtr& keep_ptr, const PermAt& permutation,
                               const MapAt& perm_map, const PermLocal& perm_local, const ScanInc& scan_inc, const ScanIncPtr& scan_inc_ptr,
                               const ScanExc& scan_exc, const ScanExcPtr& scan_exc_ptr, const SetReduced& set_reduced) {
    using T = elem_t<D>;
    const int nn = static_cast<int>(n);
    const auto abs_of = [](T x) { return std::abs(x); };

    for_each_owned(ex, nn, [&](int k) {
        keep(k) = 0;
        scan_exc[k] = 0;
        permutation(k) = -1;
        perm_local[k] = perm_map(k);
    });

    sync<Scope::Group>(ex, Mem::Global);

    // xLAED2's one tolerance, 8 eps max(|D|, |z| / ||z||); absx holds |z_k| / ||z|| (rotations
    // keep ||z||).
    map(ex, absx, abs_of, d);
    const T eig_max = detail::fold(ex, absx, sycl::maximum<T>());
    const T v_norm = nrm2<alg::Blue>(ex, z);
    map(ex, absx, [=](T x) { return std::abs(x / v_norm); }, z);
    const T v_max = detail::fold(ex, absx, sycl::maximum<T>());
    const T tol = T(8.0) * std::numeric_limits<T>::epsilon() * std::max(eig_max, v_max);
    const T rho_abs = std::abs(rho_at());
    sync<Scope::Group>(ex, Mem::Global);

    // xLAED2's pair test against the last pole kept so far (pj): rotate when |t c s| <= tol, t the
    // gap. The rotated-out pole deflates with the Rayleigh quotient of its new column, and pj
    // takes the other. A gap test alone keeps a pole a few ulps from a neighbour of far larger
    // weight, and its root stalls in laed4.
    // evidence: docs/perf/stedc.md#stedc-the-pair-deflation-test
    int pj = -1;
    for (int nj = 0; nj < nn; ++nj) {
        if (rho_abs * absx(nj) <= tol) continue;  // deflates on |z| below
        if (pj >= 0) {
            const auto [c, s, r] = lartg(z(nj), z(pj));
            const T dp = d_at(pj), dn = d_at(nj);
            if (std::abs((dn - dp) * c * s) <= tol) {
                sync<Scope::Group>(ex, Mem::Global);
                if (ex.leader()) {
                    z(pj) = T(0.0);
                    z(nj) = r;
                    d(pj) = dp * c * c + dn * s * s;
                    d(nj) = dp * s * s + dn * c * c;
                }
                const std::int32_t p0 = perm_local[pj], p1 = perm_local[nj];
                if (p0 >= 0 && p0 < n && p1 >= 0 && p1 < n) rot(ex, Givens<T>{c, s}, Qb.col(p1), Qb.col(p0));
                // The leader's z and d must be visible before the next pair reads them.
                sync<Scope::Group>(ex, Mem::Global);
            }
        }
        pj = nj;
    }

    map(ex, absx, [=](T x) { return std::abs(x / v_norm); }, z);
    sync<Scope::Group>(ex, Mem::Global);

    for_each_owned(ex, nn, [&](int k) {
        if (rho_abs * absx(k) > tol) {
            keep(k) = 1;
        } else {
            scan_exc[k] = 1;
        }
    });

    sync<Scope::Group>(ex, Mem::Global);

    // Exclusive scans give each kept / deflated pole its slot.
    batchlas::portable::joint_exclusive_scan(ex.it.get_group(), keep_ptr(), keep_ptr() + n, scan_inc_ptr(), 0, sycl::plus<std::int32_t>());
    batchlas::portable::joint_exclusive_scan(ex.it.get_group(), scan_exc_ptr(), scan_exc_ptr() + n, scan_exc_ptr(), 0,
                                             sycl::plus<std::int32_t>());

    for_each_owned(ex, nn, [&](int k) {
        if (keep(k) == 1) {
            permutation(scan_inc[k]) = k;
        } else {
            permutation(n - 1 - scan_exc[k]) = k;
        }
    });

    if (ex.leader()) {
        set_reduced(scan_inc[n - 1] + keep(n - 1));
    }
}

}  // namespace batchlas::device
