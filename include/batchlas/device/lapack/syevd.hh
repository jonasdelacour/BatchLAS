// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @brief `syevd` (xSYEVD / xHEEVD) inside a kernel: the eigenvalues, ascending, and optionally
/// the eigenvectors of one symmetric or Hermitian matrix per work-group, through
/// divide and conquer.
///
/// syev's `tier::Blocked<NB>` body (sytrd, the tridiagonal solve, ormqr) with `stedc` in place
/// of `steqr`, with or without vectors. Without vectors it departs from LAPACK (xSYEVD with
/// jobz = N calls xSTERF): `stedc<NoEigenVectors>` forms the vectors in its workspace, which
/// costs n^2 reals and is faster than the serial QL sweep. A complex matrix's real tridiagonal is
/// solved into a real Z, then lifted by the phase similarity.
/// @ingroup api_device_lapack_eig
// The syevd design (2026-12): docs/algorithms/syevd.md. The steps are detail::StedcStep and
// detail::StedcValuesStep; the driver and its workspace plan are syev's (syev.hh,
// detail::syev_blocked_run).

#include <cstdint>
#include <type_traits>

#include <batchlas/blas/enums.hh>
#include <batchlas/device.hh>
#include <batchlas/device/launch.hh>
#include <batchlas/device/lapack/stedc.hh>
#include <batchlas/device/lapack/syev.hh>

namespace batchlas::device {

/// @brief Run-time options of `syevd`.
/// @tparam Real  the matrix's real type
/// @ingroup api_device_lapack_eig
template <class Real> struct SyevdOptions {
    /// The secular iteration cap per root (`stedc`'s); a root that reaches it makes `info` 1.
    std::int32_t max_sec_iter = 50;
};

namespace detail {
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
        static_assert(WG == wg_size, "syevd: the divide-and-conquer step runs on stedc's WorkGroup<256> (width-generic tiers are open)");
        const int n = d.size();
        return dc_run<part_size, false>(ex, d, e, d, l3::global_of(z), ptrs(ws, dc_layout<R>(n, false)), max_sec_iter);
    }
};
// The values-only step, its Z in the step's workspace (stedc<NoEigenVectors>'s). It
// writes the eigenvalues over d as StedcStep does and leaves z untouched.
template <class R> struct StedcValuesStep {
    static constexpr bool real_z = false;
    std::int32_t max_sec_iter;
    static constexpr WorkspaceSize buffer_size(int n) {
        return device::buffer_size<routine::stedc<JobType::NoEigenVectors>, tier::Blocked<1>, R>(n);
    }
    template <int WG, class D, class E, class Z>
    BATCHLAS_DEVICE_INLINE int run(const WorkGroup<WG>& ex, const D& d, const E& e, const Z&, const Workspace& ws) const {
        static_assert(WG == wg_size, "syevd: the divide-and-conquer step runs on stedc's WorkGroup<256> (width-generic tiers are open)");
        const int n = d.size();
        const auto L = dc_layout<R>(n, true);
        return dc_run<part_size, false>(ex, d, e, d, l3::Global<R>{carve_global(ws, L.z), n, n, n}, ptrs(ws, L), max_sec_iter);
    }
};
template <bool V, class R> using syevd_step = std::conditional_t<V, StedcStep<R>, StedcValuesStep<R>>;
}  // namespace detail

namespace routine {
/// @brief The routine tag of `syevd` (xSYEVD / xHEEVD) for `with_tier`, `launch` and `buffer_size`.
/// @tparam J   `JobType::EigenVectors` or `JobType::NoEigenVectors` (LAPACK's jobz)
/// @tparam UL  the triangle of A that is read
/// @ingroup api_device_lapack_eig
template <JobType J, Uplo UL> struct syevd {
    /// The name `with_tier` puts in its error message.
    static constexpr const char* name = "syevd";
};
}  // namespace routine

/// @brief The `tier::Blocked<NB>` tier of `syevd`: any n >= 1, one matrix per `WorkGroup<256>`
/// (`wg_size` 256, `sg_size` 32), global and local workspace.
///
/// With vectors the global workspace is about 3 n^2 elements (syev's is about 1.2 n^2): Z, and
/// `stedc`'s two n x n blocks in the slice the stages share. Without vectors it is about 3 n^2
/// reals: `stedc`'s two blocks and its own Z, in that slice.
/// @ingroup api_device_lapack_eig
template <JobType J, Uplo UL, int NB, class Alg, class Scalar> struct tier_info<routine::syevd<J, UL>, tier::Blocked<NB, Alg>, Scalar> {
    static constexpr int wg_size = detail::blocked_cfg<Scalar>::threads;  // 256: sytrd's, stedc's and ormqr's
    static_assert(wg_size == detail::wg_size, "syevd: syev's Blocked width is stedc's");
    static constexpr int sg_size = 32;
    using executor = WorkGroup<wg_size, sg_size>;
    static constexpr int per_group = 1;
    static constexpr bool admits(int n) { return n >= 1; }
    static constexpr WorkspaceSize buffer_size(int n) {
        constexpr bool V = J == JobType::EigenVectors;
        return detail::syev_blocked_plan<V, NB, detail::syevd_alg<Scalar>, Scalar, detail::syevd_step<V, real_t<Scalar>>>(n).plan.size();
    }
};
/// @brief The tiers `with_tier` tries for `syevd`: `tier::Blocked<32>`.
/// @ingroup api_device_lapack_eig
template <JobType J, Uplo UL, class Scalar> struct tiers<routine::syevd<J, UL>, Scalar> {
    using type = tier::list<tier::Blocked<32>>;
};

/// @brief xSYEVD / xHEEVD on one n x n symmetric or Hermitian matrix A inside a kernel: the
/// eigenvalues in W, ascending, and with `JobType::EigenVectors` the eigenvectors over A.
///
/// Only the UL triangle of A is read, and the imaginary part of its diagonal is ignored. A is
/// overwritten; with `JobType::EigenVectors` column j of A leaves as the unit eigenvector of W(j).
/// Eigenvalues sort with NaN last and ties by index. One matrix per `WorkGroup<256>`, COLLECTIVE
/// over the work-group, which runs at sub-group size 32 (`BATCHLAS_REQD_SG_SIZE(L::sg_size)`).
/// `ws.global` is this matrix's slice.
/// @tparam J     `JobType::EigenVectors` or `JobType::NoEigenVectors`; both divide and conquer
/// @tparam UL    the triangle of A that is read
/// @tparam Tier  `tier::Blocked<NB>`, from `with_tier`
/// @param[in]     ex    `launch<R, Tier, T>::exec(it)`, a `WorkGroup<256>`
/// @param[in,out] A     the n x n matrix (a `Mat`); the eigenvectors on return, as above
/// @param[out]    W     n reals, the eigenvalues ascending (a vector operand or a `Real*`)
/// @param         ws    this matrix's slices of `buffer_size<routine::syevd<J, UL>, Tier, T>(n)`
/// @param[in]     opts  the secular iteration cap
/// @param[in]     live  false for a dead slot: A and W are neither read nor written
/// @retval 0   success, and always when `live` is false
/// @retval 1   not converged: a secular root or a leaf ran out
/// @retval -2  A is not square, or n < 1
/// @return     The value is uniform over the executor.
/// @ingroup api_device_lapack_eig
template <JobType J, Uplo UL, class Tier, class Ex, class MA, class WV, class Re = real_t<std::remove_cv_t<typename MA::value_type>>>
BATCHLAS_DEVICE_INLINE int syevd(const Ex& ex, const MA& A, const WV& W, const Workspace& ws, const SyevdOptions<Re>& opts = SyevdOptions<Re>{},
                                 bool live = true) {
    using T = std::remove_cv_t<typename MA::value_type>;
    using R = routine::syevd<J, UL>;
    using Tr = resolve_tier_t<R, T, Tier>;
    static_assert(HasTier<R, Tr, T>, "syevd: the routine has no such tier (tier::Blocked<NB>)");
    static_assert(std::is_same_v<Re, real_t<T>>, "syevd: options of the matrix's real type");
    constexpr bool kVecs = J == JobType::EigenVectors;
    constexpr int WG = tier_info<R, Tr, T>::wg_size;
    static_assert(std::is_same_v<Ex, WorkGroup<WG>>, "syevd: tier::Blocked<NB> runs on device::WorkGroup<256> (one matrix per work-group)");
    if (!live) return 0;
    const auto a = l3::global_of(A);
    if (a.m < 1 || a.n != a.m) return -2;
    if constexpr (kVecs) return detail::syev_blocked_run<true, UL, Tr::nb, detail::syevd_alg<T>>(ex, a, W, ws, detail::StedcStep<Re>{opts.max_sec_iter});
    else return detail::syev_blocked_run<false, UL, Tr::nb, detail::syevd_alg<T>>(ex, a, W, ws, detail::StedcValuesStep<Re>{opts.max_sec_iter});
}

}  // namespace batchlas::device
