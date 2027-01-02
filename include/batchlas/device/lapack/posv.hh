// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @ingroup api_device_lapack_chol
/// @brief ?POSV in a kernel: the Cholesky factorization of one Hermitian positive definite matrix,
/// then the solve with it, in one call on one workspace.
///
/// The routine is posv(); its routine tag is routine::posv. The tiers are `tier::Reg<8>`,
/// `tier::Reg<16>`, `tier::Reg<32>` (not for `std::complex<double>`) and `tier::Blocked<32>`
/// (`tier::Blocked<16>` for `std::complex<double>`): potrf()'s tier, then potrs()'s.

#include <type_traits>

#include <batchlas/blas/enums.hh>
#include <batchlas/device/lapack/potrf.hh>
#include <batchlas/device/lapack/potrs.hh>
#include <batchlas/device/tier.hh>
#include <batchlas/device/workspace.hh>

namespace batchlas::device {

namespace detail {
template <Uplo UL, int NB, class Alg, int WG, int SG, class MA, class MB>
BATCHLAS_DEVICE_INLINE int posv_blocked_op(const WorkGroup<WG, SG>& ex, const MA& a, const MB& b, const Workspace& ws) {
    static_assert(std::is_same_v<Alg, alg::Default>, "posv: tier::Blocked has one algorithm");
    static_assert(std::is_same_v<typename MA::value_type, typename MB::value_type>, "posv: A and B hold the same scalar type");
    const int n = a.rows();
    if (n < 0 || a.cols() != n) return -2;
    if (b.rows() != n || b.cols() < 0) return -3;
    if (n == 0) return 0;
    if (!detail::blocked_ws_ok(ws, false)) return -4;  // potrf would report it as its -3
    const int info = detail::potrf_blocked_op<UL, NB, Alg>(ex, a, ws);
    if (info != 0 || b.cols() == 0) return info;
    detail::potrs_blocked_solve<UL, NB>(ex, a, b, ws);
    return 0;
}

// potrf, then the solve from the stored factor. The barriers keep a dead slot, which runs the last
// matrix again when the caller passes no `live`, from reading what the live one already wrote.
template <Uplo UL, int N, class Ex, class MA, class MB>
BATCHLAS_DEVICE_INLINE int posv_reg_op(const Ex& ex, const MA& a_in, const MB& b, bool live) {
    using T = typename MA::value_type;
    using D = dev_scalar_t<T>;
    static_assert(std::is_same_v<T, typename MB::value_type>, "posv: A and B hold the same scalar type");
    static_assert(Ex::size == N, "posv: tier::Reg<N> runs on a Partition<N> (one lane per row)");
    static_assert(N <= reg_max_n<T>, "posv: tier::Reg<32> does not hold a complex<double> row");
    constexpr bool real_diag = Arith<D>::is_complex;
    const int n = a_in.rows(), lane = ex.lid();
    if (n < 0 || n > N || a_in.cols() != n) return -2;
    if (b.rows() != n || b.cols() < 0) return -3;
    if (n == 0) return 0;
    const bool mine = live && lane < n;
    std::int32_t info;
    {
        D* const a = base_ptr(a_in);
        const int ld = ld_of(a_in);
        Frag<D, N> r;
        if constexpr (UL == Uplo::Lower) reg_load_lower<D, N>(r.v, a, ld, lane, mine, real_diag);
        else reg_load_upper<D, N>(r.v, a, ld, lane, mine, real_diag);
        info = potf2_reg<D, N, N>(ex, r, n, live, alg::BcastShuffle{});
        ex.barrier();
        if constexpr (UL == Uplo::Lower) reg_store_lower<D, N>(r.v, a, ld, lane, mine);
        else reg_store_upper<D, N>(r.v, a, ld, lane, mine);
        ex.barrier();
    }
    potrs_reg_solve<UL, N>(ex, a_in, b, live, info == 0);
    return info;
}
}  // namespace detail

namespace routine {
/// @ingroup api_device_lapack_chol
/// @brief The routine tag of posv() for the triangle `UL`: names the routine to `with_tier`,
/// `launch`, `tier_info`, `tiers_t` and `buffer_size`.
template <Uplo UL> struct posv {
    static constexpr const char* name = "posv";  ///< The routine's name, "posv".
    static constexpr Uplo uplo = UL;             ///< The triangle that is read and factored.
};
}  // namespace routine

/// @ingroup api_device_lapack_chol
/// @brief posv()'s blocked tier `tier::Blocked<NB>`: any n and nrhs, one matrix per 256-item
/// work-group, `A` and `B` in global memory.
///
/// The executor is `WorkGroup<256, 32>`. `admits(n)` is n >= 0 when NB <= 32 (16 for
/// `std::complex<double>`), false otherwise. `buffer_size(n)` is potrf()'s Blocked plan: local
/// memory only, independent of n and nrhs; potrs() reuses its first slot.
template <Uplo UL, int NB, class Alg, class Scalar> struct tier_info<routine::posv<UL>, tier::Blocked<NB, Alg>, Scalar> {
    static constexpr int wg_size = detail::kBlockedWg;
    static constexpr int sg_size = 32;
    using executor = WorkGroup<wg_size, sg_size>;
    static constexpr int per_group = 1;
    static constexpr bool admits(int n) { return n >= 0 && NB <= detail::reg_max_n<Scalar>; }
    static constexpr WorkspaceSize buffer_size(int) { return detail::PotrfBlockedPlan<Scalar, NB>::make().size; }
};
/// @ingroup api_device_lapack_chol
/// @brief posv()'s register tier `tier::Reg<N>`: potrf()'s, one matrix of order n <= N per
/// `Partition<N>`, no workspace.
template <Uplo UL, int N, bool Exact, class Scalar>
struct tier_info<routine::posv<UL>, tier::Reg<N, Exact>, Scalar> : tier_info<routine::potrs<UL>, tier::Reg<N, Exact>, Scalar> {};
/// @ingroup api_device_lapack_chol
/// @brief posv()'s tiers for `Scalar`, smallest first: `Reg<8>`, `Reg<16>`, `Reg<32>`,
/// `Blocked<32>`; for `std::complex<double>`, `Reg<8>`, `Reg<16>`, `Blocked<16>`.
template <Uplo UL, class Scalar> struct tiers<routine::posv<UL>, Scalar> {
    using type = std::conditional_t<(detail::reg_max_n<Scalar> >= 32),
                                    tier::list<tier::Reg<8>, tier::Reg<16>, tier::Reg<32>, tier::Blocked<32>>,
                                    tier::list<tier::Reg<8>, tier::Reg<16>, tier::Blocked<16>>>;
};

/// @ingroup api_device_lapack_chol
/// @brief ?POSV in a kernel: `A` := its Cholesky factor, then \f$B := A^{-1} B\f$ when the
/// factorization succeeded.
///
/// The `UL` triangle of `A` is read and overwritten with the factor, as potrf() does; the other
/// triangle is neither read nor written. When info is 0, the n x nrhs `B` is overwritten with
/// the solution X; otherwise `B` is unchanged.
/// - `tier::Reg<N>`: `ex` a `Partition<N>`; n <= N, any nrhs (the same n and nrhs for every matrix
///   of the launch); no workspace.
/// - `tier::Blocked<NB>`: `ex` a `WorkGroup<256, 32>`; any n and nrhs; `A` and `B` in global
///   memory.
/// - `tier::upto<N>`: the first tier of `tiers_t<routine::posv<UL>, T>` that admits N.
///
/// Workspace: `ws` is this matrix's slice of `buffer_size<routine::posv<UL>, Tier, T>(n)`: local
/// memory only, 16-byte aligned (none for `tier::Reg`).
///
/// @pre Collective: every item of `ex` calls posv() with the same arguments; `A` and `B` are
/// visible to every item on entry and on return.
/// @tparam UL    `Uplo::Lower` or `Uplo::Upper`: the triangle to factor
/// @tparam Tier  `tier::Reg<N>`, `tier::Blocked<NB>` or `tier::upto<N>`
/// @param[in]     ex  the executor that owns this matrix
/// @param[in,out] A   the n x n matrix; its `UL` triangle is overwritten with the factor
/// @param[in,out] B   the n x nrhs right-hand sides; overwritten with X when info is 0
/// @param[in]     ws  this matrix's workspace slice
/// @param[in]     live  false: a dead slot of a packed launch (`launch::slot`); nothing is read or
///                    written. Left out, a dead slot solves the last matrix again, which is harmless
/// @return LAPACK's info, the same on every item of `ex`:
/// @retval 0   success: `A` holds the factor and `B` holds X
/// @retval k   (k > 0) the leading minor of order k is not positive definite; `B` is unchanged
/// @retval -2  `A` is not square, or n is larger than the tier's bound
/// @retval -3  `B` does not have n rows
/// @retval -4  `ws.local` is null or not 16-byte aligned (`tier::Blocked`)
template <Uplo UL, class Tier, class Ex, class MA, class MB>
BATCHLAS_DEVICE_INLINE int posv(const Ex& ex, const MA& A, const MB& B, const Workspace& ws, bool live = true) {
    using T = typename MA::value_type;
    using Tr = resolve_tier_t<routine::posv<UL>, T, Tier>;
    if constexpr (tier::is_reg_v<Tr>) {
        return detail::posv_reg_op<UL, Tr::n_max>(ex, A, B, live);
    } else {
        static_assert(tier::is_blocked_v<Tr>, "posv: tier::Reg<N> or tier::Blocked<NB>");
        return live ? detail::posv_blocked_op<UL, Tr::nb, typename Tr::alg_type>(ex, A, B, ws) : 0;
    }
}

}  // namespace batchlas::device
