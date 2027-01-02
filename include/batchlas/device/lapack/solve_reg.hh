// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @ingroup api_device_lapack_lu
/// @brief The register tier of the solves from a factor: what potrs(), posv(), getrs() and gesv()
/// run for `tier::Reg<N>`. Nothing here is called by name from a kernel.
// Lane r of a Partition<N> holds row r of both triangles F and G of B := G^-1 F^-1 B, read from
// the factor in memory, so each solve step costs one broadcast and no transpose by shuffles.
// n and nrhs are uniform over the SUB-GROUP: every lane reaches every broadcast, and a dead
// partition solves with the identity.

#include <cstddef>
#include <type_traits>

#include <batchlas/blas/enums.hh>
#include <batchlas/device.hh>
#include <batchlas/device/arith.hh>
#include <batchlas/device/detail/kernel_attrs.hh>

namespace batchlas::device::detail {

// x := G^-1 F^-1 x, x = row `lane` of one right-hand side; r[c] = F(lane, c) below the diagonal
// and G(lane, c) above it. f and g apply this lane's own diagonal entry (None: unit).
template <int N, class Part, class T, class DF, class DG>
BATCHLAS_DEVICE_INLINE void solve_reg_column(const Part& part, const Frag<T, N>& r, const DF& f, const DG& g, T& x, int n) {
    using Ar = arith_t<arith::Fma, T>;
    const int lane = part.lid();
    const auto step = [&](int i, const auto& d, bool after) BATCHLAS_DEVICE_BODY {
        if constexpr (!std::is_same_v<std::remove_cvref_t<decltype(d)>, None>) {
            if (lane == i) x = d(x);
        }
        const T xi = part.bcast(x, static_cast<std::uint32_t>(i));
        x = ::batchlas::device::select(after, Ar::sub(x, Ar::mul(r[i], xi)), x);
    };
BATCHLAS_UNROLL_FULL
    for (int i = 0; i < N; ++i) {
        if (i < n) step(i, f, lane > i);
    }
BATCHLAS_UNROLL_FULL
    for (int i = N - 1; i >= 0; --i) {
        if (i < n) step(i, g, lane < i);
    }
}

// Divides by the diagonal entry; a zero one gives Inf / NaN, as BLAS does.
template <class T> struct DivideBy {
    SafeRecip<T> r;
    BATCHLAS_DEVICE_INLINE T operator()(T x) const {
        using Ar = arith_t<arith::Fma, T>;
        return r.use_mul ? Ar::mul(x, r.r) : Ar::div(x, r.d);
    }
};

// Every column of B: reads row from(lane), solves, writes row to(lane). `store` false leaves B
// alone. The barrier before the writes lets a dead slot, which runs the last matrix again, read
// what the live one read.
template <int N, class Part, class T, class DF, class DG, class MB>
BATCHLAS_DEVICE_INLINE void solve_reg(const Part& part, const Frag<T, N>& r, const DF& f, const DG& g, const MB& b, int n, int from, int to,
                                      bool live, bool store) {
    const bool mine = live && part.lid() < n;
    for (int k = 0; k < b.cols(); ++k) {
        T x = Arith<T>::zero();
        if (mine) x = b(from, k);
        solve_reg_column<N>(part, r, f, g, x, n);
        part.barrier();
        if (mine && store) b(to, k) = x;
    }
    part.barrier();
}

}  // namespace batchlas::device::detail
