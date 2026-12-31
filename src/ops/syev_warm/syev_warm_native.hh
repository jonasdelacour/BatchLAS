// SPDX-License-Identifier: MIT
#pragma once

// syev_warm's element-wise kernels, launched by syev_warm.cc's composition (kernels/syev_warm_kernels.cc).
// They work on slots: packed n x n matrices in the workspace, the unfinished items first.

#include <batchlas/blas/enums.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>

#include <sycl/sycl.hpp>

#include <cstdint>
#include <limits>

namespace batchlas::ops::syev_warm {

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

// Per slot: |off(G)| / |G|; |I - V^H V|; (sum of the angles' singular values^4)^(1/4), a bound on their
// 2-norm; the part of the first that no rotation will remove; 0 where the angles are not to be used.
inline constexpr int kStats = 5;
inline constexpr int64_t kTile = 8;  // a cache line of floats
inline constexpr int kPart = 5;      // partial sums per strip of kTile columns

// Off-diagonal weight that syev() itself leaves.
template <typename Real>
inline Real noise(int64_t n) {
    return (Real(4) + Real(0.5) * sycl::sqrt(Real(n))) * std::numeric_limits<Real>::epsilon();
}

// I + T + T^2 / 2 is unitary up to |T|^4 / 4: the last pass needs that at rounding level.
template <typename Real>
inline Real angle_limit() { return sycl::sqrt(sycl::sqrt(8 * std::numeric_limits<Real>::epsilon())); }

template <typename Scalar>
struct Work {
    Span<Scalar> h, v, u, g, m;    // n x n per slot: A in full, the vectors, three products
    Span<float_t<Scalar>> d, w;    // n per slot: Rayleigh quotients, corrected eigenvalues
    Span<float_t<Scalar>> part;    // kPart per slot and strip
    Span<float_t<Scalar>> stats;   // kStats per slot
    Span<int32_t> item, move;      // slot -> batch item; pairs for the scatter and compact kernels
    Span<int32_t> status;          // per slot: syev's info
    Span<std::byte> syev;
};

// h(slot) := A(item[slot]) in full from its uplo triangle; with `start`, v(slot) := start(item[slot]).
template <Backend B, typename Scalar>
void launch_gather(Queue& q, const MV<Scalar>& A, const MV<Scalar>* start, Uplo uplo, const Work<Scalar>& ws, int64_t slots);

// From g = V^H A V and m = V^H V: u := the angles that diagonalise every pair (anti-Hermitian),
// w := the eigenvalues after them, stats[0, 1, 3, 4].
template <Backend B, typename Scalar>
void launch_angles(Queue& q, int64_t n, const Work<Scalar>& ws, int64_t slots);

// From u = T and g = T T: stats[2] and g := I + T + T T / 2 + (I - m) / 2.
template <Backend B, typename Scalar>
void launch_update(Queue& q, int64_t n, const Work<Scalar>& ws, int64_t slots);

// Slot move[2k] holds item move[2k+1]'s answer: V and W of the item, `sorted` by ascending value.
template <Backend B, typename Scalar>
void launch_scatter(Queue& q, const Scalar* vectors, const float_t<Scalar>* values, const MV<Scalar>& V,
                    Span<float_t<Scalar>> W, const Work<Scalar>& ws, int64_t count, bool sorted);

// h and v of slot move[2k+1] := those of slot move[2k]; no slot is both a source and a target.
template <Backend B, typename Scalar>
void launch_compact(Queue& q, int64_t n, const Work<Scalar>& ws, int64_t count);

}  // namespace batchlas::ops::syev_warm
