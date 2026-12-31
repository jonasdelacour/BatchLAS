// SPDX-License-Identifier: MIT
// syev_warm's element-wise kernels: no local memory and no sub-groups.
// evidence: docs/algorithms/syev_warm.md

#include <batchlas/backend_config.h>

#include <src/ops/syev_warm/syev_warm_native.hh>

#include <src/queue.hh>
#include <src/util/template-instantiations.hh>

#include <sycl/sycl.hpp>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace batchlas::ops::syev_warm {

template <Backend B, typename Scalar> struct GatherKernel {};
template <Backend B, typename Scalar> struct DiagonalKernel {};
template <Backend B, typename Scalar> struct AnglesKernel {};
template <Backend B, typename Scalar> struct AngleStatsKernel {};
template <Backend B, typename Scalar> struct DiagonalStatsKernel {};
template <Backend B, typename Scalar> struct UpdateStatsKernel {};
template <Backend B, typename Scalar> struct UpdateKernel {};
template <Backend B, typename Scalar> struct ScatterKernel {};
template <Backend B, typename Scalar> struct CompactKernel {};

namespace {

template <typename T>
inline T conj_of(const T& x) {
    if constexpr (is_std_complex_v<T>) return T(x.real(), -x.imag());
    else return x;
}
template <typename T>
inline float_t<T> re(const T& x) {
    if constexpr (is_std_complex_v<T>) return x.real();
    else return x;
}
template <typename T>
inline float_t<T> abs2(const T& x) {
    if constexpr (is_std_complex_v<T>) return x.real() * x.real() + x.imag() * x.imag();
    else return x * x;
}
template <typename T>
inline T scaled(const T& x, float_t<T> s) {
    if constexpr (is_std_complex_v<T>) return T(x.real() * s, x.imag() * s);
    else return x * s;
}

inline int64_t strips_of(int64_t n) { return (n + kTile - 1) / kTile; }
// One group of kTile x kTile items per slot and strip.
inline sycl::nd_range<2> strip_range(int64_t slots, int64_t strips) {
    constexpr size_t items = size_t(kTile * kTile);
    return {{size_t(slots), size_t(strips) * items}, {1, items}};
}
inline sycl::range<2> columns(int64_t slots, int64_t n) { return {size_t(slots), size_t(n)}; }

}  // namespace

template <Backend B, typename Scalar>
void launch_gather(Queue& q, const MV<Scalar>& A, const MV<Scalar>* start, Uplo uplo, const Work<Scalar>& ws, int64_t slots) {
    const int64_t n = A.rows(), lda = A.ld(), sa = A.stride();
    const int64_t ldv = start ? start->ld() : 0, sv = start ? start->stride() : 0;
    const Scalar *ap = A.data_ptr(), *vp = start ? start->data_ptr() : nullptr;
    Scalar *h = ws.h.data(), *v = ws.v.data();
    const int32_t* item = ws.item.data();
    const bool lower = uplo == Uplo::Lower;
    q->parallel_for<GatherKernel<B, Scalar>>(columns(slots, n), [=](sycl::id<2> id) {
        const int64_t s = int64_t(id[0]), j = int64_t(id[1]), b = item[s];
        const Scalar* a = ap + b * sa;
        Scalar* ho = h + (s * n + j) * n;
        for (int64_t i = 0; i < n; ++i) {
            if (i == j) ho[i] = Scalar(re(a[j * lda + j]));
            else ho[i] = (i > j) == lower ? a[j * lda + i] : conj_of(a[i * lda + j]);
        }
        if (vp)
            for (int64_t i = 0; i < n; ++i) v[(s * n + j) * n + i] = vp[b * sv + j * ldv + i];
    });
}

template <Backend B, typename Scalar>
void launch_angles(Queue& q, int64_t n, const Work<Scalar>& ws, int64_t slots) {
    using R = float_t<Scalar>;
    const Scalar *gp = ws.g.data(), *mp = ws.m.data();
    Scalar* tp = ws.u.data();
    R *dp = ws.d.data(), *wp = ws.w.data(), *cp = ws.part.data(), *st = ws.stats.data();
    // Rounding noise of one element of V^H A V, in units of max |d|; it grows with n.
    const R floor_eps = (R(2) + R(0.5) * sycl::sqrt(R(n))) * std::numeric_limits<R>::epsilon();
    const int64_t strips = strips_of(n);
    // Rayleigh quotients; part and stats[0] carry max |d| to the next kernel.
    q->parallel_for<DiagonalKernel<B, Scalar>>(strip_range(slots, strips), [=](sycl::nd_item<2> it) {
        const int64_t s = int64_t(it.get_group(0)), l = int64_t(it.get_local_id(1));
        const int64_t j = int64_t(it.get_group(1)) * kTile + l;
        R top = 0;
        if (l < kTile && j < n) {
            const int64_t e = s * n * n + j * (n + 1);
            const R d = re(gp[e]) / re(mp[e]);
            dp[s * n + j] = d;
            top = sycl::fabs(d);
        }
        top = sycl::reduce_over_group(it.get_group(), top, sycl::maximum<R>());
        if (l == 0) cp[(s * strips + int64_t(it.get_group(1))) * kPart] = top;
    });
    q->parallel_for<DiagonalStatsKernel<B, Scalar>>(sycl::range<1>(size_t(slots)), [=](sycl::id<1> id) {
        const int64_t s = int64_t(id[0]);
        R top = 0;
        for (int64_t p = 0; p < strips; ++p) top = sycl::fmax(top, cp[(s * strips + p) * kPart]);
        st[s * kStats] = top;
    });
    // A group takes a strip of kTile columns tile by tile, so that an element and its mirror image are
    // both read in whole cache lines.
    q->parallel_for<AnglesKernel<B, Scalar>>(strip_range(slots, strips), [=](sycl::nd_item<2> it) {
        const int64_t s = int64_t(it.get_group(0)), strip = int64_t(it.get_group(1)), l = int64_t(it.get_local_id(1));
        const int64_t j = strip * kTile + l / kTile;
        const Scalar *g = gp + s * n * n, *m = mp + s * n * n;
        const R *d = dp + s * n, dj = j < n ? d[j] : R(0), floor = floor_eps * st[s * kStats];
        // Scalars, not an array: AdaptiveCpp's CPU compiler misaligns private arrays in a group kernel.
        R off = 0, all = 0, ortho = 0, left = 0, turn = 0, w = 0;
        for (int64_t i = l % kTile; i < n && j < n; i += kTile) {
            const int64_t e = j * n + i, f = i * n + j;
            const Scalar h = scaled(g[e] + conj_of(g[f]), R(0.5));
            const Scalar r = Scalar(R(i == j ? 1 : 0)) - scaled(m[e] + conj_of(m[f]), R(0.5));
            all += abs2(h);
            ortho += abs2(r);
            if (i == j) {
                tp[s * n * n + e] = Scalar(0);
                continue;
            }
            const Scalar k = h + scaled(r, R(0.5) * (d[i] + dj));
            const R gap = dj - d[i], width = sycl::fabs(gap), k2 = abs2(k), ak = sycl::sqrt(k2);
            off += k2;
            // Rounding noise between equal values would turn by any angle: leave it, and count it.
            if (ak == R(0) || (ak < floor && width < 4 * floor)) {
                tp[s * n * n + e] = Scalar(0);
                left += k2;
                continue;
            }
            const R sign = gap > 0 || (gap == R(0) && i < j) ? R(1) : R(-1);
            // tan of half the angle whose tangent is 2 |k| / |gap|, as one Jacobi rotation has it.
            const R t = 2 * ak / (width + sycl::sqrt(width * width + 4 * k2)), angle = sycl::atan(t);
            tp[s * n * n + e] = scaled(k, sign * angle / ak);
            w += sign * ak * t;
            turn += angle * angle;
        }
        for (int64_t c = 0; c < kTile; ++c) {
            const R part = sycl::reduce_over_group(it.get_group(), l / kTile == c ? w : R(0), sycl::plus<R>());
            const int64_t col = strip * kTile + c;
            if (l == 0 && col < n) wp[s * n + col] = d[col] + part;
        }
        const auto keep = [&](int c, R x) {
            const R part = sycl::reduce_over_group(it.get_group(), x, sycl::plus<R>());
            if (l == 0) cp[(s * strips + strip) * kPart + c] = part;
        };
        keep(0, off);
        keep(1, all);
        keep(2, ortho);
        keep(3, left);
        keep(4, turn);
    });
    q->parallel_for<AngleStatsKernel<B, Scalar>>(sycl::range<1>(size_t(slots)), [=](sycl::id<1> id) {
        const int64_t s = int64_t(id[0]);
        R sum[kPart] = {0, 0, 0, 0, 0};
        for (int64_t p = 0; p < strips; ++p)
            for (int c = 0; c < kPart; ++c) sum[c] += cp[(s * strips + p) * kPart + c];
        R* o = st + s * kStats;
        o[0] = sum[1] > R(0) ? sycl::sqrt(sum[0] / sum[1]) : sum[0];  // NaN and infinity reach the host
        o[1] = sycl::sqrt(sum[2]);
        o[3] = sum[1] > R(0) ? sycl::sqrt(sum[3] / sum[1]) : sum[3];
        // Nothing but noise is left, yet it asks for a real turn: keep the vectors as they are.
        o[4] = o[0] <= noise<R>(n) && sum[4] > angle_limit<R>() * angle_limit<R>() ? R(0) : R(1);
    });
}

template <Backend B, typename Scalar>
void launch_update(Queue& q, int64_t n, const Work<Scalar>& ws, int64_t slots) {
    using R = float_t<Scalar>;
    const Scalar *tp = ws.u.data(), *mp = ws.m.data();
    Scalar* xp = ws.g.data();
    R *cp = ws.part.data(), *st = ws.stats.data();
    const int64_t strips = strips_of(n);
    q->parallel_for<UpdateKernel<B, Scalar>>(strip_range(slots, strips), [=](sycl::nd_item<2> it) {
        const int64_t s = int64_t(it.get_group(0)), strip = int64_t(it.get_group(1)), l = int64_t(it.get_local_id(1));
        const int64_t j = strip * kTile + l / kTile;
        const Scalar *t = tp + s * n * n, *m = mp + s * n * n;
        Scalar* x = xp + s * n * n;
        const R c = st[s * kStats + 4];
        R sum = 0;
        for (int64_t i = l % kTile; i < n && j < n; i += kTile) {
            const int64_t e = j * n + i;
            sum += abs2(x[e]);
            const Scalar half = scaled(m[e] + conj_of(m[i * n + j]), R(0.25));
            x[e] = Scalar(R(i == j ? 1.5 : 0)) + scaled(t[e], c) + scaled(x[e], R(0.5) * c) - half;
        }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<R>());
        if (l == 0) cp[(s * strips + strip) * kPart] = sum;
    });
    q->parallel_for<UpdateStatsKernel<B, Scalar>>(sycl::range<1>(size_t(slots)), [=](sycl::id<1> id) {
        const int64_t s = int64_t(id[0]);
        R sum = 0;
        for (int64_t p = 0; p < strips; ++p) sum += cp[(s * strips + p) * kPart];
        st[s * kStats + 2] = st[s * kStats + 4] * sycl::sqrt(sycl::sqrt(sum));
    });
}

template <Backend B, typename Scalar>
void launch_scatter(Queue& q, const Scalar* vectors, const float_t<Scalar>* values, const MV<Scalar>& V,
                    Span<float_t<Scalar>> W, const Work<Scalar>& ws, int64_t count, bool sorted) {
    using R = float_t<Scalar>;
    const int64_t n = V.rows(), ldv = V.ld(), sv = V.stride();
    Scalar* vo = V.data_ptr();
    R* wo = W.data();
    const int32_t* move = ws.move.data();
    q->parallel_for<ScatterKernel<B, Scalar>>(columns(count, n), [=](sycl::id<2> id) {
        const int64_t j = int64_t(id[1]), s = move[2 * id[0]], b = move[2 * id[0] + 1];
        const R* w = values + s * n;
        int64_t rank = j;
        if (sorted) {
            rank = 0;
            for (int64_t i = 0; i < n; ++i) rank += (w[i] < w[j] || (w[i] == w[j] && i < j)) ? 1 : 0;
        }
        wo[b * n + rank] = w[j];
        for (int64_t i = 0; i < n; ++i) vo[b * sv + rank * ldv + i] = vectors[(s * n + j) * n + i];
    });
}

template <Backend B, typename Scalar>
void launch_compact(Queue& q, int64_t n, const Work<Scalar>& ws, int64_t count) {
    Scalar *h = ws.h.data(), *v = ws.v.data();
    const int32_t* move = ws.move.data();
    q->parallel_for<CompactKernel<B, Scalar>>(columns(count, n), [=](sycl::id<2> id) {
        const int64_t j = int64_t(id[1]), from = (move[2 * id[0]] * n + j) * n, to = (move[2 * id[0] + 1] * n + j) * n;
        for (int64_t i = 0; i < n; ++i) {
            h[to + i] = h[from + i];
            v[to + i] = v[from + i];
        }
    });
}

#define SYEV_WARM_KERNELS(B_, fp)                                                                                    \
    template void launch_gather<B_, BATCHLAS_UNPAREN fp>(Queue&, const MV<BATCHLAS_UNPAREN fp>&,                     \
        const MV<BATCHLAS_UNPAREN fp>*, Uplo, const Work<BATCHLAS_UNPAREN fp>&, int64_t);                            \
    template void launch_angles<B_, BATCHLAS_UNPAREN fp>(Queue&, int64_t, const Work<BATCHLAS_UNPAREN fp>&, int64_t); \
    template void launch_update<B_, BATCHLAS_UNPAREN fp>(Queue&, int64_t, const Work<BATCHLAS_UNPAREN fp>&, int64_t); \
    template void launch_scatter<B_, BATCHLAS_UNPAREN fp>(Queue&, const BATCHLAS_UNPAREN fp*,                        \
        const float_t<BATCHLAS_UNPAREN fp>*, const MV<BATCHLAS_UNPAREN fp>&, Span<float_t<BATCHLAS_UNPAREN fp>>,     \
        const Work<BATCHLAS_UNPAREN fp>&, int64_t, bool);                                                            \
    template void launch_compact<B_, BATCHLAS_UNPAREN fp>(Queue&, int64_t, const Work<BATCHLAS_UNPAREN fp>&, int64_t);
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(SYEV_WARM_KERNELS)
#undef SYEV_WARM_KERNELS

}  // namespace batchlas::ops::syev_warm
