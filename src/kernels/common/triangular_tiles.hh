// SPDX-License-Identifier: MIT
#pragma once

// The triangular tile grid, packet type and MAC helpers the level-3 tile
// kernels share, in one place so they cannot drift on which half they visit.
// evidence: docs/perf/level3.md#syrk-and-syr2k-triangular-tiles-kernel-design

// <complex> is needed for std::conj even if a CUDA consumer included it first.
#include <complex>
#include <type_traits>
#include <sycl/sycl.hpp>
#include <batchlas/backend_config.h>
#include <batchlas/device/core.hh>
#include <batchlas/device/detail/kernel_attrs.hh>

namespace batchlas::backend::detail {

// Replaces sycl::detail::is_complex, which is a DPC++ implementation detail and
// absent from other SYCL implementations; unlike the public _v this one strips cv.
template <typename T> using is_std_complex = ::batchlas::is_std_complex<T>;
template <typename T>
inline constexpr bool is_std_complex_v = is_std_complex<std::remove_cv_t<T>>::value;
static_assert(is_std_complex_v<std::complex<float>> && is_std_complex_v<const std::complex<double>>);
static_assert(!is_std_complex_v<float> && !is_std_complex_v<const double>);

// A vector of four Scalar with the alignment the 128-bit load/store forms need.
template <typename Scalar>
struct alignas(4 * sizeof(Scalar)) TileVec4 {
    Scalar v[4];
};

template <typename Scalar>
inline const TileVec4<Scalar>& tile_vec4(const Scalar* p) {
    return *reinterpret_cast<const TileVec4<Scalar>*>(p);
}

template <typename Scalar>
inline TileVec4<Scalar>& tile_vec4(Scalar* p) {
    return *reinterpret_cast<TileVec4<Scalar>*>(p);
}

// accum + a * b, written out: std::complex operator* is the __mulsc3 libcall.
// Returns by value on purpose: a `Scalar&` into the accumulator array spills it.
// evidence: docs/perf/level3.md#level-3-the-complex-mac-and-return-by-value-rules
template <typename Scalar>
inline Scalar accumulate(const Scalar& accum, const Scalar& a, const Scalar& b) {
    if constexpr (is_std_complex_v<Scalar>) {
        using Real = typename Scalar::value_type;
        const Real ar = a.real();
        const Real ai = a.imag();
        const Real br = b.real();
        const Real bi = b.imag();
        return Scalar(accum.real() + ar * br - ai * bi,
                      accum.imag() + ar * bi + ai * br);
    } else {
        return accum + a * b;
    }
}

// v, or its conjugate when C (a complex Scalar only).
template <bool C, typename Scalar>
inline Scalar conj_if(const Scalar& v) {
    if constexpr (C && is_std_complex_v<Scalar>) return Scalar(v.real(), -v.imag());
    else return v;
}

template <typename Scalar>
inline void tile_store4(Scalar* p, const TileVec4<Scalar>& in) {
    if constexpr (sizeof(Scalar) == sizeof(float)) {
        tile_vec4(p) = in;
    } else {
BATCHLAS_UNROLL_FULL
        for (int i = 0; i < 4; ++i) {
            p[i] = in.v[i];
        }
    }
}

// Four contiguous elements into registers, by value. Trap: 128-bit only for
// float; a wider reinterpret assumes an alignment local_accessor never promised.
// evidence: docs/perf/level3.md#level-3-the-complex-mac-and-return-by-value-rules
template <typename Scalar>
inline TileVec4<Scalar> tile_load4(const Scalar* p) {
    if constexpr (sizeof(Scalar) == sizeof(float)) {
        return tile_vec4(p);
    } else {
        TileVec4<Scalar> out;
BATCHLAS_UNROLL_FULL
        for (int i = 0; i < 4; ++i) {
            out.v[i] = p[i];
        }
        return out;
    }
}

inline constexpr int kTriangularTile = 128;
inline constexpr int kTriangularTileK = 8;

inline int triangular_tiles_per_side(int n) {
    return (n + kTriangularTile - 1) / kTriangularTile;
}

inline int triangular_tile_count(int n) {
    const int t = triangular_tiles_per_side(n);
    return t * (t + 1) / 2;
}

// Tile t of the lower triangle, packed row-major: t maps to (bi, bj) with
// bj <= bi via the inverse of bi*(bi+1)/2. sqrt is only a seed here; the two
// correction loops make the result exact regardless of what the device's sqrt
// rounds to. Uplo::Upper is the same set with the pair swapped.
inline void triangular_tile_decode(int tile, int& bi, int& bj) {
#if BATCHLAS_HAS_DEVICE_FP64
    bi = static_cast<int>((sycl::sqrt(8.0 * tile + 1.0) - 1.0) * 0.5);
#else  // Metal has no double; a float seed serves as well
    bi = static_cast<int>((sycl::sqrt(8.0f * static_cast<float>(tile) + 1.0f) - 1.0f) * 0.5f);
#endif
    while (bi > 0 && bi * (bi + 1) / 2 > tile) {
        --bi;
    }
    while ((bi + 1) * (bi + 2) / 2 <= tile) {
        ++bi;
    }
    bj = tile - bi * (bi + 1) / 2;
}

}  // namespace batchlas::backend::detail
