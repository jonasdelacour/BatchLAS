// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief syrk: gram, triangular, fold, vendor. evidence: docs/perf/level3.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <variant>

namespace batchlas::ops::syrk {

struct Gram : select::NoFields<"gram"> {};              ///< syrk_gram_tiles: one tile covers C; \f$n \le 128\f$, tile SLM fits
struct Triangular : select::NoFields<"triangular"> {};  ///< syrk_triangular_tiles<T>: 128-wide tiles of one half
struct Fold : select::NoFields<"fold"> {};              ///< public gemm of the whole \f$n \times n\f$ product into scratch + fold, chunked
struct Vendor : select::NoFields<"vendor"> {};          ///< backend::syrk_vendor (per-item ?syrk loop)

using SyrkChoice = std::variant<Gram, Triangular, Fold, Vendor>;  ///< fieldless (tile, leg derived); natives: CUDA GPU

/// Every compiled choice in fallback order (§5.5); complex<double> has no triangular (registers).
template <typename Scalar>
constexpr auto candidates() {
    if constexpr (std::is_same_v<Scalar, std::complex<double>>) return std::array<SyrkChoice, 3>{Gram{}, Fold{}, Vendor{}};
    else return select::all_of<SyrkChoice>();
}

/// Is the per-item vendor loop linked for (B, Scalar)? rocblas.cc wraps the real ?syrk only.
template <Backend B, typename Scalar>
inline constexpr bool vendor_wired = select::has_library<B>(select::Lib::level3) &&
                                     !(B == Backend::ROCM && !std::is_floating_point_v<Scalar>);

inline constexpr std::array<std::string_view, 4> last_resort{"triangular", "gram", "fold", "vendor"};  ///< none runs
inline constexpr select::OpSpec spec{Op::syrk, select::Lib::level3, {last_resort}};  ///< op, vendor library, rules

// Rule keys: form (sq, tall or wide, of n and k), trans (N, T or C), n, k (op(A)'s inner extent), batch.

inline std::string_view form_of(std::int64_t a, std::int64_t b) {
    return 2 * std::min(a, b) >= std::max(a, b) ? "sq" : (a > 2 * b ? "tall" : "wide");
}

// Both tile kernels put the batch in a grid dimension, and triangular its T(T+1)/2 tiles
// (T = ceil(n/128)) in another; each is capped at 65535 work-groups, past which the launch throws.
inline constexpr std::int64_t kMaxGridBatch = 65535;  ///< batch ceiling of both tile kernels
inline constexpr std::int64_t kMaxGridTiles = 65535;  ///< triangular's tile-count ceiling
inline constexpr int kFoldWg = 256;  ///< fold_triangle's work-group (expand_group_shape)
inline constexpr int kTriangularWg = 256;  ///< syrk_triangular_tiles' \f$16 \times 16\f$ work-group
template <typename Scalar>
constexpr std::int64_t triangular_slm_bytes() {  ///< two staged \f$8 \times 128\f$ operand tiles
    return std::int64_t(2) * 8 * 128 * std::int64_t(sizeof(Scalar));
}
inline constexpr std::int64_t triangular_groups(std::int64_t n, std::int64_t tile) {  // T(T+1)/2, T = ceil(n/tile)
    const std::int64_t t = (n + tile - 1) / tile;
    return t * (t + 1) / 2;
}

// gram's launch for real T (syrk_gram_tiles.hh): 4x4 thread tiles meeting the triangle, KC = 32.
inline constexpr int gram_tile(std::int64_t n) { return n <= 32 ? 32 : (n <= 64 ? 64 : 128); }  // tile width
inline constexpr int gram_threads(std::int64_t n) {  // the lanes meeting the triangle, warp-rounded
    const int lanes = gram_tile(n) / 4;
    return (lanes * (lanes + 1) / 2 + 31) / 32 * 32;
}
template <typename Scalar>
constexpr std::int64_t gram_slm_bytes(std::int64_t n) {  // the staged [KC][tile] operand
    return std::int64_t(32) * gram_tile(n) * std::int64_t(sizeof(Scalar));
}

}  // namespace batchlas::ops::syrk
