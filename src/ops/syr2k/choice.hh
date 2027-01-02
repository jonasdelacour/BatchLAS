// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief syr2k: triangular, fold, vendor. evidence: docs/perf/level3.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <complex>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <variant>

namespace batchlas::ops::syr2k {

struct Triangular : select::NoFields<"triangular"> {};  ///< syr2k_triangular_tiles<T>, GPU; real ConjTrans runs as Trans
struct Fold : select::NoFields<"fold"> {};              ///< one gemm of \f$\alpha\,\mathrm{op}(A)\,\mathrm{op}(B)^T\f$ into scratch + two-sided fold, chunked
struct Vendor : select::NoFields<"vendor"> {};          ///< backend::syr2k_vendor (per-item ?syr2k loop)

using Syr2kChoice = std::variant<Triangular, Fold, Vendor>;  ///< fieldless: the aligned/predicated leg is derived

/// Every compiled choice, in fallback order; complex<double> has no triangular (registers, 64 KB SLM).
template <typename Scalar>
constexpr auto candidates() {
    if constexpr (std::is_same_v<Scalar, std::complex<double>>) return std::array<Syr2kChoice, 2>{Fold{}, Vendor{}};
    else return select::all_of<Syr2kChoice>();
}

/// Is the per-item vendor loop linked for (B, Scalar)? rocblas.cc wraps the real ?syr2k only.
template <Backend B, typename Scalar>
inline constexpr bool vendor_wired = select::has_library<B>(select::Lib::level3) &&
                                     !(B == Backend::ROCM && !std::is_floating_point_v<Scalar>);

template <typename Scalar>
constexpr std::int64_t triangular_slm_bytes() {  ///< four staged 8 x 128 operand tiles
    return std::int64_t(4) * 8 * 128 * std::int64_t(sizeof(Scalar));
}

inline constexpr std::array<std::string_view, 3> last_resort{"triangular", "fold", "vendor"};  ///< triangular: any GPU shape
inline constexpr select::OpSpec spec{Op::syr2k, select::Lib::level3, {last_resort}};  ///< op, vendor library, rules

// Rule keys: n (C's order), k (op(A)'s inner extent), batch.

inline constexpr int kFoldWg = 256;  ///< fold_triangle's work-group (expand_group_shape)
inline constexpr std::int64_t kMaxGridBatch = 65535;  ///< batch ceiling of the tile kernel
inline constexpr std::int64_t kMaxGridTiles = 65535;  ///< tile-count ceiling of the tile kernel

}  // namespace batchlas::ops::syr2k
