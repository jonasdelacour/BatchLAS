// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief her2k: triangular, fold, vendor. evidence: docs/perf/level3.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <complex>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <variant>

namespace batchlas::ops::her2k {

struct Triangular : select::NoFields<"triangular"> {};  ///< syr2k_triangular_tiles<T, Conjugate=true>; cfloat only
struct Fold : select::NoFields<"fold"> {};      ///< one gemm of \f$\alpha\,\mathrm{op}(A)\,\mathrm{op}(B)^H\f$ into scratch + two-sided fold, chunked
struct Vendor : select::NoFields<"vendor"> {};  ///< backend::her2k_vendor (per-item ?her2k loop)

using Her2kChoice = std::variant<Triangular, Fold, Vendor>;  ///< fieldless: tile, chunk, gemm kernel derived

/// Every compiled choice, in fallback order. No complex<double> triangular: its accumulators alone
/// fill the register file, and its four staged tiles exceed 48 KB of local memory.
template <typename Scalar>
constexpr auto candidates() {
    if constexpr (std::is_same_v<Scalar, std::complex<float>>) return select::all_of<Her2kChoice>();
    else return std::array<Her2kChoice, 2>{Fold{}, Vendor{}};
}

inline constexpr std::array<std::string_view, 3> last_resort{"fold", "triangular", "vendor"};  ///< nothing in the row runs
inline constexpr select::OpSpec spec{Op::her2k, select::Lib::level3, {last_resort}};  ///< op, vendor library, rules

// Rule keys: n (C's order), k (op(A)'s inner extent), batch.

inline constexpr int kFoldWg = 256;  ///< fold_hermitian's work-group (expand_group_shape)
inline constexpr int kTriangularWg = 256;  ///< syr2k_triangular_tiles' \f$16 \times 16\f$ work-group
template <typename Scalar>
constexpr std::int64_t triangular_slm_bytes() {  ///< four staged \f$8 \times 128\f$ operand tiles
    return std::int64_t(4) * 8 * 128 * std::int64_t(sizeof(Scalar));
}

}  // namespace batchlas::ops::her2k
