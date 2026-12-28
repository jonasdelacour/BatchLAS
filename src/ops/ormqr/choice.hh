// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief ormqr: blocked, vendor. evidence: docs/perf/qr.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::ormqr {

struct Blocked : select::NoFields<"blocked"> {};  ///< ormqr_blocked (larft + level-3 WY updates); GPU, no complex Trans
struct Vendor : select::NoFields<"vendor"> {};    ///< backend::ormqr_vendor; no complex Trans either

using OrmqrChoice = std::variant<Blocked, Vendor>;  ///< fieldless: WY width and gemm/trmm spelling are derived

template <typename Scalar>  /// Every compiled choice, in fallback order (§5.5).
constexpr auto candidates() { return select::all_of<OrmqrChoice>(); }

inline constexpr select::OpSpec spec{Op::ormqr, select::Lib::factorization};  ///< last resort (§5.5): blocked, vendor

}  // namespace batchlas::ops::ormqr
