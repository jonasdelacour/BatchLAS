// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief getri: blocked, vendor. evidence: docs/perf/lu.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::getri {

struct Blocked : select::NoFields<"blocked"> {};  ///< getri_blocked_dispatch: P into C + two public trsm; GPU, square
struct Fused : select::NoFields<"fused"> {};      ///< getri_fused_dispatch: one launch, factors and inverse in local memory
struct Vendor : select::NoFields<"vendor"> {};    ///< backend::getri_vendor; also CPU, NETLIB, heterogeneous batches

using GetriChoice = std::variant<Blocked, Fused, Vendor>;  ///< fieldless: the drivers derive wg

template <typename Scalar>  /// Every compiled choice, in fallback order (§5.5): native first.
constexpr auto candidates() { return select::all_of<GetriChoice>(); }

inline constexpr std::array<std::string_view, 2> last_resort{"vendor", "blocked"};  ///< generality order (§5.5)
inline constexpr select::OpSpec spec{Op::getri, select::Lib::factorization, {last_resort}};  ///< op, library, rules

}  // namespace batchlas::ops::getri
