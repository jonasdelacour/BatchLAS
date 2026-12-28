// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief gesv: tiny, blocked. `evidence: docs/perf/lu.md#the-fused-gesv-tier` @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::gesv {

struct Tiny : select::NoFields<"tiny"> {};        ///< gesv_tiny_dispatch: fused LU factor + solve (buckets derived)
struct Blocked : select::NoFields<"blocked"> {};  ///< public getrf + public getrs; any homogeneous batch

using GesvChoice = std::variant<Tiny, Blocked>;  ///< no vendor family: a `vendor` pin warns and runs Auto

template <typename Scalar>  /// Every compiled choice, once, in fallback order (§5.5).
constexpr auto candidates() { return select::all_of<GesvChoice>(); }

inline constexpr select::OpSpec spec{Op::gesv};  ///< no vendor library; last resort (§5.5): blocked

}  // namespace batchlas::ops::gesv
