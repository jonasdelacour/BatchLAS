// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief posv: tiny, cta, blocked.
/// `evidence: docs/perf/potrf.md#posv-selection-since-flat-kernel-selection-phase-3` @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::posv {

struct Tiny : select::NoFields<"tiny"> {};        ///< posv_tiny_dispatch: fused factor + solve, small n and nrhs
struct Cta : select::NoFields<"cta"> {};          ///< public potrf + potrs_fused_dispatch; B fits in SLM
struct Blocked : select::NoFields<"blocked"> {};  ///< public potrf + two public trsm; any homogeneous batch

using PosvChoice = std::variant<Tiny, Cta, Blocked>;  ///< fieldless: buckets, nb and wg are derived in the driver

template <typename Scalar>  /// Fallback order (§5.5). No vendor family: a `vendor` pin warns and runs Auto.
constexpr auto candidates() { return select::all_of<PosvChoice>(); }

inline constexpr select::OpSpec spec{Op::posv, select::Lib::none};  ///< no library; blocked's children report errors

}  // namespace batchlas::ops::posv
