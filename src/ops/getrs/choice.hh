// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief getrs: cta, blocked, vendor. evidence: docs/perf/lu.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::getrs {

struct Cta : select::NoFields<"cta"> {};          ///< getrs_fused_dispatch: permute + both solves; B fits in SLM
struct Blocked : select::NoFields<"blocked"> {};  ///< getrs_blocked_dispatch: laswp + two public trsm
struct Vendor : select::NoFields<"vendor"> {};    ///< backend::getrs_vendor; also takes non-conforming pairs

using GetrsChoice = std::variant<Cta, Blocked, Vendor>;  ///< natives: GPU, sub-group 32, conforming, not NETLIB

template <typename Scalar>  /// Every compiled choice, once, in fallback order (§5.5).
constexpr auto candidates() { return select::all_of<GetrsChoice>(); }

inline constexpr select::OpSpec spec{Op::getrs, select::Lib::factorization};  ///< last resort (§5.5): blocked, vendor

}  // namespace batchlas::ops::getrs
