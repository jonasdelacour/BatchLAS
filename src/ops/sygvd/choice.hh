// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief sygvd: compose, vendor. `evidence: docs/perf/sygvd.md#sygvd-routes` @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::sygvd {

struct Compose : select::NoFields<"compose"> {};  ///< potrf + sygst + syev + trsm/trmm, each child routed
struct Vendor : select::NoFields<"vendor"> {};    ///< backend::sygvd_vendor: cuSOLVER ?sygvd per item, LAPACKE

using SygvdChoice = std::variant<Compose, Vendor>;  ///< fieldless

template <class Scalar>  /// Fallback order (§5.5): native first, vendor last.
constexpr auto candidates() { return select::all_of<SygvdChoice>(); }

inline constexpr std::array<std::string_view, 2> kLastResort{"vendor", "compose"};

inline constexpr select::OpSpec spec{Op::sygvd, select::Lib::solver, select::Rules{kLastResort}};

}  // namespace batchlas::ops::sygvd
