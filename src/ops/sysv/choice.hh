// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief sysv: cta, compose. `evidence: docs/perf/sytrf.md` @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::sysv {

struct Cta : select::NoFields<"cta"> {};          ///< sysv_cta_dispatch: fused factor + solve, \f$n \le 32\f$
struct Compose : select::NoFields<"compose"> {};  ///< public sytrf + sytrs; any homogeneous batch

using SysvChoice = std::variant<Cta, Compose>;  ///< no vendor family: a `vendor` pin warns and runs Auto

template <class Scalar>  /// Every compiled choice, once, in fallback order (§5.5).
constexpr auto candidates() { return select::all_of<SysvChoice>(); }

inline constexpr std::array<std::string_view, 1> kLastResort{"compose"};

inline constexpr select::OpSpec spec{Op::sysv, select::Lib::none, select::Rules{kLastResort}};

}  // namespace batchlas::ops::sysv
