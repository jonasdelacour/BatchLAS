// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief potrs: fused, trsm.
/// `evidence: docs/perf/potrs.md#potrs-selection` @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::potrs {

struct Fused : select::NoFields<"fused"> {};  ///< potrs_fused_dispatch: both solves in one launch; B fits in SLM
struct Trsm : select::NoFields<"trsm"> {};    ///< two public trsm calls, each choosing its own kernel; any homogeneous batch

using PotrsChoice = std::variant<Fused, Trsm>;  ///< fieldless: the fused solve derives its own launch shape

template <class Scalar>  /// Fallback order (§5.5): native first, the general family last. No vendor family exists.
constexpr auto candidates() { return select::all_of<PotrsChoice>(); }

inline constexpr std::array<std::string_view, 1> last_resort{"trsm"};  ///< runs every homogeneous call
inline constexpr select::OpSpec spec{Op::potrs, select::Lib::none, {last_resort}};  ///< the trsm children report errors

}  // namespace batchlas::ops::potrs
