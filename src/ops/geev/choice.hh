// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief geev: wg, vendor. `evidence: docs/algorithms/geev.md` @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::geev {

struct Wg : select::NoFields<"wg"> {};          ///< geev_wg_dispatch: one work-group per matrix, any n, any device
struct Vendor : select::NoFields<"vendor"> {};  ///< backend::geev_vendor: LAPACKE ?geev on the host

using GeevChoice = std::variant<Wg, Vendor>;  ///< wg needs no sub-group size, so a CPU queue can pin it too

template <class Scalar>  /// Every compiled choice, once, in fallback order.
constexpr auto candidates() { return select::all_of<GeevChoice>(); }

inline constexpr std::array<std::string_view, 2> kLastResort{"vendor", "wg"};  ///< a CPU queue: LAPACK first

inline constexpr select::OpSpec spec{Op::geev, select::Lib::solver, select::Rules{kLastResort}};

}  // namespace batchlas::ops::geev
