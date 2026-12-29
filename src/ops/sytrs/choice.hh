// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief sytrs: cta, blocked, wg, vendor. `evidence: docs/perf/sytrf.md` @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::sytrs {

struct Cta : select::NoFields<"cta"> {};          ///< sytrs_cta_dispatch: converted factor in local memory, a sub-group per rhs
struct Blocked : select::NoFields<"blocked"> {};  ///< sytrs_blocked_dispatch: ?sytrs2, the public trsm twice, any n
struct Wg : select::NoFields<"wg"> {};            ///< sytrs_native_dispatch: one work-group per right-hand side
struct Vendor : select::NoFields<"vendor"> {};    ///< backend::sytrs_vendor: LAPACKE ?sytrs per item (NETLIB only)

/// natives: natives_run_on, sub-group 32, homogeneous; on NETLIB only in a vendor-free build
using SytrsChoice = std::variant<Cta, Blocked, Wg, Vendor>;

template <class Scalar>  /// Every compiled choice, once, in fallback order (§5.5).
constexpr auto candidates() { return select::all_of<SytrsChoice>(); }

inline constexpr std::array<std::string_view, 2> kLastResort{"blocked", "vendor"};

inline constexpr select::OpSpec spec{Op::sytrs, select::Lib::solver, select::Rules{kLastResort}};

}  // namespace batchlas::ops::sytrs
