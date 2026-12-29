// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief sytrf: cta, wg, blocked, vendor. `evidence: docs/perf/sytrf.md` @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::sytrf {

struct Cta : select::NoFields<"cta"> {};        ///< sytrf_cta_dispatch: one sub-group per matrix, \f$n \le 32\f$, local memory
struct Wg : select::NoFields<"wg"> {};          ///< sytrf_wg_dispatch: one work-group per matrix, unblocked, any n
struct Blocked : select::NoFields<"blocked"> {};  ///< sytrf_blocked_dispatch: ?lasyf panels + the public gemm, any n
struct Vendor : select::NoFields<"vendor"> {};  ///< backend::sytrf_vendor: cuSOLVER ?sytrf per item, LAPACKE ?sytrf

/// natives: natives_run_on, sub-group 32, homogeneous; on NETLIB only in a vendor-free build
using SytrfChoice = std::variant<Cta, Wg, Blocked, Vendor>;

template <class Scalar>  /// Every compiled choice, once, in fallback order (§5.5).
constexpr auto candidates() { return select::all_of<SytrfChoice>(); }

inline constexpr std::array<std::string_view, 2> kLastResort{"wg", "vendor"};

inline constexpr select::OpSpec spec{Op::sytrf, select::Lib::solver, select::Rules{kLastResort}};

}  // namespace batchlas::ops::sytrf
