// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief getrf: tiny, cta, blocked, vendor. evidence: docs/perf/lu.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::getrf {

struct Tiny : select::NoFields<"tiny"> {};        ///< getrf_tiny_dispatch: register-resident, \f$n \le 32\f$ (cdouble 16)
struct Cta : select::NoFields<"cta"> {};          ///< getrf_cta_dispatch: SLM-resident panel, \f$n \le\f$ the SLM ceiling
struct Blocked : select::NoFields<"blocked"> {};  ///< getrf_blocked_dispatch + the public gemm and trsm
struct Vendor : select::NoFields<"vendor"> {};    ///< backend::getrf_vendor (cuBLAS / rocSOLVER / LAPACKE)

using GetrfChoice = std::variant<Tiny, Cta, Blocked, Vendor>;  ///< natives: GPU, sub-group 32, square, not NETLIB

template <typename Scalar>  /// Every compiled choice, once, in fallback order (§5.5).
constexpr auto candidates() { return select::all_of<GetrfChoice>(); }

inline constexpr select::OpSpec spec{Op::getrf, select::Lib::factorization};  ///< §5.5: blocked, then vendor (CPU)

}  // namespace batchlas::ops::getrf
