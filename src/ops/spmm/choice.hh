// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief spmm: direct, vendor. evidence: docs/perf/spmm.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::spmm {

struct Direct : select::NoFields<"direct"> {};  ///< ops::spmm::spmm_native_csr: CSR only, no GPU gate (native_cpu too)
struct Vendor : select::NoFields<"vendor"> {};  ///< backend::spmm_vendor (cuSPARSE, rocSPARSE, netlib) less known-defect shapes

using SpmmChoice = std::variant<Direct, Vendor>;  ///< fieldless: body (by transA), column block, pair load derived

template <typename Scalar>  /// Every compiled choice, in fallback order (§5.5).
constexpr auto candidates() { return select::all_of<SpmmChoice>(); }

inline constexpr std::array<std::string_view, 2> last_resort{"vendor", "direct"};  ///< vendor: every format
inline constexpr select::OpSpec spec{Op::spmm, select::Lib::sparse, {last_resort}};  ///< op, library, rules

}  // namespace batchlas::ops::spmm
