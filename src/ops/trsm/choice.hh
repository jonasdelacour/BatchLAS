// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief trsm: cta, sg_left, blocked, vendor. evidence: docs/perf/trsm.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::trsm {

struct Cta : select::NoFields<"cta"> {};          ///< trsm_native_v1_dispatch, \f$\mathit{order} \le 32\f$
struct SgLeft : select::NoFields<"sg_left"> {};   ///< trsm_native_sg_left_dispatch: Left, \f$\mathit{order} \le 32\f$, sg 32
struct Blocked : select::NoFields<"blocked"> {};  ///< trsm_native_blocked + the public gemm, any order
struct Vendor : select::NoFields<"vendor"> {};    ///< backend::trsm_vendor; needs the level-3 library

using TrsmChoice = std::variant<Cta, SgLeft, Blocked, Vendor>;  ///< fieldless: buckets, wg ladder, outer block derived

template <typename Scalar>  /// Every compiled choice, once, in fallback order (§5.5): native first, vendor last.
constexpr auto candidates() { return select::all_of<TrsmChoice>(); }

inline constexpr select::OpSpec spec{Op::trsm, select::Lib::level3};  ///< last resort (§5.5): blocked, vendor (CPU)

// Rule keys: side, trans (ConjTrans folds to T), order (A's), q (B.cols() for Left, B.rows() for Right), batch.

}  // namespace batchlas::ops::trsm
