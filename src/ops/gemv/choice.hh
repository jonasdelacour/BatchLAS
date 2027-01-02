// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief gemv: cta, direct, vendor. evidence: docs/perf/gemv.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::gemv {

struct Cta : select::NoFields<"cta"> {};        ///< ops::gemv::gemv_native_cta, sub-group per output; Trans/ConjTrans
struct Direct : select::NoFields<"direct"> {};  ///< ops::gemv::gemv_native_direct, item per output; every device
struct Split : select::NoFields<"split"> {};    ///< ops::gemv::gemv_native_split, a row's columns over several items; NoTrans
struct Vendor : select::NoFields<"vendor"> {};  ///< backend::gemv_vendor; any shape, needs the library

using GemvChoice = std::variant<Cta, Direct, Split, Vendor>;  ///< fieldless: body and segment width W derived in the drivers

template <typename Scalar>  /// Every compiled choice, in fallback order.
constexpr auto candidates() { return select::all_of<GemvChoice>(); }

/// can_run's device terms (host-callable for tests). Cta body 3 is reqd_sub_group_size(32).
inline bool device_allows(const GemvChoice& c, const select::Device& d, bool transposed) {
    if (std::holds_alternative<Cta>(c)) return d.is_gpu && d.has_sg32 && transposed;
    if (std::holds_alternative<Split>(c)) return d.is_gpu && !transposed;
    if (std::holds_alternative<Vendor>(c)) return d.has_vendor;
    return true;
}

inline constexpr std::array<std::string_view, 2> last_resort{"vendor", "direct"};  ///< CPU: vendor, else direct (no GPU gate)
inline constexpr select::OpSpec spec{Op::gemv, select::Lib::level3, {last_resort}};  ///< op, vendor library, rules

// Rule keys: trans (ConjTrans folds to T), out and red (the lengths of y and x), batch.

}  // namespace batchlas::ops::gemv
