// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief symm: mirror, expand, vendor. evidence: docs/perf/level3.md @ingroup api_selection_ops

#include <src/ops/symm/mirror_tile.hh>
#include <src/select/select.hh>

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>
#include <variant>

namespace batchlas::ops::symm {

struct Mirror : select::NoFields<"mirror"> {};  ///< wide v2's gemm tile staging A's named triangle; no scratch
struct Expand : select::NoFields<"expand"> {};  ///< expand_mirrored into scratch + the public gemm; scratch must fit
struct Vendor : select::NoFields<"vendor"> {};  ///< backend::symm_vendor (cublas?symm / cblas_?symm loop)

using SymmChoice = std::variant<Mirror, Expand, Vendor>;  ///< fieldless: the tiles and the gemm derived; native: GPU

template <typename Scalar>  /// Every compiled choice, in fallback order (§5.5): the scratch-free mirror, expand, vendor.
constexpr auto candidates() { return select::all_of<SymmChoice>(); }

inline constexpr std::array<std::string_view, 3> last_resort{"mirror", "expand", "vendor"};  ///< nothing in the row runs
inline constexpr select::OpSpec spec{Op::symm, select::Lib::level3, {last_resort}};  ///< op, vendor library, rules

// Rule keys: form (sq, tall or wide), m, n (C's extents), batch.

/// sq if \f$2 \min \ge \max\f$, else tall (\f$a > 2b\f$) or wide: the form key.
inline std::string_view form_of(std::int64_t a, std::int64_t b) {
    return 2 * std::min(a, b) >= std::max(a, b) ? "sq" : (a > 2 * b ? "tall" : "wide");
}

inline constexpr std::int64_t kMaxGridBatch = 65535;  ///< expand_mirrored puts the batch in SYCL dim 0 = CUDA grid z
inline constexpr int kExpandWg = 256;  ///< expand_mirrored's work-group: kMirrorGroupCols x kMirrorTile

}  // namespace batchlas::ops::symm
