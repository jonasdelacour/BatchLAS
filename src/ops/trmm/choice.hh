// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief trmm: triangular, expand, vendor. evidence: docs/perf/level3.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <cstdint>
#include <string_view>
#include <variant>

namespace batchlas::ops::trmm {

struct Triangular : select::NoFields<"triangular"> {};  ///< trmm_triangular_tiles: Side::Left; tile grid \f$\le 65535\f$
struct Expand : select::NoFields<"expand"> {};          ///< expand_triangular + the public gemm; scratch must fit
struct Vendor : select::NoFields<"vendor"> {};          ///< backend::trmm_vendor (cublas?trmm loop)

using TrmmChoice = std::variant<Triangular, Expand, Vendor>;  ///< row tile (trmm_row_tile) derived; natives: CUDA GPU

template <typename Scalar>  /// Every compiled choice, in fallback order (§5.5): triangular, expand, vendor.
constexpr auto candidates() { return select::all_of<TrmmChoice>(); }

inline constexpr std::array<std::string_view, 3> last_resort{"expand", "triangular", "vendor"};  ///< nothing runs
// §5.5: Expand serves both sides, Triangular Left only.
inline constexpr select::OpSpec spec{Op::trmm, select::Lib::level3, {last_resort}};  ///< op, vendor library, rules

inline constexpr std::int64_t kMaxGridBatch = 65535;  ///< both natives: batch in grid z; 65536 throws
inline constexpr std::int64_t kMaxGridTiles = 65535;  ///< triangular: row \f$\times\f$ column tiles in grid y
inline constexpr int kNativeWg = 256;  ///< widest native work-group: the 128-row tile, the expansion

// Rule keys: side, order (A's), q (B.cols() for Left, B.rows() for Right), batch.

}  // namespace batchlas::ops::trmm
