// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief geqrf: tiny, cta, blocked, vendor. evidence: docs/perf/qr.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <cstdint>
#include <string_view>
#include <variant>

namespace batchlas::ops::geqrf {

struct Tiny : select::NoFields<"tiny"> {};        ///< geqrf_tiny_dispatch: square, registers, \f$n \le\f$ the tiny ceiling
struct Cta : select::NoFields<"cta"> {};          ///< geqrf_cta_dispatch: the whole panel in SLM (geqrf_cta_fits)
struct Blocked : select::NoFields<"blocked"> {};  ///< geqrf_blocked_dispatch + the public gemm, any \f$m \times n\f$
struct Vendor : select::NoFields<"vendor"> {};    ///< backend::geqrf_vendor; needs the factorization library

using GeqrfChoice = std::variant<Tiny, Cta, Blocked, Vendor>;  ///< fieldless: buckets, packing, nb, leaf derived

/// Every compiled choice, once, in fallback order (§5.5): narrowest first, vendor last.
template <typename Scalar>
constexpr auto candidates() { return select::all_of<GeqrfChoice>(); }

inline constexpr select::OpSpec spec{Op::geqrf, select::Lib::factorization};  ///< last resort (§5.5): blocked, vendor

// Rule keys: form (sq, tall for m > n, wide for m < n), n, aspect.

template <typename Int>  /// The aspect key: \f$\max(m, n) / \min(m, n)\f$, 1 for an empty view.
constexpr std::int64_t aspect_of(Int m, Int n) {
    const std::int64_t lo = m < n ? m : n, hi = m < n ? n : m;
    return lo < 1 ? 1 : hi / lo;
}

}  // namespace batchlas::ops::geqrf
