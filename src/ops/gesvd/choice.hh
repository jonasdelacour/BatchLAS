// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief gesvd: jacobi, cta, blocked, vendor. evidence: docs/perf/gesvd.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <variant>

namespace batchlas::ops::gesvd {

struct Jacobi : select::NoFields<"jacobi"> {};    ///< gesvdj_cta: one-sided Jacobi, \f$\max(m, n) \le 64\f$, not Hermitian
struct Cta : select::NoFields<"cta"> {};          ///< gesvd_cta: normal equations + syev_cta, \f$\max(m, n) \le 32\f$, not thin
struct Blocked : select::NoFields<"blocked"> {};  ///< gesvd_blocked: bidiagonalisation + bdsdc, or syev_blocked (Lower)
struct Vendor : select::NoFields<"vendor"> {};    ///< backend::gesvd_vendor; needs the solver library

using GesvdChoice = std::variant<Jacobi, Cta, Blocked, Vendor>;  ///< jacobi, cta need a GPU; blocked any native device; cta, blocked: complex only if Hermitian

template <typename Scalar>  /// Every compiled choice, in fallback order (§5.5): native first, vendor last.
constexpr auto candidates() { return select::all_of<GesvdChoice>(); }

inline constexpr select::OpSpec spec{Op::gesvd, select::Lib::solver};  ///< last resort (§5.5): blocked, vendor

// Rule keys: herm (N, L or U), vec (none, all or thin, from the canonical jobs), m, n.

}  // namespace batchlas::ops::gesvd
