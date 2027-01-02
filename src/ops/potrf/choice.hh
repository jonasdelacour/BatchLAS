// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief potrf: tiny, cta, lpanel:panel, blocked, tiled, vendor. evidence: docs/perf/potrf.md @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <complex>
#include <string_view>
#include <type_traits>
#include <variant>

namespace batchlas::ops::potrf {

struct Tiny : select::NoFields<"tiny"> {};  ///< potrf_tiny_dispatch: registers; \f$n \le\f$ potrf_tiny_max_n, max_wg \f$\ge 64\f$
struct Cta : select::NoFields<"cta"> {};    ///< potrf_cta_dispatch: whole matrix in SLM; \f$n \le\f$ the CTA SLM ceiling
/// potrf_lpanel_dispatch: SLM-resident panels; Lower only, \f$n \le\f$ the LPanel SLM ceiling for `panel`.
struct Lpanel {
    int panel = 8;  ///< potrf_lpanel_dispatch's nb_hint; 16 is instantiated for float only
    static constexpr std::string_view name = "lpanel";
    static constexpr std::array<std::string_view, 1> fields{"panel"};
    std::array<int, 1> values() const { return {panel}; }
    static Lpanel from(std::array<int, 1> v) { return {v[0]}; }
    bool operator==(const Lpanel&) const = default;
};
struct Blocked : select::NoFields<"blocked"> {};  ///< potrf_blocked_dispatch + gemm/trsm, Lower; nb/W: PotrfBlockedConst + env
struct Tiled : select::NoFields<"tiled"> {};      ///< potrf_tiled_dispatch: two launches per 32 columns, for a few large matrices; Lower
struct Vendor : select::NoFields<"vendor"> {};    ///< backend::potrf_vendor; needs the solver library

/// natives need select::natives_run_on (a GPU, or a vendor-free host), sub-group 32, \f$n \ge 1\f$
using PotrfChoice = std::variant<Tiny, Cta, Lpanel, Blocked, Tiled, Vendor>;

/// Every compiled choice, once, in fallback order (§5.5): simpler first, vendor last.
template <typename Scalar>
constexpr auto candidates() {
    if constexpr (std::is_same_v<Scalar, float>)
        return std::array<PotrfChoice, 7>{Tiny{}, Cta{}, Lpanel{8}, Lpanel{16}, Blocked{}, Tiled{}, Vendor{}};
    else
        return std::array<PotrfChoice, 6>{Tiny{}, Cta{}, Lpanel{8}, Blocked{}, Tiled{}, Vendor{}};
}

inline constexpr select::OpSpec spec{Op::potrf, select::Lib::solver};  ///< default last resort: blocked, vendor

}  // namespace batchlas::ops::potrf
