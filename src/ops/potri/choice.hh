// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief potri: cta, blocked:nb, vendor.
/// `evidence: docs/perf/potri.md#potri-selection` @ingroup api_selection_ops

#include <src/select/select.hh>

#include <array>
#include <string_view>
#include <type_traits>
#include <variant>

namespace batchlas::ops::potri {

struct Cta : select::NoFields<"cta"> {};  ///< ops::potri::potri_cta: trtri + lauum in local memory, one launch
/// LAPACK's blocked trtri then lauum: the CTA kernel on the \f$nb \times nb\f$ diagonal blocks, public trmm, gemm and herk/syrk.
struct Blocked {
    int nb = 64;  ///< diagonal block order; the CTA kernel must hold one block
    static constexpr std::string_view name = "blocked";
    static constexpr std::array<std::string_view, 1> fields{"nb"};
    std::array<int, 1> values() const { return {nb}; }
    static Blocked from(std::array<int, 1> v) { return {v[0]}; }
    bool operator==(const Blocked&) const = default;
};

struct Vendor : select::NoFields<"vendor"> {};  ///< backend::potri_vendor: LAPACKE ?potri per item, on the host only

using PotriChoice = std::variant<Cta, Blocked, Vendor>;

// Fallback order (§5.5): cta first, vendor last; nb = 128 for float only; nb = 32 for complex only: on 32
// KiB of local memory (Apple) its CTA ceiling is under 64, and nothing else serves n above it.
template <class Scalar>
constexpr auto candidates() {
    if constexpr (std::is_same_v<Scalar, float>)
        return std::array<PotriChoice, 4>{Cta{}, Blocked{64}, Blocked{128}, Vendor{}};
    else if constexpr (std::is_same_v<Scalar, double>)
        return std::array<PotriChoice, 3>{Cta{}, Blocked{64}, Vendor{}};
    else
        return std::array<PotriChoice, 4>{Cta{}, Blocked{64}, Blocked{32}, Vendor{}};
}

/// The CPU (no rules) takes the library first, then the one-launch kernel.
inline constexpr std::array<std::string_view, 3> last_resort{"vendor", "cta", "blocked"};
inline constexpr select::OpSpec spec{Op::potri, select::Lib::solver, {last_resort}};

}  // namespace batchlas::ops::potri
