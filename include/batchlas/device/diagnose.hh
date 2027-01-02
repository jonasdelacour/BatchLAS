// SPDX-License-Identifier: MIT
#pragma once
/** @file
 * @brief Host-side diagnostics of the device API: tier names, the tier with_tier would pick and
 * why the others were rejected, and what a routine's `info` means.
 * @ingroup api_device_launch
 *
 * Nothing here runs in a kernel or changes one. `tier_name<Tier>()` and `tier_kind<Tier>()` are
 * constexpr spellings of a tier. `explain_tier<Routine, T>(device, n)` runs with_tier's selection
 * without instantiating a kernel and returns a TierChoice that prints as a readable explanation.
 * `describe_info<Routine>(info)` decodes an `info` value per the routine's contract, and
 * `check_info<Routine>(infos)` scans a batch of them after a launch.
 */

#include <algorithm>
#include <cstddef>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <batchlas/device/core.hh>
#include <batchlas/device/exec.hh>
#include <batchlas/device/tier.hh>
#include <batchlas/device/workspace.hh>
#include <batchlas/error.hh>

namespace batchlas::device {

namespace detail {
template <std::size_t N> struct diag_fixed_str {
    char s[N]{};
};
constexpr std::string_view diag_strip_ns(std::string_view s) {
    constexpr std::string_view ns = "batchlas::device::";
    return s.substr(0, ns.size()) == ns ? s.substr(ns.size()) : s;
}
// The compiler's spelling of A (clang and GCC); a tier's Alg has no name member to read.
template <class A> constexpr std::string_view diag_type_name() {
#if defined(__clang__) || defined(__GNUC__)
    const std::string_view f = __PRETTY_FUNCTION__;
    const std::size_t b = f.find("A = ") + 4;
    return diag_strip_ns(f.substr(b, f.find_first_of(";]", b) - b));
#else
    return "Alg";
#endif
}
constexpr std::size_t diag_digits(int v) {
    std::size_t d = v < 0 ? 2 : 1;
    for (v = v < 0 ? -v : v; v >= 10; v /= 10) ++d;
    return d;
}
template <class Tier> constexpr std::string_view diag_kind() {
    if constexpr (tier::is_reg_v<Tier>) return "Reg";
    else if constexpr (tier::is_cta_v<Tier>) return "Cta";
    else if constexpr (tier::is_blocked_v<Tier>) return "Blocked";
    else if constexpr (tier::is_upto_v<Tier>) return "upto";
    else static_assert(sizeof(Tier) == 0, "tier_name: not a tier::Reg, Cta, Blocked or upto");
}
template <class Tier> constexpr int diag_order() {
    if constexpr (tier::is_blocked_v<Tier>) return Tier::nb;
    else return Tier::n_max;
}
template <class Tier> constexpr std::string_view diag_extra() {
    if constexpr (tier::is_reg_v<Tier>) return Tier::exact ? "true" : "";
    else if constexpr (tier::is_cta_v<Tier> || tier::is_blocked_v<Tier>) {
        if constexpr (std::is_same_v<typename Tier::alg_type, alg::Default>) return "";
        else return diag_type_name<typename Tier::alg_type>();
    } else return "";
}
template <class Tier> constexpr std::size_t diag_name_size() {
    const std::size_t x = diag_extra<Tier>().size();
    return diag_kind<Tier>().size() + 1 + diag_digits(diag_order<Tier>()) + (x ? x + 2 : 0) + 1;
}
template <class Tier> constexpr diag_fixed_str<diag_name_size<Tier>() + 1> diag_build_name() {
    diag_fixed_str<diag_name_size<Tier>() + 1> r{};
    std::size_t i = 0;
    auto put = [&](std::string_view s) {
        for (char c : s) r.s[i++] = c;
    };
    put(diag_kind<Tier>());
    put("<");
    int v = diag_order<Tier>();
    if (v < 0) put("-"), v = -v;
    char buf[12]{};
    int nd = 0;
    do buf[nd++] = static_cast<char>('0' + v % 10);
    while ((v /= 10) > 0);
    while (nd > 0) r.s[i++] = buf[--nd];
    if (!diag_extra<Tier>().empty()) put(", "), put(diag_extra<Tier>());
    put(">");
    return r;
}
template <class Tier> inline constexpr auto diag_name_v = diag_build_name<Tier>();
}  // namespace detail

/// @brief The tier's spelling, e.g. "Reg<8>", "Cta<64>", "Blocked<32>", "Blocked<32, alg::LeftLooking>".
/// @ingroup api_device_launch
///
/// A null-terminated string in static storage: no allocation, usable in a constant expression and
/// in a with_tier callable (`tier = device::tier_name<Tier>();`). The Alg argument appears only
/// when it is not `alg::Default`, and Reg's Exact only when true.
/// @tparam Tier a tier::Reg, tier::Cta, tier::Blocked or tier::upto
/// @return the spelling
template <class Tier> constexpr const char* tier_name() { return detail::diag_name_v<Tier>.s; }

/// @brief The tier's kind: "Reg", "Cta", "Blocked" or "upto".
/// @ingroup api_device_launch
/// @tparam Tier a tier::Reg, tier::Cta, tier::Blocked or tier::upto
/// @return the kind, a string literal
template <class Tier> constexpr const char* tier_kind() { return detail::diag_kind<Tier>().data(); }

/// @brief Why with_tier skipped a tier: bits of TierCheck::reasons.
/// @ingroup api_device_launch
enum class TierReject : unsigned {
    None = 0,
    Bound = 1,  ///< n is above the tier's own bound (N of Reg<N> or Cta<N>).
    Admits = 2,  ///< tier_info's `admits(n)` is false (e.g. n < 1, or Reg<N, true> with n != N).
    Fp64 = 4,  ///< A double or complex<double> tier on a device without fp64.
    WorkGroup = 8,  ///< `wg_size` is above the device's maximum work-group size.
    SubGroup = 16,  ///< The device does not offer the tier's `sg_size`.
    LocalMem = 32,  ///< `per_group` local slices do not fit the device's local memory.
    /// with_tier's predicate disagrees with this header's reading of it: tier.hh changed.
    Unexplained = 64,
};

/// @brief One tier of an explain_tier call: its shape, whether it was chosen, and why not.
/// @ingroup api_device_launch
struct TierCheck {
    /// @brief Where the tier stands: rejected before the choice, chosen, or after the choice.
    enum class Status { Rejected, Chosen, NotTried };
    const char* tier = "";  ///< tier_name of the tier.
    const char* kind = "";  ///< tier_kind of the tier.
    Status status = Status::NotTried;  ///< Rejected, Chosen or NotTried.
    unsigned reasons = 0;  ///< TierReject bits; 0 unless Rejected.
    std::string why;  ///< The reasons in words; empty unless Rejected.
    int n_max = -1;  ///< The tier's bound; -1 for any n.
    std::string executor;  ///< The executor type of one matrix, e.g. "WorkGroup<64, 32>".
    int wg_size = 0;  ///< Work-items per work-group.
    int sg_size = 0;  ///< The sub-group size the kernel requires.
    int per_group = 0;  ///< Matrices per work-group.
    std::size_t local_needed = 0;  ///< `per_group * buffer_size(n).local_bytes`; 0 when not reached.
    std::size_t local_limit = 0;  ///< `DeviceLimits::local_mem_for(wg_size)`.
    /// @brief Whether `reasons` has bit r.
    /// @param r the reason
    /// @return true when the tier was rejected for r
    bool has(TierReject r) const { return (reasons & static_cast<unsigned>(r)) != 0; }
};

/// @brief What explain_tier found: the tier with_tier runs for (Routine, T, n) on a device, its
/// launch shape and workspace, and each listed tier's verdict.
/// @ingroup api_device_launch
///
/// Prints, with `operator<<` or to_string, as a multi-line explanation.
struct TierChoice {
    const char* routine = "";  ///< `Routine::name`.
    std::string scalar;  ///< The scalar type, e.g. "complex<float>".
    int n = 0;  ///< The order with_tier was asked for.
    DeviceLimits limits;  ///< The limits the choice was made on.
    bool ok = false;  ///< True when a tier admits n.
    const char* tier = "none";  ///< tier_name of the chosen tier, or "none".
    const char* kind = "none";  ///< tier_kind of the chosen tier, or "none".
    std::string executor;  ///< The chosen tier's executor type.
    int wg_size = 0;  ///< The chosen tier's work-group size.
    int sg_size = 0;  ///< The chosen tier's sub-group size.
    int per_group = 0;  ///< The chosen tier's matrices per work-group.
    WorkspaceSize workspace{};  ///< One matrix's workspace in the chosen tier at the given extents.
    std::vector<TierCheck> tiers;  ///< Every listed tier, in with_tier's order.
    std::string error;  ///< When no tier admits n: the message with_tier throws; else empty.
    /// @brief ok.
    explicit operator bool() const { return ok; }
};

namespace detail {
template <class E> struct diag_exec_name {
    static std::string get() { return std::string(diag_type_name<E>()); }
};
template <int WG, int SG> struct diag_exec_name<WorkGroup<WG, SG>> {
    static std::string get() { return "WorkGroup<" + std::to_string(WG) + ", " + std::to_string(SG) + ">"; }
};
template <int WG, int P, class O, int SG> struct diag_exec_name<Teams<WG, P, O, SG>> {
    static std::string get() { return "Teams<" + std::to_string(WG) + ", " + std::to_string(P) + ">"; }
};
template <int SG> struct diag_exec_name<SubGroup<SG>> {
    static std::string get() { return "SubGroup<" + std::to_string(SG) + ">"; }
};
template <int P, bool M, class Impl> struct diag_exec_name<Partition<P, M, Impl>> {
    static std::string get() {
        if constexpr (!std::is_same_v<Impl, sycl::sub_group>) return "SgpPartition<" + std::to_string(P) + ">";
        else return "Partition<" + std::to_string(P) + (M ? ", true>" : ">");
    }
};
template <> struct diag_exec_name<Thread> {
    static std::string get() { return "Thread"; }
};
template <Scope S, int SG> struct diag_exec_name<RtGroup<S, SG>> {
    static std::string get() { return S == Scope::Group ? "RtGroup<Scope::Group>" : "RtGroup<Scope::Sub>"; }
};

template <class T> std::string diag_scalar_name() {
    using R = typename Arith<T>::real_t;
    const char* r = std::is_same_v<R, float> ? "float" : std::is_same_v<R, double> ? "double" : "real";
    return Arith<T>::is_complex ? "complex<" + std::string(r) + ">" : std::string(r);
}

inline std::string diag_sizes_text(const std::vector<std::size_t>& v) {
    std::string s = "{";
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
    return s + "}";
}

// A faithful copy of detail::tier_fits (tier.hh) that names every failing test instead of
// answering bool; explain_tier checks it against tier_fits itself on every tier.
template <class Routine, class Tier, class T> TierCheck diag_check_tier(const DeviceLimits& lim, int n) {
    using I = tier_info<Routine, Tier, T>;
    TierCheck c;
    c.tier = tier_name<Tier>();
    c.kind = tier_kind<Tier>();
    c.n_max = Tier::n_max;
    c.executor = diag_exec_name<typename I::executor>::get();
    c.wg_size = I::wg_size;
    c.sg_size = I::sg_size;
    c.per_group = I::per_group;
    c.local_limit = lim.local_mem_for(static_cast<std::size_t>(I::wg_size));
    std::vector<std::string> why;
    auto reject = [&](TierReject r, std::string w) {
        c.reasons |= static_cast<unsigned>(r);
        why.push_back(std::move(w));
    };
    const std::string ns = std::to_string(n);
    const bool in_bound = bound_admits<Tier>(n), admitted = in_bound && I::admits(n);
    if (!in_bound) reject(TierReject::Bound, "n=" + ns + " is above the tier's bound " + std::to_string(Tier::n_max));
    else if (!admitted) reject(TierReject::Admits, "the routine does not run n=" + ns + " in this tier (tier_info::admits)");
    if (std::is_same_v<typename Arith<T>::real_t, double> && !lim.fp64) reject(TierReject::Fp64, "needs fp64, which the device lacks");
    if (static_cast<std::size_t>(I::wg_size) > lim.max_work_group_size)
        reject(TierReject::WorkGroup, "a work-group of " + std::to_string(I::wg_size) + " items is above the device's maximum " +
                                          std::to_string(lim.max_work_group_size));
    if (std::find(lim.sub_group_sizes.begin(), lim.sub_group_sizes.end(), static_cast<std::size_t>(I::sg_size)) == lim.sub_group_sizes.end())
        reject(TierReject::SubGroup, "sub-group size " + std::to_string(I::sg_size) + " is not among the device's " +
                                         diag_sizes_text(lim.sub_group_sizes));
    if (admitted) {
        c.local_needed = I::buffer_size(n).local_bytes * static_cast<std::size_t>(I::per_group);
        if (c.local_needed > c.local_limit)
            reject(TierReject::LocalMem, "needs " + std::to_string(c.local_needed) + " B of local memory (" +
                                             std::to_string(I::per_group) + " x " + std::to_string(c.local_needed / I::per_group) +
                                             " B), the device allows " + std::to_string(c.local_limit) + " B at a work-group of " +
                                             std::to_string(I::wg_size));
    }
    const bool fits = tier_fits<Routine, Tier, T>(lim, n);
    if (fits != (c.reasons == 0))
        reject(TierReject::Unexplained, std::string("with_tier's predicate says the tier ") + (fits ? "fits" : "does not fit") +
                                            ", which this explanation does not reproduce (tier.hh changed?)");
    c.status = fits ? TierCheck::Status::Chosen : TierCheck::Status::Rejected;
    for (std::size_t i = 0; i < why.size(); ++i) c.why += (i ? "; " : "") + why[i];
    return c;
}

template <class Routine, class T, class Tier, class... E> void diag_visit_explain(TierChoice& r, int n, const E&... extents) {
    if (r.ok) {
        TierCheck& c = r.tiers.emplace_back();
        c.tier = tier_name<Tier>();
        c.kind = tier_kind<Tier>();
        c.n_max = Tier::n_max;
        return;
    }
    TierCheck c = diag_check_tier<Routine, Tier, T>(r.limits, n);
    if (c.status == TierCheck::Status::Chosen) {
        using I = tier_info<Routine, Tier, T>;
        r.ok = true;
        r.tier = c.tier;
        r.kind = c.kind;
        r.executor = c.executor;
        r.wg_size = c.wg_size;
        r.sg_size = c.sg_size;
        r.per_group = c.per_group;
        if constexpr (sizeof...(E) == 0) r.workspace = I::buffer_size(n);
        else r.workspace = I::buffer_size(extents...);
    }
    r.tiers.push_back(std::move(c));
}
template <class Routine, class T, class... Tiers, class... E>
void diag_explain_list(TierChoice& r, int n, tier::list<Tiers...>, const E&... extents) {
    (diag_visit_explain<Routine, T, Tiers>(r, n, extents...), ...);
}
}  // namespace detail

/// @brief Host side: the tier with_tier would run Routine in for scalar T at order n, and why
/// each tier before it was rejected, without instantiating any kernel.
/// @ingroup api_device_launch
///
/// The verdict on each tier is with_tier's own predicate, tried in the same order, so the chosen
/// tier is with_tier's. The workspace is the chosen tier's `buffer_size(extents...)`, or
/// `buffer_size(n)` when no extents are given. When no tier admits n, `ok` is false and `error`
/// holds the message with_tier would throw; nothing is thrown.
/// @tparam Routine a routine tag from device::routine
/// @tparam T the scalar type
/// @tparam List the tiers to try, in order (default: the routine's tiers_t)
/// @tparam E the extent types, as the routine's tier_info::buffer_size takes them
/// @param lim the device limits
/// @param n the order with_tier is asked for
/// @param extents the problem's extents for the workspace (n, or m and n, or n and nrhs, ...)
/// @return the TierChoice
template <class Routine, class T, class List = tiers_t<Routine, T>, class... E>
TierChoice explain_tier(const DeviceLimits& lim, int n, E... extents) {
    TierChoice r;
    r.routine = Routine::name;
    r.scalar = detail::diag_scalar_name<T>();
    r.n = n;
    r.limits = lim;
    detail::diag_explain_list<Routine, T>(r, n, List{}, extents...);
    if (!r.ok) r.error = std::string(Routine::name) + ": no device tier admits n=" + std::to_string(n);
    return r;
}
/// @brief Host side: explain_tier on the limits of device d (DeviceLimits::of(d)).
/// @ingroup api_device_launch
/// @tparam Routine a routine tag from device::routine
/// @tparam T the scalar type
/// @tparam List the tiers to try, in order (default: the routine's tiers_t)
/// @tparam E the extent types
/// @param d the device
/// @param n the order with_tier is asked for
/// @param extents the problem's extents for the workspace
/// @return the TierChoice
template <class Routine, class T, class List = tiers_t<Routine, T>, class... E>
TierChoice explain_tier(const sycl::device& d, int n, E... extents) {
    return explain_tier<Routine, T, List>(DeviceLimits::of(d), n, extents...);
}

/// @brief Prints a TierChoice: a summary line, the device limits, then one line per tier.
/// @ingroup api_device_launch
/// @param os the stream
/// @param c the choice
/// @return os
inline std::ostream& operator<<(std::ostream& os, const TierChoice& c) {
    os << c.routine << "<" << c.scalar << "> at n=" << c.n << ": ";
    if (c.ok) os << c.tier << " on " << c.executor << "\n";
    else os << "no tier (" << c.error << ")\n";
    const DeviceLimits& l = c.limits;
    os << "  device: " << l.local_mem_bytes << " B local memory";
    if (l.local_scratch_per_item) os << " less " << l.local_scratch_per_item << " B per item";
    os << ", sub-group sizes " << detail::diag_sizes_text(l.sub_group_sizes) << ", max work-group " << l.max_work_group_size
       << (l.fp64 ? ", fp64" : ", no fp64") << "\n";
    std::size_t w = 4;
    for (const TierCheck& t : c.tiers) w = std::max(w, std::string_view(t.tier).size());
    for (const TierCheck& t : c.tiers) {
        os << "  " << t.tier << std::string(w + 2 - std::string_view(t.tier).size(), ' ');
        if (t.status == TierCheck::Status::Rejected) os << "rejected: " << t.why << "\n";
        else if (t.status == TierCheck::Status::NotTried) os << "not tried\n";
        else
            os << "chosen: " << t.executor << ", wg " << t.wg_size << ", sg " << t.sg_size << ", " << t.per_group
               << (t.per_group == 1 ? " matrix" : " matrices") << " per work-group; workspace per matrix " << c.workspace.local_bytes
               << " B local, " << c.workspace.global_bytes << " B global\n";
    }
    if (c.tiers.empty()) os << "  (the tier list is empty)\n";
    return os;
}
/// @brief The text `operator<<` prints for a TierChoice.
/// @ingroup api_device_launch
/// @param c the choice
/// @return the multi-line explanation
inline std::string to_string(const TierChoice& c) {
    std::ostringstream s;
    s << c;
    return s.str();
}

namespace detail {
enum class DiagRule { Executor, FirstMatrix, Lapack, NoArgs };
struct DiagArg {
    int code;
    const char* arg;
    const char* why;
};
struct DiagInfoTable {
    std::string_view name;
    DiagRule rule;
    const char* positive;  // "{k}" is replaced by info; nullptr: no positive value
    std::span<const DiagArg> args;
    const char* positive_cta = nullptr;
    const char* positive_blocked = nullptr;
};
inline constexpr const char* kDiagPotrfPos = "the leading minor of order {k} is not positive definite: a pivot <= 0 or NaN";
inline constexpr DiagArg kDiagChol[] = {{-2, "A", "not square, or n above the tier's bound"},
                                    {-3, "ws", "ws.local is null or not 16-byte aligned (Cta and Blocked tiers)"}};
inline constexpr DiagArg kDiagPotrs[] = {{-2, "A", "not square"},
                                     {-3, "B", "does not have n rows"},
                                     {-4, "ws", "ws.local is null or not 16-byte aligned"}};
inline constexpr DiagArg kDiagPotri[] = {{-2, "A", "not square"}, {-3, "ws", "ws.local or ws.global is null or not 16-byte aligned"}};
inline constexpr DiagArg kDiagSytrf[] = {
    {-1, "the executor", "its run-time width is not whole 32-wide sub-groups, or is wider than Blocked<1>'s 256 items"},
    {-2, "N", "A is not square, or n is outside the tier"},
    {-4, "LDA", "A's leading dimension is less than max(1, n)"}};
inline constexpr DiagArg kDiagSytrs[] = {
    {-1, "the executor", "its run-time width is not whole 32-wide sub-groups, or is wider than Blocked<1>'s 256 items"},
    {-2, "N", "A is not square, or n is outside the tier"},
    {-5, "LDA", "A's leading dimension is less than max(1, n)"},
    {-7, "B", "B does not have n rows"},
    {-8, "LDB", "B's leading dimension is less than max(1, n)"}};
inline constexpr DiagArg kDiagGeqrf[] = {{-2, "tau", "shorter than min(m, n); nothing written"},
                                     {-3, "ws", "ws.global is null; nothing written"}};
inline constexpr DiagArg kDiagOrgqr[] = {{-1, "A", "m < n; nothing written"},
                                     {-2, "tau", "shorter than n; nothing written"},
                                     {-3, "ws", "ws.global is null; nothing written"}};
inline constexpr DiagArg kDiagOrmqr[] = {{-1, "A", "A's rows are not Q's order (C's rows for Side::Left, columns for Side::Right)"},
                                     {-2, "tau", "shorter than min(m, n) of A; nothing written"},
                                     {-4, "ws", "ws.global is null; nothing written"}};
inline constexpr DiagArg kDiagGebrd[] = {{-1, "A", "m < n; nothing written"}};
inline constexpr DiagArg kDiagOrmbr[] = {{-1, "A", "fewer rows than columns; nothing written"},
                                     {-3, "C", "C's order on side SD does not match A; nothing written"}};
inline constexpr DiagArg kDiagOrtho[] = {{-2, "A", "k exceeds the tier::Cta<N> bound N; A untouched"}};
inline constexpr DiagArg kDiagSyev[] = {{-2, "A", "not square, or n < 1, or n above the tier::Cta bound"}};
inline constexpr DiagArg kDiagSyevd[] = {{-2, "A", "not square, or n < 1"}};
inline constexpr DiagArg kDiagSteqr[] = {{-2, "d", "n < 1, or n above the tier::Cta bound"}};
inline constexpr DiagArg kDiagSygst[] = {{-2, "A", "not square, or n above the tier::Cta bound"}, {-3, "B", "smaller than n x n"}};
inline constexpr DiagArg kDiagSy2sb[] = {{-1, "A", "not square"},
                                     {-2, "AB", "fewer than kd + 1 rows, or not n columns"},
                                     {-3, "tau", "shorter than n - kd"},
                                     {-4, "kd", "kd < 0"}};
inline constexpr DiagArg kDiagSb2st[] = {{-1, "AB", "fewer than kd + 1 rows, or n above the tier::Cta bound"},
                                     {-2, "d", "shorter than n"},
                                     {-3, "e", "shorter than n - 1"},
                                     {-4, "tau", "shorter than n - 1"},
                                     {-5, "kd", "kd < 0"}};
inline constexpr DiagArg kDiagGesvd[] = {{-1, "A", "m or n is above the tier's N; nothing written"},
                                     {-2, "S", "holds fewer than min(m, n) values; nothing written"},
                                     {-3, "U", "the wrong shape for JU; nothing written"},
                                     {-4, "Vh", "the wrong shape for JVT; nothing written"}};
inline constexpr const char* kDiagQlPos = "the QL/QR iteration did not converge";
inline constexpr const char* kDiagQlCta = "the QL/QR iteration did not converge within the sweep cap (tier::Cta reports 1)";
inline constexpr const char* kDiagQlBlocked = "the QL/QR iteration did not converge: {k} off-diagonal entries are still nonzero";
inline constexpr const char* kDiagDcPos = "a secular equation root ran out of opts.max_sec_iter iterations, or a leaf did not converge";
inline constexpr DiagInfoTable kDiagTables[] = {
    {"potrf", DiagRule::Executor, kDiagPotrfPos, kDiagChol},
    {"potrs", DiagRule::Executor, nullptr, kDiagPotrs},
    {"posv", DiagRule::Executor, "the leading minor of order {k} is not positive definite; B is unchanged", kDiagPotrs},
    {"potri", DiagRule::Executor, "the factor's diagonal entry {k} is exactly zero, so A is singular; A is unchanged", kDiagPotri},
    {"trtri", DiagRule::Executor, "the diagonal entry {k} is exactly zero (Diag::NonUnit), so A is singular; A is unchanged", kDiagPotri},
    {"lauum", DiagRule::Executor, nullptr, kDiagPotri},
    {"getrf", DiagRule::NoArgs, "U({k}, {k}) is exactly zero: the factorization is complete, but U is singular", {}},
    {"getrs", DiagRule::NoArgs, nullptr, {}},
    {"gesv", DiagRule::NoArgs, "U({k}, {k}) is exactly zero, so A is singular and X is not meaningful", {}},
    {"getri", DiagRule::NoArgs, "U({k}, {k}) is exactly zero, so A is singular and its inverse is not meaningful", {}},
    {"inv", DiagRule::NoArgs, "U({k}, {k}) of the copy's LU factor is exactly zero, so Ainv is not meaningful", {}},
    {"sytrf", DiagRule::Lapack, "D({k}, {k}) is exactly zero: the factor is complete, but D is singular", kDiagSytrf},
    {"sytrs", DiagRule::Lapack, nullptr, kDiagSytrs},
    {"sysv", DiagRule::Lapack, "D({k}, {k}) is exactly zero, so A is singular; B is unchanged", kDiagSytrs},
    {"geqrf", DiagRule::FirstMatrix, nullptr, kDiagGeqrf},
    {"orgqr", DiagRule::FirstMatrix, nullptr, kDiagOrgqr},
    {"ormqr", DiagRule::FirstMatrix, nullptr, kDiagOrmqr},
    {"gebrd", DiagRule::FirstMatrix, nullptr, kDiagGebrd},
    {"ormbr", DiagRule::FirstMatrix, nullptr, kDiagOrmbr},
    {"ortho", DiagRule::Executor, "a Cholesky pass's Gram matrix is not positive definite (potrf's info {k}); A holds the previous pass", kDiagOrtho},
    {"syev", DiagRule::Executor, kDiagQlPos, kDiagSyev, kDiagQlCta, kDiagQlBlocked},
    {"syevd", DiagRule::Executor, kDiagDcPos, kDiagSyevd},
    {"sytrd", DiagRule::Executor, nullptr, kDiagSyev},
    {"steqr", DiagRule::Executor, kDiagQlPos, kDiagSteqr, kDiagQlCta, kDiagQlBlocked},
    {"stedc", DiagRule::NoArgs, kDiagDcPos, {}},
    {"stebz", DiagRule::NoArgs, nullptr, {}},
    {"stein", DiagRule::NoArgs, nullptr, {}},
    {"sygst", DiagRule::Executor, nullptr, kDiagSygst},
    {"sy2sb", DiagRule::FirstMatrix, nullptr, kDiagSy2sb},
    {"sb2st", DiagRule::FirstMatrix, nullptr, kDiagSb2st},
    {"ritz_values", DiagRule::NoArgs, nullptr, {}},
    {"gesvd", DiagRule::FirstMatrix, "the bidiagonal solver did not converge, or a singular value is NaN", kDiagGesvd},
    {"bdsqr", DiagRule::NoArgs, "the sweep reached maxit without converging, or a singular value is NaN", {}},
    {"bdsdc", DiagRule::NoArgs, "a secular equation root ran out of iterations", {}},
    {"spmm", DiagRule::NoArgs, nullptr, {}},
    {"iluk_apply", DiagRule::NoArgs, nullptr, {}},
    {"iluk_factorize", DiagRule::NoArgs, "row {k}'s pivot is unusable (zero, and no shift is set)", {}},
};
constexpr const DiagInfoTable* diag_find_table(std::string_view name) {
    for (const DiagInfoTable& t : kDiagTables)
        if (t.name == name) return &t;
    return nullptr;
}
inline const char* diag_rule_text(DiagRule r) {
    switch (r) {
        case DiagRule::Executor: return " (arguments counted from the executor: ex is 1)";
        case DiagRule::FirstMatrix: return " (arguments counted from the first matrix, not the executor)";
        case DiagRule::Lapack: return " (LAPACK's ?SYTRF/?SYTRS/?SYSV argument numbers, not positions in this call)";
        default: return "";
    }
}
inline std::string diag_with_k(std::string s, int k) {
    for (std::size_t p; (p = s.find("{k}")) != std::string::npos;) s.replace(p, 3, std::to_string(k));
    return s;
}
}  // namespace detail

/// @brief Host side: what `info` means for the routine named `routine` (its `Routine::name`).
/// @ingroup api_device_launch
///
/// 0 is success; a positive value is the routine's own failure with k substituted; a negative one
/// names the invalid argument by the numbering rule of the routine's family. A value the routine
/// never returns, and a routine with no table entry, get an honest generic message.
/// @param routine the routine's name, e.g. "potrf"
/// @param info the value the routine returned
/// @param kind the tier kind ("Reg", "Cta", "Blocked") where it refines the meaning, or empty
/// @return a message that opens with the routine's name
inline std::string describe_info(std::string_view routine, int info, std::string_view kind = {}) {
    using detail::DiagArg, detail::DiagRule, detail::diag_rule_text;
    const std::string name(routine), k = std::to_string(info);
    if (info == 0) return name + ": success (info 0)";
    const detail::DiagInfoTable* t = detail::diag_find_table(routine);
    if (!t) {
        if (info > 0) return name + ": info " + k + ", the routine's own failure at step " + k + " (no table entry here; see its reference)";
        return name + ": argument " + std::to_string(-info) + " is invalid (no table entry here; the numbering is per family, see its reference)";
    }
    if (info > 0) {
        const char* p = kind == "Cta" && t->positive_cta ? t->positive_cta : kind == "Blocked" && t->positive_blocked ? t->positive_blocked : t->positive;
        if (!p) return name + ": info " + k + " is not a value " + name + " returns (it reports no failure of its own)";
        return name + ": " + detail::diag_with_k(p, info) + " (info " + k + ")";
    }
    if (t->rule == DiagRule::NoArgs) return name + ": info " + k + " is not a value " + name + " returns (" + name + " checks no arguments)";
    for (const DiagArg& a : t->args)
        if (a.code == info)
            return name + ": argument " + std::to_string(-info) + " (" + a.arg + ") is invalid: " + a.why + diag_rule_text(t->rule);
    return name + ": argument " + std::to_string(-info) + " is invalid, though " + name + " documents no info " + k + diag_rule_text(t->rule);
}
/// @brief Host side: what `info` means for Routine, refined by Tier where the meaning depends on
/// it (syev's and steqr's positive values).
/// @ingroup api_device_launch
/// @tparam Routine a routine tag from device::routine
/// @tparam Tier the tier the routine ran in, or void when unknown
/// @param info the value the routine returned
/// @return a message that opens with the routine's name
template <class Routine, class Tier = void> std::string describe_info(int info) {
    if constexpr (std::is_void_v<Tier>) return describe_info(Routine::name, info);
    else return describe_info(Routine::name, info, tier_kind<Tier>());
}

/// @brief The result of check_info: whether every matrix of a batch returned 0, and the first
/// failure.
/// @ingroup api_device_launch
struct InfoCheck {
    const char* routine = "";  ///< `Routine::name`.
    bool ok = true;  ///< True when every info is 0.
    int batch = 0;  ///< The number of infos scanned.
    int failures = 0;  ///< How many are nonzero.
    int first = -1;  ///< The first matrix with a nonzero info, or -1.
    int info = 0;  ///< Its info.
    int first_negative = -1;  ///< The first matrix with a negative info (an invalid argument), or -1.
    int negative_info = 0;  ///< Its info.
    /// @brief ok.
    explicit operator bool() const { return ok; }
    /// @brief The failure in words: describe_info of the first negative info if any, else of the
    /// first failure, with its matrix and the failure count; "<routine>: all n infos are 0" when ok.
    /// @return a message that opens with the routine's name
    std::string message() const {
        if (ok) return std::string(routine) + ": all " + std::to_string(batch) + " infos are 0";
        const bool neg = first_negative >= 0;
        return describe_info(routine, neg ? negative_info : info) + " [matrix " + std::to_string(neg ? first_negative : first) +
               "; " + std::to_string(failures) + " of " + std::to_string(batch) + " matrices failed]";
    }
};

/// @brief Prints InfoCheck::message().
/// @ingroup api_device_launch
/// @param os the stream
/// @param r the check
/// @return os
inline std::ostream& operator<<(std::ostream& os, const InfoCheck& r) { return os << r.message(); }

/// @brief Host side: scans a batch's infos, as copied back after a launch.
/// @ingroup api_device_launch
/// @tparam Routine a routine tag from device::routine
/// @param infos one info per matrix, host-readable
/// @return the InfoCheck
template <class Routine> InfoCheck check_info(std::span<const int> infos) {
    InfoCheck r;
    r.routine = Routine::name;
    r.batch = static_cast<int>(infos.size());
    for (std::size_t b = 0; b < infos.size(); ++b) {
        if (infos[b] == 0) continue;
        if (r.failures++ == 0) r.first = static_cast<int>(b), r.info = infos[b];
        if (infos[b] < 0 && r.first_negative < 0) r.first_negative = static_cast<int>(b), r.negative_info = infos[b];
    }
    r.ok = r.failures == 0;
    return r;
}
/// @brief Host side: check_info over `batch` infos at `infos`.
/// @ingroup api_device_launch
/// @tparam Routine a routine tag from device::routine
/// @param infos one info per matrix, host-readable
/// @param batch the number of matrices
/// @return the InfoCheck
template <class Routine> InfoCheck check_info(const int* infos, int batch) {
    return check_info<Routine>(std::span<const int>(infos, static_cast<std::size_t>(batch > 0 ? batch : 0)));
}
/// @brief Host side: check_info, throwing when any info is nonzero.
/// @ingroup api_device_launch
/// @tparam Routine a routine tag from device::routine
/// @param infos one info per matrix, host-readable
/// @throws batchlas::invalid_argument when an info is negative (an invalid argument)
/// @throws batchlas::convergence_error when an info is positive (the routine's own failure)
template <class Routine> void check_info_or_throw(std::span<const int> infos) {
    const InfoCheck r = check_info<Routine>(infos);
    if (r.ok) return;
    if (r.first_negative >= 0) throw batchlas::invalid_argument(r.message());
    throw batchlas::convergence_error(r.message());
}
/// @brief Host side: check_info_or_throw over `batch` infos at `infos`.
/// @ingroup api_device_launch
/// @tparam Routine a routine tag from device::routine
/// @param infos one info per matrix, host-readable
/// @param batch the number of matrices
/// @throws batchlas::invalid_argument when an info is negative
/// @throws batchlas::convergence_error when an info is positive
template <class Routine> void check_info_or_throw(const int* infos, int batch) {
    check_info_or_throw<Routine>(std::span<const int>(infos, static_cast<std::size_t>(batch > 0 ? batch : 0)));
}

}  // namespace batchlas::device
