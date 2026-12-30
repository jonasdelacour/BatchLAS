// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief Flat kernel selection: one choose() per op over a short rule list, or a race (race.hh).
/// Spec: docs/design/flat-kernel-selection.md §4-§5. Everything here is generic over a choice
/// std::variant whose alternatives are family structs (§4.1). @ingroup api_selection
// State that a test and the library must share (pins, test orders, trace depth) lives in select.cc
// behind BATCHLAS_API: a header-local static would be one copy per DSO under -fvisibility=hidden.

#include <src/select/coverage.hh>
#include <src/select/race.hh>
#include <src/select/vendor.hh>
#include <batchlas/blas/enums.hh>
#include <batchlas/blas/queue-dispatch.hh>
#include <batchlas/error.hh>
#include <batchlas/export.hh>
#include <batchlas/util/sycl-device-queue.hh>

#include <algorithm>
#include <array>
#include <charconv>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <unordered_map>
#include <variant>
#include <vector>

namespace batchlas::select {
/// @addtogroup api_selection
/// @{

// ---- device facts (§5.1) ---------------------------------------------------------------

/// The device facts a `can_run` predicate reads (§5.1).
struct Device {
    std::string key;     ///< "sm_120", "gfx90a", "intel", "apple_m5_max", "cpu"
    std::string family;  ///< "sm", "gfx", "intel", "apple", "cpu"
    bool is_gpu = false;
    bool has_sg32 = false;
    bool has_vendor = false;  ///< the asking op's library group (OpSpec::vendor) is compiled in
    std::int64_t slm_budget = 0;  ///< LOCAL_MEM_SIZE less a 4 KiB reserve, bytes: any work-group size
    int max_wg = 0;  ///< MAX_WORK_GROUP_SIZE
    std::int64_t slm_per_item = 0;  ///< local memory the runtime adds per work-item (Metal: 8)
    /// Work-groups in SYCL dim 0/1 of a 2-D/3-D launch (CUDA grid z/y); Metal: \f$2^{32} - 1\f$.
    std::int64_t max_groups_yz = 65535;
    std::int64_t scratch_budget = 0;  ///< one call's scratch lease: min(MAX_MEM_ALLOC_SIZE, GLOBAL_MEM_SIZE / 4)

    /// slm_budget for a launch of @p wg work-items (>= slm_budget when wg <= max_wg).
    constexpr std::int64_t slm_budget_for(int wg) const {
        return wg >= max_wg ? slm_budget : slm_budget + slm_per_item * (max_wg - wg);
    }
};

/// Key and family only; the capability fields stay default.
BATCHLAS_API Device device_from_key(std::string_view key);

/// The device key of an Apple GPU from its device name: "Apple M5 Max" -> "apple_m5_max".
BATCHLAS_API std::string apple_device_key(std::string_view device_name);

/// The facts of @p dev for backend @p b; memoized per (device, backend, has_vendor).
BATCHLAS_API const Device& describe(const batchlas::Device& dev, Backend b, bool has_vendor);

/// The facts of @p q's device, with Device::has_vendor answering for the library group @p vendor.
template <Backend B>
const Device& device_of(const Queue& q, Lib vendor = Lib::none) {
    return describe(q.device(), B, has_library<B>(vendor));
}

/// The dtype word of rules, races and traces: float, double, cfloat or cdouble.
template <typename Scalar>
constexpr std::string_view dtype_name() {
    if constexpr (std::is_same_v<Scalar, float>) return "float";
    else if constexpr (std::is_same_v<Scalar, double>) return "double";
    else if constexpr (std::is_same_v<Scalar, std::complex<float>>) return "cfloat";
    else {
        static_assert(std::is_same_v<Scalar, std::complex<double>>, "unsupported scalar");
        return "cdouble";
    }
}

// ---- families and spelling (§4.1, §5.2) -----------------------------------------------

/// A string literal as a template argument: the name of a NoFields family.
template <std::size_t N>
struct FamilyName {
    char s[N]{};
    constexpr FamilyName(const char (&a)[N]) { std::copy_n(a, N, s); }
};
/// Base of a family with no knobs: `struct Cta : NoFields<"cta"> {};`.
/// Generic code builds such families as `A{}`.
template <FamilyName L>
struct NoFields {
    static constexpr std::string_view name{L.s, sizeof(L.s) - 1};
    static constexpr std::array<std::string_view, 0> fields{};
    std::array<int, 0> values() const { return {}; }
    bool operator==(const NoFields&) const = default;
};

/// Every alternative of a field-less choice variant, in declaration (= fallback) order.
template <typename Choice>
constexpr auto all_of() {
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return std::array<Choice, sizeof...(I)>{Choice{std::variant_alternative_t<I, Choice>{}}...};
    }(std::make_index_sequence<std::variant_size_v<Choice>>{});
}

/// std::visit over a choice with one lambda per family.
template <typename... F>
struct overloaded : F... { using F::operator()...; };
template <typename... F>
overloaded(F...) -> overloaded<F...>;

namespace detail {

template <typename Choice, typename F>
void for_each_family(F&& f) {
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        (f(std::type_identity<std::variant_alternative_t<I, Choice>>{}), ...);
    }(std::make_index_sequence<std::variant_size_v<Choice>>{});
}

inline std::vector<std::string_view> split(std::string_view s, char sep) {
    std::vector<std::string_view> out;
    std::size_t start = 0;
    for (std::size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == sep) {
            out.push_back(s.substr(start, i - start));
            start = i + 1;
        }
    }
    return out;
}

inline bool parse_int(std::string_view t, int& out) {
    if (t.empty()) return false;
    const auto r = std::from_chars(t.data(), t.data() + t.size(), out);
    return r.ec == std::errc{} && r.ptr == t.data() + t.size();
}

}  // namespace detail

/// The family name of @p c, e.g. "lpanel" for `lpanel:panel=8`.
template <typename Choice>
std::string_view family_of(const Choice& c) {
    return std::visit([](const auto& a) { return std::decay_t<decltype(a)>::name; }, c);
}

/// Output spelling, always the long form: family[:field=value]...
template <typename Choice>
std::string to_string(const Choice& c) {
    return std::visit([](const auto& a) {
        using A = std::decay_t<decltype(a)>;
        std::string s(A::name);
        const auto v = a.values();
        for (std::size_t i = 0; i < v.size(); ++i) {
            s += ':';
            s += A::fields[i];
            s += '=';
            s += std::to_string(v[i]);
        }
        return s;
    }, c);
}

/// Accepts the long form and positional shorthand ("lpanel:8"); exact case, no whitespace.
/// @return the choice, or nullopt with the reason in `*err` (when non-null).
template <typename Choice>
std::optional<Choice> parse(std::string_view text, std::string* err = nullptr) {
    const auto tok = detail::split(text, ':');
    std::optional<Choice> out;
    std::string why = "unknown family '" + std::string(tok[0]) + "'";
    detail::for_each_family<Choice>([&](auto id) {
        using A = typename decltype(id)::type;
        if (out || tok[0] != A::name) return;
        constexpr std::size_t K = A::fields.size();
        if (tok.size() - 1 != K) {
            why = std::string(A::name) + " takes " + std::to_string(K) + " field(s), got " +
                  std::to_string(tok.size() - 1);
            return;
        }
        std::array<int, K> vals{};
        std::array<bool, K> seen{};
        for (std::size_t i = 1; i < tok.size(); ++i) {
            std::string_view t = tok[i];
            std::size_t idx = i - 1;
            if (const auto eq = t.find('='); eq != std::string_view::npos) {
                const auto f = std::find(A::fields.begin(), A::fields.end(), t.substr(0, eq));
                if (f == A::fields.end()) {
                    why = "unknown field '" + std::string(t.substr(0, eq)) + "' of " + std::string(A::name);
                    return;
                }
                idx = static_cast<std::size_t>(f - A::fields.begin());
                t = t.substr(eq + 1);
            }
            if (seen[idx]) {
                why = "field '" + std::string(A::fields[idx]) + "' given twice";
                return;
            }
            if (!detail::parse_int(t, vals[idx])) {
                why = "'" + std::string(t) + "' is not an integer";
                return;
            }
            seen[idx] = true;
        }
        if constexpr (K == 0) out = Choice{A{}};
        else out = Choice{A::from(vals)};
    });
    if (!out && err) *err = "'" + std::string(text) + "': " + why;
    return out;
}

// ---- op-supplied rules ------------------------------------------------------------------

/// What an op adds to the generic walk: its last-resort order.
struct Rules {
    /// Families in generality order (§5.5); the rest follow in candidate-list order.
    std::span<const std::string_view> last_resort{};
};

namespace detail {

BATCHLAS_API bool trace_enabled() noexcept;

/// testing::set_order() is in effect for @p op, which then neither follows its rules nor races.
BATCHLAS_API bool order_replaced(std::string_view op);

/// The kernels to try for one call, best first: the test's order, else the op's rules for a GPU or CPU
/// queue; nullptr when there are none and the last resort decides.
BATCHLAS_API std::shared_ptr<const std::vector<std::string>> order_of(std::string_view op, std::string_view dtype,
                                                                      const Key& key, bool gpu);
BATCHLAS_API void note_decision(std::string_view op, std::string spelling, std::string tag);
// A class-word pin ("native", "vendor") that nothing in its class can serve: once per op and word.
BATCHLAS_API void warn_pin_fallback(std::string_view op, std::string_view word, const Device& d);
BATCHLAS_API std::optional<std::string> pin_text(std::string_view op, std::string* source);
BATCHLAS_API void push_pin(std::string_view op, std::string text, bool strict = false);
BATCHLAS_API bool pin_strict(std::string_view op);  // the innermost ScopedPin of op is strict
BATCHLAS_API void pop_pin(std::string_view op);
struct NativeFacts;
// `fields` is what the trace line prints after the dtype; empty means the shape's n and batch.
BATCHLAS_API bool trace_open(std::string_view op, const std::string& spelling, bool vendor,
                             const coverage::Shape& shape, const NativeFacts& facts, const Key& fields);
BATCHLAS_API void trace_close();

template <typename Choice, std::size_t N>
bool is_candidate(const Choice& c, const std::array<Choice, N>& candidates) {
    return std::find(candidates.begin(), candidates.end(), c) != candidates.end();
}

// The rules' order (§5.5), then the last resort. nullopt only when native_only.
template <typename Choice, std::size_t N, typename CanRun>
std::optional<Choice> walk(std::string_view op, std::string_view dtype, const Device& d, const Key& key,
                           const std::array<Choice, N>& candidates, CanRun& can_run, const Rules& rules,
                           bool native_only) {
    auto eligible = [&](const Choice& c) {
        return is_candidate(c, candidates) && !(native_only && family_of(c) == "vendor") && can_run(c);
    };
    const char* pin_note = native_only ? ", pinned native" : "";
    if (const auto ranked = order_of(op, dtype, key, d.is_gpu))
        for (const std::string& s : *ranked) {
            std::string err;
            const auto c = parse<Choice>(s, &err);
            if (!c) throw ::batchlas::internal_error(std::string(op) + ": bad kernel in its rules: " + err);
            if (!eligible(*c)) continue;
            if (trace_enabled()) note_decision(op, to_string(*c), std::string("rules") + pin_note);
            return c;
        }
    std::vector<Choice> order;
    for (std::string_view fam : rules.last_resort)
        for (const Choice& c : candidates)
            if (family_of(c) == fam) order.push_back(c);
    for (const Choice& c : candidates)
        if (std::find(order.begin(), order.end(), c) == order.end()) order.push_back(c);
    for (const Choice& c : order) {
        if (!eligible(c)) continue;
        if (trace_enabled()) note_decision(op, to_string(c), std::string("last resort") + pin_note);
        return c;
    }
    if (native_only) return std::nullopt;
    throw ::batchlas::unsupported(std::string(op) + ": no runnable kernel on " + d.key);
}

// §5.2 / R6. nullopt means "auto": the caller runs the normal walk. The class words
// `native` and `vendor` fall back to auto with a warning; every other spelling throws.
// `strict`: a class word that cannot serve the shape throws too, and
// `vendor` must resolve to the candidate spelled `vendor`.
template <typename Choice, std::size_t N, typename CanRun>
std::optional<Choice> resolve_pin(std::string_view op, std::string_view dtype, const Device& d, const Key& key,
                                  const std::array<Choice, N>& candidates, CanRun& can_run, const Rules& rules,
                                  const std::string& text, const std::string& source, bool strict = false) {
    const std::string where = std::string(op) + ": " + source + "=\"" + text + "\"";
    if (text == "auto") return std::nullopt;
    const std::string refused = where + " (strict): no " + text + " candidate can run this shape on " + d.key;
    if (text == "native") {
        if (auto c = walk(op, dtype, d, key, candidates, can_run, rules, true)) return c;
        if (strict) throw ::batchlas::invalid_argument(refused);
        warn_pin_fallback(op, "native", d);
        return std::nullopt;
    }
    if (text == "vendor") {
        for (const Choice& k : candidates)
            if (family_of(k) == "vendor" && (!strict || to_string(k) == text) && can_run(k)) {
                if (trace_enabled()) note_decision(op, to_string(k), "pinned");
                return k;
            }
        if (strict) throw ::batchlas::invalid_argument(refused);
        warn_pin_fallback(op, "vendor", d);  // a vendor-free build: `vendor` falls back to Auto
        return std::nullopt;
    }
    std::string err;
    const std::optional<Choice> c = parse<Choice>(text, &err);
    if (!c) throw ::batchlas::invalid_argument(where + " is not a valid choice: " + err);
    if (!is_candidate(*c, candidates))
        throw ::batchlas::invalid_argument(where + ": " + to_string(*c) + " is not a compiled " + std::string(op) +
                                           " " + std::string(dtype) + " candidate");
    if (!can_run(*c))
        throw ::batchlas::invalid_argument(where + ": " + to_string(*c) + " cannot run this shape on " + d.key);
    if (trace_enabled()) note_decision(op, to_string(*c), "pinned");
    return c;
}

}  // namespace detail

// ---- pins (§5.2) ------------------------------------------------------------------------

/// Tag for a strict ScopedPin: a class word ("native", "vendor") that cannot serve the shape
/// throws batchlas::invalid_argument instead of falling back to auto.
struct StrictPin {};

/// RAII pin for @p op: wins over BATCHLAS_<OP>_ROUTE on this thread; nests, restoring the outer
/// pin on exit. Takes a choice, or any pin word ("auto", "native", "vendor", a spelling).
template <typename Choice>
class ScopedPin {
public:
    ScopedPin(std::string_view op, std::string_view word, StrictPin) : op_(op) {
        detail::push_pin(op_, std::string(word), true);
    }
    ScopedPin(std::string_view op, const Choice& c) : op_(op) { detail::push_pin(op_, to_string(c)); }
    ScopedPin(std::string_view op, std::string_view word) : op_(op) { detail::push_pin(op_, std::string(word)); }
    ~ScopedPin() { detail::pop_pin(op_); }
    ScopedPin(const ScopedPin&) = delete;
    ScopedPin& operator=(const ScopedPin&) = delete;

private:
    std::string op_;
};

// ---- rules and race (docs/design/rules-and-race.md) ------------------------------

namespace detail {

inline bool pinned(std::string_view op) {
    std::string source;
    const auto pin = pin_text(op, &source);
    return pin && *pin != "auto";
}

/// Does this call race? Not under a test's own order.
inline bool races(std::string_view op, bool gpu) {
    return race::mode(op, gpu) == race::Mode::race && !order_replaced(op);
}

/// The default `fits` of run(): the op takes no caller workspace.
struct AlwaysFits {
    template <typename Choice>
    bool operator()(const Choice&) const { return true; }
};

/// The compiled candidate spelled @p s, else nullptr. Remembered: a settled race asks on every call.
/// An op's candidates depend on the scalar alone.
template <typename Scalar, typename Choice, std::size_t N>
const Choice* candidate(const std::array<Choice, N>& candidates, const std::string& s) {
    thread_local std::unordered_map<std::string, std::optional<Choice>> known;
    auto at = known.find(s);
    if (at == known.end()) {
        auto c = parse<Choice>(s);
        if (c && !is_candidate(*c, candidates)) c.reset();
        at = known.emplace(s, c).first;
    }
    return at->second ? &*at->second : nullptr;
}

template <typename Scalar, typename Choice, std::size_t N, typename CanRun>
auto runnable_spelling(const std::array<Choice, N>& candidates, CanRun& can_run) {
    return [&](const std::string& s) {
        const Choice* c = candidate<Scalar>(candidates, s);
        return c && can_run(*c);
    };
}

/// A race is per physical device and per set of compiled libraries, not per device key.
inline const std::string& race_device(const Queue& q, const Device& d) {
    thread_local std::unordered_map<const Device*, std::string> names;  // get_name() is a driver query
    std::string& name = names[&d];
    if (name.empty()) {
        name = d.key + "/" + q.device().get_name() + (d.has_vendor ? "" : "/no-vendor");
        std::replace(name.begin(), name.end(), '\t', ' ');
    }
    return name;
}

}  // namespace detail

// ---- the selection algorithm (§5.5) -----------------------------------------------------

/// Selection without a race: the pin, else the first candidate passing @p can_run in the op's rules, else
/// in @p rules' last-resort order.
/// @throws batchlas::invalid_argument for a bad pin (R6); batchlas::unsupported when nothing can run.
template <typename Choice, std::size_t N, typename CanRun>
Choice choose(std::string_view op, std::string_view dtype, const Device& d, const Key& key,
              const std::array<Choice, N>& candidates, CanRun&& can_run, const Rules& rules = {}) {
    std::string source;
    if (auto text = detail::pin_text(op, &source))
        if (auto c = detail::resolve_pin(op, dtype, d, key, candidates, can_run, rules, *text, source,
                                         detail::pin_strict(op)))
            return *c;
    return *detail::walk(op, dtype, d, key, candidates, can_run, rules, false);
}

// ---- trace and coverage (§5.5) ----------------------------------------------------------

namespace detail {
/// The coverage row's native_route_existed / native_route_supported (tri-state, -1 unknown).
struct NativeFacts {
    bool existed = true;
    int supported = -1;
};
}  // namespace detail
using detail::NativeFacts;

/// Over the op's candidates: any non-vendor compiled, and any of those passing can_run.
template <typename Choice, std::size_t N, typename CanRun>
NativeFacts native_facts(const std::array<Choice, N>& candidates, CanRun&& can_run) {
    NativeFacts f{false, 0};
    for (const Choice& c : candidates)
        if (family_of(c) != "vendor") {
            f.existed = true;
            if (can_run(c)) f.supported = 1;
        }
    return f;
}

/// Prints the last choose() decision for `op` under BATCHLAS_SELECT_TRACE=1, indents nested
/// scopes, and records the coverage row. The shape is required: with coverage on and trace
/// off no decision is noted, so scalar, backend and uplo can come from nowhere else.
/// `fields` are the key fields the line shows (posv: n, nrhs, batch); empty prints n and batch.
class TraceScope {
public:
    template <typename Choice>
    TraceScope(std::string_view op, const Choice& c, const coverage::Shape& shape, NativeFacts facts = {},
               const Key& fields = {}) {
        if (detail::trace_enabled() || coverage::dynamic_enabled())
            active_ = detail::trace_open(op, to_string(c), family_of(c) == "vendor", shape, facts, fields);
    }
    ~TraceScope() {
        if (active_) detail::trace_close();
    }
    TraceScope(const TraceScope&) = delete;
    TraceScope& operator=(const TraceScope&) = delete;

private:
    bool active_ = false;
};

// ---- an op's whole selection path (§4.3) -------------------------------------------------

inline constexpr std::array<std::string_view, 2> kBlockedThenVendor{"blocked", "vendor"};  ///< default last resort

/// What an op's choice.hh declares once: its name, the library its Vendor family calls (one
/// gate for can_run, the launch arm and the NoRouteError), and its last-resort order.
struct OpSpec {
    Op op;
    Lib vendor = Lib::none;  ///< Lib::none: the op has no vendor family
    Rules rules{kBlockedThenVendor};
    constexpr std::string_view name() const { return op_name(op); }  ///< rule, pin and trace name
};

/// The Vendor arm of an op without its library: record the miss and throw NoRouteError.
template <Backend B, typename Scalar>
[[noreturn]] void no_vendor(const OpSpec& op) {
    throw_no_vendor_route<Scalar>(op.op, B, library_name<B>(op.vendor));
}

/// choose(), with "nothing runnable" in a build without the op's library reported as
/// NoRouteError plus a coverage `miss` row (the vendor-free burn-down reads them).
/// can_run(choice, device) is the op's R3 predicate. `<op>_buffer_size` calls this (R5).
template <Backend B, typename Scalar, typename Choice, std::size_t N, typename CanRun>
Choice pick(const OpSpec& op, const Device& d, const Key& key, const std::array<Choice, N>& candidates,
            CanRun&& can_run) {
    auto ok = [&](const Choice& c) { return can_run(c, d); };
    try {
        return choose(op.name(), dtype_name<Scalar>(), d, key, candidates, ok, op.rules);
    } catch (const ::batchlas::unsupported&) {
        if (op.vendor != Lib::none && !has_library<B>(op.vendor) &&
            std::none_of(candidates.begin(), candidates.end(), ok))
            no_vendor<B, Scalar>(op);
        throw;
    }
}

template <Backend B, typename Scalar, typename Choice, std::size_t N, typename CanRun>
Choice pick(const OpSpec& op, const Queue& q, const Key& key, const std::array<Choice, N>& candidates,
            CanRun&& can_run) {
    ::batchlas::detail::require_device_fp64<Scalar>(q, std::string(op.name()).c_str());  // <NETLIB> on Metal
    return pick<B, Scalar>(op, device_of<B>(q, op.vendor), key, candidates, can_run);
}

namespace detail {

/// This call's arm in race mode; an empty ticket for an op without rules.
template <typename Scalar, typename Choice, std::size_t N, typename CanRun, typename Fits>
race::Ticket enter_race(const OpSpec& op, const Queue& q, const Device& d, const Key& key,
                        const std::array<Choice, N>& candidates, CanRun& can_run, Fits& fits) {
    const race::RuleSet* rules = race::Quiet::on() ? nullptr : race::race_rules(op.name(), d.is_gpu);
    if (!rules) return {};
    auto ok = [&](const Choice& c) { return can_run(c, d) && fits(c); };
    race::Ticket t = race::enter(*rules, race_device(q, d), dtype_name<Scalar>(), key,
                                 runnable_spelling<Scalar>(candidates, ok));
    if (trace_enabled() && !t.spelling.empty()) note_decision(op.name(), t.spelling, std::string(t.tag));
    return t;
}

}  // namespace detail

/// The `fits` of an op with a caller workspace: does need(choice) fit in @p have bytes? The last
/// answer is kept, since a race asks before the launch does.
template <typename Choice, typename Need>
auto fits_in(std::size_t have, Need need) {
    return [have, need, last = std::optional<std::pair<Choice, bool>>{}](const Choice& c) mutable {
        if (!last || !(last->first == c)) last.emplace(c, have >= need(c));
        return last->second;
    };
}

/// A public entry point after validation: pick, open the trace/coverage scope (the shape's
/// scalar and backend are filled here; `trace_fields` as for TraceScope), then launch(choice)
/// inside it, so children nest under this line. @p fits: the caller's workspace holds a choice; only
/// a race asks, and leaves out an arm that does not fit. @return whatever @p launch returns.
template <Backend B, typename Scalar, typename Choice, std::size_t N, typename CanRun, typename Launch,
          typename Fits = detail::AlwaysFits>
decltype(auto) run(const OpSpec& op, Queue& q, const Key& key, const std::array<Choice, N>& candidates,
                   CanRun&& can_run, coverage::Shape shape, const Key& trace_fields, Launch&& launch, Fits&& fits = Fits{}) {
    ::batchlas::detail::require_device_fp64<Scalar>(q, std::string(op.name()).c_str());  // <NETLIB> on Metal
    const Device& d = device_of<B>(q, op.vendor);
    // A pin promises repeatable results, so nothing races below a pinned call.
    const bool racing = detail::races(op.name(), d.is_gpu), pinned = racing && detail::pinned(op.name());
    const race::Quiet quiet(pinned);
    race::Ticket ticket;
    if (racing && !pinned) ticket = detail::enter_race<Scalar>(op, q, d, key, candidates, can_run, fits);
    const Choice c = ticket.spelling.empty() ? pick<B, Scalar>(op, d, key, candidates, can_run)
                                             : *detail::candidate<Scalar>(candidates, ticket.spelling);
    shape.scalar = scalar_kind_of<Scalar>;
    shape.backend = B;
    NativeFacts facts;
    if (coverage::dynamic_enabled()) facts = native_facts(candidates, [&](const Choice& k) { return can_run(k, d); });
    TraceScope trace(op.name(), c, shape, facts, trace_fields);
    if (!ticket.timed()) return launch(c);
    q.wait();
    ticket.start();
    decltype(auto) done = launch(c);
    done.wait();
    q.wait();
    ticket.stop();
    return done;
}

/// The workspace of `<op>_buffer_size`: need(choice) for the picked choice. In an open race, the most any
/// arm needs, leaving out arms above both the rules' pick and the device's scratch budget.
template <Backend B, typename Scalar, typename Choice, std::size_t N, typename CanRun, typename Need>
std::size_t workspace_of(const OpSpec& op, const Queue& q, const Key& key, const std::array<Choice, N>& candidates,
                         CanRun&& can_run, Need&& need) {
    const Device& d = device_of<B>(q, op.vendor);
    const bool racing = detail::races(op.name(), d.is_gpu);
    const race::Quiet quiet(racing && detail::pinned(op.name()));  // as in run(): the ops inside take their rules
    if (racing && !race::Quiet::on())
        if (const race::RuleSet* rules = race::race_rules(op.name(), d.is_gpu)) {
            auto ok = [&](const Choice& c) { return can_run(c, d); };
            const auto budget = static_cast<std::size_t>(std::max<std::int64_t>(0, d.scratch_budget));
            // Settled: only the winner runs, and sizes only shrink over time, so an older one still fits.
            if (rules->arms > 1) {
                const std::string won = race::winner(*rules, detail::race_device(q, d), dtype_name<Scalar>(), key);
                const Choice* c = won.empty() ? nullptr : detail::candidate<Scalar>(candidates, won);
                if (c && ok(*c))
                    if (const std::size_t bytes = need(*c); bytes <= budget) return bytes;
            }
            std::size_t most = need(pick<B, Scalar>(op, d, key, candidates, can_run));
            const std::size_t cap = std::max(most, budget);
            const auto arms = race::arms(*rules, detail::race_device(q, d), dtype_name<Scalar>(), key,
                                         detail::runnable_spelling<Scalar>(candidates, ok));
            for (const std::string& a : arms)
                if (const std::size_t bytes = need(*parse<Choice>(a)); bytes <= cap) most = std::max(most, bytes);
            return most;
        }
    return need(pick<B, Scalar>(op, q, key, candidates, can_run));
}

/// Defined beside Queue so the header-only linalg wrappers share it.
using ::batchlas::detail::on_in_order_queue;

/// @}

namespace testing {
/// Ranks one op's spellings for a dtype and key, best first.
using Order = std::function<std::vector<std::string>(std::string_view dtype, const Key& key)>;
/// Replaces @p op's rules, on every queue, until clear_orders().
BATCHLAS_API void set_order(std::string_view op, Order order);
BATCHLAS_API void clear_orders();
BATCHLAS_API void reset_warnings();
}  // namespace testing

}  // namespace batchlas::select
