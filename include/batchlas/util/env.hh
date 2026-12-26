// SPDX-License-Identifier: MIT
#pragma once
#include <batchlas/config.hh>
#include <cstdlib>
#include <optional>
#include <string>

/// @file
/// @brief The shared environment-variable parsers and the ScopedEnvVar RAII setter.
///
/// These parsers define the spellings that `BATCHLAS_*` knobs accept; batchlas::settings() calls
/// them for every typed field.
/// @see @ref design_environment
/// @ingroup api_config

namespace batchlas {

// Declared, not included: this header is reached by nearly every device TU, and the declaration
// is all ScopedEnvVar needs.
namespace detail {
BATCHLAS_API void reload_settings();
}  // namespace detail

/// @brief Parses an on/off value. Every `BATCHLAS_*` switch reads its variable through this.
///
/// On: `1`, `true`, `t`, `on`, `yes`, `y`, `enable`, `enabled`, or any other non-zero integer. Off:
/// `0`, `false`, `f`, `off`, `no`, `n`, `disable`, `disabled`. Letter case is ignored.
/// @param[in] v the variable's value (`std::getenv(...)`), not its name; `nullptr` means unset
/// @return the parsed value; `std::nullopt` when unset, empty or not a recognised spelling, which
///         every switch treats as "use the default"
/// @ingroup api_config_lowlevel
// Takes the VALUE. A name-taking overload once existed and made env_truthy("BATCHLAS_X") silently
// always false. evidence: docs/design/environment.md#environment-the-shared-parsers-in-envhh
inline std::optional<bool> env_flag(const char* v) {
    if (!v || !*v) return std::nullopt;
    std::string s(v);
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    for (const char* on : {"true", "t", "on", "yes", "y", "enable", "enabled"})
        if (s == on) return true;
    for (const char* off : {"false", "f", "off", "no", "n", "disable", "disabled"})
        if (s == off) return false;
    char* end = nullptr;
    const long number = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') return std::nullopt;
    return number != 0;
}

/// @brief True when env_flag() reads `v` as on.
/// @param[in] v the variable's value, or `nullptr` when unset
/// @return false for an unset, empty or unrecognised value
/// @ingroup api_config_lowlevel
inline bool env_truthy(const char* v) { return env_flag(v).value_or(false); }

/// @brief True when env_flag() reads `v` as off.
///
/// Not `!env_truthy(v)`: an unset variable is neither truthy nor falsy, which lets a caller
/// distinguish "forced off" from "not specified".
/// @param[in] v the variable's value, or `nullptr` when unset
/// @return false for an unset, empty or unrecognised value
/// @ingroup api_config_lowlevel
inline bool env_falsy(const char* v) { return !env_flag(v).value_or(true); }

/// @brief The integer value of environment variable `name`.
/// @param[in] name     the variable's name
/// @param[in] fallback returned when the variable is unset or `std::stoi` rejects it
/// @return the parsed value; note that `std::stoi` accepts a numeric prefix (`"16x"` is 16)
/// @ingroup api_config_lowlevel
inline int env_int_or(const char* name, int fallback) {
    const char* v = std::getenv(name);
    if (!v) return fallback;
    try {
        return std::stoi(std::string(v));
    } catch (...) {
        return fallback;
    }
}

/// @brief As env_int_or(), but a non-positive parsed value (\f$\le 0\f$) also yields `fallback`.
///
/// The shape of every kernel-geometry knob: a forced work-group count, tile width or sub-group
/// count is meaningless at zero or below.
/// @param[in] name     the variable's name
/// @param[in] fallback returned when unset, unparseable or non-positive
/// @return the parsed value when it is positive, else `fallback`
/// @ingroup api_config_lowlevel
inline int env_positive_int_or(const char* name, int fallback) {
    const int v = env_int_or(name, fallback);
    return v > 0 ? v : fallback;
}

/// @brief The value of environment variable `name`, or `fallback` when it is unset or empty.
/// @param[in] name     the variable's name
/// @param[in] fallback returned when the variable is unset or set to the empty string
/// @return the variable's value, copied, or `fallback`
/// @ingroup api_config_lowlevel
inline std::string env_string_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    return std::string(v);
}

/// @brief Sets (or unsets) an environment variable for a scope and restores it on exit.
///
/// Both the constructor and the destructor call detail::reload_settings(), so the library sees
/// the pinned value immediately and stops seeing it when the scope ends. A raw `::setenv` is
/// invisible to batchlas::settings(); use this instead.
/// @code
/// {
///     ScopedEnvVar pin("BATCHLAS_GEMM_ROUTE", "native");
///     gemm(ctx, a, b, c, GemmOptions<float>{});   // runs the native kernel
/// }
/// @endcode
/// @pre `name` outlives the object (in practice a string literal); it is borrowed, not copied.
/// @warning Not thread-safe, because the process environment is not: construct from a test body
///          or benchmark setup, never inside a parallel region. Do not let one straddle a
///          `*_buffer_size()` query and its solve.
/// @see @ref design_environment
/// @ingroup api_config
// Name borrowed so no heap allocation lands inside timed benchmark lambdas.
// evidence: docs/design/environment.md#environment-scopedenvvar
class ScopedEnvVar {
public:
    /// @brief Pin `name` to `value` for the scope.
    /// @param[in] name  the variable's name; borrowed, must outlive the object
    /// @param[in] value the value to set, or `nullptr` to unset the variable for the duration (which
    ///                  asks for the automatic route regardless of the surrounding environment)
    ScopedEnvVar(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name_)) {
            old_value_ = old;
            had_old_value_ = true;
        }
        if (value) {
            ::setenv(name_, value, 1);
        } else {
            ::unsetenv(name_);
        }
        detail::reload_settings();
    }

    /// @brief Restore the previous value (or unset state) and reload the settings.
    ~ScopedEnvVar() {
        if (had_old_value_) {
            ::setenv(name_, old_value_.c_str(), 1);
        } else {
            ::unsetenv(name_);
        }
        // Nested instances restore innermost-first, so this reload matches the enclosing scope.
        detail::reload_settings();
    }

    // Copying would restore the same variable twice, the second time from a stale snapshot.
    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    const char* name_;
    std::string old_value_;
    bool had_old_value_ = false;
};

}  // namespace batchlas
