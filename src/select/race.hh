// SPDX-License-Identifier: MIT
#pragma once

/// @file
/// @brief Kernel selection: a short rule list per op, optionally settled by a race on
/// the caller's device. evidence: docs/design/rules-and-race.md @ingroup api_selection

#include <batchlas/export.hh>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace batchlas::select {

/// One field of a lookup key, value as text; a Key lists the fields an op's rules may name.
struct KeyField {
    std::string name;
    std::string value;
    KeyField(std::string_view n, std::string_view v) : name(n), value(v) {}
    KeyField(std::string_view n, std::int64_t v) : name(n), value(std::to_string(v)) {}
};
using Key = std::vector<KeyField>;

}  // namespace batchlas::select

namespace batchlas::select::race {

enum class Mode { rules, race };

/// `BATCHLAS_SELECT`; unset: race on a GPU queue, and on a CPU queue race for gemv and rules for the rest.
/// @throws batchlas::invalid_argument for any other word
BATCHLAS_API Mode mode(std::string_view op, bool gpu);

struct Rule {
    std::string_view when;   ///< conditions that must all hold, e.g. "n<=16 jobz=V bytes>4 real"; "m*n<=64" takes a product
    std::string_view order;  ///< spellings, best first
    bool alone = false;      ///< no later rule adds a kernel, nor does a neighbour: with one spelling, no race
};

struct RuleSet {
    std::string_view op;
    std::string_view weights;     ///< the log keys as "<field>:<weight>"
    std::size_t arms;             ///< kernels per race; 1: the op takes its rules
    std::span<const Rule> rules;  ///< first match first
    bool cpu = false;             ///< raced on a CPU queue: see kSettlingRuns
};

/// nullptr for an op without rules: iluk, and on a CPU queue every op but gemv and spmm.
BATCHLAS_API const RuleSet* rules_of(std::string_view op, bool gpu = true);
/// The set a race uses: rules_of(), or the GPU's where a CPU queue has none.
BATCHLAS_API const RuleSet* race_rules(std::string_view op, bool gpu);

/// Does @p when hold? @throws batchlas::internal_error if it does not parse or names no field.
BATCHLAS_API bool holds(std::string_view when, std::string_view dtype, const Key& key);

/// Every spelling of the matching rules, first match first, without repeats.
BATCHLAS_API std::vector<std::string> ranked(const RuleSet& set, std::string_view dtype, const Key& key);

/// ranked() of a rules_of() set, memoized by op, device type, dtype and key: rules mode asks on every call.
BATCHLAS_API std::shared_ptr<const std::vector<std::string>> shipped_order(const RuleSet& set, std::string_view dtype,
                                                                           const Key& key);

inline constexpr int kTimedRuns = 2;        ///< per arm, after one untimed run
inline constexpr int kShortRuns = 5;        ///< the same where the leader takes under kShort seconds
inline constexpr double kShort = 2e-4;
/// On a CPU, calls of kSettlingFrom to kSettlingTo seconds start faster or slower than they go on, so an arm's
/// first kSettlingRuns times only drop clear losers. Kernels there load a few times per process, not per
/// shape: a first launch is not held against the race.
inline constexpr int kSettlingRuns = 8;
inline constexpr double kSettlingFrom = 1e-4, kSettlingTo = 1e-3;
inline constexpr double kGrossLoser = 1.5;  ///< an arm this far behind the leader after two timed runs leaves
inline constexpr double kHopeless = 8.0;    ///< the same after one: an idle GPU alone costs a run 4x
inline constexpr double kTie = 1.03;        ///< ties keep the arms' order
inline constexpr double kFreeLoss = 0.2;    ///< seconds a race may lose before it waits for calls that pay for it
inline constexpr double kReach = 3.0;       ///< weighted log2 distance to a settled neighbour

/// One call's part in a race. While `timed`, the caller drains the queue, launches, drains it
/// again and calls stop(); a ticket destroyed without stop() records nothing.
class BATCHLAS_API Ticket {
public:
    Ticket() = default;
    Ticket(Ticket&&) noexcept;
    Ticket& operator=(Ticket&&) noexcept;  ///< onto a ticket that was never started
    ~Ticket();
    bool timed() const { return entry_ != nullptr; }
    void start();
    void stop();

    std::string spelling;  ///< the arm to launch; empty when no arm can run this call
    std::string_view tag;  ///< for the trace: "race" or "raced"

private:
    friend BATCHLAS_API Ticket enter(const RuleSet&, std::string_view, std::string_view, const Key&,
                                     const std::function<bool(const std::string&)>&);
    std::shared_ptr<void> entry_;
    std::size_t arm_ = 0;
    std::size_t depth_ = 0;
    std::chrono::steady_clock::time_point t0_{};
};

/// The arm for one call. A key's first call fixes its arms: the winners of up to two settled
/// neighbours, then ranked(), restricted to @p runnable, at most `arms`.
BATCHLAS_API Ticket enter(const RuleSet& set, std::string_view device, std::string_view dtype, const Key& key,
                          const std::function<bool(const std::string&)>& runnable);

/// The settled winner of this key, else empty.
BATCHLAS_API std::string winner(const RuleSet& set, std::string_view device, std::string_view dtype, const Key& key);

/// Every arm a later enter() of this key may return: what a workspace query must cover.
BATCHLAS_API std::vector<std::string> arms(const RuleSet& set, std::string_view device, std::string_view dtype,
                                           const Key& key, const std::function<bool(const std::string&)>& runnable);

/// While one made with @p on is alive, no op called on this thread races: each takes its rules.
class BATCHLAS_API Quiet {
public:
    explicit Quiet(bool on);
    ~Quiet();
    Quiet(const Quiet&) = delete;
    static bool on();

private:
    bool on_;
};

/// Around the parts of one split batch: a nested op settled in one part keeps that winner in the later
/// ones, whose batch may differ. @p split false, or inside another Parts: does nothing.
class BATCHLAS_API Parts {
public:
    explicit Parts(bool split);
    ~Parts();
    Parts(const Parts&) = delete;

private:
    bool owner_;
};

BATCHLAS_API std::size_t raced_calls();  ///< so far in this process; a call that adds none has settled
BATCHLAS_API std::size_t open_races();  ///< with a finished run in this process and no winner yet

BATCHLAS_API void reset();  ///< forgets every race; the cache file is read again on next use

}  // namespace batchlas::select::race
