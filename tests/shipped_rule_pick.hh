// SPDX-License-Identifier: MIT
#pragma once

// Auto's expected pick for one shape, read from the shipped rules, so a refit changes the
// expectation and not the test. Not via select::choose: the first spelling of the op's rules that a
// strict ScopedPin accepts while `probe` runs the op. Keys are spelled by the test;
// AutoReadsEveryKeyField (its own rows) proves key_of's wiring independently.
// evidence: docs/design/rules-and-race.md#rules-and-race-the-rules

#include <src/select/race.hh>
#include <src/select/select.hh>

#include <stdexcept>
#include <string>
#include <string_view>

namespace test_utils {

inline constexpr const char* kNoRuleRuns = "<no kernel of the rules runs: last resort>";

/// Has `op` rules on this device's queues? Without them Auto takes the last resort (select.hh walk, §5.5).
inline bool has_rules(std::string_view op, const batchlas::select::Device& d) {
    return batchlas::select::race::rules_of(op, d.is_gpu) != nullptr;
}

// `native_only`: what the class word "native" resolves to (the vendor family is skipped).
template <typename Choice, typename Probe>
std::string shipped_rule_pick(std::string_view op, std::string_view dtype, const batchlas::select::Device& d,
                              const batchlas::select::Key& key, Probe&& probe, bool native_only = false) {
    const batchlas::select::race::RuleSet* rules = batchlas::select::race::rules_of(op, d.is_gpu);
    if (!rules) return kNoRuleRuns;
    for (const std::string& spelling : batchlas::select::race::ranked(*rules, dtype, key)) {
        if (native_only && spelling.rfind("vendor", 0) == 0) continue;
        try {
            const batchlas::select::ScopedPin<Choice> pin(op, spelling, batchlas::select::StrictPin{});
            probe();
        } catch (const std::invalid_argument& err) {  // resolve_pin's three refusals; else taken
            const std::string w = err.what();
            if (w.find("cannot run") != std::string::npos || w.find("(strict): no ") != std::string::npos ||
                w.find("is not a compiled") != std::string::npos)
                continue;
        } catch (...) {  // the pin was taken; the launch failing is the family's business
        }
        return spelling;
    }
    return kNoRuleRuns;
}

}  // namespace test_utils
