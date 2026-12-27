// SPDX-License-Identifier: MIT
// Tests choose by the tables unless told otherwise. evidence: docs/design/rules-and-race.md#rules-and-race-reproducibility

#include <batchlas/util/env.hh>

#include <cstdlib>

namespace {
[[maybe_unused]] const bool chosen = [] {
    ::setenv("BATCHLAS_SELECT", "tables", 0);
    batchlas::detail::reload_settings();
    return true;
}();
}  // namespace
