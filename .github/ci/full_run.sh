#!/usr/bin/env bash
# Whether this CI run executes every test, or only those whose reachable code changed
# (docs/ci.md#which-tests-run). Prints `all` or `reachable`.
#
#   .github/ci/full_run.sh          # needs the parent commit: actions/checkout with fetch-depth 2
#
# Every test runs on the schedule, when run_nightly is ticked (FULL_RUN=true), and for a change of
# the version, which is what a release pull request is.
set -eu
if [ "${GITHUB_EVENT_NAME:-}" = schedule ] || [ "${FULL_RUN:-}" = true ]; then
    echo all
elif git rev-parse --quiet --verify HEAD^1 > /dev/null &&
        git diff --quiet HEAD^1 HEAD -- include/batchlas/version.hh; then
    echo reachable
else
    echo all
fi
