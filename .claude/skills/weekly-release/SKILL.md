---
name: weekly-release
description: Cut the weekly BatchLAS release from origin/main. If main moved since the last vX.Y.Z tag and carries a user-visible change, check that CI and the GPU gates pass and that the new code is clean, write the changelog section from the merged PRs, bump the version and open ONE "Release vX.Y.Z" PR; merging it publishes the release. Runs weekly from launchd (~/.weekly-release/run.sh); also invocable by hand ("cut a release", "weekly release").
---

# Weekly release

Goal: at most one release PR a week. It bumps the version and dates the changelog section, and it
is opened only when main is green and clean. Merging it publishes the GitHub Release
(`.github/workflows/release.yml` tags the merge commit; see [releasing](../../../docs/developer/releasing.md)). Any doubt
means no release this week: say why in the report. A skipped week costs nothing; a bad release
ships to consumers.

The changelog is written here, not on every PR: a PR may add its own `[Unreleased]` entry, and
this run keeps it, but this run fills in what is missing.

## 0. Is there anything to release

- `git fetch origin --tags`. `LAST=$(git describe --tags --abbrev=0 --match 'v[0-9]*.[0-9]*.[0-9]*' origin/main)`,
  `HEAD_SHA=$(git rev-parse origin/main)`.
- `git rev-list --count $LAST..origin/main` is 0: stop, report "no changes since $LAST", nothing else.
- An open release PR (`gh pr list --state open --search 'Release v in:title head:release/'`) from an
  earlier week: close it with a comment that this run supersedes it, delete its branch, and go on.
- Work in a fresh worktree from `origin/main` (EnterWorktree, name `release-<YYYY-MM-DD>`).

## 1. What changed

- `git log --first-parent --oneline $LAST..origin/main` and
  `gh pr list --state merged --base main --limit 200 --json number,title,mergedAt,mergeCommit,files`,
  kept to the merge commits in that range. Direct pushes count too.
- Classify each PR by what a consumer sees, not by its title: Added, Changed, Deprecated, Removed,
  Fixed, Security, or internal (tests, CI, benchmarks, scripts, docs for contributors, refactors with
  no visible effect). Read the diff of `include/`, `python/`, `cmake/`, `CMakeLists.txt` options and
  user docs (`docs/guide/`, `docs/cpp-api.md`) for each one. Hand this to `scout` agents (one per
  batch of PRs) and judge their summaries yourself.
- **Nothing user-visible:** no release. Report the internal PRs and stop.
- **Breaking:** anything that breaks the promise in
  [versioning and compatibility](../../../docs/cpp-api.md#versioning-and-compatibility) (a removed or
  changed covered API, an ABI break of the `.so`). That needs a major version and a new SONAME, so
  it is the user's call: no release. Report the PRs, why they break, and the draft notes for a
  major release.

## 2. Tests pass

All of these, on `HEAD_SHA`. A failure that also fails at `$LAST`, or that the ledger for that box
lists, is not a blocker; anything else is.

- **CI:** `gh run list --workflow ci.yml --branch main --commit $HEAD_SHA --json conclusion,status`.
  Pending: wait with `scripts/agent/wait_for.sh` in the background. A failed or missing run: no release.
- **CUDA gate on jrhnbr:** `scripts/agent/dispatch.sh hosts`, then
  `scripts/agent/dispatch.sh start jrhnbr release-gate-<date> "<brief>" --gpu <free GPU> --base $HEAD_SHA`.
  The brief: run `scripts/gate.sh` (full and vf, `ONEAPI_DEVICE_SELECTOR='cuda:*;opencl:cpu'`),
  attribute every failure with `scripts/agent/attribute_failures.py --base $LAST`, write the
  verdicts to `.dispatch/report.md`, then delete the build trees. Read it with `dispatch.sh report`.
  jrhnbr unreachable, or its GPUs busy with someone else's sweep for more than ~3 h: no release.
- **Metal gate on this Mac:** `scripts/gate.sh --only full` with the env from
  `~/.weekly-release/env.sh` (`BATCHLAS_GATE_CUDA=OFF`, `BATCHLAS_GATE_PRESET=acpp-metal-tests`),
  failures attributed the same way. It runs while the CUDA gate runs.
- Run `_heavy`/`_slow` tests as the gate does; never cut a release on a filtered subset.

## 3. The code is clean

Review the diff `$LAST..$HEAD_SHA` of `src/`, `include/`, `python/` and `cmake/`, split by area,
one `verifier` agent per area. Each gets the diff and the agent core rules, not your opinion, and
looks for:

- correctness bugs a consumer would hit (wrong results, a crash, UB, a workspace too small);
- leftovers: debug prints, `TODO`/`FIXME`/`XXX` added in the range, commented-out code, a
  `BATCHLAS_*` env flag read but not documented;
- tests disabled or skipped in the range (`DISABLED_`, new `GTEST_SKIP`), tolerances loosened, and
  entries added to `tests/known-failures*.txt` in the range;
- a public header change without a changelog entry or doc update.

Then `scripts/agent/prepush.sh --only checks` and `--only docs` on the worktree.

A confirmed correctness bug, a failing check, a disabled test or loosened tolerance without a
stated reason, or an unexplained ledger addition blocks the release: report it with file and
line. Lesser findings do not block; list them in the PR body under "Cleanliness notes".

## 4. The release PR

- Version: Added or Deprecated in the section -> minor (`X.Y+1.0`); otherwise patch (`X.Y.Z+1`).
- Branch `release/vX.Y.Z` from `HEAD_SHA`. Change exactly the release points in
  [releasing](../../../docs/developer/releasing.md#releasing-version-bump-points):
  `project(BatchLAS VERSION ...)` in `CMakeLists.txt` and the four macros in
  `include/batchlas/version.hh`.
- `docs/changelog.md`:
  - keep every existing `[Unreleased]` entry, tighten wording only where it is wrong, and add an
    entry for every user-visible PR that has none, citing it as `#N`. Write for consumers:
    what changed and what to do, no internal file names unless the consumer includes them;
  - rename the heading to `## [X.Y.Z] - <today> {#changelog-X-Y-Z}` and its `###` ids from
    `changelog-unreleased-*` to `changelog-X-Y-Z-*`; open an empty `## [Unreleased] {#changelog-unreleased}`
    above it; fix the link definitions at the bottom (`[Unreleased]` compares `vX.Y.Z...HEAD`, a new
    `[X.Y.Z]` line);
  - Markdown links only, relative to `docs/`, no `@ref`.
- `python3 .github/ci/release_notes.py --self-test` and `python3 .github/ci/release_notes.py vX.Y.Z --check`
  must pass; then `scripts/agent/prepush.sh`, and paste its `REVIEW` lines into the body.
- Commit `release: vX.Y.Z`, push, and `gh pr create --title "Release vX.Y.Z" --body-file F`
  (ready for review, not draft). Body:

  ```text
  ## Release notes
  <the section, as release_notes.py prints it>
  ## Tests
  CI run <url> · CUDA gate (jrhnbr, <gpu>) <verdict> · Metal gate <verdict>; failures and their attribution
  ## Cleanliness notes
  ## Version
  <why minor/patch>
  Merging publishes vX.Y.Z (release.yml tags the merge commit).
  ```

- Do not merge it and do not push a tag: merging is the user's step. Then
  `scripts/agent/ci_failures.sh <pr>` in the background until it stops returning 2, and fix
  failures the release commit caused.

## 5. Clean up and report

- `dispatch.sh stop jrhnbr release-gate-<date>` and `dispatch.sh rm`; here
  `scripts/build_trees.py empty .`, then remove the worktree. Do it also when there is no release.
- Report: released version and PR URL, or "no release" with the reason (no changes, nothing
  user-visible, breaking, a test failure, a review finding); the PRs in the range and how each was
  classified; test verdicts per box.
