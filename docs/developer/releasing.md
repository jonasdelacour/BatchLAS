# Releasing {#dev_releasing}

> **Status:** current · release workflow `.github/workflows/release.yml`, extractor `.github/ci/release_notes.py`

How to cut a BatchLAS release: bump the version, date the changelog section, merge, and the
merge commit is tagged `vX.Y.Z`. That publishes a source-only GitHub Release whose notes are that
version's section of the [changelog](../changelog.md). What a major, minor or patch number
promises is in [versioning and compatibility](../guide/compatibility.md).

## Releasing: the weekly release {#releasing-weekly}

A weekly run (`.claude/skills/weekly-release/SKILL.md`, started by launchd on the maintainer's
A weekly run (`.claude/skills/weekly-release/SKILL.md`, on the maintainer's Mac) does all of this when
`main` has a user-visible change since the last tag: CI, the CUDA and Metal gates, a review, the changelog,
the version bump and one `Release vX.Y.Z` PR. Merging it publishes the release. A breaking change is left
to the maintainer.

## Releasing: where the version number lives {#releasing-version-bump-points}

Three files carry the number, and they must agree:

| File | What to change |
| --- | --- |
| `CMakeLists.txt` | `project(BatchLAS VERSION X.Y.Z ...)` |
| `include/batchlas/version.hh` | `BATCHLAS_VERSION_MAJOR`, `_MINOR`, `_PATCH` and `BATCHLAS_VERSION_STRING` |
| `packaging/conda/recipe.yaml` | `context: version` |

Configure stops when the first two disagree (`cmake/BatchLASVersion.cmake`); the package's own test
catches the recipe. The SONAME, the CMake package version, `batchlas.pc` and `batchlas.__version__` follow
from them. A major bump changes the SONAME, and the version probes in `examples/consumer_test.sh` need
updating with it.

## Releasing: the changelog section {#releasing-the-changelog-section}

`docs/changelog.md` follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). A PR may add
its entry under `## [Unreleased]`, but need not: the weekly release writes the entries still
missing from the PRs merged since the last tag. To release:

1. Rename `[Unreleased]` to the version with the release date, in ISO form, and open a new empty
   `[Unreleased]` above it:
   `## [1.1.0] - 2027-02-14 {#changelog-1-1-0}`. The `{#...}` id is for Doxygen; keep ids unique.
2. Group entries under `### Added`, `### Changed`, `### Deprecated`, `### Removed`, `### Fixed`
   and `### Security`. Cite a pull request as `#N`, or a commit by its short id.
3. Use Markdown links only, relative to `docs/` (`design/known-defects.md#...`); no `@ref`, which
   GitHub cannot render. The extractor rewrites relative links to `blob/<tag>/docs/...`.
4. Update the link definitions at the bottom: `[Unreleased]` compares the new tag with `HEAD`, and
   the new version gets its own line.

Check the section before tagging, exactly as the workflow will:

```bash
python3 .github/ci/release_notes.py --self-test       # the extractor still reads the format
python3 .github/ci/release_notes.py v1.1.0 --check    # tag, CMake, version.hh, a dated section
python3 .github/ci/release_notes.py v1.1.0            # the notes, on stdout
```

## Releasing: the tag and what release.yml does {#releasing-the-tag-and-the-workflow}

Let CI and the GPU gate pass (@ref dev_ci, @ref testing) on the release PR, then merge it. A merge
to `main` that changes `include/batchlas/version.hh` to a version with no tag yet runs
`.github/workflows/release.yml`, which tags the merge commit `vX.Y.Z` itself. A `version.hh`
change whose tag exists already is not a release, and the workflow skips it.

A hand-made tag still works, for a release from a commit other than the merge:

```bash
git fetch origin
git tag -a v1.1.0 -m "BatchLAS 1.1.0" <commit>
git push origin v1.1.0
```

The `notes` job (read-only) checks the tag and extracts the changelog section; `publish` creates the
release without running repository code. `--check` refuses a tag that is not `vX.Y.Z`, one that disagrees
with the versions above, and a changelog section that is missing, undated, `[YANKED]`, empty or uses
`@ref`. Nothing is published then: fix the tree on `main`, delete
a refused tag, and push the tag by hand at the fixed commit.

The release carries no built binaries (the [nightly](../ci.md#the-nightly-release) does): its assets are GitHub's own "Source code" zip and tar.gz.

## Releasing: Git LFS objects in the source archives {#releasing-git-lfs-in-archives}

`benchmarks/results/` is in Git LFS, and GitHub's source archives hold only pointers to it unless the
repository setting **Settings → General → Archives → Include Git LFS objects in archives** is on. A
release works either way: nothing builds from those files.
