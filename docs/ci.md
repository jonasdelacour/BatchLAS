# CI: what it proves, and how to stand the runner up {#dev_ci}

> **Status:** current · CUDA is tested on the self-hosted runner `jrhnbr` since 2026-12-27

Two jobs run tests. `acpp-compile` builds everything with AdaptiveCpp on a GitHub-hosted machine and
runs the suite on its CPU. `gpu-gate` builds with DPC++ and CUDA and tests on a self-hosted
workstation. Both skip the tests a change [cannot affect](#which-tests-run). `gpu-gate` runs only while the repository variable `GPU_RUNNER` is `true`; when it does not
run, the check list shows "CUDA NOT TESTED". `.github/workflows/ci.yml` is the authority.

## The jobs

Triggers: push to `main`, pull requests, `workflow_dispatch` (input `run_nightly`), cron `17 3 * * *`.

| Job | Runs on | When | Does |
| --- | --- | --- | --- |
| `cmake-lint` | `ubuntu-latest` | always | `check_cmake_syntax.py`; `cmake --list-presets=all` (no configure) |
| `exported-package` | `ubuntu-latest` | always | `check_exported_package.py --source`: no host paths in the export |
| `public-headers` | `ubuntu-latest` | always | `check_public_headers.py` (no `src/` includes), `check_no_unprefixed_includes.py`, `check_no_global_names.py` |
| `comment-density` | `ubuntu-latest` | always | `check_comment_density.py` (18% per file), `check_evidence_anchors.py`, `compare_failures.py --self-test`, `reachable_tests.py --self-test`, `check_markdown_locations.py`, each after its `--self-test` |
| `lfs-pointers` | `ubuntu-latest` | always | `check_lfs_pointers.py`: no raw content under an LFS path |
| `docs` | `ubuntu-latest` | always | `gen_db_pages.py --self-test`, pinned Doxygen 1.18.0, `BATCHLAS_DOCS_STRICT=1 sh scripts/build_docs.sh build/docs` (fails on any warning or dead cited anchor); uploads `docs-html` |
| `docs-deploy` | `ubuntu-latest` | push to `main` | Publishes the Pages artifact; fails until an admin sets Settings → Pages → Source to "GitHub Actions" |
| `acpp-compile` | `ubuntu-24.04` | always | AdaptiveCpp 25.10 generic target, CUDA off: compiles every target and the Python package, then runs the [selected](#which-tests-run) tests of `ctest -LE slow` on the CPU against `tests/known-failures-acpp-cpu.txt`. 120 min |
| `acpp-cuda-consumer` | `ubuntu-24.04` | always | Vendor-free BatchLAS for `cuda:sm_89` via acpp, installed, consumed as C++23. Nothing runs. 120 min |
| `gpu-gate` | `[self-hosted, linux, x64, cuda]` | push, pull requests from this repository's branches, cron | `scripts/gate.sh --only full --reachable` ([locally](#running-all-of-it-locally)): CUDA required at configure, the [selected](#which-tests-run) tests, the ledger; the Python package with [PyTorch, JAX and CuPy](#python-on-the-gpu); asserts `nvidia_gpu_sm_89`; `cmake --install` + `run_local_checks.sh <prefix>`. Cron and `run_nightly` run every test and add the vendor-free tree (build gated, tests reported). The gate summary is on the run page |
| `gpu-coverage` | `ubuntu-latest` | always | Named "CUDA NOT TESTED (no GPU runner)", with a warning, when `gpu-gate` cannot run |
| `nightly-package` | `ubuntu-24.04` | cron, `run_nightly` | The [conda package](guide/build.md#guide_build_conda), once every test job has passed |
| `nightly-gpu-test` | `[self-hosted, linux, x64, cuda]` | cron, `run_nightly` | `.github/ci/package_gpu_test.sh`: installs that package in a fresh environment and runs `python/tests` on the GPU |
| `nightly-release` | `ubuntu-latest` | cron | Publishes that package as the [nightly release](#the-nightly-release) |

Doxygen version bumps: [Building the site](developer/documentation.md#building-the-site).

**Not covered:** AMD/ROCm; Apple GPUs; CPU-only DPC++/`icpx` builds (reasoning at the foot of
`ci.yml`); macOS, Windows; Python on Metal; benchmarks under DPC++; performance; other NVIDIA
architectures and CUDA versions; multi-GPU; flakiness; anything a skipped test would cover.

### Which tests run {#which-tests-run}

A push or pull request runs a test only if the code it can reach has not passed before. After the
build, `scripts/reachable_tests.py` gives each ctest entry a fingerprint, and skips the entry when that
fingerprint is among those that passed on the same machine. So a new benchmark runs no kernel test,
a change to one kernel runs the tests whose binaries can call it, and a comment runs none.

| Part of the fingerprint | How it is found |
| --- | --- |
| Compiled code | The objects of the test binary, then every library object that defines a symbol one of them leaves undefined, transitively (`nm`), and the link commands. A library object whose static initialiser calls another library object counts for every test |
| The entry | Command, arguments and ctest properties; the scripts and repository files it names |
| The machine | SYCL toolchain, external shared libraries, GPU and OpenCL drivers, `BATCHLAS_*` and runtime environment variables |

The link is what the code *can* call, not what it did call, so a kernel chosen at run time counts for
every test that reaches the choice: a change to `gemm` still runs more than half of the suite.

**Every test runs** on the nightly, with `run_nightly` ticked, when `include/batchlas/version.hh`
changes (a release), and when the build tree or the record cannot be read. These always run: tests
that failed last time, and entries that run no binary of the tree (scripts, `consumer_package_tests`),
unless the ctest property `REQUIRED_FILES` lists what they read (`device_header_only_tests`). The
Python tests list the extension module there too, which then counts as their binary.
The run page says how many were selected. A skipped test passed with this same code, but maybe by
luck: the nightly is what catches a flaky one.

The record is `passed-tests.json` in the gate's persistent tree, and an Actions cache entry for
`acpp-compile`; deleting it runs everything once. AdaptiveCpp puts a random id in each object, so there
a recompiled object always counts as changed, and only a ccache hit as unchanged.

### Python on the GPU

`gpu-gate` builds the Python package and runs `python/tests` in `~/.cache/batchlas-ci/python`, a virtual
environment of about 7 GB that `.github/ci/gpu_python_env.sh` creates from
`.github/ci/python-gpu-requirements.txt` and rebuilds when that file changes. The tests hand real arrays
of PyTorch, JAX and CuPy to `batchlas.linalg` and back; there, a missing library fails instead of being
skipped. The gate shows one GPU to the tests, so the cases for a second one are skipped. For the same run
by hand, set `BATCHLAS_GATE_PYTHON` to such an interpreter before `scripts/gate.sh`.

### The nightly

It waits on `jrhnbr` until nobody uses the machine (`.github/ci/wait_until_quiet.sh`): the build lock
free, both GPUs idle, at most an eighth of the cores busy, twice a minute apart. After two hours it gives
up until the next night, with a warning on the run page. It also skips a night when `main` is still the
commit of the last full run that passed (`~/.cache/batchlas-ci/full-run-passed`).

### The nightly release

When every test job of the scheduled run has passed, CI builds the conda package, tests it on the
workstation's GPU and replaces the
[`nightly` pre-release](https://github.com/jonasdelacour/BatchLAS/releases/tag/nightly) with it. There is
one nightly at a time, and the `nightly` tag moves to its commit. After a failed test, on a night when the
workstation was busy, and while `main` is unchanged, the previous nightly stays.

To try the packaging from a branch, run the CI workflow on it with `run_nightly`: that builds and tests the
package, uploads it to the run page, and publishes nothing.

### The acpp-compile job

See [Two SYCL implementations](design/sycl-implementations.md). `--acpp-targets=generic` needs no GPU
or CUDA toolkit and has no device link; it catches DPC++-only spellings.

| Step | What |
| --- | --- |
| Toolchain | Ubuntu 24.04 `clang-20 llvm-20-dev libclang-20-dev libomp-20-dev`, netlib `liblapacke-dev liblapack-dev libblas-dev`, `ccache`; for Python `python3-dev python3-pybind11 python3-numpy python3-scipy python3-pytest` |
| AdaptiveCpp | `.github/ci/build_adaptivecpp.sh`: tag `v25.10.0` (must resolve to `9f842c70`), OpenMP + generic only; cached on tag, commit, `llvm-20-dev` version, script hash |
| BatchLAS | `.github/ci/acpp_compile.sh`: preset `acpp-tests`, `Release`, `-Werror=unknown-attributes`, `BATCHLAS_ENABLE_CUDA=OFF`, benchmarks and Python on; asserts `Using AdaptiveCpp targets: generic`, `Using AdaptiveCpp for SYCL:`, `Found LAPACKE:`, `Python tests: registered`; builds `all` |
| Completeness | `.github/ci/check_built_tests.py`: every registered ctest executable exists |
| Tests | `.github/ci/acpp_test.sh`: `ctest -LE slow`, one test per core, each on one thread; `compare_failures.py` against `tests/known-failures-acpp-cpu.txt`. With a third argument, the record of passed tests, only the [selected](#which-tests-run) ones |

Blind spot: with CUDA off, `src/backends/{cublas,cusolver,cusparse}.cc` and every `#if BATCHLAS_HAS_CUDA_BACKEND` block are not compiled. The tests run the
NETLIB instantiations on AdaptiveCpp's OpenMP device, whose sub-group size is 1, so kernels that need
32 lanes are refused there, and the `slow` label and two cases named in `acpp_test.sh` do not run.

```bash
.github/ci/build_adaptivecpp.sh "$HOME/acpp-ci"          # or reuse an existing 25.10 install
JOBS=32 .github/ci/acpp_compile.sh "$HOME/acpp-ci" build/acpp-ci
.github/ci/acpp_test.sh build/acpp-ci /tmp/acpp-tests        # about 11 minutes on 4 cores
```

### The acpp-cuda-consumer job {#ci_acpp_cuda_consumer_job}

`acpp -std=c++23 --acpp-targets=cuda:sm_89` as an outside project, against CUDA 12.8 from NVIDIA's apt
repo (acpp 25.10's clang rejects CUDA 13; see
[multipass CUDA](design/sycl-implementations.md#sycl-impl-cuda-aot)). AdaptiveCpp is built with
`ACPP_CUDA_PATH`; BatchLAS with `BATCHLAS_ACPP_TARGETS=cuda:sm_89`, `BATCHLAS_ENABLE_VENDOR_BLAS=OFF`,
target `batchlas_components`. Asserts: `backend_config.h` has `BATCHLAS_HAS_CUDA_BACKEND 1` and 0 for
`CUBLAS`, `CUSOLVER`, `CUSPARSE`, `LAPACKE`, `CBLAS`; `readelf -d` of every installed `libbatchlas*.so`
`NEEDED`s no LAPACKE, CBLAS, BLAS or CUDA math library; the `examples/consumer` verbose build shows
`-std=c++23` and `--acpp-targets=cuda:sm_89`.

## Standing up the self-hosted runner

`jrhnbr` was set up this way on 2026-12-27. Do these in order; the first keeps strangers' code off the machine.

1. **Approval for forks.** Settings → Actions → General → "Approval for running fork pull request
   workflows from contributors": choose **Require approval for all external contributors**, Save.
2. **The hook.** On the workstation, from a checkout of `main`:

   ```bash
   install -m 755 .github/ci/runner_job_started.sh ~/batchlas-runner-hook.sh
   ```

3. **The runner.** Settings → Actions → Runners → New self-hosted runner → Linux, x64 (a 404
   means the browser is signed out). In the home directory run the page's "Download" commands only,
   which create `~/actions-runner`, then, with the page's one-hour token:

   ```bash
   cd ~/actions-runner
   ./config.sh --url https://github.com/jonasdelacour/BatchLAS --token <REGISTRATION_TOKEN> \
     --name jrhnbr --labels cuda --work _work --unattended --replace
   echo "ACTIONS_RUNNER_HOOK_JOB_STARTED=$HOME/batchlas-runner-hook.sh" >> .env
   sudo ./svc.sh install "$USER"     # not root: HOME must be yours, for ccache and the gate trees
   sudo ./svc.sh start && sudo ./svc.sh status
   ```

4. **The switch.** Settings → Secrets and variables → Actions → Variables → New repository variable:
   `GPU_RUNNER` = `true`. Then run the CI workflow on `main` from the Actions tab.

Use the system service, not `./run.sh` (inherits the login shell, so it hides the environment trap)
and not a `systemd --user` unit (`Linger=no`). The job needs `git-lfs` on the `PATH` below. To take
the machine out of CI, set `GPU_RUNNER` to `false` and `sudo ./svc.sh stop`.

### Who may use the runner {#who-may-use-the-runner}

A job runs as the workstation's user, with that user's files and keys. The repository is public, and a
fork's pull request runs the fork's copy of `ci.yml`, so nothing in this repository's workflow can keep
a fork off the runner. Two things on the owner's side do:

- **The approval setting.** No workflow of an outside contributor's pull request starts until a
  maintainer approves it. GitHub's default asks only for first-time contributors. Approving a run
  approves its workflow file: read the pull request's `.github/` first.
- **The hook.** `.github/ci/runner_job_started.sh` runs before every job and refuses a pull request
  from a fork, any event other than `push`, `pull_request`, `schedule` and `workflow_dispatch`, and
  another repository's job. It is a copy outside the checkout, so a pull request cannot change it;
  copy it again after editing it.

The `if:` on `gpu-gate` only makes a fork's job show as skipped instead of refused.

### Sharing the box {#sharing-the-box}

`scripts/gate.sh` holds `/tmp/batchlas-build.lock` from its first build to its last test, in CI as by
hand, so a CI gate, a release gate and a pre-push gate never overlap: each waits for the one before.
A timing campaign gets the same protection by holding the lock itself:

```bash
flock /tmp/batchlas-build.lock <the campaign's command>
```

It then starts after a running CI gate, and CI waits until it ends (the job allows 12 h). Without the
lock a campaign can share the box with a CI gate: the gate avoids busy GPUs, not a busy machine.
`scripts/b` does not take this lock in its default mode, so builds inside the campaign are fine;
`scripts/gate.sh` does, so never run it inside. `cat /tmp/batchlas-build.lock.info` names the last
holder that recorded itself.

### Disk space {#disk-space}

What CI keeps on the workstation, in `~/.cache/batchlas-ci`, is a fixed set that is overwritten in place:
the trees `build-gate`, `build-gate-vf` and `build-perf`, and the Python environment. Every other build tree
is temporary. `scripts/build_trees.py` empties it: object files, libraries, programs and compiler
temporaries go; logs, results and the configuration stay, and `scripts/b` builds it again.

| | |
| --- | --- |
| Which trees | Those listed in `~/.cache/batchlas-trees`: `scripts/b` lists a tree that holds no object file yet, `seed_build_tree.sh` the one it makes, and `build_trees.py add TREE` any other |
| Never | Trees built before this existed or without `scripts/b`; those of the main checkout (`~/BatchLAS`, `~/Projects/BatchLAS`) itself, which seed the others; `BATCHLAS_KEEP_TREE=1` (the CI trees); `build_trees.py keep TREE`; a tree that a process runs in or from |
| When | Its `build_trees.py run` job ended, failed, was stopped or has vanished; 3 days without use (`BATCHLAS_TREES_DAYS`); 6 hours without use, longest unused first, while all listed trees exceed 40 GB (`BATCHLAS_TREES_MAX_GB`) |
| Who does it | Every `scripts/b`, and every `gpu-gate` job, so at least once a day on the workstation |

`gpu-gate` sets `TMPDIR` to a folder in the runner's `_work/_temp`, which the runner empties before and
after every job, so a full `/tmp` does not fail the tests and a job leaves nothing behind.

`scripts/b` compresses build logs older than a day. The compiler cache has its own limit, 20 GB
(`BATCHLAS_CCACHE_MAXSIZE`).

## The performance check {#the-performance-check}

`.github/workflows/perf.yml` runs `.github/ci/perf_check.sh` on the workstation every Saturday (06:43
UTC), or by hand from the Actions tab on any branch, with a choice of ops. It holds the build lock,
times every kernel of every op on random shapes with `select_pilot_benchmark`, first on the RTX 4090 and
then on the CPU (`select_pilot_cpu_benchmark`, operands up to 64 MiB instead of 512), and puts a report on the run
page (`scripts/perf_watch.py`).
The same script times Metal and the CPU on a Mac (`acpp-metal`, macOS has no runner). The project's Mac Studio runs it from
launchd on Saturdays and keeps its reports in `~/.cache/batchlas-ci/perf`. No machine covers Blackwell, AMD
or Intel GPUs. The report lists:

- shapes over 1.15x the time of the previous weekly run, and the average per op;
- shapes where the default choice trails the fastest kernel, and what racing cost;
- headroom: shapes that run at a lower Gflop/s than a smaller problem of the same op, which points at a
  weak or missing kernel. Cache effects show up here too, so profile before believing a row.

The seeds are fixed, so every run times the same shapes. Weekly runs are kept on the workstation in
`~/.cache/batchlas-ci/perf`; a run by hand is compared with the newest of them and kept only if
you tick `keep`. A slow result
never fails the run, and nothing in it feeds back into which kernel the library picks. One run is not
proof of a regression: repeat it before acting. A pull request that changes these files gets a short run.

## The environment trap

The service gets `/etc/environment` only: no `/opt/dpcpp-cuda`, no CUDA, no `LD_LIBRARY_PATH`. Under
`BATCHLAS_ENABLE_CUDA=AUTO` that configures and passes `ctest` as a CPU-only build, so `ci.yml` records
the toolchain and runs `scripts/agent/gpu_health.sh`, `scripts/gate.sh` pins
`-DBATCHLAS_ENABLE_CUDA=ON`, and the job greps the configure log for `nvidia_gpu_sm_89`. Keep all three.

| Variable | Value |
| --- | --- |
| `PATH` | prepend `/opt/dpcpp-cuda/bin`, `/usr/local/cuda-13.3/bin` |
| `LD_LIBRARY_PATH` | `/opt/dpcpp-cuda/lib` (mandatory), `/usr/local/cuda-13.3/lib64`, `/opt/intel/oneapi-tbb-2022.3.0/lib/intel64/gcc4.8`, `/usr/lib/x86_64-linux-gnu` |
| `CUDA_PATH` | `/usr/local/cuda-13.3` |
| `HOME` | `/home/jonaslacour` (from the service user) |

Must not be set: `LIBRARY_PATH` (drags the HPC SDK `libgomp` into links), `BATCHLAS_TEST_BACKEND` /
`BATCHLAS_TEST_FLOAT_TYPE` (a typo skips every test green), `OPENBLAS_CORETYPE` (set per test).

The workflow `env:` block is authoritative; `~/actions-runner/.env` holds only the hook's path and is
read at service start.

## The known-failures workflow

`main` is not green. The gate is not `ctest`'s exit code: `.github/ci/compare_failures.py` judges the
gtest XML and ctest JUnit against the ledger `tests/known-failures.txt` (expected failures, one per
line, each with a `#` reason; a debt ledger, not an allowlist).

```bash
mkdir -p build-dev-tests/gtest-xml
GTEST_OUTPUT=xml:build-dev-tests/gtest-xml/ \
    ctest --preset dev-tests --output-junit ctest.xml      # trailing slash: one XML per executable
python3 .github/ci/compare_failures.py --junit ctest.xml \
    --gtest-dir build-dev-tests/gtest-xml \
    --require consumer_package_tests --expected-tests-from build-dev-tests
```

| Flag | Meaning |
| --- | --- |
| `--known` | Ledger (`acpp_test.sh` names `-acpp-cpu.txt`); default by tree: `known-failures.txt` (DPC++), `-acpp.txt` (`--sycl-impl ACPP`), `-acpp-metal.txt` (`--gpu-family METAL`), `-acpp-cuda.txt` (`--acpp-targets cuda:sm_XX`); `--build-dir <tree>` reads these from the cache |
| `--host-ledger` | Per-host supplement `tests/known-failures-host-<host>.txt`; DPC++ trees only |
| `--expected-tests-from <tree>` | JUnit count must equal `ctest -N` of the tree (catches a truncated run); add `--label-exclude slow` after `-LE slow` |
| `--min-tests N` | Fixed floor from a known-good full configure of `main`, never the tree under test. `scripts/gate.sh`: 100 (full) |
| `--require <test>` | Anything but a real pass is an error; full runs only (`consumer_package_tests` is `slow`) |

Exit 1 on `NEW FAILURES` (failed, not listed) and on `NEWLY PASSING` (listed, passed: delete the line
in the same commit as the fix). Also reported: `SKIPPED` (no case executed), `LISTED BUT NOT IN THIS
REPORT` (did not run), `[COARSE: …]` (matched at ctest level only).

Entries are `<ctest-test>::<Suite>.<Case>`; pin typed tests with `;type_param=<spelling>` (the script
prints the observed spelling; a mismatched pin is an error). Typed-test indices shift with the
configuration (`SteqrTest/0` differs under `BATCHLAS_CPU_TARGET=none`), and `lanczos_tests` compiles to
zero tests without a GPU backend, so its entries land in `LISTED BUT NOT IN THIS REPORT`.

## Running all of it locally

```bash
.github/ci/run_local_checks.sh                 # exactly what the hosted static jobs run
.github/ci/run_local_checks.sh /tmp/inst       # ...plus the package installed with cmake --install
BATCHLAS_BUILD_DIR=build .github/ci/run_local_checks.sh   # picks the tree's ledger
```

It builds the docs when Doxygen 1.18+ is on `PATH` (`DOXYGEN=` to override; `BATCHLAS_DOCS_STRICT=1`
to match the `docs` job).

The full tree by hand (the preset sets `execution.jobs=1`; do not add `-j`):

```bash
cmake --preset dev-tests -DBATCHLAS_ENABLE_CUDA=ON
cmake --build --preset dev-tests
ctest --preset dev-tests
```

`scripts/gate.sh` does this on persistent trees:
`build-gate` (full ctest, `compare_failures.py`; report `build-gate/gate/compare.txt`) and
`build-gate-vf` (`-DBATCHLAS_ENABLE_VENDOR_BLAS=OFF`, `-LE slow`, no ledger), summary in
`build-gate/gate-summary.txt`. It sets `ONEAPI_DEVICE_SELECTOR='cuda:*;opencl:cpu'` when unset and
`sycl-ls` lists `native_cpu`. Serial on the 4090 box (2026-10): `-LE 'slow|heavy'` 416 s, full 1287 s.

Both trees build first. With two GPUs visible, the two ctests then run at once, each serial: vf on
the first GPU, full on the second, each with `DPCPP_CPU_NUM_CUS` at cores/2 (the Intel OpenCL CPU
runtime's thread count; on threadripper02 the default 64-thread pool burned 96 s of sys time for
7 s of wall). The full tree used to wait for the vf tree's 3939 s. Each tree's ctest gets its own
`TMPDIR` (`$TMPDIR/batchlas-gate-<user>-<full|vf>`, outside the checkout: `tune_tests` builds a
scratch git repo there), so the death-test scratch paths cannot collide. Without
`CUDA_VISIBLE_DEVICES`, GPUs above `BATCHLAS_GPU_BUSY_UTIL` % (30) or with compute processes
holding more than `BATCHLAS_GPU_BUSY_MEM_MB` (4096; desktop graphics do not count) are skipped; with
one idle GPU left, both trees run on it, one after the other. So does a busy box: more than
`BATCHLAS_GATE_MAX_LOAD` busy cores (default cores/4, a 2 s `/proc/stat` sample after the builds,
so the gate's own build does not count) or another process above 200% CPU (the summary names it). `--serial`, a single
visible GPU (`CUDA_VISIBLE_DEVICES=0`), `--parallel` or
`--only` run one tree at a time. `--no-build` tests the trees as built (the summary header says
`no-build`), and `BATCHLAS_GATE_DIR` / `BATCHLAS_GATE_VF_DIR` / `BATCHLAS_BUILD_LOCK` point
the gate at other trees and another lock. `--reachable` runs only the [tests whose code
changed](#which-tests-run) since they last passed in that tree.

Each ctest writes `<tree>/gate/rss.tsv` (`scripts/gate_rss.py`; Linux): peak summed RSS per ctest
entry, death-test children included, the box's lowest `MemAvailable`, and a cross-check against
`/usr/bin/time`'s exact largest process. The summary quotes the top three entries. After each run,
the gate rewrites `Testing/Temporary/CTestCostData.txt` from the junit times. A serial ctest never
reads that file and writes time/runs, so the costs had sunk to half the real times, and any
ranking built on them was wrong.

Not a pre-push gate: `-LE slow` (no slow suites, no `consumer_package_tests`), `-LE 'slow|heavy'` (also
no saturating-batch race guards), `BATCHLAS_TEST_TARGET_SET=smoke`. Scoping table: `tests/README.md`.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Runner offline | Unit not enabled after reboot; registration removed; failed self-update | `sudo ~/actions-runner/svc.sh status`, `journalctl -u 'actions.runner.*' -n 100`; restart or re-run `config.sh --replace` |
| Workflow stuck for hours | No online runner, or another gate or campaign holds `/tmp/batchlas-build.lock` | Check the Actions tab and `/tmp/batchlas-build.lock.info`; times out at 12 h |
| ccache never warms | Bare `ccache` launcher hashes absolute paths | Use `<builddir>/batchlas-ccache` (`cmake/BatchLASCcache.cmake`). Links are never cached |
| Green, but packaging untested | `consumer_package_tests` skips with code 77 | `--require consumer_package_tests` (`scripts/gate.sh` passes it) |
| Green, zero assertions | `GTEST_SKIP()` in `BatchLASTest::SetUp` (bad `BATCHLAS_TEST_BACKEND`/`_FLOAT_TYPE`) | Read `SKIPPED` in the `compare_failures.py` report, not the exit code |

### OOM kill during ctest

`ctest` dies with no test failure or "Child aborted"; `dmesg -T | grep -i 'killed process'` names the
victim. The box has 125 GB and no swap, and both recorded kills had a build or a second `ctest`
running. Stop everything else and keep each `ctest` serial. The gate's two-tree phase is the
exception, and it is safe for these reasons: it starts only after both builds have finished, it
holds the build lock, so no build can start beside it, and it records per-entry peak RSS and the
box's lowest `MemAvailable` (`<tree>/gate/rss.tsv`). If that minimum nears zero, run
`scripts/gate.sh --serial`.
