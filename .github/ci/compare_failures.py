#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate a ctest run against tests/known-failures.txt, so a not-green tree can still have CI.

THE DEFECT THIS EXISTS FOR
    `main` fails four tests and has for months (two in lanczos_tests, two in
    steqr_tests). A CI job that fails on a non-zero ctest exit can therefore
    never go green, and a job that never goes green is switched off within a
    week -- which is how this project ended up with .github/workflows/ci.yml
    running three text scanners and nothing else. Compile errors, link errors,
    ABI breakage and wrong numbers all pass that workflow. This script is what
    lets a real ctest run be a gate: it fails on any failure that is NOT in the
    ledger, and it warns when a ledger entry starts passing, so the ledger
    cannot quietly become a place to hide regressions.

    Nothing else can do this. ctest's exit code is one bit and cannot express
    "these four are expected"; `-E` would silently suppress the other 40-odd
    cases in the same two binaries; and ctest exits 0 on a SKIP, so it cannot
    tell a run that tested packaging from one whose packaging test found no
    device and gave up.

GRANULARITY: GTEST CASE, NOT CTEST TEST
    The ledger is keyed `<ctest-test>::<Suite>.<Case>`, read from per-binary
    gtest XML. Keying it on the ctest test name instead would mask every case in
    lanczos_tests and all 10 TYPED_TESTs x 4 instantiations of steqr_tests --
    about 40 cases -- in order to excuse 4. ctest's own junit is kept as a
    second layer rather than replaced, for two things it alone can see:
    consumer_package_tests is a bash script that writes no gtest XML at all, and
    a test binary that was never built appears only there.

    Get the gtest layer by exporting GTEST_OUTPUT before the run; no CMake change
    is needed, because CMake's per-test ENVIRONMENT property is additive:

        mkdir -p build-dev-tests/gtest-xml
        GTEST_OUTPUT=xml:build-dev-tests/gtest-xml/ \
            ctest --preset dev-tests --output-junit ctest.xml
        python3 .github/ci/compare_failures.py --junit ctest.xml \
            --gtest-dir build-dev-tests/gtest-xml \
            --require consumer_package_tests \
            --expected-tests-from build-dev-tests

    The trailing slash on GTEST_OUTPUT is required -- it selects directory mode.

THE TWO XML SCHEMAS DISAGREE ABOUT WHICH ATTRIBUTE CARRIES THE OUTCOME
    In ctest's junit, `status` is the outcome: run / fail / notrun / disabled.
    In gtest's XML, `status` only says whether the case was attempted and
    `result` carries the outcome (completed / skipped / suppressed) -- a
    *failing* gtest case is status="run" result="completed" with a <failure>
    child. Reusing one parser's logic on the other file reads every skip as a
    pass. They are parsed separately here, on purpose.

WHAT COUNTS AS A FAILURE, AND THE JUNIT BLIND SPOT
    A ctest test whose executable does not exist emits the SAME status="notrun"
    and the SAME <skipped> child as a legitimate SKIP_RETURN_CODE=77 skip,
    differing only in the message text -- and ctest folds it into the file's
    `skipped=` count while its own exit code calls it a failure. So the summary
    attributes on the root element are not trusted here at all; every case is
    classified individually, and a <skipped message> that is not one of ctest's
    two known skip reasons is treated as a HARD FAILURE rather than defaulted to
    benign. If a CMake upgrade rewords those strings this script starts failing
    loudly, which is the correct direction to be wrong in.

WHAT THIS DOES NOT CATCH
    * A vacuous green run. GTEST_SKIP inside BatchLASTest::SetUp exits 0, and
      should_run_backend treats an unrecognised BATCHLAS_TEST_BACKEND value as
      "skip everything", so one typo in a CI env var turns every test green with
      zero assertions. The SKIPPED section below reports every binary in which
      no case executed, but reporting is all it does -- CI must also simply not
      set BATCHLAS_TEST_BACKEND or BATCHLAS_TEST_FLOAT_TYPE.
    * A truncated run, unless you pass --expected-tests or --expected-tests-from.
      A count from the tested tree (--expected-tests-from) sees only a run that
      stopped early; a configure that registered fewer tests shrinks the count
      with it, which only the checked-in --min-tests floor catches. A never-built
      executable is not a count problem: it is still registered, and its
      notrun testcase is classified FAILED below.
    * Anything about the build. This reads reports; it never compiles.
    * Flakiness. One run in, one verdict out.

Usage:
    python3 .github/ci/compare_failures.py --junit FILE [--gtest-dir DIR]
                                           [--known FILE | --sycl-impl DPCPP|ACPP
                                            [--gpu-family METAL] | --build-dir DIR]
                                           [--require NAME]...
                                           [--expected-tests N | --expected-tests-from DIR
                                            [--label-exclude REGEX]] [--min-tests N]
    python3 .github/ci/compare_failures.py --self-test
Exit code 0 = gated clean (warnings are still possible), 1 = gate failed.
"""

import argparse
import os
import re
import socket
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_KNOWN = os.path.join(REPO, "tests", "known-failures.txt")
# An AdaptiveCpp build has its own, self-contained ledger: the shared defects are listed in both,
# because an entry that passes under one implementation would otherwise fail the other's gate.
DEFAULT_KNOWN_ACPP = os.path.join(REPO, "tests", "known-failures-acpp.txt")


# An AdaptiveCpp Metal tree (BATCHLAS_GPU_FAMILY_RESOLVED=METAL) has a third, also
# self-contained ledger: no device fp64 and a different GPU, so few entries are shared.
DEFAULT_KNOWN_ACPP_METAL = os.path.join(REPO, "tests", "known-failures-acpp-metal.txt")

# An AdaptiveCpp multipass CUDA tree (BATCHLAS_ACPP_TARGETS=cuda:sm_XX) has a fourth: its
# failures differ from the generic tree's, and a multipass-only entry would read NEWLY PASSING there.
DEFAULT_KNOWN_ACPP_CUDA = os.path.join(REPO, "tests", "known-failures-acpp-cuda.txt")


def cache_value_of(build_dir, name, keep_empty=False):
    """The value of cache entry NAME in a configured tree's CMakeCache.txt, or None.

    An entry that is present but empty is None too, unless KEEP_EMPTY returns it as "".
    """
    try:
        with open(os.path.join(build_dir, "CMakeCache.txt"), encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith(name + ":"):
                    value = line.split("=", 1)[1].strip()
                    return value if (value or keep_empty) else None
    except OSError:
        pass
    return None


def sycl_impl_of(build_dir):
    """BATCHLAS_SYCL_IMPL_RESOLVED from a configured tree's cache, or None."""
    return cache_value_of(build_dir, "BATCHLAS_SYCL_IMPL_RESOLVED")


# A per-machine supplement, read on top of the default ledger only (never with --known): defects
# that reproduce on one box's driver, DPC++ build or GPU and nowhere else (the 2x4090 box's
# native_cpu and SYCL-assertion crashes). It may name a whole ctest test, which the main ledger
# avoids, because a crashed binary writes no gtest XML to name a case from. DPC++ trees only: its
# entries pin DPC++ type_params and whole binaries, which on an acpp tree would excuse other crashes.
def default_host_ledger(impl, host=None):
    if impl == "ACPP":
        return None
    host = (host or socket.gethostname()).split(".", 1)[0].lower()
    path = os.path.join(REPO, "tests", "known-failures-host-%s.txt" % host)
    return path if os.path.isfile(path) else None


def default_ledger(impl, gpu_family, acpp_targets=None):
    if impl == "ACPP" and gpu_family == "METAL":
        return DEFAULT_KNOWN_ACPP_METAL
    if impl == "ACPP" and (acpp_targets or "").startswith("cuda:"):
        return DEFAULT_KNOWN_ACPP_CUDA
    return DEFAULT_KNOWN_ACPP if impl == "ACPP" else DEFAULT_KNOWN

# The only two <skipped message> values ctest 3.28 emits for a real skip. A
# third value means something else went wrong -- "Unable to find executable"
# above all -- and must not be waved through as a skip.
CTEST_REAL_SKIP = re.compile(r"^(SKIP_RETURN_CODE=\d+|SKIP_REGULAR_EXPRESSION_MATCHED)$")

# GTEST_OUTPUT directory mode names the file after the EXECUTABLE, so the eight
# route-pinned reruns collide with their unpinned twin and gtest disambiguates
# with a counter: gemm_tests.xml and gemm_tests_1.xml. Which one holds the
# pinned run is decided by ctest execution order, not by anything declared.
RERUN_SUFFIX = re.compile(r"^(.*)_(\d+)$")

# A <name>_heavy ctest entry (tests/CMakeLists.txt, BATCHLAS_HEAVY_TESTS) runs the cases of
# <name>'s executable that <name> itself filters out, and writes <name>_heavy.xml. The two
# filters are exact complements, so folding the file back onto <name> loses nothing and a
# ledger line keeps naming the executable whichever tier the case runs in. A <name>_slow
# entry (BATCHLAS_SLOW_CASES_<name>) is the same kind of complement and folds the same way.
HEAVY_SUFFIX = "_heavy"
TIER_SUFFIXES = (HEAVY_SUFFIX, "_slow")

# ctest's own words for "the process died" rather than "a test case reported a
# failure". gtest writes its XML only at the end of a run, so any of these means
# there IS no case-level evidence -- and a ledger entry naming one case must not
# be allowed to excuse the whole binary dying. This repo aborts on SYCL
# assertions in exactly the two suites the ledger lists, so it is not a
# hypothetical.
_PROCESS_DEATH = ("segfault", "sigsegv", "sigabrt", "aborted", "timeout", "timed out",
                  "exception", "illegal", "bus error", "child aborted", "numerical")


def _is_process_death(detail):
    d = (detail or "").lower()
    return any(w in d for w in _PROCESS_DEATH)

PASSED, FAILED, SKIPPED, DISABLED = "passed", "failed", "skipped", "disabled"


class Result(object):
    """One outcome, from either layer, under one ledger-shaped identity."""

    def __init__(self, ident, outcome, detail="", type_param=None, source="", ran=True):
        self.ident = ident
        self.outcome = outcome
        self.detail = detail
        self.type_param = type_param
        self.source = source
        # False only for "ctest called this a skip but the test never executed"
        # -- a missing executable, above all. Such a result is a failure that the
        # ledger must NOT be allowed to absorb: a build that produced no
        # steqr_tests binary would otherwise be reported as the two steqr
        # failures we already know about, which is the exact blind spot this
        # script's header claims to close.
        self.ran = ran


def read_known(path):
    """Parse the ledger. Returns ([(ident, type_param_or_None, lineno)], findings)."""
    entries, findings = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            # ';' is the field separator because it is the one punctuation mark
            # that cannot occur in a C++ template-id, and a type_param is a
            # template-id: 'SteqrConfig<double, (batchlas::Backend)6>' carries
            # commas, spaces, angle brackets, colons and parentheses.
            ident, type_param = line, None
            if ";" in line:
                ident, _, rest = line.partition(";")
                ident = ident.strip()
                key, _, value = rest.partition("=")
                if key.strip() != "type_param":
                    findings.append("%s:%d: error: unknown field %r "
                                    "(only `;type_param=<...>` is understood)"
                                    % (os.path.relpath(path, REPO), lineno, key.strip()))
                    continue
                type_param = value.strip()
            entries.append((ident, type_param, lineno))
    return entries, findings


def read_junit(path):
    """ctest --output-junit. `status` is the outcome here; the summary counts are not trusted."""
    results = []
    root = ET.parse(path).getroot()
    for tc in root.iter("testcase"):
        # name and classname are both the ctest test name; either will do.
        name = tc.get("name") or tc.get("classname") or "(unnamed)"
        status = tc.get("status") or ""
        skipped = tc.find("skipped")
        if status == "run":
            results.append(Result(name, PASSED, source=path))
        elif status == "fail":
            failure = tc.find("failure")
            detail = (failure.get("message") if failure is not None else "") or "Failed"
            results.append(Result(name, FAILED, detail, source=path))
        elif status == "disabled":
            results.append(Result(name, DISABLED, "DISABLED property", source=path))
        elif status == "notrun":
            message = (skipped.get("message") if skipped is not None else "") or ""
            if CTEST_REAL_SKIP.match(message):
                results.append(Result(name, SKIPPED, message, source=path))
            else:
                # The blind spot: a never-built executable lands here, looking
                # exactly like a skip apart from this string.
                results.append(Result(name, FAILED,
                                      "not run (%s) -- ctest records this as a skip, but the "
                                      "test did not execute" % (message or "no reason given"),
                                      source=path, ran=False))
        else:
            results.append(Result(name, FAILED, "unrecognised ctest status %r" % status,
                                  source=path))
    return results


def read_gtest_dir(path, junit_names):
    """Per-binary gtest XML. `result` is the outcome here, NOT `status`.

    Returns (results, binaries, ambiguous). `binaries` is every executable that
    wrote a file -- needed to tell "this case passed" from "this binary produced
    no XML at all", which are very different things for a ledger entry.
    """
    results, binaries, ambiguous = [], set(), set()
    names = sorted(n for n in os.listdir(path) if n.endswith(".xml"))
    stems = set(n[:-len(".xml")] for n in names)
    for name in names:
        binary = name[:-len(".xml")]
        # Fold gemm_tests_1.xml back onto gemm_tests, but remember that we did:
        # a failure reported out of one of these cannot be attributed to the
        # pinned or the unpinned run with any confidence.
        # Route-pinned reruns (tests/CMakeLists.txt registers 8 of them: gemm,
        # gemv, trsm, potrf, geqrf, orgqr, getrf, spmm) share an executable with
        # their unpinned twin, so gemm_tests_1.xml and gemm_tests.xml describe
        # DIFFERENT runs of the same cases.
        #
        # This used to fold `_1` back onto the bare name. That did not merely
        # lose attribution, it erased failures: files are read in sorted order
        # and reconcile() assigns by identity, so the passing `_1` result
        # overwrote a genuine failure from the unpinned run and the failure
        # appeared in no section at all. `_1` is the NATIVE rerun, so the
        # direction erased was a default-route (vendor) regression -- 16 of the
        # 70 ctest tests, and the half more likely to matter.
        #
        # Each file now keeps its own identity. A pinned rerun's failure is
        # reported against `gemm_tests_1::Suite.Case`, which is exactly what a
        # ledger entry would have to name to excuse it.
        m = RERUN_SUFFIX.match(binary)
        if m and (m.group(1) in junit_names or m.group(1) in stems):
            ambiguous.add(binary)
        binaries.add(binary)
        owner = binary
        for suffix in TIER_SUFFIXES:
            if binary.endswith(suffix) and len(binary) > len(suffix):
                owner = binary[:-len(suffix)]
                binaries.add(owner)
                break
        full = os.path.join(path, name)
        for tc in ET.parse(full).getroot().iter("testcase"):
            ident = "%s::%s.%s" % (owner, tc.get("classname") or "", tc.get("name") or "")
            result = tc.get("result")
            failure = tc.find("failure")
            if failure is None:
                failure = tc.find("error")
            if result == "skipped":
                outcome, detail = SKIPPED, "GTEST_SKIP"
            elif result == "suppressed":
                outcome, detail = DISABLED, "DISABLED_ prefix"
            elif failure is not None:
                head = (failure.get("message") or "").strip().splitlines()
                outcome, detail = FAILED, head[0] if head else "failed"
            elif result in (None, "completed"):
                # Older gtest omits `result`; fall back to `status`, where
                # notrun means a DISABLED_ case.
                outcome = DISABLED if tc.get("status") == "notrun" else PASSED
                detail = ""
            else:
                outcome, detail = FAILED, "unrecognised gtest result %r" % result
            results.append(Result(ident, outcome, detail, tc.get("type_param"), source=full))
    return results, binaries, ambiguous


def reconcile(junit_results, gtest_results, gtest_binaries):
    """Fold the two layers into one identity space.

    A ctest test that failed is attributed to its failing gtest CASES where we
    have them; where we do not -- a bash script, a binary that crashed before
    writing XML, a run with no --gtest-dir -- the ctest test name is itself the
    identity. That one rule is what lets consumer_package_tests and a typed
    gtest case live in the same ledger.
    """
    by_ident = {}
    failing_binaries = set()
    for r in gtest_results:
        # Worst outcome wins. Two files can still land on one identity (a rerun
        # whose stem is not matched, a hand-assembled report), and a PASSED must
        # never overwrite a FAILED -- that is how a real failure disappeared.
        prev = by_ident.get(r.ident)
        if prev is None or (prev.outcome != FAILED and r.outcome == FAILED):
            by_ident[r.ident] = r
        if r.outcome == FAILED:
            # The FILE's stem, not the ident's: a folded <name>_heavy failure must excuse
            # only the <name>_heavy ctest entry, never a process death of <name>.
            failing_binaries.add(os.path.basename(r.source)[:-len(".xml")])
    for r in junit_results:
        if r.outcome == FAILED and r.ident in failing_binaries:
            continue  # already accounted for, case by case
        # A rerun of a whole suite (<exe>_native, <exe>_race) writes its XML as <exe>.xml or <exe>_1.xml, so
        # its failing cases are already there under those names. A process death is not. Only
        # when every failing run left its own failing file: two concurrent runs can write one
        # <exe>.xml, and the surviving file then holds only the other run's cases.
        if r.outcome == FAILED and r.ident.endswith(("_native", "_race")) and not _is_process_death(r.detail):
            stem = r.ident.rsplit("_", 1)[0]
            files = set(b for b in gtest_binaries
                        if b == stem or (RERUN_SUFFIX.match(b) and RERUN_SUFFIX.match(b).group(1) == stem))
            runs_failed = sum(1 for j in junit_results if j.outcome == FAILED and j.ident in (stem, stem + "_native", stem + "_race"))
            if len(files & failing_binaries) >= runs_failed:
                continue
        if r.outcome in (PASSED, SKIPPED, DISABLED) and r.ident in gtest_binaries:
            continue  # the gtest layer is strictly more precise
        by_ident[r.ident] = r
    return by_ident


def section(title, rows):
    print("")
    print("=== %s (%d) ===" % (title, len(rows)))
    for text in rows:
        print("  %s" % text)
    if not rows:
        print("  (none)")


def registered_tests(build_dir, label_exclude):
    """`ctest -N` count of the tests registered in build_dir (minus -LE label_exclude), or None."""
    if not os.path.isdir(build_dir):
        return None
    cmd = ["ctest", "--test-dir", build_dir, "-N"] + (["-LE", label_exclude] if label_exclude else [])
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    found = re.search(r"^Total Tests: (\d+)$", out.stdout, re.M)
    return int(found.group(1)) if out.returncode == 0 and found else None

# Two registered ctest tests, one slow-labelled; a junit holding only the fast one.
_FIXTURE_CTEST = ('add_test(alpha "true")\nadd_test(beta "true")\n'
                  'set_tests_properties(beta PROPERTIES LABELS "slow")\n')
_FIXTURE_JUNIT = ('<?xml version="1.0"?>\n<testsuite tests="1">'
                  '<testcase name="alpha" classname="alpha" status="run"/></testsuite>\n')
# gemm_x and its gemm_x_heavy tier; the heavy file holds the one failing case.
_FIXTURE_HEAVY_XML = ('<?xml version="1.0"?>\n<testsuites><testsuite name="S">'
                      '<testcase name="C" classname="S" status="run" result="completed">'
                      '<failure message="boom"/></testcase></testsuite></testsuites>\n')
_FIXTURE_BASE_XML = ('<?xml version="1.0"?>\n<testsuites><testsuite name="S">'
                     '<testcase name="D" classname="S" status="run" result="completed"/>'
                     "</testsuite></testsuites>\n")


def _heavy_junit(base_status, heavy_status):
    case = '<testcase name="%s" classname="%s" status="%s">%s</testcase>'
    fail = '<failure message="Failed"/>'
    return ('<?xml version="1.0"?>\n<testsuite tests="2">'
            + case % ("gemm_x", "gemm_x", base_status, fail if base_status == "fail" else "")
            + case % ("gemm_x_heavy", "gemm_x_heavy", heavy_status, fail if heavy_status == "fail" else "")
            + "</testsuite>\n")


def self_test():
    """Arm --expected-tests-from both ways against a two-test CTestTestfile fixture."""
    print("== compare_failures self-test (expected vs observed exit code)")
    tmp = tempfile.mkdtemp(prefix="compare_failures_selftest_")
    bad = 0
    try:
        build = os.path.join(tmp, "build")
        os.mkdir(build)
        with open(os.path.join(build, "CTestTestfile.cmake"), "w") as fh:
            fh.write(_FIXTURE_CTEST)
        junit, known = os.path.join(tmp, "junit.xml"), os.path.join(tmp, "known.txt")
        with open(junit, "w") as fh:
            fh.write(_FIXTURE_JUNIT)
        open(known, "w").close()
        base = ["compare_failures", "--junit", junit, "--known", known]
        for want, sel in ((DEFAULT_KNOWN_ACPP_CUDA, ("ACPP", None, "cuda:sm_89")),
                          (DEFAULT_KNOWN_ACPP, ("ACPP", None, "generic")),
                          (DEFAULT_KNOWN_ACPP_METAL, ("ACPP", "METAL", "generic")),
                          (DEFAULT_KNOWN, ("DPCPP", None, "cuda:sm_89"))):
            got = default_ledger(*sel)
            ok = got == want
            bad += not ok
            print("  %s ledger for %s: %s" % ("ok  " if ok else "FAIL", sel, os.path.basename(got)))
        host_ledger = os.path.join(REPO, "tests", "known-failures-host-jrhnbr.txt")
        for want, impl in ((None, "ACPP"), (host_ledger, "DPCPP"), (host_ledger, None)):
            got = default_host_ledger(impl, "JRHNBR.local")
            ok = got == want
            bad += not ok
            print("  %s host ledger for %s: %s" % ("ok  " if ok else "FAIL", impl, got and os.path.basename(got)))
        cases = [
            (["--expected-tests-from", build, "--label-exclude", "slow"], 0,
             "1 registered outside -LE slow, 1 in the junit"),
            (["--expected-tests-from", build], 1, "2 registered, 1 in the junit: a shrunken run"),
            (["--expected-tests-from", os.path.join(tmp, "absent")], 1,
             "no tree to count is a failure, not a pass"),
            (["--expected-tests", "1"], 0, "the literal form still works"),
            (["--expected-tests-from", build, "--label-exclude", "slow", "--min-tests", "2"], 1,
             "registered and run agree at 1, under a floor of 2: the suite shrank"),
            (["--expected-tests-from", build, "--label-exclude", "slow", "--min-tests", "1"], 0,
             "at the floor passes"),
        ]
        gdir = os.path.join(tmp, "gtest")
        os.mkdir(gdir)
        for name, text in (("gemm_x_heavy.xml", _FIXTURE_HEAVY_XML), ("gemm_x.xml", _FIXTURE_BASE_XML)):
            with open(os.path.join(gdir, name), "w") as fh:
                fh.write(text)
        hknown = os.path.join(tmp, "heavy_known.txt")
        with open(hknown, "w") as fh:
            fh.write("gemm_x::S.C\n")
        for base_status, heavy_status in (("run", "fail"), ("fail", "run")):
            with open(os.path.join(tmp, "heavy_%s.xml" % base_status), "w") as fh:
                fh.write(_heavy_junit(base_status, heavy_status))
        heavy = ["--gtest-dir", gdir, "--known", hknown]
        cases += [
            (["--known", hknown, "--junit", os.path.join(tmp, "heavy_run.xml")], 0,
             "with no gtest layer a gemm_x:: ledger line coarse-matches a failing gemm_x_heavy"),
            (heavy + ["--junit", os.path.join(tmp, "heavy_run.xml")], 0,
             "a gemm_x_heavy case matches its gemm_x:: ledger line"),
            (heavy + ["--junit", os.path.join(tmp, "heavy_fail.xml")], 1,
             "gemm_x failing with no failing case of its own is not excused by gemm_x_heavy"),
        ]
        crash = os.path.join(tmp, "crash.xml")
        with open(crash, "w") as fh:
            fh.write('<?xml version="1.0"?>\n<testsuite tests="1"><testcase name="alpha" '
                     'classname="alpha" status="fail"><failure message="Subprocess aborted"/>'
                     "</testcase></testsuite>\n")
        host = os.path.join(tmp, "host.txt")
        with open(host, "w") as fh:
            fh.write("alpha\n")
        cases += [
            (["--junit", crash], 1, "a crashed test is new without a host ledger"),
            (["--junit", crash, "--host-ledger", host], 0, "the host ledger excuses the crash"),
            (["--junit", junit, "--host-ledger", host], 1,
             "a host entry that passes is NEWLY PASSING, as in the main ledger"),
        ]
        for extra, expect, why in cases:
            try:
                got = main(base + extra)
            except SystemExit as exc:
                got = exc.code
            ok = got == expect
            bad += 0 if ok else 1
            print("  %-4s expected %s observed %s  %s" % ("ok" if ok else "FAIL", expect, got, why))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("compare_failures self-test: %d failure(s)" % bad)
    return 1 if bad else 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--junit", metavar="FILE",
                        help="ctest --output-junit report")
    parser.add_argument("--gtest-dir", metavar="DIR",
                        help="directory written by GTEST_OUTPUT=xml:DIR/ (one file per binary)")
    parser.add_argument("--known", metavar="FILE",
                        help="the ledger (default: tests/known-failures.txt, "
                             "tests/known-failures-acpp.txt for an AdaptiveCpp build, or "
                             "tests/known-failures-acpp-metal.txt for an AdaptiveCpp Metal build)")
    parser.add_argument("--host-ledger", metavar="FILE",
                        help="per-machine supplement read on top of the ledger (default: "
                             "tests/known-failures-host-<short hostname>.txt when it exists, "
                             "--known is not given and the tree is not AdaptiveCpp; 'none' "
                             "disables it)")
    parser.add_argument("--sycl-impl", choices=("DPCPP", "ACPP"),
                        help="the SYCL implementation the run was built with; picks the default "
                             "ledger (default: read from --build-dir, else DPCPP)")
    parser.add_argument("--gpu-family", metavar="FAMILY",
                        help="BATCHLAS_GPU_FAMILY_RESOLVED of the tested tree; METAL with ACPP picks "
                             "tests/known-failures-acpp-metal.txt (default: read from --build-dir, "
                             "else the BATCHLAS_GPU_FAMILY_RESOLVED environment variable)")
    parser.add_argument("--acpp-targets", metavar="TARGETS",
                        help="BATCHLAS_ACPP_TARGETS of the tested tree; cuda:sm_XX with ACPP picks "
                             "tests/known-failures-acpp-cuda.txt (default: read from --build-dir)")
    parser.add_argument("--build-dir", metavar="DIR",
                        help="the tested build tree; its CMakeCache.txt names the SYCL implementation")
    parser.add_argument("--require", metavar="NAME", action="append", default=[],
                        help="test that MUST have actually run; repeatable, or comma-separated")
    count = parser.add_mutually_exclusive_group()
    count.add_argument("--expected-tests", metavar="N", type=int,
                       help="fail unless the junit holds exactly N testcases")
    count.add_argument("--expected-tests-from", metavar="DIR",
                       help="fail unless the junit holds as many testcases as `ctest --test-dir "
                            "DIR -N` registers (with --label-exclude, as the run filtered)")
    parser.add_argument("--label-exclude", metavar="REGEX",
                        help="the -LE filter the run used; applied to the --expected-tests-from count")
    parser.add_argument("--min-tests", metavar="N", type=int,
                        help="fail if the junit holds fewer than N testcases: a checked-in floor "
                             "that a tree-derived --expected-tests-from count cannot supply")
    args = parser.parse_args(argv[1:])
    if args.expected_tests_from is not None:
        args.expected_tests = registered_tests(args.expected_tests_from, args.label_exclude)
        if args.expected_tests is None:
            print("compare_failures: `ctest -N` could not count the tests registered in %s"
                  % args.expected_tests_from)
            return 1

    impl = args.sycl_impl
    if impl is None and args.build_dir:
        impl = sycl_impl_of(args.build_dir)
        if impl is None:
            print("compare_failures: %s/CMakeCache.txt names no BATCHLAS_SYCL_IMPL_RESOLVED; "
                  "reconfigure it or pass --sycl-impl" % args.build_dir)
            return 1
    family = args.gpu_family
    if family is None and args.build_dir:
        # An empty entry (every non-Metal acpp tree) is an answer: only an absent one reads the env.
        family = cache_value_of(args.build_dir, "BATCHLAS_GPU_FAMILY_RESOLVED", keep_empty=True)
    if family is None:
        family = os.environ.get("BATCHLAS_GPU_FAMILY_RESOLVED") or None
    family = family.upper() if family else None
    if family == "METAL" and impl is None:
        impl = "ACPP"  # Metal is reachable only through AdaptiveCpp.
    if args.host_ledger is None and args.known is None:
        args.host_ledger = default_host_ledger(impl)
    if args.host_ledger == "none":
        args.host_ledger = None
    if args.known is None:
        targets = args.acpp_targets
        if targets is None and args.build_dir:
            targets = cache_value_of(args.build_dir, "BATCHLAS_ACPP_TARGETS")
        args.known = default_ledger(impl, family, targets)
    print("compare_failures: ledger %s (SYCL implementation %s%s)"
          % (os.path.relpath(args.known, REPO), impl or "DPCPP, by default",
             ", GPU family " + family if family else ""))
    if args.host_ledger:
        print("compare_failures: host ledger %s (on top; entries marked [host])"
              % os.path.relpath(args.host_ledger, REPO))

    if not args.junit and not args.gtest_dir:
        print("compare_failures: nothing to read -- pass --junit and/or --gtest-dir")
        return 1

    errors = []
    junit_results = []
    if args.junit:
        if not os.path.isfile(args.junit):
            print("compare_failures: no such junit file: %s" % args.junit)
            return 1
        junit_results = read_junit(args.junit)
    junit_names = set(r.ident for r in junit_results)

    gtest_results, gtest_binaries, ambiguous = [], set(), set()
    gtest_dir_given = bool(args.gtest_dir)
    if args.gtest_dir:
        if not os.path.isdir(args.gtest_dir):
            print("compare_failures: no such gtest XML directory: %s" % args.gtest_dir)
            return 1
        gtest_results, gtest_binaries, ambiguous = read_gtest_dir(args.gtest_dir, junit_names)
        # A --gtest-dir that yields nothing is not "no gtest layer requested",
        # it is a broken one, and every ledger entry would then fall through to
        # the coarse binary-level branch. That silently downgrades the gate to
        # exactly the granularity tests/known-failures.txt exists to avoid.
        if not gtest_binaries:
            print("compare_failures: --gtest-dir %s contains no .xml files. The gate would "
                  "degrade to binary level, which the ledger forbids: two of the four listed "
                  "failures share a binary with passing cases." % args.gtest_dir)
            return 1

    ledger = os.path.relpath(args.known, REPO)
    if ledger.startswith(".."):                    # ledger outside the repo (a test fixture)
        ledger = args.known
    entries, ledger_findings = read_known(args.known)
    entries = [(i, t, n, ledger, "") for i, t, n in entries]
    errors += ledger_findings
    if args.host_ledger:
        host_entries, host_findings = read_known(args.host_ledger)
        host_name = os.path.relpath(args.host_ledger, REPO)
        entries += [(i, t, n, host_name, "  [host]") for i, t, n in host_entries]
        errors += host_findings
    by_ident = reconcile(junit_results, gtest_results, gtest_binaries)

    known_failures, newly_passing, listed_skipped, not_reported = [], [], [], []
    warnings, consumed = [], set()
    new_failures, skipped, vacuous = [], [], []

    host_whole_tests = {e[0] for e in entries if e[4] and "::" not in e[0]}
    for ident, type_param, lineno, ledger, mark in entries:
        binary = ident.split("::", 1)[0]
        result = by_ident.get(ident)
        if result is not None and not result.ran:
            continue  # never executed; not eligible for the ledger, see Result.ran
        if result is None and "::" in ident and binary not in gtest_binaries:
            # No gtest XML for this binary, so a failure could only have been
            # recorded at ctest-test level. Match coarsely rather than calling a
            # long-known failure new -- but say so, every time. `ran` is what
            # keeps a missing executable out of this branch.
            #
            # TWO THINGS THIS BRANCH MUST NOT EXCUSE, both proven to pass green
            # before they were excluded:
            #
            #  * A PROCESS-LEVEL DEATH. gtest writes its XML at the END of a
            #    run, so a binary that segfaults, aborts on a SYCL assertion or
            #    hits its timeout writes nothing -- and then looks exactly like
            #    "no gtest layer for this binary". A ledger entry naming one
            #    case cannot excuse the whole binary dying; the failure is not
            #    the known one. See _PROCESS_DEATH.
            #  * A LOST GTEST LAYER. If --gtest-dir was supplied and this binary
            #    still produced no XML, the layer did not degrade by design, it
            #    broke. Coarse-matching there silently turns a case-level gate
            #    into a binary-level one, which is what this ledger exists to
            #    prevent. Handled at the call site, where args are in scope.
            coarse = by_ident.get(binary)
            # A case in a <name>_heavy or _slow tier is still ledgered as <name>::Case: with no
            # gtest layer the only failing ctest entry it can match is the tier's.
            for suffix in TIER_SUFFIXES:
                tier = by_ident.get(binary + suffix)
                if (coarse is None or coarse.outcome != FAILED) and tier is not None \
                        and tier.outcome == FAILED:
                    coarse, binary = tier, binary + suffix
            if coarse is not None and coarse.outcome == FAILED and coarse.ran \
                    and _is_process_death(coarse.detail) and binary in host_whole_tests:
                continue  # the host ledger names this whole test: its own entry excuses the death
            if coarse is not None and coarse.outcome == FAILED and coarse.ran \
                    and _is_process_death(coarse.detail):
                new_failures.append(
                    "%s  [the ctest test %s died at process level (%s); gtest wrote no XML, so "
                    "no ledger entry can excuse it -- this is not the known case failing]"
                    % (ident, binary, coarse.detail))
                consumed.add(binary)
                continue
            if coarse is not None and coarse.outcome == FAILED and coarse.ran \
                    and gtest_dir_given:
                errors.append(
                    "compare_failures: error: %s failed but wrote no gtest XML, although "
                    "--gtest-dir was given. It crashed, timed out, or was never built. A ledger "
                    "entry cannot excuse a run that did not happen." % binary)
                consumed.add(binary)
                continue
            if coarse is not None and coarse.outcome == FAILED and coarse.ran:
                consumed.add(binary)
                known_failures.append("%s  [COARSE: matched the ctest test %s; no gtest XML for "
                                      "this binary, so the specific case is unverified]"
                                      % (ident, binary))
                continue
        if result is None:
            not_reported.append("%s  (%s:%d)" % (ident, ledger, lineno))
            continue
        # The typed-test index trap: honouring an index-keyed entry under a
        # different configure preset would suppress a different test entirely.
        # Deliberately NOT consumed, so the outcome it failed to excuse still
        # shows up below under its own heading rather than vanishing.
        if type_param is not None and result.type_param is not None \
                and type_param != result.type_param:
            errors.append("%s:%d: error: %s is pinned to type_param=%r but "
                          "this run reports type_param=%r -- the typed-test index has shifted, so "
                          "this entry names a different test"
                          % (ledger, lineno, ident, type_param, result.type_param))
            continue
        consumed.add(ident)
        if result.outcome == FAILED:
            known_failures.append("%s%s%s" % (ident, "  (%s)" % result.detail if result.detail else "", mark))
            if type_param is None and result.type_param is not None:
                warnings.append("%s:%d: %s is a typed test with no "
                                "`;type_param=` pin -- paste in the observed spelling: "
                                ";type_param=%s" % (ledger, lineno, ident, result.type_param))
        elif result.outcome == PASSED:
            newly_passing.append("%s  (%s:%d)" % (ident, ledger, lineno))
        else:
            listed_skipped.append("%s  [%s: %s] -- listed as a known failure but did not run, so "
                                  "it is neither confirmed nor fixed"
                                  % (ident, result.outcome, result.detail))

    # Everything the ledger did not account for. `consumed` holds the identities
    # an entry matched -- including a coarse ctest-level match, which is why the
    # parent test name can be in there alongside gtest case names.
    for ident in sorted(by_ident):
        result = by_ident[ident]
        if ident in consumed:
            continue
        if result.outcome == FAILED:
            note = ("  [from a route-pinned rerun pair; see the header]"
                    if ident.split("::", 1)[0] in ambiguous else "")
            new_failures.append("%s  (%s)%s" % (ident, result.detail or "failed", note))
        elif result.outcome in (SKIPPED, DISABLED):
            skipped.append("%s  [%s: %s]" % (ident, result.outcome, result.detail))

    # A binary in which nothing executed is the shape of the vacuous-green
    # failure mode: a BATCHLAS_TEST_BACKEND typo skips every case and exits 0.
    for binary in sorted(gtest_binaries):
        cases = [r for r in gtest_results if r.ident.split("::", 1)[0] == binary]
        if cases and not [r for r in cases if r.outcome in (PASSED, FAILED)]:
            vacuous.append("%s: all %d case(s) skipped -- this binary asserted nothing"
                           % (binary, len(cases)))

    # --require is the answer to "ctest exits 0 on a skip". A GPU job whose
    # packaging test silently skipped has not tested packaging.
    required = []
    for item in args.require:
        required += [n.strip() for n in item.split(",") if n.strip()]
    for name in required:
        result = by_ident.get(name)
        ran = [r for r in gtest_results
               if r.ident.split("::", 1)[0] == name and r.outcome in (PASSED, FAILED)]
        if result is None and not ran:
            errors.append("compare_failures: required test %r is absent from this report -- it was "
                          "never registered or never reached, so the run proves less than it "
                          "appears to" % name)
        elif not ran and result is not None and result.outcome in (SKIPPED, DISABLED):
            errors.append("compare_failures: required test %r %s (%s) -- the runner lacked a "
                          "prerequisite, so the run proves less than it appears to; this run must "
                          "not be reported as having tested %s"
                          % (name, result.outcome, result.detail, name))

    # Counted off the junit only: the gtest layer has no idea how many ctest
    # tests were supposed to exist, and a binary that was never built writes no
    # gtest XML to be missed.
    if args.expected_tests is not None and args.junit and len(junit_results) != args.expected_tests:
        errors.append("compare_failures: junit holds %d test(s), expected %d -- the run stopped "
                      "early or was filtered differently from the count"
                      % (len(junit_results), args.expected_tests))
    if args.min_tests is not None and args.junit and len(junit_results) < args.min_tests:
        errors.append("compare_failures: junit holds %d test(s), under the --min-tests floor of "
                      "%d -- the suite shrank (fewer tests registered); lower the floor only if "
                      "the tests were removed on purpose" % (len(junit_results), args.min_tests))

    # Diff-shaped, NEW FAILURES first, and every section prints even when empty:
    # a human scanning a CI log needs "0 new failures" to be visible, not
    # inferred from the absence of a heading.
    section("NEW FAILURES", new_failures)
    section("KNOWN FAILURES", known_failures)
    section("NEWLY PASSING", newly_passing)
    section("SKIPPED", skipped + listed_skipped + vacuous)
    if not_reported:
        section("LISTED BUT NOT IN THIS REPORT", not_reported)
        print("  (expected when the run was filtered, e.g. `ctest -LE slow`; also what a GPU-less "
              "build looks like, since lanczos_tests then compiles to zero tests)")

    print("")
    for text in warnings:
        print("compare_failures: warning: %s" % text)
    if newly_passing:
        print("compare_failures: %d listed failure(s) now PASS. Someone fixed them. Delete those "
              "lines from %s -- while they stay, the ledger hides the "
              "regression that re-breaks them.\n"
              "  This FAILS the gate rather than warning, so that deleting the line is "
              "unavoidable rather than optional. A warning inside a green tick is how the "
              "SytrdBlockedLatrdGridCudaTest entry went stale in the first place: the GPU job "
              "uploads its report only on failure, so on a green run the warning exists nowhere "
              "but in scrollback." % (len(newly_passing), "the ledger named beside each"))
    for text in errors:
        print(text)

    print("compare_failures: %d new failure(s), %d known, %d newly passing, %d skipped"
          % (len(new_failures), len(known_failures), len(newly_passing),
             len(skipped) + len(listed_skipped)))
    return 1 if (new_failures or errors or newly_passing) else 0


if __name__ == "__main__":
    sys.exit(self_test() if sys.argv[1:] == ["--self-test"] else main(sys.argv))
