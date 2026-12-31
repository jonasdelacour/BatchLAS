#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Skip the ctest entries whose reachable code already passed, unchanged.

    scripts/reachable_tests.py select --build-dir B --store S --plan P [--label-exclude RE] [--all]
    scripts/reachable_tests.py record --store S --plan P --junit J
    scripts/reachable_tests.py --self-test

`select` runs on a built tree. It gives every ctest entry a fingerprint and writes to P the entries
whose fingerprint has not passed before; `record` stores the ones that then passed. The fingerprint
of an entry that runs a binary of the tree covers
  - its command, arguments and ctest properties, and the environment variables that steer a run;
  - the contents of every object file it can reach: its own, then for each undefined symbol every
    library object that defines it, transitively (`nm`), and the commands that linked them;
  - the repository files its objects name by path, and the scripts on its command line;
  - the shared libraries outside the tree, the SYCL toolchain, the GPU driver and the OpenCL drivers.
An entry that runs no binary of the tree (a script) is always selected, unless its REQUIRED_FILES
property lists the files and directories it reads: their contents are its fingerprint then. A Python
extension module of the tree listed there counts as the binary the entry runs. Every entry is selected
when the tree cannot be read. Kernels chosen at run time are covered: the code that chooses must
reference what it can choose. Not covered: a test that passes by luck. The nightly run therefore
uses --all, which selects everything and still records. Design: docs/ci.md#which-tests-run.
Linux (ELF) only.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEEP = 100  # fingerprints remembered per entry: branches alternate on one store
ENV = re.compile(r"(BATCHLAS|SYCL|ONEAPI|UR|ACPP|OMP|OPENBLAS|DPCPP|CUDA_LAUNCH)_|GTEST_FILTER$")
ENV_IGNORED = re.compile(r"BATCHLAS_(GATE|BUILD|GPU_BUSY|FULL_BUILD)|ACPP_APPDB_DIR$|DPCPP_CPU_NUM_CUS$")


def run(*cmd, check=False):
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if check and p.returncode:
        raise RuntimeError("%s: %s" % (" ".join(cmd), p.stderr.strip()))
    return p.stdout


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stat_id(path):
    st = os.stat(path)
    return "%s %d %d" % (path, st.st_size, st.st_mtime_ns)


def tree_sha(path):
    """Contents of a file, or of every file below a directory."""
    if os.path.isfile(path):
        return file_sha(path)
    rows = []
    for d, dirs, files in os.walk(path):
        dirs[:] = sorted(n for n in dirs if n != "__pycache__" and n[0] != ".")
        rows += ["%s %s" % (os.path.join(d, f), file_sha(os.path.join(d, f))) for f in sorted(files)
                 if os.path.isfile(os.path.join(d, f))]
    return sha("\n".join(rows))


def link_lines(build):
    """(output path, object paths, the command without them) of every link, from Makefiles or Ninja."""
    ninja = os.path.join(build, "build.ninja")
    if os.path.exists(ninja):
        text = open(ninja, encoding="utf-8").read().replace("$\n", " ")
        for m in re.finditer(r"^build ([^:|]+?)(?: \|[^:]*)?: \w*_LINKER__\S* ([^|\n]*)([^\n]*(?:\n .*)*)", text, re.M):
            objs = [o for o in m.group(2).split() if o.endswith(".o")]
            flags = " ".join(re.findall(r"^ +\w*(?:FLAGS|LINK_\w+) = .*", m.group(3), re.M))
            for out in m.group(1).split():
                yield os.path.join(build, out), [os.path.join(build, o) for o in objs], flags
        return
    for d, _, files in os.walk(build):
        if "link.txt" not in files:
            continue
        cwd = os.path.dirname(os.path.dirname(d))
        text = open(os.path.join(d, "link.txt"), encoding="utf-8").read()
        for rsp in re.findall(r"@(\S+\.rsp)", text):
            text += " " + open(os.path.join(cwd, rsp), encoding="utf-8").read()
        objs = [os.path.normpath(os.path.join(cwd, o)) for o in re.findall(r"[^\s\"]+\.o\b", text)]
        out = re.search(r"\s-o\s+(\S+)", text) or re.search(r"\s(\S+\.a)\s", text)
        if out:
            yield os.path.normpath(os.path.join(cwd, out.group(1))), objs, re.sub(r"[^\s\"]+\.(o\b|rsp)", "", text)


def symbols(obj):
    """(defined, undefined, symbols a static initialiser refers to) of one object file."""
    defined, undefined = set(), set()
    for line in run("nm", obj, check=True).splitlines():  # fails on LTO objects, which hide their calls
        f = line.split()
        if len(f) >= 2 and len(f[-2]) == 1:
            (undefined if f[-2] in "Uvw" and len(f) == 2 else defined).add(f[-1])
    init = set()
    for line in run("objdump", "-r", "-j", ".text.startup", obj).splitlines():
        f = line.split()
        if len(f) == 3 and f[1].startswith("R_"):
            init.add(re.sub(r"[+-]0x[0-9a-f]+$", "", f[2]))
    if not init and ".init_array" in run("objdump", "-h", obj):
        init = undefined  # the initialiser is in another section (gcc -O0): assume it calls everything
    return defined, undefined, init


class Tree:
    def __init__(self, build):
        self.build = build
        self.exes, self.lib, self.links = {}, set(), {}
        for out, objs, command in link_lines(build):
            for o in objs:
                self.links.setdefault(o, set()).add(sha(" ".join(command.split())))
            if re.search(r"/lib[^/]*\.(so[.\d]*|a)$", out):
                self.lib.update(objs)
            else:
                self.exes[out] = objs
        objs = sorted(self.lib.union(*self.exes.values()) if self.exes else self.lib)
        objs = [o for o in objs if os.path.exists(o)]
        if not self.exes or not self.lib:
            raise RuntimeError("no links found in %s" % build)
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            self.syms = dict(zip(objs, pool.map(symbols, objs)))
            self.hash = dict(zip(objs, pool.map(file_sha, objs)))
        self.defs = {}
        for o in self.lib & set(objs):
            for s in self.syms[o][0]:
                self.defs.setdefault(s, set()).add(o)
        self.edges = {o: set().union(*(self.defs.get(s, ()) for s in self.syms[o][1])) - {o} for o in objs}
        # A library object whose static initialiser calls into another one can change a program that
        # never refers to it, so every program reaches it.
        self.always = {o for o in self.lib & set(objs)
                       if any(self.defs.get(s, set()) - {o} for s in self.syms[o][2] & self.syms[o][1])}

    def reach(self, exe):
        if any(o not in self.syms for o in self.exes[exe]):
            raise RuntimeError("%s was linked from objects that are gone" % exe)
        seen = set(self.exes[exe]) | self.always
        todo = list(seen)
        while todo:
            for o in self.edges[todo.pop()] - seen:
                seen.add(o)
                todo.append(o)
        return seen

    def gtest(self, exe):
        """Whether EXE is a googletest binary, which writes an XML report."""
        return any(s.startswith("_ZN7testing") for o in self.exes[exe] for s in self.syms.get(o, ((), ()))[1])

    def external(self, exe):
        """Shared libraries of EXE outside the tree, by path, size and time."""
        libs = re.findall(r"=> (/\S+)", run("ldd", exe))
        return sorted(stat_id(os.path.realpath(p)) for p in libs
                      if not os.path.realpath(p).startswith(self.build + os.sep))

    def named_files(self, exe):
        """Repository files and directories whose absolute path is a string in EXE's own objects."""
        found, pat = set(), re.compile(re.escape(REPO.encode()) + rb"/[\w./+-]+")
        for o in set(self.exes[exe]) - self.lib:
            with open(o, "rb") as f:
                found |= {p.decode() for p in pat.findall(f.read())}
        return sorted(os.path.normpath(p) for p in found if os.path.exists(p)
                      and not os.path.normpath(p).startswith(self.build + os.sep))


def toolchain(build):
    """What a run depends on outside the tree and the linker's view: compiler, plugins, drivers."""
    rows = []
    cache = open(os.path.join(build, "CMakeCache.txt"), encoding="utf-8").read()
    cxx = re.search(r"^CMAKE_CXX_COMPILER:\w+=(.*)$", cache, re.M)
    if cxx:
        real = os.path.realpath(cxx.group(1))
        rows.append(stat_id(real))
        lib = os.path.join(os.path.dirname(os.path.dirname(real)), "lib")
        for d in (lib, os.path.join(lib, "hipSYCL")):
            if os.path.isdir(d):
                rows += sorted(stat_id(e.path) for e in os.scandir(d) if e.is_file() and ".so" in e.name)
    vendors = "/etc/OpenCL/vendors"
    for icd in sorted(os.listdir(vendors)) if os.path.isdir(vendors) else []:
        path = open(os.path.join(vendors, icd), encoding="utf-8").read().strip()
        rows.append(stat_id(path) if os.path.exists(path) else path)
    if os.path.exists("/proc/driver/nvidia/version"):
        rows.append(open("/proc/driver/nvidia/version", encoding="utf-8").read())
    rows += sorted("%s=%s" % kv for kv in os.environ.items() if ENV.match(kv[0]) and not ENV_IGNORED.match(kv[0]))
    return sha("\n".join(rows))


def registered(build, label_exclude):
    """[(number, entry)] of ctest's registered entries, numbered as `ctest -I` counts them."""
    tests = json.loads(run("ctest", "--test-dir", build, "--show-only=json-v1"))["tests"]
    out = []
    for i, t in enumerate(tests, 1):
        props = {p["name"]: p["value"] for p in t.get("properties", [])}
        if not (label_exclude and any(re.search(label_exclude, l) for l in props.get("LABELS", []))):
            out.append((i, t["name"], t.get("command", []), props))
    return out


def own_scripts(command, exe=None):
    """Hashes of the repository files on a command line, but for EXE."""
    return [file_sha(a) for a in command if a.startswith(REPO + os.sep) and os.path.isfile(a)
            and os.path.realpath(a) != exe]


def fingerprints(build, entries):
    """{name: fingerprint, or None for an entry that must always run}."""
    try:
        tree, base = Tree(build), toolchain(build)
    except (OSError, RuntimeError, AttributeError) as e:
        print("reachable_tests: every entry runs: %s" % e, file=sys.stderr)
        return {name: None for _, name, _, _ in entries}, None
    per_exe, files, out = {}, {}, {}
    for _, name, command, props in entries:
        inputs = props.get("REQUIRED_FILES") or []
        exe = next((os.path.realpath(a) for a in command + inputs if os.path.realpath(a) in tree.exes), None)
        read = ["%s %s" % (p, tree_sha(p)) for p in inputs if os.path.exists(p) and os.path.realpath(p) != exe]
        if exe is None:
            out[name] = sha(json.dumps([base, read, command, props, own_scripts(command)], sort_keys=True)) if inputs else None
            continue
        if exe not in per_exe:
            try:
                reach = sorted(tree.reach(exe))
                rows = ["%s %s" % (os.path.relpath(o, build), tree.hash[o]) for o in reach]
                rows += sorted(set().union(*(tree.links[o] for o in reach)))
                named = tree.named_files(exe)
                for p in named:
                    files.setdefault(p, None if p == REPO else tree_sha(p))
                bad = any(files[p] is None for p in named)
                per_exe[exe] = None if bad else sha("\n".join(
                    rows + tree.external(exe) + ["%s %s" % (p, files[p]) for p in named]))
            except (OSError, RuntimeError) as e:
                print("reachable_tests: %s always runs: %s" % (name, e), file=sys.stderr)
                per_exe[exe] = None
        out[name] = per_exe[exe] and sha(json.dumps([base, per_exe[exe], command, props, own_scripts(command, exe)]
                                                    + ([read] if read else []), sort_keys=True))
    return out, tree


def load(store):
    try:
        with open(store, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def select(args):
    build = os.path.realpath(args.build_dir)
    entries = registered(build, args.label_exclude)
    prints, tree = fingerprints(build, entries)
    passed = {} if args.all else load(args.store)
    chosen = [(i, n) for i, n, _, _ in entries if prints[n] is None or prints[n] not in passed.get(n, [])]
    names = {n for _, n in chosen}
    gtest = tree is None or any(tree.gtest(a) for _, n, command, _ in entries if n in names
                                for a in map(os.path.realpath, command) if a in tree.exes)
    with open(args.plan, "w", encoding="utf-8") as f:
        json.dump({"fingerprints": prints, "selected": [n for _, n in chosen], "registered": len(entries),
                   "gtest": gtest,  # false: no selected entry writes a googletest report
                   # -I start,end,stride,number,...: the range names the first entry only.
                   "ctest_i": ",".join(str(i) for i in [chosen[0][0]] * 2 + [1] + [i for i, _ in chosen[1:]])
                   if chosen else ""}, f, indent=1)
    print("%d of %d tests selected; the other %d passed before with the same reachable code"
          % (len(chosen), len(entries), len(entries) - len(chosen)))
    return 0


def record(args):
    with open(args.plan, encoding="utf-8") as f:
        prints = json.load(f)["fingerprints"]
    passed = load(args.store)
    for case in ET.parse(args.junit).getroot().iter("testcase"):
        name, mark = case.get("name"), prints.get(case.get("name"))
        if mark is None:
            continue
        kept = [p for p in passed.get(name, []) if p != mark]
        if case.get("status") == "run":
            kept.append(mark)
        elif case.get("status") != "fail":
            continue
        passed[name] = kept[-KEEP:]
    os.makedirs(os.path.dirname(os.path.abspath(args.store)), exist_ok=True)
    with open(args.store + ".tmp", "w", encoding="utf-8") as f:
        json.dump(passed, f, indent=0, sort_keys=True)
    os.replace(args.store + ".tmp", args.store)
    return 0


SELF_TEST = {
    "CMakeLists.txt": """cmake_minimum_required(VERSION 3.20)
project(t CXX)
enable_testing()
add_library(lib SHARED a.cc b.cc start.cc)
set_target_properties(lib PROPERTIES LINK_OPTIONS "${LIB_FLAGS}")
foreach(t a b data)
  add_executable(t_${t} t_${t}.cc)
  target_link_libraries(t_${t} lib)
endforeach()
target_compile_definitions(t_data PRIVATE DATA="${CMAKE_SOURCE_DIR}/data.txt")
add_library(module MODULE module.cc)
set_target_properties(module PROPERTIES PREFIX "")
target_link_libraries(module lib)
add_test(NAME a COMMAND t_a)
add_test(NAME a_again COMMAND t_a ${A_ARG})
add_test(NAME b COMMAND sh ${CMAKE_SOURCE_DIR}/wrap.sh $<TARGET_FILE:t_b>)
add_test(NAME data COMMAND t_data)
add_test(NAME script COMMAND sh -c true)
add_test(NAME declared COMMAND sh -c true)
set_property(TEST declared PROPERTY REQUIRED_FILES ${CMAKE_SOURCE_DIR}/read)
add_test(NAME module COMMAND sh -c true)
set_property(TEST module PROPERTY REQUIRED_FILES $<TARGET_FILE:module> ${CMAKE_SOURCE_DIR}/py)
""",
    "a.cc": "int shared(); int a() { return shared() - 1; }\n",
    "b.cc": "int shared() { return 1; } int unused() { return 5; }\n"
            "namespace testing { int init() { return 0; } }\n",
    "start.cc": "int two(); int two() { return 2; }\n",
    "t_a.cc": "int a(); int main() { return a(); }\n",
    "t_b.cc": "namespace testing { int init(); }\n"
              "int two(); int main() { return testing::init() + two() - 2; }\n",
    "t_data.cc": "#include <cstdio>\nint main() { std::FILE* f = std::fopen(DATA, \"r\"); return !f; }\n",
    "module.cc": "int two(); int shared(); int early = two(); int run() { return early; }\n",
    "py/x.py": "1\n",
    "py/__pycache__/x.pyc": "1\n",
    "data.txt": "1\n",
    "read/x.txt": "1\n",
    "wrap.sh": 'exec "$1"\n',
}


def self_test():
    """Change one thing at a time in a small project and compare the selection with the expected one."""
    global REPO
    with tempfile.TemporaryDirectory() as tmp:
        REPO = src = os.path.realpath(tmp)
        build, store, plan, junit = (os.path.join(src, n) for n in ("build", "store.json", "plan.json", "junit.xml"))
        always, binaries = {"script"}, {"a", "a_again", "b", "data", "module"}
        every = binaries | {"script", "declared"}
        os.mkdir(os.path.join(src, "read"))
        os.makedirs(os.path.join(src, "py", "__pycache__"))

        def write(name, text):
            with open(os.path.join(src, name), "w", encoding="utf-8") as f:
                f.write(text)

        def picked(*defines):
            subprocess.run(["cmake", "-S", src, "-B", build, *defines], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["cmake", "--build", build], check=True, stdout=subprocess.DEVNULL)
            select(argparse.Namespace(build_dir=build, store=store, plan=plan, label_exclude=None, all=False))
            with open(plan, encoding="utf-8") as f:
                return json.load(f)

        def run_and_record():
            got = picked()
            subprocess.run(["ctest", "--test-dir", build, "-I", got["ctest_i"], "--output-junit", junit],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            ran = {c.get("name") for c in ET.parse(junit).getroot().iter("testcase")}
            record(argparse.Namespace(store=store, plan=plan, junit=junit))
            return ran, set(got["selected"])

        def edit(name, old, new):
            write(name, SELF_TEST[name].replace(old, new))

        for name, text in SELF_TEST.items():
            write(name, text)
        cases = [("first run", run_and_record(), (every, every)), ("nothing changed", set(picked()["selected"]), always)]
        for name, old, new, want in (
                ("a.cc", "- 1", "- 1 + 0 * shared()", {"a", "a_again"}),
                ("b.cc", "return 5", "return 6", {"a", "a_again", "b"}),
                ("start.cc", "return 2", "int x = 2; return x", {"b", "module"}),
                ("start.cc", "int two();", "int shared(); int early = shared(); int two();", binaries),
                ("t_data.cc", "!f", "f == nullptr ? 2 : 0", {"data"}),
                ("data.txt", "1", "2", {"data"}),
                ("read/x.txt", "1", "2", {"declared"}),
                ("py/x.py", "1", "2", {"module"}),
                ("py/__pycache__/x.pyc", "1", "2", set()),
                ("module.cc", "return early", "return early + shared()", {"module"}),
                ("wrap.sh", "exec", "exec env", {"b"}),
                ("CMakeLists.txt", "t_a ${A_ARG}", "t_a x", {"a_again"}),
                ("CMakeLists.txt", "COMMAND t_data)", "COMMAND t_data)\nset_tests_properties(data PROPERTIES TIMEOUT 9)",
                 {"data"})):
            edit(name, old, new)
            got = picked()
            cases.append(("%s: %s" % (name, new), (set(got["selected"]), got["gtest"]), (always | want, "b" in want)))
            write(name, SELF_TEST[name])
            cases.append(("%s restored" % name, set(picked()["selected"]), always))
        cases.append(("link flags", set(picked("-DLIB_FLAGS=-Wl,-z,now")["selected"]), {"a", "a_again", "b", "module"} | always))
        picked("-DLIB_FLAGS=")
        os.environ["BATCHLAS_SELF_TEST"] = "1"
        cases.append(("environment", set(picked()["selected"]), every))
        del os.environ["BATCHLAS_SELF_TEST"]
        # A failure is remembered as one, so the entry runs until it passes again.
        edit("t_b.cc", "- 2", "- 3")
        cases.append(("failing test", run_and_record(), ({"b", "script"},) * 2))
        cases.append(("still failing", set(picked()["selected"]), {"b", "script"}))
        write("t_b.cc", SELF_TEST["t_b.cc"])
        write("store.json", "{")
        cases.append(("unreadable store", set(picked()["selected"]), every))
    bad = [c for c in cases if c[1] != c[2]]
    for what, got, want in bad:
        print("self-test: %s: got %s, expected %s" % (what, got, want), file=sys.stderr)
    print("self-test: %d of %d cases as expected" % (len(cases) - len(bad), len(cases)))
    return bool(bad)


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    s, r = sub.add_parser("select"), sub.add_parser("record")
    s.add_argument("--build-dir", required=True)
    s.add_argument("--label-exclude", help="a ctest -LE filter to apply first")
    s.add_argument("--all", action="store_true", help="select every entry; record still learns from it")
    r.add_argument("--junit", required=True)
    for p in (s, r):
        p.add_argument("--store", required=True, help="JSON file of the fingerprints that passed")
        p.add_argument("--plan", required=True)
    args = ap.parse_args()
    return select(args) if args.mode == "select" else record(args)


if __name__ == "__main__":
    sys.exit(main())
