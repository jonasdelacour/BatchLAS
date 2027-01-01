#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Self-test for scripts/build_trees.py on small CMake projects, through scripts/b and seed_build_tree.sh.

    python3 scripts/tests/test_build_trees.py
"""

import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(SCRIPTS, "build_trees.py")
W = os.path.realpath(tempfile.mkdtemp(prefix="build-trees-"))
ENV = dict(os.environ, BATCHLAS_TREES_DIR=W + "/list", BATCHLAS_TREES_HOMES=W + "/old", BATCHLAS_BUILD_LOCK_MODE="exclusive",
           BATCHLAS_BUILD_LOCK=W + "/lock", BATCHLAS_MIN_MEM_GB="0")
for name in ("BATCHLAS_KEEP_TREE", "BATCHLAS_TREE_OWNER", "BATCHLAS_TREES_DAYS", "BATCHLAS_TREES_MAX_GB"):
    ENV.pop(name, None)
fails = []


def check(what, ok):
    print("%s %s" % ("ok  " if ok else "FAIL", what))
    if not ok:
        fails.append(what)


def sh(*cmd, env=None, cwd=W):
    return subprocess.run(cmd, cwd=cwd, env=dict(ENV, **(env or {})), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True)


def tool(*args, **env):
    return sh(sys.executable, TOOL, *args, env=env)


def project(name):
    """A configured tree in its own checkout, holding results that must survive."""
    src = os.path.join(W, name)
    os.makedirs(src + "/build/results")
    with open(src + "/CMakeLists.txt", "w") as f:
        f.write("cmake_minimum_required(VERSION 3.16)\nproject(p C)\nadd_library(l SHARED l.c)\n"
                "add_executable(prog m.c)\ntarget_link_libraries(prog l)\n")
    with open(src + "/l.c", "w") as f:
        f.write("int l(void) { return 0; }\n")
    with open(src + "/m.c", "w") as f:
        f.write("int l(void);\nint main(void) { return l(); }\n")
    sh("git", "init", "-q", src)
    sh("git", "-C", src, "add", "CMakeLists.txt", "l.c", "m.c")
    sh("git", "-C", src, "-c", "user.name=t", "-c", "user.email=t", "commit", "-qm", "t")
    sh("cmake", "-S", src, "-B", src + "/build")
    for result in ("timings.csv", "trace.json", "run.sh"):
        with open(src + "/build/results/" + result, "w") as f:
            f.write("#!/bin/sh\n")
    os.chmod(src + "/build/results/run.sh", 0o755)
    return src + "/build"


def build(tree, **env):
    return sh(SCRIPTS + "/b", "-B", tree, "prog", env=env)


def built(tree):
    return len(glob.glob(tree + "/**/*.o", recursive=True)) + os.path.exists(tree + "/prog")


def listed():
    out = []
    for file in glob.glob(W + "/list/*.json"):
        with open(file) as f:
            out.append(json.load(f)["path"])
    return out


def age(tree, hours):
    """Pretend that TREE was last used HOURS ago."""
    t = time.time() - hours * 3600
    for top, _, names in os.walk(tree):
        for n in names:
            os.utime(os.path.join(top, n), (t, t), follow_symlinks=False)
    for file in glob.glob(W + "/list/*.json"):
        with open(file) as f:
            mine = json.load(f)["path"] == tree
        if mine:
            os.utime(file, (t, t))


def intact(tree, logs=True):
    return (all(os.path.exists(tree + "/results/" + n) for n in ("timings.csv", "trace.json", "run.sh"))
            and (not logs or glob.glob(tree + "/logs/*.log")) and os.path.exists(tree + "/CMakeCache.txt"))


def until(test, seconds=30):
    end = time.time() + seconds
    while time.time() < end and not test():
        time.sleep(0.1)
    return test()


def main():
    a = project("a")
    os.mkdir(a + "/.tmp")
    open(a + "/.tmp/left.bin", "w").close()
    check("scripts/b builds and lists a new tree", build(a).returncode == 0 and listed() == [a] and built(a) == 3)
    age(a, 71)
    tool("sweep")
    check("a tree unused for under 3 days stays", built(a) == 3)
    age(a, 73)
    os.utime(a + "/prog", (time.time(), time.time() - 1e6))
    tool("sweep")
    check("running a program counts as use", built(a) == 3)
    age(a, 73)
    runs = subprocess.Popen(["sleep", "60"], cwd=a)
    tool("sweep")
    check("a tree that a process works in stays", built(a) == 3)
    runs.kill()
    runs.wait()
    tool("sweep")
    check("an unused tree is emptied", built(a) == 0 and not os.listdir(a + "/.tmp") and not listed())
    check("its logs, results and configuration stay", intact(a))
    check("scripts/b builds and lists it again", build(a).returncode == 0 and built(a) == 3 and listed() == [a])

    old = project("old")
    sh("cmake", "--build", old)
    build(old)
    age(old, 5000)
    tool("sweep")
    check("a tree built before this existed is never listed", old not in listed() and built(old) == 3)
    check("empty refuses it too", "nothing was deleted" in tool("empty", old).stdout and built(old) == 3)

    kept = project("kept")
    build(kept, BATCHLAS_KEEP_TREE="1")
    check("BATCHLAS_KEEP_TREE=1 does not list a tree", kept not in listed() and built(kept) == 3)
    again = project("again")
    build(again)
    tool("keep", again)
    age(again, 5000)
    tool("sweep")
    check("keep takes a tree off the list for good", again not in listed() and built(again) == 3)

    linked = W + "/old/.claude/worktrees/linked"
    sh("git", "-C", W + "/old", "worktree", "add", "-q", linked)
    shutil.rmtree(old)
    sh("cmake", "-S", W + "/old", "-B", old)
    build(old)
    check("a tree of the main checkout is not listed", old not in listed() and built(old) == 3)
    seeded = sh(SCRIPTS + "/seed_build_tree.sh", "--allow-dirty", old, linked + "/build")
    check("a seeded tree in a worktree of it is listed", seeded.returncode == 0 and linked + "/build" in listed())
    tool("empty", linked)
    check("empty finds the trees below a directory", built(linked + "/build") == 0 and built(old) == 3)

    plain = project("plain")
    sh("cmake", "--build", plain)
    tool("add", plain)
    tool("empty", plain)
    check("add lists a tree that plain cmake built", built(plain) == 0 and bool(intact(plain, logs=False)))

    big = project("big")
    build(big)
    for t, hours in ((a, 20), (big, 10)):
        age(t, hours)
    one = sum(os.lstat(f).st_blocks * 512 for f in glob.glob(big + "/**/*", recursive=True) if os.path.isfile(f))
    tool("sweep", BATCHLAS_TREES_MAX_GB=str(one * 1.5 / 1e9))
    check("over the limit, the longest unused goes first", built(a) == 0 and built(big) == 3)
    age(big, 5)
    tool("sweep", BATCHLAS_TREES_MAX_GB="0")
    check("the limit spares a tree used in the last 6 hours", built(big) == 3)

    for name, script, code in (("ends", "true", 0), ("fails", "exit 7", 7)):
        t = project(name)
        r = tool("run", "--", "sh", "-c", "%s/b -B %s prog && test -x %s/prog && %s" % (SCRIPTS, t, t, script))
        check("a job that %s leaves no build, and its exit code" % name,
              r.returncode == code and built(t) == 0 and bool(intact(t)))
    for name, sig in (("stopped", signal.SIGTERM), ("hung up", signal.SIGHUP), ("killed", signal.SIGKILL)):
        t = project(name.replace(" ", "-"))
        job = subprocess.Popen([sys.executable, TOOL, "run", "--", "sh", "-c",
                                "%s/b -B %s prog; echo $$ > %s/results/pid; exec sleep 60" % (SCRIPTS, t, t)],
                               env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        until(lambda: os.path.exists(t + "/results/pid"))
        tool("sweep")
        there = built(t) == 3
        job.send_signal(sig)
        job.wait()
        if sig == signal.SIGKILL:
            tool("sweep")
        check("a job that is %s leaves no build%s" % (name, " after the next sweep" if sig == signal.SIGKILL else ""),
              there and built(t) == 0 and bool(intact(t)))
        if sig == signal.SIGKILL:
            with open(t + "/results/pid") as f:
                os.kill(int(f.read()), signal.SIGTERM)

    gone = project("gone")
    build(gone)
    shutil.rmtree(gone)
    sh("cmake", "-S", W + "/gone", "-B", gone)
    sh("cmake", "--build", gone)
    age(gone, 5000)
    tool("sweep")
    check("another tree at a listed path is left alone", gone not in listed() and built(gone) == 3)
    return 1 if fails else 0


try:
    rc = main()
finally:
    shutil.rmtree(W)
sys.exit(rc)
