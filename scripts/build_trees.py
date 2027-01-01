#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Empty the build trees nobody uses any more, so that they do not fill the disk.

    scripts/build_trees.py run -- COMMAND...   run a job; empty the trees it made when it ends, fails or is stopped
    scripts/build_trees.py empty PATH...       empty the listed trees at or below PATH now (the last step of a task)
    scripts/build_trees.py keep TREE...        never empty TREE
    scripts/build_trees.py add TREE...         list a tree that plain cmake built; scripts/b and seed_build_tree.sh do it themselves
    scripts/build_trees.py list                the listed trees, their size and last use
    scripts/build_trees.py sweep               empty what is due (scripts/b and the CUDA job do this)

Emptying deletes object files, libraries, programs and the compiler's temporaries (.tmp) only. Logs, results, the configuration and every
other file stay, so `scripts/b` builds the tree again. Only trees listed in ~/.cache/batchlas-trees are
ever touched. scripts/b lists a tree that holds no object file yet, and seed_build_tree.sh the one it
makes. Not listed: older trees, those of the main checkout (~/BatchLAS, ~/Projects/BatchLAS; its worktrees
are not it), and those built with BATCHLAS_KEEP_TREE=1.

A tree is due when its `run` job is gone, when it is unused for BATCHLAS_TREES_DAYS (3), or, longest
unused first, while all of them exceed BATCHLAS_TREES_MAX_GB (40) and it is unused for 6 hours. A tree
that a process runs in or from is never due.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
import time

LIST = os.environ.get("BATCHLAS_TREES_DIR") or os.path.expanduser("~/.cache/batchlas-trees")
DAYS = float(os.environ.get("BATCHLAS_TREES_DAYS") or 3)
MAX_GB = float(os.environ.get("BATCHLAS_TREES_MAX_GB") or 40)
CAP_IDLE_H = 6
# The main checkouts (scripts/agent/dispatch.sh, repo_of); their trees are the seeds of the others.
HOMES = [os.path.realpath(os.path.expanduser(p)) for p in
         (os.environ.get("BATCHLAS_TREES_HOMES") or "~/BatchLAS:~/Projects/BatchLAS").split(":")]
OWNER = "BATCHLAS_TREE_OWNER"
KEEP = ".batchlas-keep"
ID = ".batchlas-tree"  # inode numbers are reused, so a tree carries the id of its entry
BUILT = re.compile(r"\.(o|obj|a|so|dylib|bc|spv|cubin|fatbin|gch|pch)$|\.so\.[0-9.]+$")
# ELF, ar, and the Mach-O variants (64-bit, 32-bit, universal).
MAGIC = (b"\x7fELF", b"!<ar", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe")


def entry(tree):
    return os.path.join(LIST, hashlib.sha1(tree.encode()).hexdigest()[:16] + ".json")


def started(pid):
    """When process PID started, or "" when there is none. Guards against a reused pid."""
    return subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], stdout=subprocess.PIPE,
                          env=dict(os.environ, LC_ALL="C"), universal_newlines=True).stdout.strip()


def files(tree):
    for top, _, names in os.walk(tree):
        for name in names:
            path = os.path.join(top, name)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                yield path, st


def is_built(path, st):
    if BUILT.search(path):
        return True
    if not st.st_mode & 0o100:
        return False
    try:
        with open(path, "rb") as f:
            return f.read(4) in MAGIC
    except OSError:
        return False


def measure(tree, listed):
    """Bytes on disk, and the last use: of its entry, or of a library or program (access times are daily)."""
    size, used = 0, listed
    for path, st in files(tree):
        size += st.st_blocks * 512
        if st.st_mode & 0o100 or ".so" in path or path.endswith(".dylib"):
            used = max(used, st.st_mtime, st.st_atime)
    return size, min(used, time.time())


def in_use():
    """Every directory and program this user's processes run in or from, or None when unknown."""
    if os.path.isdir("/proc/self"):
        found = []
        for pid in filter(str.isdigit, os.listdir("/proc")):
            for link in ("cwd", "exe"):
                try:
                    found.append(os.readlink("/proc/%s/%s" % (pid, link)))
                except OSError:
                    pass
        return found
    try:
        out = subprocess.run(["lsof", "-a", "-u", str(os.getuid()), "-d", "cwd,txt", "-Fn"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True).stdout
    except OSError:
        return None
    return [line[1:] for line in out.splitlines() if line.startswith("n")] or None


def below(path, top):
    return path == top or path.startswith(top + os.sep)


def load():
    """path -> entry, for every listed tree that is still the one that was listed."""
    trees = {}
    for name in os.listdir(LIST):
        if not name.endswith(".json"):
            continue
        file = os.path.join(LIST, name)
        try:
            with open(file) as f:
                e = json.load(f)
            st = os.lstat(e["path"])
            with open(os.path.join(e["path"], ID)) as f:
                same = f.read() == e["id"]
            same = (same and stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid()
                    and os.path.isfile(os.path.join(e["path"], "CMakeCache.txt"))
                    and not os.path.exists(os.path.join(e["path"], KEEP)))
        except (OSError, ValueError, KeyError):
            same = False
        if same:
            e["used"] = os.path.getmtime(file)
            trees[e["path"]] = e
        else:
            os.unlink(file)
    return trees


def empty(tree, why):
    freed = 0
    for path, st in list(files(tree)):
        if below(path, os.path.join(tree, ".tmp")) or is_built(path, st):
            try:
                os.unlink(path)
                freed += st.st_blocks * 512
            except OSError as e:
                print("trees: %s" % e, file=sys.stderr)
    os.unlink(entry(tree))
    print("trees: emptied %s, %.1f GB (%s); logs and results are still there" % (tree, freed / 1e9, why),
          file=sys.stderr)


def try_empty(tree, why, wait=0):
    for _ in range(wait + 1):
        busy = in_use()
        if busy is not None and not any(below(p, tree) for p in busy):
            empty(tree, why)
            return True
        if wait:
            time.sleep(1)
    print("trees: %s is in use, so it stays for now (%s)" % (tree, why), file=sys.stderr)
    return False


def sweep():
    now, left = time.time(), []
    for tree, e in load().items():
        if e["owner"] and started(e["owner"][0]) != e["owner"][1]:
            try_empty(tree, "the job that made it is gone")
            continue
        size, used = measure(tree, e["used"])
        idle = (now - used) / 3600
        if not e["owner"] and idle >= DAYS * 24:
            try_empty(tree, "unused for %d days" % (idle / 24))
        else:
            left.append((-idle, size, tree, e))
    total = sum(x[1] for x in left)
    for idle, size, tree, e in sorted(left, key=lambda x: x[0]):
        if total <= MAX_GB * 1e9:
            break
        if not e["owner"] and -idle >= CAP_IDLE_H and try_empty(tree, "all trees exceed %g GB" % MAX_GB):
            total -= size


def in_worktree(tree):
    """Is TREE in a linked worktree (.git is a file), not in the main checkout itself?"""
    while tree not in HOMES:
        tree = os.path.dirname(tree)
        if os.path.exists(os.path.join(tree, ".git")):
            return os.path.isfile(os.path.join(tree, ".git"))
    return False


def use(tree, added):
    """scripts/b is about to build TREE, or the caller says that it is a temporary one."""
    file, keep = entry(tree), os.path.join(tree, KEEP)
    if added and os.path.exists(keep):
        os.unlink(keep)  # copied from a seed
    listed = load().get(tree)
    if listed and (not listed["owner"] or started(listed["owner"][0]) == listed["owner"][1]):
        os.utime(file)
        return
    if os.environ.get("BATCHLAS_KEEP_TREE") == "1" or os.path.exists(keep):
        return
    if not added and not listed and any(BUILT.search(path) for path, _ in files(tree)):
        return
    if any(below(tree, home) for home in HOMES) and not in_worktree(tree):
        return
    pid = os.environ.get(OWNER)
    start = started(pid) if pid else ""
    new = os.urandom(8).hex()
    with open(os.path.join(tree, ID), "w") as f:
        f.write(new)
    with open(file + ".tmp", "w") as f:
        json.dump({"path": tree, "id": new, "owner": [pid, start] if start else None}, f)
    os.replace(file + ".tmp", file)
    until = "when this job ends" if start else "after %g days without use" % DAYS
    print("trees: %s is emptied %s (scripts/build_trees.py keep %s)" % (tree, until, tree), file=sys.stderr)


def run(command):
    me = [str(os.getpid()), started(os.getpid())]
    child, stopped = None, []

    def stop(sig, _):
        stopped.append(sig)
        if child:
            try:
                os.killpg(child.pid, signal.SIGTERM if len(stopped) == 1 else signal.SIGKILL)
            except OSError:
                pass

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        child = subprocess.Popen(command, env=dict(os.environ, **{OWNER: me[0]}), start_new_session=True)
    except OSError as e:
        sys.exit("trees: %s" % e)
    if stopped:
        stop(stopped[0], None)
    rc = child.wait()
    with locked():
        for tree, e in load().items():
            if e["owner"] == me:
                try_empty(tree, "its job ended", wait=20)
    return 128 + stopped[0] if stopped else rc if rc >= 0 else 128 - rc


def locked():
    os.makedirs(LIST, exist_ok=True)
    f = open(os.path.join(LIST, "lock"), "w")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "empty", "keep", "list", "sweep", "use", "add"])
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.action == "run":
        command = a.args[1:] if a.args[:1] == ["--"] else a.args
        return run(command) if command else ap.error("run needs a command")
    paths = [os.path.realpath(p) for p in a.args]
    with locked():
        if a.action == "sweep":
            sweep()
        elif a.action in ("use", "add"):
            for tree in paths:
                use(tree, a.action == "add")
            if a.action == "use":
                sweep()
        elif a.action == "keep":
            for tree in paths:
                open(os.path.join(tree, KEEP), "w").close()
            load()
        elif a.action == "empty":
            failed = False
            for top in paths:
                mine = [t for t in load() if below(t, top)]
                if not mine:
                    print("trees: no listed tree at or below %s, so nothing was deleted" % top, file=sys.stderr)
                for tree in mine:
                    failed |= not try_empty(tree, "asked")
            return int(failed)
        else:
            for tree, e in load().items():
                size, used = measure(tree, e["used"])
                print("%6.1f GB  used %s  %s%s" % (size / 1e9, time.strftime("%F %H:%M", time.localtime(used)),
                                                   tree, "  (until its job ends)" if e["owner"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
