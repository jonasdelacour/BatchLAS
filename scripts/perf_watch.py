#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rank where BatchLAS is slow, from select_pilot_benchmark output (docs/ci.md, "The performance check").

  perf_watch.py NEW.csv... [--against OLD.csv...] [--top N]     a Markdown report
  perf_watch.py --device-api NEW.csv [--against OLD.csv]        the same for device_api_benchmark
  perf_watch.py --self-test

Three lists: shapes slower than the older run; shapes where the default choice trails the fastest
kernel; and headroom, shapes whose best kernel runs at a lower rate than the same op reaches on a
smaller problem. A larger problem should not run at a lower rate, so a high value means a missing or
weak kernel rather than a wrong choice. Nothing here feeds back into which kernel the library picks.
"""
import argparse
import csv
import math
import re
import sys
from collections import defaultdict

SLOWER = 1.15  # a shape this far behind the older run is listed; the benchmark repeats to about 5%
MIN_MS = 0.05  # below this a call times the queue, not the kernel


def flops(op, d):
    """Real-arithmetic operations of one item, leading order. None: no model for the op."""
    m, n, k, r = (d.get(x, 0) for x in "mnkr")
    order, q = d.get("order", 0), d.get("q", 0)
    small, large = min(m, n), max(m, n)
    qr = 2 * large * small**2 - 2 * small**3 / 3
    lu, chol = 2 * n**3 / 3, n**3 / 3
    return {
        "gemm": 2 * m * n * k, "trsm": order**2 * q, "trmm": n**2 * r, "gemv": 2 * m * n,
        "symm": 2 * m**2 * n, "hemm": 2 * m**2 * n, "syrk": m**2 * n, "herk": m**2 * n,
        "syr2k": 2 * m**2 * n, "her2k": 2 * m**2 * n,
        "getrf": lu, "getri": 4 * n**3 / 3, "getrs": 2 * n**2 * r, "gesv": lu + 2 * n**2 * r,
        "potrf": chol, "potri": 2 * n**3 / 3, "potrs": 2 * n**2 * r, "posv": chol + 2 * n**2 * r,
        "sytrf": chol, "sytrs": 2 * n**2 * r, "sysv": chol + 2 * n**2 * r,
        "geqrf": qr, "orgqr": qr, "ormqr": 4 * m**2 * n - 2 * m * n**2,
        "syev": 4 * n**3 / 3, "sygst": n**3, "sygvd": 9 * n**3, "gesvd": 2 * qr,
    }.get(op)


class Row:
    def __init__(self, rec):
        self.op, self.dtype, self.shape = rec["op"], rec["dtype"], rec["shape"]
        self.arm, self.best = rec["best_arm"], float(rec["best_ms"])
        self.behind = float(rec.get("race") or rec["rules"])  # the default: a CPU queue does not race
        self.ms = self.best * self.behind
        self.lost_ms = float(rec.get("race_lost_calls") or 0) * self.best
        self.dims = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", self.shape)}
        # What precedes the sizes (side, transpose, job) selects a different problem.
        self.kind = self.shape.split("=")[0].rpartition(" ")[0]
        per_item = flops(self.op, self.dims)
        scale = 4 if self.dtype.startswith("c") else 1
        work = per_item and per_item * scale * self.dims["batch"]
        self.rate = work / (self.best * 1e6) if work and self.best > 0 else None  # Gflop/s

    key = property(lambda self: (self.op, self.dtype, self.shape))


def read(paths):
    rows, devices = {}, set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        devices.update(m[1] for m in (re.match(r"# device (.*) seed \d+$", x) for x in lines) if m)
        for rec in csv.DictReader(x for x in lines if x and not x.startswith("#")):
            if rec["op"] == "op":  # files of single ops joined into one repeat the header
                continue
            row = Row(rec)
            rows.setdefault(row.key, row)
    if not rows:
        sys.exit("perf_watch: no timed shapes in " + " ".join(paths))
    if len(devices) > 1:
        sys.exit("perf_watch: files of different devices: " + ", ".join(sorted(devices)))
    return rows, (devices.pop() if devices else "unknown device")


def headroom(rows):
    """(factor, row, the smaller problem that runs `factor` times faster), largest first."""
    groups, out = defaultdict(list), []
    for r in rows:
        if r.rate and r.best >= MIN_MS:
            groups[r.op, r.dtype, r.kind].append(r)
    for group in groups.values():
        for r in group:
            smaller = [o for o in group if all(o.dims[d] <= r.dims[d] for d in r.dims)]
            top = max(smaller, key=lambda o: o.rate)
            if top.rate > r.rate:
                out.append((top.rate / r.rate, r, top))
    return sorted(out, key=lambda x: -x[0])


def geomean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def table(head, body):
    if not body:
        return "None.\n"
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in body]) + "\n"


def report(new, device, old=None, top=20):
    rows = list(new.values())
    out = [f"# Performance check: {device}\n", f"{len(rows)} shapes.\n"]
    if old is not None:
        both = [(new[k].ms / old[k].ms, new[k], old[k]) for k in new if k in old and old[k].ms > 0]
        out.append(f"## Slower than the previous run\n\n{len(both)} shapes in both runs.\n")
        if both:
            per_op = defaultdict(list)
            for ratio, n, _ in both:
                per_op[n.op, n.dtype].append(ratio)
            moved = sorted(((geomean(v), k, len(v)) for k, v in per_op.items()), reverse=True)
            out.append(f"All shapes: {geomean([b[0] for b in both]):.3f}x the previous time.\n")
            out.append(table(["op", "dtype", "shapes", "time against previous"],
                             [(*k, c, f"{g:.3f}x") for g, k, c in moved if abs(g - 1) > 0.03]))
            slow = sorted((b for b in both if b[0] > SLOWER and b[1].ms >= MIN_MS), key=lambda b: -b[0])
            out.append(f"{len(slow)} shapes are over {SLOWER}x:\n")
            out.append(table(["op", "dtype", "shape", "before", "now", "ratio", "best kernel before, now"],
                             [(n.op, n.dtype, n.shape, f"{o.ms:.3f} ms", f"{n.ms:.3f} ms", f"{x:.2f}x",
                               f"`{o.arm}`, `{n.arm}`") for x, n, o in slow[:top]]))
    out.append("## Default choice against the fastest kernel\n")
    out.append(f"All shapes: {100 * (geomean([r.behind for r in rows]) - 1):.1f}% behind.\n")
    missed = sorted((r for r in rows if r.behind > 1.1), key=lambda r: -r.behind)
    out.append(f"{len(missed)} shapes are over 1.1x:\n")
    out.append(table(["op", "dtype", "shape", "fastest", "its time", "default"],
                     [(r.op, r.dtype, r.shape, f"`{r.arm}`", f"{r.best:.3f} ms", f"{r.behind:.2f}x")
                      for r in missed[:top]]))
    out.append("## Headroom\n\nA smaller problem of the same op runs at a higher rate. Two per op at most.\n")
    seen, picked = defaultdict(int), []
    for factor, r, o in headroom(rows):
        seen[r.op] += 1
        if seen[r.op] <= 2:
            picked.append((r.op, r.dtype, r.shape, f"`{r.arm}`", f"{r.rate:.0f}", f"{o.rate:.0f} at {o.shape}",
                           f"{factor:.1f}x"))
    out.append(table(["op", "dtype", "shape", "fastest", "Gflop/s", "smaller problem", "headroom"], picked[:top]))
    costly = [r for r in sorted(rows, key=lambda r: -r.lost_ms) if r.lost_ms > 0][: top // 2]
    if not costly:
        return "\n".join(out)
    out.append("## Time lost while racing\n")
    out.append(table(["op", "dtype", "shape", "lost"],
                     [(r.op, r.dtype, r.shape, f"{r.lost_ms / 1e3:.2f} s") for r in costly]))
    return "\n".join(out)


def read_device_api(path):
    """{(routine, type, n): (us per matrix, tier)} of a device_api_benchmark file."""
    with open(path, encoding="utf-8") as f:
        rows = csv.DictReader(x for x in f if x.strip() and not x.startswith("#"))
        return {(r["routine"], r["type"], int(r["n"])): (float(r["us_per_matrix"]), r["tier"]) for r in rows}


def device_api_report(new, old=None, top=20):
    out = [f"## Routines inside a kernel\n\n{len(new)} timings of the device API.\n"]
    if old is not None:
        slow = sorted(((new[k][0] / old[k][0], k) for k in new if k in old and old[k][0] > 0), reverse=True)
        slow = [(x, k) for x, k in slow if x > SLOWER]
        out.append(f"{len(slow)} are over {SLOWER}x the previous run:\n")
        out.append(table(["routine", "type", "n", "before", "now", "ratio", "tier before, now"],
                         [(*k, f"{old[k][0]:.4g} us", f"{new[k][0]:.4g} us", f"{x:.2f}x", f"`{old[k][1]}`, `{new[k][1]}`")
                          for x, k in slow[:top]]))
    return "\n".join(out)


def self_test():
    def row(op, shape, best, race, arm="a", dtype="float", lost="1"):
        return Row(dict(op=op, dtype=dtype, shape=shape, best_arm=arm, best_ms=best, race=race, race_lost_calls=lost))

    small, large = row("potrf", "n=100 r=3 batch=200", "1", "1.0"), row("potrf", "n=200 r=3 batch=200", "24", "1.3")
    (hit,) = headroom([small, large])
    assert hit[1] is large and hit[2] is small and abs(hit[0] - 3) < 1e-9
    # Twice the work in twice the time is no headroom, and neither is another transpose's rate.
    assert not headroom([small, row("potrf", "n=100 r=3 batch=400", "2", "1.0")])
    assert not headroom([row("gemm", "NN m=9 n=9 k=9 batch=200", "1", "1"), row("gemm", "CN m=9 n=9 k=9 batch=200", "2", "1")])
    assert row("gemm", "NC m=2 n=3 k=5 batch=7", "1e-6", "1", dtype="cfloat").rate == 4 * 60 * 7
    new, old = {r.key: r for r in (small, large)}, {small.key: small, large.key: row("potrf", large.shape, "20", "1.3")}
    text = report(new, "d", old)
    assert "1 shapes are over 1.15x" in text and "| potrf | float | n=200 r=3 batch=200 | 26.000 ms | 31.200 ms | 1.20x |" in text
    assert "0 shapes are over 1.15x" in report(new, "d", new)
    # A CPU run has no race columns.
    cpu = Row(dict(op="potrf", dtype="float", shape="n=9 r=1 batch=200", best_arm="a", best_ms="2", rules="1.5"))
    assert cpu.ms == 3 and "racing" not in report({cpu.key: cpu}, "c")
    was, now = {("inv", "float", 8): (1.0, "Cta<8>")}, {("inv", "float", 8): (1.2, "Blocked<32>")}
    assert "| inv | float | 8 | 1 us | 1.2 us | 1.20x | `Cta<8>`, `Blocked<32>` |" in device_api_report(now, was)
    assert "0 are over" in device_api_report(was, was)
    print("perf_watch self-test: ok")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("new", nargs="*")
    p.add_argument("--against", nargs="+", default=[])
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--device-api", action="store_true")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if not a.new:
        p.error("no input file")
    if a.device_api:
        return print(device_api_report(read_device_api(a.new[0]), read_device_api(a.against[0]) if a.against else None, a.top))
    new, device = read(a.new)
    old = None
    if a.against:
        old, before = read(a.against)
        if before != device:
            sys.exit(f"perf_watch: {device} against {before}")
    print(report(new, device, old, a.top))


if __name__ == "__main__":
    main()
