#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Draw the website's speed charts from docs/pages/speed.csv, on every documentation build.

Writes speed_charts.html (every function), speed_front.html (the start page) and speed_table.html. The CSV is the
output of `select_pilot_benchmark sizes=8,16,32,64,128,256,512 1 all gpu 1024`; the weekly performance check
prints a new one (docs/ci.md). Nothing here is typed in by hand but the names of the functions.

Usage:
    python3 docs/tools/speed_charts.py --out build/docs/generated
"""
import argparse
import csv
import html
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from perf_watch import flops  # noqa: E402

CSV = os.path.join(REPO, "docs", "pages", "speed.csv")
FRONT = ("gemm", "gesv", "syev", "gesvd")
GROUPS = [
    ("Solve equations", [
        ("gesv", "Solve A x = b"), ("posv", "Solve, A positive definite"), ("sysv", "Solve, A symmetric"),
        ("trsm", "Solve, A triangular"), ("getrs", "Solve from LU factors"), ("potrs", "Solve from Cholesky factors"),
        ("sytrs", "Solve from symmetric factors")]),
    ("Factor and invert", [
        ("getrf", "LU factors"), ("potrf", "Cholesky factor"), ("sytrf", "Symmetric factors"), ("geqrf", "QR factors"),
        ("orgqr", "Build Q from QR factors"), ("ormqr", "Multiply by Q from QR factors"),
        ("getri", "Inverse from LU factors"), ("potri", "Inverse from a Cholesky factor")]),
    ("Eigenvalues and singular values", [
        ("syev", "Eigenvalues and eigenvectors"), ("sygvd", "Generalised eigenvalues and eigenvectors"),
        ("gesvd", "Singular values")]),
    ("Multiply", [
        ("gemm", "Matrix times matrix"), ("gemv", "Matrix times vector"), ("spmm", "Sparse matrix times vector"),
        ("symm", "Symmetric matrix times matrix"), ("trmm", "Triangular matrix times matrix"),
        ("syrk", "Matrix times its own transpose"), ("syr2k", "Symmetric product of two matrices"),
        ("hemm", "Hermitian matrix times matrix"), ("herk", "Complex matrix times its own adjoint"),
        ("her2k", "Hermitian product of two matrices")]),
]
# NVIDIA has these for one matrix at a time only; the binding calls it once per matrix (src/backends/cu*.cc).
ONE_BY_ONE = {"symm", "syrk", "syr2k", "trmm", "hemm", "herk", "her2k", "orgqr", "ormqr", "sytrf", "sygvd"}
W, H, TOP, BASE, LEFT = 360, 190, 26, 162, 42


def read(path):
    """{op: [(n, batch, work of one matrix in flop, our ms, NVIDIA's ms or None)]}, and the device."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    device = next(m[1] for m in (re.match(r"# device (.*) seed \d+$", x) for x in lines) if m)
    out = {}
    for rec in csv.DictReader(x for x in lines if x and not x.startswith("#")):
        d = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", rec["shape"])}
        n = d.get("n") or d["order"]
        work = (flops(rec["op"], d) or 2 * 0.05 * n * n * d.get("r", 1)) * (4 if rec["dtype"].startswith("c") else 1)
        ours = float(rec["best_ms"]) * float(rec["race"])
        theirs = float(rec["vendor_ms"]) if rec["vendor_ms"] else None
        out.setdefault(rec["op"], []).append((n, d["batch"], work, ours, theirs))
    # NVIDIA's way to solve is two calls. Equal batches only: the operands are the same size.
    steps = {(op, n, batch): theirs for op in ("getrf", "getrs") for n, batch, _, _, theirs in out.get(op, [])}
    out["gesv"] = [(n, batch, work, ours, (steps.get(("getrf", n, batch)) or 0) + steps["getrs", n, batch]
                    if steps.get(("getrf", n, batch)) and steps.get(("getrs", n, batch)) else None)
                   for n, batch, work, ours, _ in out.get("gesv", [])]
    return out, device


def number(x):
    return f"{x:,.0f}" if x >= 99.5 else f"{x:.2g}" if x < 9.95 else f"{x:.0f}"


def ratio(ours, theirs):
    r = theirs / ours
    return f"{r:.0f}×" if r >= 9.95 else f"{r:.1f}×"


def micros(ms, batch):
    us = 1e3 * ms / batch
    return f"{us:,.0f} µs" if us >= 99.5 else f"{us:.3g} µs"


def ceiling(x):
    """The smallest 1, 2 or 5 times a power of ten that is at least x."""
    step = 10.0 ** (len(str(int(x))) - 1) if x >= 1 else 0.1
    while True:
        for k in (1, 2, 5):
            if k * step >= x:
                return k * step
        step *= 10


def column(x, width, top, css):
    """A column with a rounded top, standing on the base line; never thinner than a visible line."""
    top = min(top, BASE - 1.5)
    r = min(3, BASE - top)
    return (f'<path class="{css}" d="M{x:.1f} {BASE}V{top + r:.1f}q0 {-r:.1f} {r:.1f} {-r:.1f}h{width - 2 * r:.1f}'
            f'q{r:.1f} 0 {r:.1f} {r:.1f}V{BASE}z"/>')


def chart(op, title, rows):
    rate = [(n, batch, work * batch / (ours * 1e6), work * batch / (theirs * 1e6) if theirs else None, ours, theirs)
            for n, batch, work, ours, theirs in rows]
    top = ceiling(max(max(a, b or 0) for _, _, a, b, _, _ in rate))

    def y(v):
        return BASE - (BASE - TOP) * v / top
    svg = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}: speed at each size">']
    for v in (0, top / 2, top):
        svg.append(f'<line class="bl-grid" x1="{LEFT}" x2="{W}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text x="{LEFT - 5}" y="{y(v) + 3.5:.1f}" text-anchor="end">{number(v) if v else 0}</text>')
    band = (W - LEFT) / len(rate)
    for i, (n, batch, a, b, ours, theirs) in enumerate(rate):
        mid, tip = LEFT + band * (i + 0.5), f"{n} × {n}, {batch:,} matrices. BatchLAS: {micros(ours, batch)} each"
        if theirs:
            tip += f". NVIDIA: {micros(theirs, batch)} each"
        svg.append(f'<g><title>{tip}</title><rect class="bl-hit" x="{mid - band / 2:.1f}" y="0" '
                   f'width="{band:.1f}" height="{H}"/>')
        if b:
            svg += [column(mid - 15, 14, y(a), "bl-ours"), column(mid + 1, 14, y(b), "bl-theirs"),
                    f'<text class="bl-ratio" x="{mid:.1f}" y="{min(y(max(a, b)), BASE - 2) - 6:.1f}" '
                    f'text-anchor="middle">{ratio(ours, theirs)}</text>']
        else:
            svg.append(column(mid - 7, 14, y(a), "bl-ours"))
        svg.append(f'<text x="{mid:.1f}" y="{BASE + 16}" text-anchor="middle">{n}</text></g>')
    note = ""
    if not any(r[4] for r in rows):
        note = "No NVIDIA function to compare with."
    elif op in ONE_BY_ONE:
        note = "NVIDIA's function takes one matrix at a time."
    elif op == "gesv":
        note = "NVIDIA: LU factors, then solve."
    elif not all(r[4] for r in rows):
        note = f"NVIDIA's function stops at {max(r[0] for r in rows if r[4])} × {max(r[0] for r in rows if r[4])}."
    return (f'<figure class="bl-chart"><figcaption><b>{html.escape(title)}</b> <code>{op}</code></figcaption>'
            + "".join(svg) + f"</svg><p>{note}</p></figure>")


LEGEND = ('<p class="bl-legend"><span class="bl-key bl-ours"></span>BatchLAS '
          '<span class="bl-key bl-theirs"></span>NVIDIA\'s own library</p>')


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="directory to write the charts into")
    ap.add_argument("--csv", default=CSV)
    args = ap.parse_args(argv)
    data, device = read(args.csv)
    names = {op: title for _, ops in GROUPS for op, title in ops}
    missing = [op for op in names if op not in data]
    if missing:
        sys.exit("speed_charts: no timings for " + ", ".join(missing))

    def grid(ops):
        return '<div class="bl-charts">' + "".join(chart(op, names[op], data[op]) for op in ops) + "</div>"
    rows = [f"<tr><td><code>{op}</code></td><td>{n}</td><td>{batch:,}</td><td>{micros(ours, batch)}</td>"
            f"<td>{micros(theirs, batch) if theirs else '–'}</td></tr>"
            for op in names for n, batch, _, ours, theirs in data[op]]
    pages = {
        "speed_front.html": LEGEND + '<div class="bl-two">' + grid(FRONT) + "</div>",
        "speed_charts.html": LEGEND + "".join(f"<h2>{group}</h2>" + grid([op for op, _ in ops])
                                              for group, ops in GROUPS),
        "speed_table.html": '<details class="bl-numbers"><summary>All times as a table</summary>'
                            '<table class="markdownTable"><tr><th>Function</th><th>Size</th><th>Matrices per call</th>'
                            "<th>BatchLAS, per matrix</th><th>NVIDIA, per matrix</th></tr>"
                            + "".join(rows) + "</table></details>",
    }
    os.makedirs(args.out, exist_ok=True)
    for name, text in pages.items():
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(f"speed_charts: {len(names)} functions on {device}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
