#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate the database pages of the documentation site.

Four pages are derived from the tree on every docs build, so they cannot drift:

  results_database.md   one row per raw result file in benchmarks/results/:
                        campaign, op, dtype, machine, when it was committed,
                        whether this checkout holds the data or only the LFS
                        pointer, and which documentation pages cite it.
  evidence_index.md     the reverse of every `evidence: docs/<page>.md#<a>`
                        pointer: for each cited section, the code that
                        depends on it.
  op_kernels.md         every op under src/ops/: its kernel families and knobs
                        (from choice.hh) and its evidence page.
  device_api.dox        the group design_device_la_api under api_device: every
                        public batchlas::device signature with its brief, by
                        group and header (device_api_page.py).

Usage:
    python3 docs/tools/gen_db_pages.py --out build/docs/generated
    python3 docs/tools/gen_db_pages.py --self-test
"""

import argparse
import csv
import io
import os
import re
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, ".github", "ci"))
import check_evidence_anchors as evidence  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_api_page  # noqa: E402

RESULTS = os.path.join("benchmarks", "results")
DTYPES = ("cdouble", "cfloat", "double", "float")
OPS = ("geqrf", "getrf", "getrs", "orgqr", "potrf", "posv", "gesv", "gemm",
       "syevx", "syev", "gesvd", "gesvdj", "getri", "trsm", "ormqr")
MACHINES = {"rtx4090": "RTX 4090 (sm_89)", "sm120": "RTX PRO 6000 Blackwell (sm_120, threadripper02)"}
DEFAULT_MACHINE = "RTX 4090 (sm_89), primary box — not recorded in file"
LFS_HEADER = "version https://git-lfs.github.com/spec/v1"


def git(*args, cwd=REPO):
    try:
        out = subprocess.run(("git",) + args, cwd=cwd, capture_output=True, text=True, check=True)
        return out.stdout
    except (OSError, subprocess.CalledProcessError):
        return ""


def added_commits(root):
    """Path -> (date, short hash) of the commit that first added it."""
    log = git("log", "--diff-filter=A", "--format=@%cs %h", "--name-only", "--", RESULTS, cwd=root)
    added = {}
    stamp = None
    for line in log.splitlines():
        if line.startswith("@"):
            stamp = tuple(line[1:].split(" ", 1))
        elif line.strip() and stamp:
            added[line.strip()] = stamp  # log is newest first; keep the oldest
    return added


def classify(name):
    stem = os.path.splitext(name)[0]
    tokens = stem.split("_")
    campaign = tokens[0] if re.fullmatch(r"p\d+", tokens[0]) else "_".join(tokens[:2]) if tokens[0] == "factor" else tokens[0]
    op = next((t for t in tokens if t in OPS), "")
    dtype = next((t.rstrip("0123456789") for t in tokens if t.rstrip("0123456789") in DTYPES), "")
    machine = next((MACHINES[t] for t in tokens if t in MACHINES), DEFAULT_MACHINE)
    return campaign, op, dtype, machine


def describe_data(path):
    """(status, summary) for a result file as it exists in this checkout."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(1 << 20)
    except OSError:
        return "missing", ""
    if head.startswith(LFS_HEADER):
        size = re.search(r"^size (\d+)", head, re.M)
        return "LFS pointer", ("%s bytes in LFS" % size.group(1)) if size else ""
    if path.endswith(".csv"):
        rows = list(csv.reader(io.StringIO(head)))
        if rows:
            return "present", "%d rows; columns: %s" % (len(rows) - 1, ", ".join(rows[0][:8]) + (" …" if len(rows[0]) > 8 else ""))
    return "present", "%d lines" % head.count("\n")


def doc_citations(root):
    """Result file name -> sorted docs pages mentioning it."""
    cites = {}
    for dirpath, dirnames, filenames in os.walk(os.path.join(root, "docs")):
        dirnames[:] = sorted(d for d in dirnames if d not in evidence.SKIP_DIRS)
        for name in filenames:
            if not name.endswith(".md"):
                continue
            path = os.path.join(dirpath, name)
            text = open(path, encoding="utf-8", errors="replace").read()
            for hit in set(re.findall(r"(?:benchmarks/results/)?([\w.+-]+\.(?:csv|jsonl|log|txt|sh))", text)):
                cites.setdefault(hit, set()).add(os.path.relpath(path, root))
    return {k: sorted(v) for k, v in cites.items()}


def results_page(root):
    folder = os.path.join(root, RESULTS)
    names = []
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for f in filenames:
            if not f.startswith("."):
                names.append(os.path.relpath(os.path.join(dirpath, f), folder))
    names.sort()
    added = added_commits(root)
    cites = doc_citations(root)
    rows, pointers = [], 0
    for name in names:
        path = os.path.join(folder, name)
        campaign, op, dtype, machine = classify(os.path.basename(name))
        if os.sep in name:
            campaign = name.split(os.sep)[0] + "/" + campaign
        status, summary = describe_data(path)
        pointers += status == "LFS pointer"
        date, commit = added.get(os.path.join(RESULTS, name), ("", ""))
        cited = ", ".join("`%s`" % c for c in cites.get(os.path.basename(name), [])) or "—"
        rows.append("| `%s` | %s | %s | %s | %s | %s %s | %s | %s |" % (
            name, campaign, op or "—", dtype or "—", machine, date, ("`%s`" % commit) if commit else "",
            status + (" (" + summary + ")" if summary else ""), cited))
    out = [
        "# Results database {#results_database}",
        "",
        "Generated by `docs/tools/gen_db_pages.py` on every docs build. Do not edit.",
        "",
        "Every raw measurement grid lives in `benchmarks/results/` (Git LFS). This page",
        "is the catalogue: the campaign it belongs to, what it measured, where it was",
        "measured, when it was committed, and which evidence pages distil it. The",
        "distilled conclusions are in @ref perf_evidence; the rules for adding a grid",
        "are in @ref documentation_conventions.",
        "",
        "%d files, %d of them only an LFS pointer in the checkout this site was built" % (len(rows), pointers),
        "from (run `git lfs pull` to materialise them).",
        "",
        "| File | Campaign | Op | Type | Machine | Added | Data | Cited by |",
        "|------|----------|----|------|---------|-------|------|----------|",
    ] + rows
    return "\n".join(out) + "\n"


def evidence_page(root):
    refs = evidence.collect_references(root)
    by_page = {}
    for target, sites in refs.items():
        page, _, anchor = target.partition("#")
        by_page.setdefault(page, {}).setdefault(anchor, []).extend(sites)
    out = [
        "# Evidence index {#evidence_index}",
        "",
        "Generated by `docs/tools/gen_db_pages.py` on every docs build. Do not edit.",
        "",
        "Code comments do not carry measurements; they carry a pointer",
        "`evidence: docs/<page>.md#<section>` to the section that holds the",
        "measurement. This is the reverse map: for each cited section, every place in",
        "the code, tests and build that depends on it. Before changing or deleting a",
        "section, check what cites it here. `.github/ci/check_evidence_anchors.py`",
        "keeps every pointer resolvable.",
        "",
        "%d pointers into %d sections of %d pages." % (
            sum(len(s) for s in refs.values()), sum(len(a) for a in by_page.values()), len(by_page)),
        "",
    ]
    for page in sorted(by_page):
        out += ["## %s" % page, "", "| Section | Cited by |", "|---------|----------|"]
        for anchor in sorted(by_page[page]):
            sites = sorted(set(by_page[page][anchor]))
            label = ("`#%s`" % anchor) if anchor else "(whole page)"
            out.append("| %s | %s |" % (label, "<br>".join("`%s`" % s for s in sites)))
        out.append("")
    return "\n".join(out) + "\n"


OPS_DIR = os.path.join("src", "ops")
FAMILY = re.compile(r'^struct\s+(\w+)\s*:\s*select::NoFields<"([^"]+)">\s*\{\s*\};\s*(?://\s*(.*))?$')
STRUCT = re.compile(r"^struct\s+(\w+)\s*\{(?:\s*//\s*(.*))?$")
NAMED = re.compile(r'static\s+constexpr\s+std::string_view\s+name\s*=\s*"([^"]+)"')
FIELDS = re.compile(r"static\s+constexpr\s+std::array<std::string_view,\s*\d+>\s+fields\{([^}]*)\}")
SPEC = re.compile(r"select::OpSpec\s+spec\{([^;]*)\};\s*(?://\s*(.*))?")
# Which evidence page records each op's measurements.
PERF_PAGE = {"posv": "potrf", "getrf": "lu", "getrs": "lu", "getri": "lu", "gesv": "lu",
             "geqrf": "qr", "orgqr": "qr", "ormqr": "qr", "symm": "level3", "syrk": "level3",
             "syr2k": "level3", "trmm": "level3", "hemm": "level3", "herk": "level3", "her2k": "level3"}


def parse_choice(path):
    """Families (spelling, struct, fields, note) and spec of one choice.hh."""
    text = open(path, encoding="utf-8", errors="replace").read()
    fams, current = [], None
    for line in text.splitlines():
        line = line.strip()
        m = FAMILY.match(line)
        if m:
            fams.append({"name": m.group(2), "struct": m.group(1), "fields": [], "note": m.group(3) or ""})
            continue
        m = STRUCT.match(line)
        if m:
            current = {"name": "", "struct": m.group(1), "fields": [], "note": m.group(2) or ""}
            continue
        if current is not None:
            n = NAMED.search(line)
            if n:
                current["name"] = n.group(1)
            f = FIELDS.search(line)
            if f:
                current["fields"] = re.findall(r'"([^"]+)"', f.group(1))
            if line.startswith("};"):
                if current["name"]:
                    fams.append(current)
                current = None
    spec = SPEC.search(text)
    return {"families": fams,
            "spec": spec.group(1).strip() if spec else "",
            "spec_note": (spec.group(2) or "").strip() if spec else ""}


def perf_ref(root, op):
    page = PERF_PAGE.get(op, op)
    path = os.path.join(root, "docs", "perf", page + ".md")
    if not os.path.isfile(path):
        return ""
    first = open(path, encoding="utf-8", errors="replace").readline()
    m = re.search(r"\{#([A-Za-z0-9_]+)\}", first)
    return "@ref " + (m.group(1) if m else "md_docs_2perf_2" + page)


def selection_page(root):
    ops_dir = os.path.join(root, OPS_DIR)
    ops = sorted(d for d in os.listdir(ops_dir)
                 if os.path.isfile(os.path.join(ops_dir, d, "choice.hh"))) if os.path.isdir(ops_dir) else []
    out = [
        "# Kernel families per op {#op_kernels}",
        "",
        "Generated by `docs/tools/gen_db_pages.py` on every docs build. Do not edit.",
        "",
        "`src/ops/<op>/choice.hh` declares the kernel *families* an op can run and the knobs each one",
        "takes. Rules and, on a GPU queue, a race choose among them (@ref design_rules_and_race). The",
        "design is @ref design_flat_selection; the measurements behind each op's families are on its",
        "evidence page.",
        "",
        "%d ops." % len(ops),
        "",
    ]
    for op in ops:
        info = parse_choice(os.path.join(ops_dir, op, "choice.hh"))
        ref = perf_ref(root, op)
        out += ["## %s {#selection_%s}" % (op, op), ""]
        out.append("Source: `src/ops/%s/choice.hh`%s." % (op, (" · evidence: " + ref) if ref else ""))
        out.append("")
        if info["families"]:
            out += ["| Family | Knobs | Kernel |", "|--------|-------|--------|"]
            for f in info["families"]:
                out.append("| `%s` | %s | %s |" % (f["name"], ", ".join("`%s`" % x for x in f["fields"]) or "—",
                                                  f["note"].replace("|", "\\|") or "—"))
            out.append("")
        if info["spec"]:
            out.append("Spec: `OpSpec{%s}`%s" % (info["spec"], (" — " + info["spec_note"]) if info["spec_note"] else ""))
        out.append("")
    return "\n".join(out) + "\n"


# Pages an older generator wrote; left in a reused --out they would define a label twice.
STALE = ("device_api.md", "selection_tables.md")


def write(out_dir, root):
    os.makedirs(out_dir, exist_ok=True)
    pages = {"results_database.md": results_page(root), "evidence_index.md": evidence_page(root),
             "op_kernels.md": selection_page(root), "device_api.dox": device_api_page.page(root)}
    for stale in STALE:
        if os.path.exists(os.path.join(out_dir, stale)):
            os.remove(os.path.join(out_dir, stale))
    for name, text in pages.items():
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
            fh.write(text)
    return pages


def self_test():
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, RESULTS))
        os.makedirs(os.path.join(root, "docs", "perf"))
        os.makedirs(os.path.join(root, "src"))
        with open(os.path.join(root, RESULTS, "p2_gesv_cfloat.csv"), "w") as fh:
            fh.write("op,type,n\ngesv,cfloat,4\n")
        with open(os.path.join(root, RESULTS, "syevx_sparse_gap_rtx4090.csv"), "w") as fh:
            fh.write(LFS_HEADER + "\noid sha256:0\nsize 42\n")
        with open(os.path.join(root, "docs", "perf", "x.md"), "w") as fh:
            fh.write("# X\n\n## The window\n\nSee benchmarks/results/p2_gesv_cfloat.csv.\n")
        with open(os.path.join(root, "src", "a.cc"), "w") as fh:
            # Spelled in two halves so the evidence checker does not read the fixture.
            fh.write("// evid" + "ence: docs/perf/x.md#the-window\n")
        os.makedirs(os.path.join(root, RESULTS, "routing"))
        with open(os.path.join(root, RESULTS, "routing", "sm89_potrf_archive.jsonl"), "w") as fh:
            fh.write("{}\n")
        os.makedirs(os.path.join(root, OPS_DIR, "potrf"))
        with open(os.path.join(root, OPS_DIR, "potrf", "choice.hh"), "w") as fh:
            fh.write('struct Tiny : select::NoFields<"tiny"> {};  // registers\n'
                     'struct Lpanel {\n    static constexpr std::string_view name = "lpanel";\n'
                     '    static constexpr std::array<std::string_view, 1> fields{"panel"};\n};\n'
                     "inline constexpr select::OpSpec spec{Op::potrf, select::Lib::solver};\n")
        os.makedirs(os.path.join(root, "out"))
        with open(os.path.join(root, "out", STALE[0]), "w") as fh:
            fh.write("# Old {#design_device_la_api}\n")
        pages = write(os.path.join(root, "out"), root)
        res, ev = pages["results_database.md"], pages["evidence_index.md"]
        sel = pages["op_kernels.md"]
        checks = [
            ("gesv row", "| `p2_gesv_cfloat.csv` | p2 | gesv | cfloat |" in res),
            ("present data", "present (1 rows" in res),
            ("citation", "`docs/perf/x.md`" in res),
            ("lfs pointer", "LFS pointer (42 bytes in LFS)" in res),
            ("machine from name", "| RTX 4090 (sm_89) |" in res),
            ("evidence reverse map", "| `#the-window` | `src/a.cc:1` |" in ev),
            ("results subdirectory", "`routing/sm89_potrf_archive.jsonl`" in res),
            ("selection family", "| `tiny` | — | registers |" in sel),
            ("selection knobs", "| `lpanel` | `panel` |" in sel),
        ]
        checks.append(("device api scan", device_api_page.self_test()[0]))
        dev = pages["device_api.dox"]
        checks.append(("device api page", "@defgroup design_device_la_api " in dev and "\n@ingroup api_device\n" in dev))
        checks.append(("device api on the real headers", not device_api_page.check_page(REPO)))
        checks.append(("stale page removed", not os.path.exists(os.path.join(root, "out", STALE[0]))))
        bad = [name for name, ok in checks if not ok]
        if bad:
            print("gen_db_pages --self-test: FAILED: %s" % ", ".join(bad))
            return 1
    print("gen_db_pages --self-test: ok, %d checks" % len(checks))
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="directory to write the generated pages into")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.out:
        ap.error("--out is required")
    pages = write(args.out, REPO)
    print("gen_db_pages: wrote %s to %s" % (", ".join(sorted(pages)), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
