# SPDX-License-Identifier: MIT
"""The first thing a program does with BatchLAS works: importing it before NumPy, and calling it from several threads."""

from __future__ import annotations

import subprocess
import sys

_BATCHLAS_FIRST = """
import sys
import batchlas

# Holds on every machine; the calls below only crash where two BLAS installations share file names.
modules = list(sys.modules)
assert modules.index("numpy.linalg._umath_linalg") < modules.index("batchlas._batchlas")

import numpy as np
a = np.random.default_rng(0).standard_normal((3, 32, 32))
a = a + a.transpose(0, 2, 1)

def check(w, v):
    np.testing.assert_allclose(a @ v, v * w[:, None, :], atol=1e-10)

check(*{first}.linalg.eigh(a)[:2])
check(*{second}.linalg.eigh(a)[:2])
"""


def _run_code(code: str, timeout: int = 300) -> None:
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
    assert done.returncode == 0, f"exit {done.returncode}\n{done.stderr[-2000:]}"


def _run(first: str, second: str) -> None:
    _run_code(_BATCHLAS_FIRST.replace("{first}", first).replace("{second}", second))


def test_numpy_works_after_batchlas_was_imported_first():
    _run("np", "batchlas")


def test_batchlas_works_before_numpy_did_any_linear_algebra():
    _run("batchlas", "np")


def test_first_calls_from_several_threads_do_not_hang():
    # pybind11 2.11 loaded NumPy's interface in the first call, and two threads doing so waited for each other.
    _run_code("""
import threading
import numpy as np
import batchlas

a, together, results = np.eye(3)[None], threading.Barrier(3), []

def first_call():
    together.wait()
    results.append(batchlas.linalg.matmul(a, a))

threads = [threading.Thread(target=first_call, daemon=True) for _ in range(3)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
assert len(results) == 3 and all((r == a).all() for r in results)
""", timeout=60)
