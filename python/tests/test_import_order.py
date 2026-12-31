# SPDX-License-Identifier: MIT
"""`import batchlas` works as the first import of a program, before NumPy has done anything."""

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


def _run(first: str, second: str) -> None:
    code = _BATCHLAS_FIRST.replace("{first}", first).replace("{second}", second)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, f"exit {done.returncode}\n{done.stderr[-2000:]}"


def test_numpy_works_after_batchlas_was_imported_first():
    _run("np", "batchlas")


def test_batchlas_works_before_numpy_did_any_linear_algebra():
    _run("batchlas", "np")
