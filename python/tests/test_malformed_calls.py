# SPDX-License-Identifier: MIT
"""Calls whose arguments do not fit together raise instead of corrupting memory."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import batchlas as bl

BATCH, M, N = 3, 8, 5


@pytest.fixture
def lu():
    a = np.random.default_rng(0).standard_normal((BATCH, N, N)) + N * np.eye(N)
    return bl.getrf(a)


@pytest.fixture
def qr():
    return bl.geqrf(np.random.default_rng(1).standard_normal((BATCH, M, N)))


@pytest.mark.parametrize("bad", [0, -1, N + 1, 10**7, -(10**7)])
def test_pivots_out_of_range_raise(lu, bad):
    factors, pivots = lu
    pivots = pivots.copy()
    pivots[1, 2] = bad
    with pytest.raises(ValueError, match="pivots must be 1-based"):
        bl.getrs(factors, np.ones((BATCH, N, 2)), pivots)
    with pytest.raises(ValueError, match="pivots must be 1-based"):
        bl.getri(factors, pivots)


def test_pivots_at_both_ends_of_the_range_are_accepted():
    # The last pivot is always n; a leading 1 is "no swap".
    factors, pivots = bl.getrf(np.stack([np.eye(N)] * 2))
    assert pivots.min() == 1 and pivots.max() == N
    np.testing.assert_allclose(bl.getri(factors, pivots), np.stack([np.eye(N)] * 2))


@pytest.mark.parametrize("shape", [(BATCH, N - 1), (BATCH, N + 1), (1, N), (N, BATCH)])
def test_tau_of_another_shape_raises(qr, shape):
    with pytest.raises(ValueError, match="tau shape"):
        bl.orgqr(qr[0], np.zeros(shape))
    with pytest.raises(ValueError, match="tau shape"):
        bl.ormqr(qr[0], np.ones((BATCH, M, 2)), np.zeros(shape))


@pytest.mark.parametrize("side,shape", [("left", (BATCH, N, M)), ("right", (BATCH, M, N)), ("left", (BATCH, 1, 1))])
def test_ormqr_c_of_another_order_raises(qr, side, shape):
    with pytest.raises(bl.InvalidArgumentError, match="ormqr: C must have"):
        bl.ormqr(qr[0], np.ones(shape), qr[1], side=side)


@pytest.mark.parametrize("side", ["left", "right"])
def test_ormqr_still_applies_q(qr, side):
    rng = np.random.default_rng(2)
    c = rng.standard_normal((BATCH, M, 2) if side == "left" else (BATCH, 2, M))
    q = bl.ormqr(qr[0], np.stack([np.eye(M)] * BATCH), qr[1])
    want = q @ c if side == "left" else c @ q
    np.testing.assert_allclose(bl.ormqr(qr[0], c, qr[1], side=side), want, atol=1e-12)


def test_orgqr_of_a_wide_matrix_raises():
    factors, tau = bl.geqrf(np.random.default_rng(3).standard_normal((BATCH, N, M)))
    with pytest.raises(bl.InvalidArgumentError, match="orgqr: A must have"):
        bl.orgqr(factors, tau)


@pytest.mark.parametrize("shape", [(2, 4, 6), (2, 6, 4)])
def test_inv_of_a_non_square_matrix_raises(shape):
    with pytest.raises(bl.InvalidArgumentError, match="inv: A must be square"):
        bl.inv(np.ones(shape))


def corrupt(matrix, field, index, value):
    getattr(matrix, field)[index] = value
    return matrix


@pytest.mark.parametrize(
    "field,index,value",
    [
        ("indices", 3, 6),
        ("indices", 3, -1),
        ("indices", 3, 5_000_000),
        ("indptr", 0, 1),
        ("indptr", 2, 4_000_000),
        ("indptr", 3, 1),
        ("indptr", 6, 7),
    ],
)
def test_corrupt_csr_raises(field, index, value):
    sp = pytest.importorskip("scipy.sparse")
    good = sp.csr_matrix(np.diag(np.arange(1.0, 7.0)))
    np.testing.assert_allclose(bl.spmm(good, np.eye(6)), good.toarray())
    with pytest.raises(ValueError, match="sparse matrix"):
        bl.spmm(corrupt(good, field, index, value), np.eye(6))


@pytest.mark.parametrize("op", ["syev_blocked", "syev_two_stage", "gesvd_blocked"])
def test_a_device_that_cannot_run_a_solver_is_refused_in_its_name(op):
    try:
        getattr(bl, op)(np.eye(40)[None])
    except bl.UnsupportedError as refused:
        assert str(refused).startswith(f"{op}: the device has no 32-wide sub-groups")


# A device without 32-wide sub-groups refuses these. They used to get half-way first, and freeing the
# call's buffers under the running kernels showed as a crash at some later point, so the oracle is the
# exit code of a process that repeats the call.
@pytest.mark.parametrize("op", ["syev_two_stage", "gesvd_blocked"])
def test_a_failing_call_does_not_free_buffers_in_use(op):
    code = f"""
import numpy as np, batchlas as bl
a = np.stack([np.eye(70) * 70 + 1] * 8)
for _ in range(40):
    try:
        bl.{op}(a)
    except bl.UnsupportedError:
        pass
"""
    env = dict(os.environ, PYTHONPATH=str(Path(bl.__file__).resolve().parents[1]))
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
