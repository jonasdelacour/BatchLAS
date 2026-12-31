# SPDX-License-Identifier: MIT
"""NumPy arrays of any memory layout reach the kernels, and their results come back, element for element.

The large shapes take the driver copies on an NVIDIA GPU, the small ones the host loops.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

import batchlas as bl

SHAPES = [(5, 4), (1, 5, 4), (3, 5, 4), (2, 3, 5, 4), (300, 250), (40, 61, 35), (4, 10, 33, 34), (1, 260, 130)]


def _numbered(shape, dtype):
    out = np.arange(1, np.prod(shape) + 1).reshape(shape).astype(dtype)
    return out - 1j * out[..., ::-1] if np.issubdtype(dtype, np.complexfloating) else out


def _layouts(a):
    yield "C", a
    yield "F", np.asfortranarray(a)
    yield "column-major items", a.swapaxes(-1, -2).copy().swapaxes(-1, -2)
    wide = np.full(tuple(2 * s for s in a.shape), 7, dtype=a.dtype)
    every_other = tuple(slice(None, None, 2) for _ in a.shape)
    wide[every_other] = a
    yield "every other", wide[every_other]
    yield "reversed", a[..., ::-1].copy()[..., ::-1]
    yield "first axis reversed", a[::-1].copy()[::-1]
    fields = np.zeros(a.shape, dtype=np.dtype([("other", a.real.dtype), ("value", a.dtype)]))
    fields["value"] = a
    yield "records", fields["value"]


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("shape", SHAPES)
def test_round_trip(shape, dtype):
    a = _numbered(shape, dtype)
    for name, x in _layouts(a):
        before = x.copy()
        got = bl.linalg.tril(x, shape[-1])
        assert got.flags.c_contiguous and got.dtype == dtype
        np.testing.assert_array_equal(got, a, err_msg=name)
        np.testing.assert_array_equal(x, before, err_msg=name)
        if a.ndim <= 3:
            np.testing.assert_array_equal(np.reshape(bl.scale(x, 2), shape), 2 * a, err_msg=name)


@pytest.mark.parametrize("n, batch", [(4, 3), (40, 100)])
def test_repeated_items(n, batch):
    one = _numbered((n, n), np.float64)
    for x in (np.broadcast_to(one, (batch, n, n)), np.broadcast_to(one[:, ::-1], (batch, n, n)),
              np.broadcast_to(one[:, :1], (batch, n, n)), np.broadcast_to(np.float64(3), (batch, n, n))):
        np.testing.assert_array_equal(bl.linalg.tril(x, n), x)


@pytest.mark.parametrize("batch", [3, 9000])
def test_vectors_and_status(batch):
    """Eigenvalues, pivots and per-item status, on both sides of the size limit."""
    scale = np.arange(1, batch + 1, dtype=np.float64)
    a = np.zeros((batch, 3, 3))
    a[:, 0, 2], a[:, 1, 1], a[:, 2, 0] = scale, 2 * scale, 4 * scale
    factors, pivots, info = bl.linalg.lu(a)
    np.testing.assert_array_equal(pivots, np.tile([3, 2, 3], (batch, 1)))
    np.testing.assert_array_equal(np.diagonal(factors, axis1=1, axis2=2), scale[:, None] * [4, 2, 1])
    np.testing.assert_array_equal(info, np.zeros(batch))
    a[1::2] = -np.eye(3)
    a[::2] = np.eye(3)
    np.testing.assert_array_equal(np.asarray(bl.linalg.cholesky(a).info) != 0, np.arange(batch) % 2 == 1)
    np.testing.assert_allclose(bl.linalg.eigvalsh(a * scale[:, None, None]),
                               np.where(np.arange(batch) % 2, -scale, scale)[:, None] * np.ones(3), rtol=1e-12)


def test_results_own_their_memory():
    a = _numbered((50, 40, 40), np.float64)
    results = [bl.linalg.tril(a + i, 40) for i in range(12)]
    for i, result in enumerate(results):
        np.testing.assert_array_equal(result, a + i)


def test_other_threads_run_during_a_copy():
    """A large copy lets other Python threads work and leaves its own result alone."""
    a, seen, stop = _numbered((64, 256, 256), np.float32), [], threading.Event()

    def count():
        while not stop.is_set():
            seen.append(sum(range(100)))

    other = threading.Thread(target=count)
    other.start()
    try:
        np.testing.assert_array_equal(bl.linalg.tril(a, 256), a)
    finally:
        stop.set()
        other.join()
    assert seen


def test_too_many_dimensions():
    with pytest.raises(ValueError, match="dense arrays must have shape"):
        bl.scale(np.zeros((2, 2, 2, 2)), 1.0)
