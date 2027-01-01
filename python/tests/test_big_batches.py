# SPDX-License-Identifier: MIT
"""A NumPy batch that does not fit in the GPU's memory is cut. A made-up amount of free memory stands in for a full GPU."""

import numpy as np
import pytest
from test_all_gpus import CALLS, CPU, GPUS, N, assert_same, matrices, spd

from batchlas import _batchlas as ext
from batchlas import linalg as la

pytestmark = pytest.mark.skipif(not (CPU or GPUS), reason="needs a device")
DEVICE = "gpu" if GPUS else "cpu"
ITEM = 4 * N * N * la._ROOM  # what a call on one float32 matrix is taken to need


@pytest.fixture
def free(monkeypatch):
    """Sets the free memory and lists how often it was asked for, with or without giving memory back."""
    asked = []

    def set_free(size):
        monkeypatch.setattr(la, "_ALWAYS_FITS", 0)
        monkeypatch.setattr(ext, "_free_gpu_memory", lambda backend, device, release: asked.append(release) or size)
        return asked

    return set_free


@pytest.fixture
def parts(monkeypatch):
    """The batch size of every inverse the extension computes."""
    seen = []
    inverse = ext._linalg_inv

    def record(handle, *queue):
        seen.append(handle.shape[0] if len(handle.shape) == 3 else 1)
        return inverse(handle, *queue)

    monkeypatch.setattr(ext, "_linalg_inv", record)
    return seen


@pytest.mark.parametrize("name", CALLS)
def test_same_result_as_uncut(name, free):
    want = CALLS[name](DEVICE)
    asked = free(3 * ITEM)
    assert_same(CALLS[name](DEVICE), want)
    assert (True in asked) == (name not in ("one matrix", "smaller batch than cards"))


def test_parts_fill_the_free_memory(free, parts):
    a = spd((7,))
    free(3 * ITEM + 1)
    inverse = la.inv(a, device=DEVICE).inverse
    assert parts == [3, 3, 1]
    np.testing.assert_allclose(inverse @ a, np.broadcast_to(np.eye(N), a.shape), atol=1e-3)


def test_a_batch_that_fits_stays_whole(free, parts):
    asked = free(7 * ITEM)
    la.inv(spd((7,)), device=DEVICE)
    assert parts == [7] and asked == [False]


def test_one_matrix_is_the_smallest_part(free, parts):
    free(0)
    la.inv(spd((2, 2)), device=DEVICE)
    assert parts == [1] * 4


def test_unknown_memory_means_no_cut(free, parts):
    free(None)
    la.inv(spd((7,)), device=DEVICE)
    assert parts == [7]


def test_integers_count_as_float64(free, parts):
    free(2 * 2 * ITEM)
    la.inv(np.broadcast_to(np.eye(N, dtype=np.int8), (5, N, N)), device=DEVICE)
    assert parts == [2, 2, 1]


def test_small_calls_do_not_ask(monkeypatch):
    monkeypatch.setattr(ext, "_free_gpu_memory", lambda *args: pytest.fail("asked for the free memory"))
    la.inv(spd((7,)), device=DEVICE)


def test_every_gpu_cuts_its_own_part(monkeypatch, free, parts):
    monkeypatch.setattr(ext, "_equal_gpus", lambda: [DEVICE] * 2)
    a = spd((7,))
    free(2 * ITEM)
    inverse = la.inv(a, device="gpus").inverse
    assert sorted(parts) == [1, 2, 2, 2]
    np.testing.assert_allclose(inverse @ a, np.broadcast_to(np.eye(N), a.shape), atol=1e-3)


def test_info_stays_with_its_matrix(free):
    a = spd((7,))
    a[5] = -np.eye(N)
    free(2 * ITEM)
    assert np.flatnonzero(la.cholesky(a, device=DEVICE).info).tolist() == [5]


@pytest.mark.parametrize("call, elements", [
    (lambda a, b: la.matmul(a, b, device=DEVICE), 8 + 8 + 64),
    (lambda a, b: la.matmul(b, a, trans_a="t", trans_b="t", device=DEVICE), 8 + 8 + 64),
    (lambda a, b: la.gram(a, trans="n", device=DEVICE), 8 + 64),
    (lambda a, b: la.gram(a, device=DEVICE), 8 + 1),
    (lambda a, b: la.svd(a, device=DEVICE), 8 + 64 + 1),
    (lambda a, b: la.svd(a, full_matrices=False, device=DEVICE), 8),
    (lambda a, b: la.svd(a, full_matrices=False, jobvh="all", device=DEVICE), 8 + 1),
])
def test_large_results_count(monkeypatch, call, elements):
    asked = []
    fits = la._items_that_fit
    monkeypatch.setattr(la, "_ALWAYS_FITS", 0)
    monkeypatch.setattr(la, "_items_that_fit", lambda size, count, **queue: asked.append(size) or fits(size, count, **queue))
    call(matrices((3,), 1, rows=8), matrices((3,), 8, rows=1))
    assert asked == [4 * elements]


@pytest.mark.skipif(not GPUS, reason="needs an NVIDIA GPU")
def test_free_memory_of_the_gpu():
    kept = ext._free_gpu_memory("auto", "gpu", False)
    free = ext._free_gpu_memory("auto", "gpu", True)
    assert 0 < free < 2**50 and kept > 0
