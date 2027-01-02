# SPDX-License-Identifier: MIT
"""device="gpus" and calls from several threads. The CPU device stands in for the cards where there are not two."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import batchlas as bl
from batchlas import _batchlas as ext
from batchlas import linalg as la

N = 5
GPUS = ext._equal_gpus()
CPU = any(d["type"] == "cpu" for d in bl.available_devices())


@pytest.fixture(params=["cpu", "gpu"])
def parts(request, monkeypatch):
    """The devices a "gpus" call uses."""
    if request.param == "gpu":
        if len(GPUS) < 2:
            pytest.skip("needs two equal GPUs")
        return GPUS
    if not CPU:
        pytest.skip("needs a CPU device")
    monkeypatch.setattr(ext, "_equal_gpus", lambda: ["cpu", "cpu", "cpu"])
    return ["cpu"] * 3


def matrices(batch, cols=N, seed=0, rows=N):
    return np.random.default_rng(seed).standard_normal((*batch, rows, cols)).astype(np.float32)


def spd(batch, seed=0):
    a = matrices(batch, seed=seed)
    return a @ a.swapaxes(-1, -2) + N * np.eye(N, dtype=np.float32)


CALLS = {
    "matmul": lambda d: la.matmul(matrices((7,)), matrices((7,), 2, 1), device=d),
    "matmul, one b for all": lambda d: la.matmul(matrices((2, 4)), matrices((), 3, 1), device=d),
    "matmul, one a for all": lambda d: la.matmul(matrices(()), matrices((2, 4), 3, 1), device=d),
    "matvec": lambda d: la.matvec(matrices((7,)), matrices((7,))[:, 0], device=d),
    "matvec, one x for all": lambda d: la.matvec(matrices((7,)), np.arange(N, dtype=np.float32), device=d),
    "gram": lambda d: la.gram(matrices((7,), 3), device=d),
    "solve": lambda d: la.solve(spd((7,)), matrices((7,), 2), device=d),
    "solve, vectors": lambda d: la.solve(spd((2, 4)), matrices((2, 4))[..., 0], device=d),
    "solve, one vector for all": lambda d: la.solve(spd((7,)), np.arange(N, dtype=np.float32), device=d),
    "solve_spd": lambda d: la.solve_spd(spd((7,)), matrices((7,), 2), device=d),
    "solve_banded": lambda d: la.solve_banded((1, 1), spd((2, 4))[..., 1:4, :], matrices((2, 4))[..., 0], device=d),
    "solve_banded, one ab for all": lambda d: la.solve_banded((2, 1), spd(())[1:], matrices((7,), 2), device=d),
    "solve_triangular": lambda d: la.solve_triangular(spd((7,)), matrices((7,), 2), alpha=2, device=d),
    "cholesky": lambda d: la.cholesky(spd((7,)), device=d),
    "eigvalsh": lambda d: la.eigvalsh(spd((7,)), device=d),
    "eigvalsh, generalized": lambda d: la.eigvalsh(spd((7,)), spd((), 1), device=d),
    "eigvalsh, subset": lambda d: la.eigvalsh(spd((7,)), subset_by_index=(1, 2), device=d),
    "inv": lambda d: la.inv(spd((2, 2, 2)), device=d),
    "singular values": lambda d: la.svd(matrices((7,)), compute_uv=False, device=d),
    "lstsq": lambda d: la.lstsq(matrices((7,), 3), matrices((7,), 2, 1), device=d),
    "lstsq, vectors": lambda d: la.lstsq(matrices((2, 4), 3), matrices((2, 4), 1, 1)[..., 0], device=d),
    "lu": lambda d: la.lu(matrices((7,)), device=d),
    "lu_solve": lambda d: la.lu_solve(la.lu(spd((2, 4))), matrices((2, 4), 3), trans="t", device=d),
    "lu_solve, vectors": lambda d: la.lu_solve(la.lu(spd((7,))), matrices((7,))[..., 0], device=d),
    "lu_solve, one a for all": lambda d: la.lu_solve(la.lu(spd(())), matrices((7,), 2), device=d),
    "cho_solve": lambda d: la.cho_solve(la.cholesky(spd((7,))), matrices((7,), 2), device=d),
    "cho_solve, one vector for all": lambda d: la.cho_solve(la.cholesky(spd((7,))), np.arange(N, dtype=np.float32),
                                                            device=d),
    "qr": lambda d: la.qr(matrices((7,), 3), device=d),
    "eigvals": lambda d: la.eigvals(matrices((7,)), device=d),
    "slogdet": lambda d: la.slogdet(matrices((7,)), device=d),
    "tril": lambda d: la.tril(matrices((7,)), -1, device=d),
    "norm": lambda d: la.norm(matrices((2, 4)), 1, device=d),
    "one matrix": lambda d: la.norm(matrices(()), device=d),
    "smaller batch than cards": lambda d: la.transpose(matrices((1,)), device=d),
}


def assert_same(got, want):
    if not isinstance(want, tuple):
        got, want = (got,), (want,)
    assert type(got) is type(want)
    for g, w in zip(got, want, strict=True):
        if w is None:
            assert g is None
            continue
        assert np.shape(g) == np.shape(w) and np.asarray(g).dtype == np.asarray(w).dtype
        np.testing.assert_allclose(g, w, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("name", CALLS)
def test_same_result_as_one_device(parts, name, monkeypatch):
    if name in ("one matrix", "smaller batch than cards") and parts[0] == "cpu":
        monkeypatch.setattr(ext, "_equal_gpus", lambda: ["cpu"])
        if not GPUS:
            pytest.skip("runs on the first GPU")
    assert_same(CALLS[name]("gpus"), CALLS[name](parts[0]))


def test_every_device_gets_an_equal_part(parts, monkeypatch):
    seen = []
    solve = ext._linalg_inv

    def record(handle, backend, device):
        seen.append((device, handle.shape[0] if len(handle.shape) == 3 else 1))
        return solve(handle, backend, device)

    monkeypatch.setattr(ext, "_linalg_inv", record)
    a = spd((7,))
    inverse = la.inv(a, device="gpus").inverse
    np.testing.assert_allclose(inverse @ a, np.broadcast_to(np.eye(N), a.shape), atol=1e-3)
    assert sorted(device for device, _ in seen) == sorted(parts)
    sizes = [size for _, size in seen]
    assert sum(sizes) == 7 and max(sizes) - min(sizes) <= 1


def test_info_stays_with_its_matrix(parts):
    a = spd((7,))
    a[5] = -np.eye(N)
    info = la.cholesky(a, device="gpus").info
    assert info[5] == 1 and np.count_nonzero(info) == 1


def test_an_error_in_a_part_reaches_the_caller(parts):
    with pytest.raises((ValueError, bl.BatchLASException)):
        la.cholesky(np.ones((7, 3, 4), np.float32), device="gpus")
    assert np.all(la.cholesky(spd((7,)), device="gpus").info == 0)


VENDOR_CALLS = {
    "gemm": lambda a, d: la.matmul(a, a, device=d),
    "getrs": lambda a, d: la.solve(a, a[..., :2], device=d).x,
    "getrf": lambda a, d: la.lu(a, device=d).lu,
    "getri": lambda a, d: la.inv(a, device=d).inverse,
    "potrf": lambda a, d: la.cholesky(a, device=d).factor,
    "trsm": lambda a, d: la.solve_triangular(a, a, device=d),
    "syev": lambda a, d: la.eigh(a, device=d).eigenvalues,
    "gesvd": lambda a, d: la.svd(a, compute_uv=False, device=d).S,
}


@pytest.mark.skipif(len(GPUS) < 2, reason="needs two equal GPUs")
@pytest.mark.parametrize("op", VENDOR_CALLS)
def test_vendor_route_on_one_gpu_after_the_other(op):
    """A cuBLAS handle belongs to one GPU, so a process-wide one breaks on the second."""
    a = matrices((256,), 128, rows=128)  # below n = 128 the old handles went unnoticed
    a = a @ a.swapaxes(1, 2) / 128 + np.eye(128, dtype=np.float32)
    with bl.route(op, "vendor"):
        first, second, both = (VENDOR_CALLS[op](a, device) for device in ("gpu:0", "gpu:1", "gpus"))
    np.testing.assert_allclose(second, first, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(both, first, rtol=1e-3, atol=1e-3)


def test_threads_give_the_results_of_one_thread():
    device = "gpu" if GPUS else "cpu"
    batches = [spd((40,), seed) for seed in range(8)]
    want = [la.eigh(a, device=device).eigenvalues for a in batches]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda a: la.eigh(a, device=device).eigenvalues, batches * 4))
    for index, values in enumerate(got):
        np.testing.assert_allclose(values, want[index % 8], rtol=1e-4, atol=1e-3)
