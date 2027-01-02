# SPDX-License-Identifier: MIT
"""PyTorch, JAX and CuPy arrays in and out of batchlas.linalg.

The first half needs no GPU: a stand-in array hands NumPy memory over through DLPack, and every result
must be bit-identical to the plain NumPy call on the CPU device, which test_linalg.py checks against
NumPy itself. The second half runs where a library and an NVIDIA GPU are present.
"""

from __future__ import annotations

import functools
import os
import types

import numpy as np
import pytest

import batchlas as bl

L = bl.linalg
ALL = [np.float32, np.float64, np.complex64, np.complex128]


class StandIn:
    def __init__(self, array):
        self.array = array
        self.shape, self.ndim = array.shape, array.ndim

    def __getitem__(self, key):
        return StandIn(self.array[key])

    def __dlpack_device__(self):
        return self.array.__dlpack_device__()

    def __dlpack__(self, *, stream):
        assert stream == 1
        return self.array.__dlpack__()

    def __array_namespace__(self):
        return types.SimpleNamespace(from_dlpack=lambda x: StandIn(np.from_dlpack(x)))


@pytest.fixture
def stand_in(monkeypatch):
    try:
        L.triu(np.eye(2), device="cpu")
    except (RuntimeError, bl.BatchLASException) as error:
        pytest.skip(f"this build cannot run on this machine's CPU device: {error}")
    monkeypatch.setattr(L, "_GPU_TYPES", (1,))
    return StandIn


def _rand(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    out = rng.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        out = out + 1j * rng.standard_normal(shape)
    return out.astype(dtype)


def _spd(shape, dtype, seed=0):
    x = _rand(shape, dtype, seed)
    return x @ x.conj().swapaxes(-1, -2) + shape[-1] * np.eye(shape[-1], dtype=dtype)


def _layouts(a):
    """The values of `a` in other memory layouts."""
    yield a
    yield np.asfortranarray(a)
    wide = np.full(tuple(2 * s for s in a.shape), 7, dtype=a.dtype)
    every_other = tuple(slice(None, None, 2) for _ in a.shape)
    wide[every_other] = a
    yield wide[every_other]
    yield a[..., ::-1].copy()[..., ::-1]


def _same(got, want):
    if not isinstance(want, tuple):
        got, want = (got,), (want,)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        if w is None:
            assert g is None
            continue
        assert isinstance(g, StandIn)
        assert g.array.dtype == np.asarray(w).dtype
        np.testing.assert_array_equal(g.array, w)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("batch", [(), (3,), (2, 3)])
def test_layouts(stand_in, dtype, batch):
    a, b = _rand(batch + (5, 4), dtype), _rand(batch + (4, 7), dtype, 1)
    for x in _layouts(a):
        for y in _layouts(b):
            got = L.matmul(stand_in(x), stand_in(y))
            _same(got, L.matmul(a, b, device="cpu"))
            np.testing.assert_allclose(got.array, a @ b, rtol=0, atol=1e-4)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("batch", [(), (3,), (2, 3)])
def test_functions(stand_in, dtype, batch):
    spd, general, tall = _spd(batch + (6, 6), dtype), _rand(batch + (6, 6), dtype), _rand(batch + (7, 4), dtype)
    rhs = _rand(batch + (6, 2), dtype, 2)
    calls = [
        (L.cholesky, (spd,), {}), (L.cholesky, (spd,), {"lower": False}),
        (L.eigh, (spd,), {}), (L.eigh, (spd, _spd(batch + (6, 6), dtype, 3)), {}),
        (L.eigvalsh, (spd,), {}), (L.eigvalsh, (spd, _spd(batch + (6, 6), dtype, 3)), {}),
        (L.solve, (general, rhs), {}), (L.solve, (general, rhs[..., 0]), {}), (L.solve_spd, (spd, rhs), {}),
        (L.solve_banded, ((1, 1), general[..., :3, :], rhs), {}), (L.solve_banded, ((2, 1), general[..., :4, :], rhs[..., 0]), {}),
        (L.solve_triangular, (spd, rhs), {}), (L.inv, (general,), {}), (L.lu, (general,), {}), (L.qr, (tall,), {}), (L.slogdet, (general,), {}),
        (L.eigvals, (general,), {}),
        (L.lstsq, (tall, _rand(batch + (7, 2), dtype, 5)), {}), (L.lstsq, (tall, _rand(batch + (7,), dtype, 5)), {}),
        (L.svd, (tall,), {}), (L.svd, (tall,), {"full_matrices": False}), (L.svd, (tall,), {"compute_uv": False}),
        (L.svd, (spd,), {"compute_uv": False, "hermitian_uplo": "lower"}),
        (L.matvec, (tall, _rand(batch + (4,), dtype, 4)), {}),
        (L.triu, (tall, 1), {}), (L.tril, (tall, -1), {}), (L.norm, (tall,), {}), (L.gram, (tall,), {}),
    ]
    if not np.issubdtype(dtype, np.complexfloating):
        calls += [(L.transpose, (tall,), {}), (L.cond, (spd,), {})]
    for function, args, options in calls:
        given = [stand_in(x) if isinstance(x, np.ndarray) else x for x in args]
        _same(function(*given, **options), function(*args, **options, device="cpu"))


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_subset(stand_in, dtype):
    a = _spd((3, 8, 8), dtype)
    values = np.linalg.eigvalsh(a)
    for options in ({"subset_by_index": (1, 3)}, {"subset_by_value": (0.0, float(values[0, 4]) + 1e-3)}):
        _same(L.eigh(stand_in(a), **options), L.eigh(a, **options, device="cpu"))
        _same(L.eigvalsh(stand_in(a), **options), L.eigvalsh(a, **options, device="cpu"))


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("batch", [(), (3,), (2, 3)])
def test_solves_with_factors(stand_in, dtype, batch):
    general, spd = _rand(batch + (6, 6), dtype), _spd(batch + (6, 6), dtype)
    f, c = L.lu(general, device="cpu"), L.cholesky(spd, device="cpu")
    given = L.LUResult(*map(stand_in, f))
    for rhs in (_rand(batch + (6, 2), dtype, 2), _rand(batch + (6,), dtype, 2), _rand((6,), dtype, 2)):
        for trans in "ntc":
            _same(L.lu_solve(given, stand_in(rhs), trans=trans), L.lu_solve(f, rhs, trans=trans, device="cpu"))
        _same(L.cho_solve(L.CholeskyResult(*map(stand_in, c)), stand_in(rhs)), L.cho_solve(c, rhs, device="cpu"))
    want = L.lu_solve(f, rhs, device="cpu")
    for pivots in _layouts(f.pivots):
        for dtype_of_pivots in (np.int32, np.int64):
            pair = stand_in(f.lu), stand_in(pivots.astype(dtype_of_pivots, copy=False))
            _same(L.lu_solve(pair, stand_in(rhs)), want)


def test_solves_with_factors_refuse_bad_pivots(stand_in):
    f = L.lu(_rand((3, 4, 4), np.float64), device="cpu")
    b = stand_in(np.ones((3, 4)))
    for bad in (0, 5):
        pivots = f.pivots.copy()
        pivots[2, 1] = bad
        with pytest.raises(ValueError, match="pivots must be 1-based"):
            L.lu_solve((stand_in(f.lu), stand_in(pivots)), b)
    with pytest.raises(ValueError, match="pivots have shape"):
        L.lu_solve((stand_in(f.lu), stand_in(f.pivots[:2])), b)
    with pytest.raises(TypeError, match="int32 or int64"):
        L.lu_solve((stand_in(f.lu), stand_in(f.pivots.astype(np.float64))), b)
    with pytest.raises(ValueError, match="one operand is on a GPU"):
        L.lu_solve((stand_in(f.lu), f.pivots), b)


def test_one_against_a_batch(stand_in):
    one, many = _spd((4, 4), np.float64), _rand((2, 3, 4, 4), np.float64)
    vector = _rand((4,), np.float64)
    for a, b in ((one, many), (many, one)):
        _same(L.matmul(stand_in(a), stand_in(b)), L.matmul(a, b, device="cpu"))
        _same(L.solve(stand_in(a), stand_in(b)), L.solve(a, b, device="cpu"))
    _same(L.solve(stand_in(many), stand_in(vector)), L.solve(many, vector, device="cpu"))
    _same(L.matvec(stand_in(many), stand_in(vector)), L.matvec(many, vector, device="cpu"))
    _same(L.matvec(stand_in(one), stand_in(many[..., 0])), L.matvec(one, many[..., 0], device="cpu"))


def test_result_outlives_its_source_and_input_is_unchanged(stand_in):
    a = _rand((3, 5, 5), np.float64)
    before = a.copy()
    result = L.inv(stand_in(a)).inverse.array
    want = result.copy()
    for seed in range(20):  # reuses the memory if the result does not own it
        L.inv(stand_in(_rand((3, 5, 5), np.float64, seed + 1)))
    np.testing.assert_array_equal(result, want)
    np.testing.assert_array_equal(a, before)


def test_refused(stand_in):
    a = _rand((3, 4, 4), np.float32)
    with pytest.raises(ValueError, match="device"):
        L.inv(stand_in(a), device="gpu")
    with pytest.raises(ValueError, match="one operand is on a GPU"):
        L.matmul(stand_in(a), a)
    with pytest.raises(ValueError, match="dtypes must match"):
        L.matmul(stand_in(a), stand_in(a.astype(np.float64)))
    with pytest.raises(TypeError, match="dtype"):
        L.inv(stand_in(a.astype(np.int32)))
    with pytest.raises(ValueError, match="batch shapes differ"):
        L.matmul(stand_in(a), stand_in(a[:2]))
    with pytest.raises(ValueError, match="empty batch"):
        L.inv(stand_in(a[:0]))
    with pytest.raises(ValueError, match="2 dimensions"):
        L.inv(stand_in(a[0, 0]))
    with pytest.raises(ValueError, match="x has shape"):
        L.matvec(stand_in(a), stand_in(a[:2, 0]))


def _torch(index):
    torch = pytest.importorskip("torch")
    if torch.cuda.device_count() <= index:
        pytest.skip("PyTorch sees too few GPUs")
    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    return (lambda a: torch.from_numpy(a.copy()).to(device), lambda t: t.cpu().numpy(),
            lambda t: isinstance(t, torch.Tensor) and t.device == device)


def _jax(index):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    try:
        device = jax.devices("cuda")[index]
    except (RuntimeError, IndexError):
        pytest.skip("JAX sees too few GPUs")
    return (lambda a: jax.device_put(a, device), np.asarray,
            lambda t: isinstance(t, jax.Array) and t.devices() == {device})


def _cupy(index):
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() <= index:
            pytest.skip("CuPy sees too few GPUs")
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("CuPy sees no GPU")
    cupy.cuda.Device(index).use()
    return cupy.asarray, cupy.asnumpy, lambda t: isinstance(t, cupy.ndarray) and t.device.id == index


@pytest.fixture(params=[(_torch, 0), (_torch, 1), (_jax, 0), (_jax, 1), (_cupy, 0), (_cupy, 1)],
                ids=["torch-0", "torch-1", "jax-0", "jax-1", "cupy-0", "cupy-1"])
def library(request):
    make, index = request.param
    try:
        if not bl.compiled_features()["has_cuda_backend"]:
            pytest.skip("this build has no CUDA backend")
        return make(index)
    except pytest.skip.Exception as reason:
        if index == 0 and os.environ.get("BATCHLAS_GATE_PYTHON"):  # the CUDA job has a GPU and all three
            pytest.fail(str(reason))
        raise


@pytest.mark.parametrize("dtype", ALL)
def test_library(library, dtype):
    put, get, is_there = library
    a, general, b = _spd((2, 64, 16, 16), dtype), _rand((2, 64, 16, 16), dtype), _rand((2, 64, 16, 3), dtype, 1)
    tol = 1e-3 if np.dtype(dtype) in (np.float32, np.complex64) else 1e-10

    values, vectors, info = L.eigh(put(a))
    assert is_there(values) and is_there(vectors) and is_there(info)
    values, vectors, info = get(values), get(vectors), get(info)
    assert values.dtype == np.real(a).dtype and vectors.dtype == dtype and info.shape == (2, 64)
    assert not info.any()
    np.testing.assert_allclose(values, np.linalg.eigvalsh(a), rtol=0, atol=100 * tol)
    np.testing.assert_allclose(a @ vectors, vectors * values[..., None, :], rtol=0, atol=100 * tol)

    x = get(L.solve(put(general), put(b)).x)
    np.testing.assert_allclose(general @ x, b, rtol=0, atol=100 * tol)
    np.testing.assert_allclose(get(L.matmul(put(general), put(b[0, 0]))), general @ b[0, 0], rtol=0, atol=tol)
    f, c = L.lu(put(general)), L.cholesky(put(a))
    for rhs in (b, b[..., 0], b[0, 0, :, 0]):  # matrices, vectors, and one vector for all
        x, y = L.lu_solve(f, put(rhs)), L.cho_solve(c, put(rhs))
        assert is_there(x) and is_there(y)
        column = rhs if rhs is b else rhs[..., None]
        x, y = (get(z) if rhs is b else get(z)[..., None] for z in (x, y))
        np.testing.assert_allclose(general @ x, np.broadcast_to(column, x.shape), rtol=0, atol=100 * tol)
        np.testing.assert_allclose(a @ y, np.broadcast_to(column, y.shape), rtol=0, atol=100 * tol)
    part = L.lu_solve((f.lu[1, ::2], f.pivots[1, ::2]), put(b[1, ::2].copy()))  # pivots with gaps in memory
    np.testing.assert_allclose(general[1, ::2] @ get(part), b[1, ::2], rtol=0, atol=100 * tol)
    q, r = L.qr(put(general))
    assert is_there(q) and is_there(r)
    np.testing.assert_allclose(get(q) @ get(r), general, rtol=0, atol=tol)
    fit = L.lstsq(put(general[..., :3]), put(b))
    assert is_there(fit.x) and is_there(fit.residuals) and not get(fit.info).any()
    np.testing.assert_allclose(get(fit.x), np.linalg.pinv(general[..., :3]) @ b, rtol=0, atol=100 * tol)
    sign, logabsdet = L.slogdet(put(general))
    assert is_there(sign) and is_there(logabsdet) and sign.shape == (2, 64)
    want = np.linalg.slogdet(general)
    np.testing.assert_allclose(get(sign), want.sign, rtol=0, atol=100 * tol)
    np.testing.assert_allclose(get(logabsdet), want.logabsdet, rtol=0, atol=100 * tol)
    values = L.eigvals(put(general))
    assert is_there(values) and values.shape == general.shape[:-1]
    trace = np.trace(general, axis1=-2, axis2=-1)
    np.testing.assert_allclose(get(values).sum(-1), trace, rtol=0, atol=100 * tol)
    single = L.norm(put(a[0, 0]))
    assert is_there(single) and single.shape == ()
    np.testing.assert_allclose(get(single), np.linalg.norm(a[0, 0]), rtol=tol)


@functools.lru_cache
def _orthogonal():
    """A matrix whose powers keep their size, so a stale or lost result is far off; and its 256th power."""
    q = np.linalg.qr(_rand((1500, 1500), np.float64))[0]
    return q, np.linalg.matrix_power(q, 256)


def test_library_orders_kernels(library):
    """Results are right when the input is still being computed and is used right after the call."""
    put, get, _ = library
    q, want = _orthogonal()
    a = np.stack([q, q.T, -q, -q.T]).astype(np.float32)
    start = put(a)

    def busy():  # keeps the library's stream at work for longer than our call needs to start
        x = start
        for _ in range(100):
            x = x @ start
        return x

    kept, x = [busy()], start
    for _ in range(6):  # queued on the library's stream, not awaited
        x = x @ x
    y = L.matmul(x, x)
    kept.append(busy())
    z = y @ y  # queued, and then y's memory is given back
    del y
    for seed in range(3):
        L.matmul(put(_rand(a.shape, np.float32, seed)), start)
    np.testing.assert_allclose(get(z), np.stack([want, want.T, want, want.T]), rtol=0, atol=1e-3)
