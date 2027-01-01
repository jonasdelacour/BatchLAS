# SPDX-License-Identifier: MIT
"""Lists of matrices of different sizes in batchlas.linalg, checked against NumPy item by item.

The sizes straddle the limit at which a list is cut into several calls, are out of order and repeat.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import batchlas as bl
from batchlas import _batchlas as ext
from batchlas import _sizes
from test_linalg import ALL, REAL, _backward_stable, _banded, _close, _h, _op, _poison, _rand, _tol

L = bl.linalg
SIZES = [3, 9, 4, 1, 9, 5, 2, 6]
SHAPES = [(3, 5), (9, 4), (4, 4), (1, 3), (6, 8), (9, 4), (2, 1), (7, 2), (8, 3)]


@pytest.fixture(autouse=True)
def more_padding(monkeypatch):
    """A wider limit than the default, so that these small sizes share calls and get padded a lot."""
    monkeypatch.setattr(_sizes, "_SPREAD", 2)


def _hermitian(rng, n, dtype, scale=1.0):
    a = _rand(rng, (n, n), dtype)
    return ((a + _h(a)) * scale / 2).astype(dtype)


def _positive(rng, n, dtype):
    a = _rand(rng, (n, n), dtype)
    return (a @ _h(a) + n * np.eye(n)).astype(dtype)


def _shapes(arrays):
    assert isinstance(arrays, list)
    return [array.shape for array in arrays]


def _orthonormal(q, dtype):
    _close(_h(q) @ q, np.eye(q.shape[1]), dtype, 10)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("trans_a, trans_b", [("n", "n"), ("c", "n"), ("n", "t")])
def test_products(dtype, trans_a, trans_b):
    rng = np.random.default_rng(1)
    a = [_rand(rng, shape if trans_a == "n" else shape[::-1], dtype) for shape in SHAPES]
    b = [_rand(rng, (n, 2 + i) if trans_b == "n" else (2 + i, n), dtype) for i, (_, n) in enumerate(SHAPES)]
    for x, y, got in zip(a, b, L.matmul(a, b, trans_a=trans_a, trans_b=trans_b, alpha=2), strict=True):
        _close(got, 2 * _op(x, trans_a) @ _op(y, trans_b), dtype, 10)
    v = [_rand(rng, (n,), dtype) for _, n in SHAPES]
    for x, y, got in zip(a, v, L.matvec(a, v, trans=trans_a), strict=True):
        _close(got, _op(x, trans_a) @ y, dtype, 10)


def test_which_sizes_share_a_call(monkeypatch):
    monkeypatch.undo()
    calls = []

    @_sizes.takes_sizes(_sizes.Identity(status=False))
    def record(a):
        calls.append(a.shape)
        return a

    for n, got in zip((8, 40, 32, 10, 31), record([np.eye(n) for n in (8, 40, 32, 10, 31)]), strict=True):
        np.testing.assert_array_equal(got, np.eye(n))
    assert sorted(calls) == [(1, 31, 31), (2, 10, 10), (2, 40, 40)]


def test_one_matrix_for_every_item():
    rng = np.random.default_rng(2)
    a, b = _rand(rng, (3, 4), np.float64), [_rand(rng, (4, k), np.float64) for k in (1, 7, 2)]
    for x, got in zip(b, L.matmul(a, b), strict=True):
        _close(got, a @ x, np.float64)
    spd = _positive(rng, 4, np.float64)
    r = L.solve(spd, b)
    for x, got in zip(b, r.x, strict=True):
        _close(spd @ got, x, np.float64)


@pytest.mark.parametrize("dtype", ALL)
def test_solvers_and_status(dtype):
    rng = np.random.default_rng(3)
    a = [_rand(rng, (n, n), dtype) + 4 * np.eye(n, dtype=dtype) for n in SIZES]
    b = [_rand(rng, (n, 1 + i % 3), dtype) for i, n in enumerate(SIZES)]
    v = [x[:, 0] for x in b]
    a[2][:, 1] = 0  # the 4 x 4 one: U[1, 1] is zero
    info = [0, 0, 2, 0, 0, 0, 0, 0]
    solved, inverse = L.solve(a, b), L.inv(a)
    assert list(solved.info) == list(inverse.info) == info and solved.info.dtype == np.int32
    assert _shapes(L.solve(a, v).x) == [(n,) for n in SIZES]
    for i, n in enumerate(SIZES):
        if i != 2:
            _close(a[i] @ solved.x[i], b[i], dtype, 100)
            _close(a[i] @ L.solve(a, v).x[i], v[i], dtype, 100)
            _close(a[i] @ inverse.inverse[i], np.eye(n), dtype, 100)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("l_and_u", [(1, 1), (2, 1), (0, 3)])
def test_banded(dtype, l_and_u):
    rng = np.random.default_rng(17)
    a, ab = zip(*(_banded(rng, *l_and_u, n, dtype) for n in SIZES))
    b = [_rand(rng, (n, 1 + i % 3), dtype) for i, n in enumerate(SIZES)]
    ab[2][l_and_u[1]:, 0], ab[4][l_and_u[1], 1] = 0, np.nan
    r, v = L.solve_banded(l_and_u, list(ab), b), L.solve_banded(l_and_u, ab, [x[:, 0] for x in b])
    assert list(r.info) == list(v.info) == [0, 0, 1, 0, -1, 0, 0, 0]
    assert _shapes(v.x) == [(n,) for n in SIZES]
    for i in range(len(SIZES)):
        if i in (2, 4):
            assert np.isnan(r.x[i]).all()
            continue
        _backward_stable(a[i], r.x[i], b[i], dtype)
        _backward_stable(a[i], v.x[i][:, None], b[i][:, :1], dtype)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("lower", [True, False])
def test_positive_definite_and_triangular(dtype, lower):
    rng = np.random.default_rng(4)
    a = [_positive(rng, n, dtype) for n in SIZES]
    b = [_rand(rng, (n, 2), dtype) for n in SIZES]
    a[5][3, 3] = -1  # the 5 x 5 one: the leading minor of order 4 fails
    read = [_poison(x, lower) for x in a]
    r, factor = L.solve_spd(read, b, lower=lower), L.cholesky(read, lower=lower)
    assert list(r.info) == list(factor.info) == [0, 0, 0, 0, 0, 4, 0, 0]
    right = L.solve_triangular(factor.factor, [_h(x) for x in b], lower=lower, side="right", trans="c")
    for i in set(range(len(SIZES))) - {5}:
        f = factor.factor[i]
        _close(a[i] @ r.x[i], b[i], dtype, 100)
        _close(f @ _h(f) if lower else _h(f) @ f, a[i], dtype, 10)
        _close(right[i] @ _h(f), _h(b[i]), dtype, 100)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("shift", [-50.0, 0.0, 50.0])
def test_eigh(dtype, lower, shift):
    rng = np.random.default_rng(5)
    a = [_hermitian(rng, n, dtype, 10.0 ** (i - 4)) + np.asarray(shift, dtype) * np.eye(n, dtype=dtype)
         for i, n in enumerate(SIZES)]
    read = [_poison(x, lower) for x in a]
    r, values = L.eigh(read, lower=lower), L.eigvalsh(read, lower=lower)
    assert not r.info.any()
    for x, w, v, only in zip(a, r.eigenvalues, r.eigenvectors, values, strict=True):
        size = np.linalg.norm(x, 2)
        _close(w / size, np.linalg.eigvalsh(x) / size, dtype)
        _close(only / size, w / size, dtype)
        _close(x @ v / size, v * w / size, dtype)
        _orthonormal(v, dtype)


def test_eigh_values_keep_their_scale():
    """Diagonal and zero matrices, whose largest eigenvalue is the bound itself, next to large ones."""
    a = [np.diag([1e-9, 3e-9]), 1e9 * np.eye(3), np.zeros((4, 4)), -np.eye(3)]
    r = L.eigh(a)
    for x, w, v in zip(a, r.eigenvalues, r.eigenvectors, strict=True):
        np.testing.assert_allclose(w, np.sort(np.diag(x)), rtol=1e-12)
        _orthonormal(v, np.float64)


@pytest.mark.parametrize("lower", [True, False])
def test_added_eigenvalue_is_above_the_real_ones_but_not_far(lower):
    """The solvers here split off the added block exactly, so only this sees a value of the wrong size."""
    rng = np.random.default_rng(12)
    for scale in (1e-8, 1.0, 1e8):
        for a in (_hermitian(rng, 9, np.complex128, scale), scale * np.eye(9), -scale * np.eye(9)):
            value = _sizes._above_spectrum(_poison(a, lower)[None], lower)[0]
            size = np.linalg.norm(a, 2)
            assert np.linalg.eigvalsh(a)[-1] + size / 10 < value < 4 * size


def test_eigh_subsets():
    rng = np.random.default_rng(6)
    a = [_hermitian(rng, n, np.float64) for n in (5, 3, 4, 9)]
    by_index, by_value = L.eigh(a, subset_by_index=(1, 2)), L.eigvalsh(a, subset_by_value=(-0.5, np.inf))
    assert list(by_index.count) == [2] * 4 and not by_index.info.any()
    for i, x in enumerate(a):
        want = np.linalg.eigvalsh(x)
        _close(by_index.eigenvalues[i], want[1:3], np.float64)
        _close(x @ by_index.eigenvectors[i], by_index.eigenvectors[i] * want[1:3], np.float64, 10)
        want = want[want > -0.5]
        assert by_value.count[i] == len(want)
        _close(by_value.eigenvalues[i][:len(want)], want, np.float64)
    with pytest.raises(ValueError, match="item 1: subset_by_index"):
        L.eigh(a, subset_by_index=(0, 3))


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("lower", [True, False])
def test_generalized_eigh(dtype, lower):
    rng = np.random.default_rng(7)
    a = [_hermitian(rng, n, dtype) for n in SIZES]
    b = [_positive(rng, n, dtype) for n in SIZES]
    b[5] = -b[5]
    read = [_poison(x, lower) for x in a], [_poison(x, lower) for x in b]
    r, values = L.eigh(*read, lower=lower), L.eigvalsh(*read, lower=lower)
    assert r.info[5] == 6 and np.count_nonzero(r.info) == 1  # 5 + the minor that failed
    for i in set(range(len(SIZES))) - {5}:
        w, v = r.eigenvalues[i], r.eigenvectors[i]
        _close(a[i] @ v, b[i] @ v * w, dtype, 100)
        _close(_h(v) @ b[i] @ v, np.eye(SIZES[i]), dtype, 100)
        _close(values[i], w, dtype, 10)


def test_generalized_eigh_far_above_the_first_guess():
    """Nearly dependent basis functions push an eigenvalue far above anything the entries show."""
    b, a = np.eye(3), np.diag([1.0, -1.0, 2.0])
    b[0, 1] = b[1, 0] = 1 - 1e-6
    big = np.diag(np.arange(1.0, 6.0))
    r, values = L.eigh([a, big], [b, np.eye(5)]), L.eigvalsh([a, big], [b, np.eye(5)])
    want = np.sort(np.linalg.eigvals(np.linalg.solve(b, a)).real)
    assert want[-1] > 500
    for w in (r.eigenvalues, values):
        np.testing.assert_allclose(w[0], want, rtol=1e-8)
        _close(w[1], np.arange(1.0, 6.0), np.float64)
    v = r.eigenvectors[0]
    np.testing.assert_allclose(_h(v) @ b @ v, np.eye(3), atol=1e-8)


@pytest.mark.parametrize("dtype", ALL)
def test_matrix_function(dtype):
    rng = np.random.default_rng(8)
    a = [_positive(rng, n, dtype) * 10.0 ** (i - 4) for i, n in enumerate(SIZES)]
    root, inverse = L.matrix_function(a, "sqrt"), L.matrix_function(a, "inverse")
    small = [(x / np.linalg.norm(x, 2) - 30 * np.eye(len(x))).astype(dtype) for x in a]
    exp = L.matrix_function(small, "exp")
    assert not (root.info.any() or inverse.info.any() or exp.info.any())
    for i, x in enumerate(a):
        size = np.linalg.norm(x, 2)
        _close(root.value[i] @ root.value[i] / size, x / size, dtype)
        _close(inverse.value[i] @ x, np.eye(len(x)), dtype, 100)
        w, v = np.linalg.eigh(small[i].astype(np.complex128))
        _close(exp.value[i] * np.exp(30), (v * np.exp(w + 30)) @ _h(v), dtype, 100)
    a[2] = -a[2]
    assert list(L.matrix_function(a, "sqrt").info) == [0, 0, SIZES[2], 0, 0, 0, 0, 0]


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("full", [True, False])
def test_svd(dtype, full):
    rng = np.random.default_rng(9)
    a = [_rand(rng, shape, dtype) for shape in SHAPES + [(5, 5), (6, 6)]]
    a[2][:, 0] = a[2][:, 1]  # rank deficient, square
    a[1][:, 0] = 0  # and tall
    r, values = L.svd(a, full_matrices=full), L.svd(a, compute_uv=False)
    assert values.U is None and values.Vh is None and not r.info.any()
    for x, u, s, vh, only in zip(a, r.U, r.S, r.Vh, values.S, strict=True):
        m, n = x.shape
        k = min(m, n)
        assert u.shape == (m, m if full else k) and vh.shape == (n if full else k, n)
        want = np.linalg.svd(x, compute_uv=False)
        _close(s, want, dtype, 10)
        _close(only, want, dtype, 10)
        _close((u[:, :k] * s) @ vh[:k], x, dtype, 10)
        _orthonormal(u, dtype)
        _orthonormal(_h(vh), dtype)


@pytest.mark.parametrize("dtype", ALL)
def test_lu(dtype):
    rng = np.random.default_rng(10)
    a = [_rand(rng, shape, dtype) for shape in [(3, 3), (5, 5), (4, 4), (9, 9)]]
    a[0][:, 2] = 0
    r = L.lu(a)
    assert list(r.info) == [3, 0, 0, 0]
    for x, lu, pivots in zip(a, r.lu, r.pivots, strict=True):
        rows = np.arange(len(x))
        for step, pivot in enumerate(pivots):
            rows[[step, pivot - 1]] = rows[[pivot - 1, step]]
        _close((np.tril(lu, -1) + np.eye(len(x))) @ np.triu(lu), x[rows], dtype, 10)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("trans", ["n", "c"])
def test_solving_from_factors(dtype, trans):
    rng = np.random.default_rng(17)
    a = [_rand(rng, (n, n), dtype) for n in SIZES]
    spd = [_positive(rng, n, dtype) for n in SIZES]
    b = [_rand(rng, (n, 1 + i % 3), dtype) for i, n in enumerate(SIZES)]
    factors, upper = L.lu(a), L.cholesky(spd, lower=False)
    for x, y, got, vector in zip(a, b, L.lu_solve(factors, b, trans=trans),
                                 L.lu_solve(factors[:2], [y[:, 0] for y in b], trans=trans), strict=True):
        _close(_op(x, trans) @ got, y, dtype, 1000)
        _close(_op(x, trans) @ vector, y[:, 0], dtype, 1000)
    for x, y, got in zip(spd, b, L.cho_solve(upper, b, lower=False), strict=True):
        _close(x @ got, y, dtype, 100)
    one = L.lu(a[1])
    sides = [_rand(rng, (9, k), dtype) for k in (1, 4)]
    for y, got in zip(sides, L.lu_solve(one, sides), strict=True):
        _close(a[1] @ got, y, dtype, 1000)


def test_wrong_pivots_are_refused():
    factors, pivots, _ = L.lu([2 * np.eye(3), np.eye(4)])
    b = [np.ones(3), np.ones(4)]
    for wrong, message in [([pivots[0] + 1, pivots[1]], "item 0: pivots must lie between 1 and 3"),
                           (pivots[::-1], "item [01]: pivots have shape"), (pivots[:1], "item 1: pivots have shape")]:
        with pytest.raises(ValueError, match=message):
            L.lu_solve((factors, wrong), b)
    with pytest.raises(TypeError, match="integers"):
        L.lu_solve((factors, [p.astype(float) for p in pivots]), b)


@pytest.mark.parametrize("dtype", ALL)
def test_eigvals(dtype):
    rng = np.random.default_rng(18)
    a = [_rand(rng, (n, n), dtype) for n in SIZES]
    for x, got in zip(a, L.eigvals(a), strict=True):
        want = np.linalg.eigvals(x)
        assert got.shape == want.shape
        distance = np.abs(got[:, None] - want)
        assert max(distance.min(0).max(), distance.min(1).max()) < 100 * _tol(dtype) * max(1, np.linalg.norm(x, 2))


@pytest.mark.parametrize("dtype", ALL)
def test_lstsq(dtype):
    rng = np.random.default_rng(15)
    shapes = [(9, 3), (4, 4), (8, 5), (3, 7), (5, 6), (6, 4), (1, 1), (9, 9), (2, 5)]
    a = []
    for m, n in shapes:  # singular values from 1 to 3
        u, _, vh = np.linalg.svd(_rand(rng, (m, n), dtype), full_matrices=False)
        a.append(((u * np.linspace(3, 1, min(m, n))) @ vh).astype(dtype))
    b = [_rand(rng, (m, 1 + i % 3), dtype) for i, (m, _) in enumerate(shapes)]
    a[2][:, 3] = a[2][:, 1]
    r, single = L.lstsq(a, b), L.lstsq(a, [x[:, 0] for x in b])
    assert list(r.info) == list(single.info) == [0, 0, 4, 0, 0, 0, 0, 0, 0]
    assert single.residuals.shape == (len(a),) and single.residuals.dtype == np.zeros(1, dtype).real.dtype
    for i in set(range(len(a))) - {2}:
        want = np.linalg.pinv(a[i]) @ b[i]
        _close(r.x[i], want, dtype, 10)
        _close(single.x[i], want[:, 0], dtype, 10)
        left = (np.abs(b[i] - a[i] @ want) ** 2).sum(0) if len(a[i]) > a[i].shape[1] else np.zeros(b[i].shape[1])
        _close(r.residuals[i], left, dtype, 10)
        _close(single.residuals[i], left[0], dtype, 10)
        assert a[i].shape[0] > a[i].shape[1] or not r.residuals[i].any()


@pytest.mark.parametrize("dtype", ALL)
def test_qr_and_slogdet(dtype):
    rng = np.random.default_rng(14)
    a = [_rand(rng, shape, dtype) for shape in [(9, 3), (9, 9), (5, 5), (8, 6), (3, 2), (2, 2), (1, 1)]]
    a[3][:, 1] = a[3][:, 0]  # rank deficient
    r = L.qr(a)
    for x, q, upper in zip(a, r.Q, r.R, strict=True):
        assert q.shape == x.shape and upper.shape == (x.shape[1],) * 2
        _close(q @ upper, x, dtype, 10)
        _orthonormal(q, dtype)
        assert not np.tril(upper, -1).any()
    square = [_rand(rng, (n, n), dtype) for n in SIZES]
    square[2][:, 0] = 0
    got = L.slogdet(square)
    for i, x in enumerate(square):
        sign, log = np.linalg.slogdet(x)
        _close(got.sign[i], sign, dtype, 100)
        assert log == got.logabsdet[i] if i == 2 else abs(log - got.logabsdet[i]) < _tol(dtype) * 100


@pytest.mark.parametrize("dtype", REAL)
def test_shape_and_norm_functions(dtype):
    rng = np.random.default_rng(11)
    a = [_rand(rng, shape, dtype) for shape in SHAPES]
    for got, want in [
        (L.triu(a, 1), [np.triu(x, 1) for x in a]),
        (L.tril(a, k=-1), [np.tril(x, -1) for x in a]),
        (L.transpose(a), [x.T for x in a]),
        (L.gram(a), [x.T @ x for x in a]),
        (L.gram(a, trans="n"), [x @ x.T for x in a]),
    ]:
        for x, y in zip(got, want, strict=True):
            assert x.shape == y.shape
            _close(x, y, dtype, 10)
    for ord in ("fro", 1, np.inf):
        _close(L.norm(a, ord), [np.linalg.norm(x, ord) for x in a], dtype)
    square = [_positive(rng, n, dtype) for n in SIZES]
    _close(L.cond(square), [np.linalg.cond(x, "fro") for x in square], dtype, 100)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_broken_item_stays_alone(dtype, bad):
    rng = np.random.default_rng(16)
    a = [_positive(rng, n, dtype) for n in SIZES]
    b = [_positive(rng, n, dtype) for n in SIZES]
    a[2][2, 1] = bad
    for name, call in {
        "cholesky": L.cholesky, "lu": L.lu, "inv": L.inv, "svd": L.svd, "eigh": L.eigh,
        "function": lambda x: L.matrix_function(x, "sqrt"), "solve": lambda x: L.solve(x, b),
        "solve_spd": lambda x: L.solve_spd(x, b), "lstsq": lambda x: L.lstsq(x, b), "two": lambda x: L.eigh(x, b),
        "values": lambda x: (L.eigvalsh(x), None),
    }.items():
        *results, info = call(a)
        if info is not None:
            assert info[2] == -1 and np.count_nonzero(info) == 1, name
        if name != "lstsq":
            assert np.isnan(results[0][2]).all(), name
        assert all(np.isfinite(x).all() for i, x in enumerate(results[0]) if i != 2), name


def test_eigh_when_the_bound_overflows():
    h = np.array([[1, 1], [1, -1]])
    a = np.kron(h, h).astype(np.float32) * 1.2e38  # rows add up to more than float32 holds, eigenvalues +-2.4e38
    assert not L.eigh([a, np.eye(5, dtype=np.float32)]).info.any()


def test_dtypes_lists_and_equal_sizes():
    r = L.solve([[[2, 0], [0, 4]], np.eye(3, dtype=np.float32)], [[2, 4], np.ones(3, np.float32)])
    assert [x.dtype for x in r.x] == [np.float64] * 2
    _close(r.x[0], [1, 1], np.float64)
    assert L.eigvalsh([np.eye(3)] * 2).shape == (2, 3)


@pytest.mark.skipif(all(d["type"] != "cpu" for d in bl.available_devices()), reason="needs a CPU device")
def test_on_several_devices(monkeypatch):
    rng = np.random.default_rng(13)
    sizes = [n for n in SIZES if n > 1]  # a lone 1 x 1 would go to "gpu", like any batch of one
    a, b = [_positive(rng, n, np.float64) for n in sizes], [_rand(rng, (n,), np.float64) for n in sizes]
    monkeypatch.setattr(ext, "_equal_gpus", lambda: ["cpu", "cpu"])
    for x, y, got in zip(a, b, L.solve(a, b, device="gpus").x, strict=True):
        _close(x @ got, y, np.float64, 10)


def test_gpu_arrays_are_refused():
    class OnGpu:
        def __init__(self, n):
            self.shape, self.ndim = (n, n), 2

        def __dlpack_device__(self):
            return 2, 0

    with pytest.raises(ValueError, match="takes NumPy arrays"):
        L.inv([OnGpu(3), OnGpu(4)])


@pytest.mark.parametrize("call, message", [
    (lambda a: L.eigh([a[0], np.ones((2, 4))]), "item 1: a is not square"),
    (lambda a: L.qr([a[0], np.ones((2, 4))]), "item 1: qr needs at least as many rows as columns"),
    (lambda a: L.solve(a, [np.ones(3), np.ones(4)]), "item 1: b does not fit a"),
    (lambda a: L.solve(a, [np.ones(5), np.ones(3)]), "item 0: b does not fit a"),
    (lambda a: L.solve_banded((1, 1), [np.ones((3, 3)), np.ones((4, 5))], [np.ones(3), np.ones(5)]),
     "item 1: ab needs one row"),
    (lambda a: L.solve_banded((1, 1), [np.ones((3, 3)), np.ones((3, 5))], [np.ones(3), np.ones(4)]),
     "item 1: b does not fit ab"),
    (lambda a: L.lstsq(a, [np.ones(3), np.ones(4)]), "item 1: b does not fit a"),
    (lambda a: L.matmul(a, [np.ones((5, 2)), np.ones((3, 2))]), "item 0: the inner dimensions differ"),
    (lambda a: L.eigh(a, a[::-1]), "item 0: b does not fit a"),
    (lambda a: L.matmul(a, a + a), "a has 2 matrices and the other operand 4"),
    (lambda a: L.inv([a[0], np.ones((2, 2, 2))]), "expected 2 dimensions"),
    (lambda a: L.eigh([[1.0, 2.0], [3.0]]), "a[0] has shape (2,); expected 2 dimensions"),
])
def test_what_does_not_fit_is_refused(call, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        call([np.eye(3), np.eye(5)])
