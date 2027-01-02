# SPDX-License-Identifier: MIT
"""NumPy-referenced tests for the batchlas.linalg submodule (the C++ batchlas::linalg layer).

Every case runs batch 3 with distinct items and at least one non-contiguous operand; a routine
that reads one triangle gets the other poisoned with large finite values; complex cases carry
nonzero imaginary parts; status tests break exactly one item and expect `info` nonzero there only.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import batchlas as bl

L = bl.linalg
REAL = [np.float32, np.float64]
ALL = [np.float32, np.float64, np.complex64, np.complex128]
POISON = 1.0e6
BATCH = 3


def _tol(dtype) -> float:
    return 2e-4 if np.dtype(dtype) in (np.float32, np.complex64) else 1e-10


def _rand(rng, shape, dtype):
    out = rng.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        out = out + 1j * rng.standard_normal(shape)
    return out.astype(dtype)


def _strided(a):
    """The same values as `a`, as a view whose last axis has stride 2."""
    wide = np.zeros(a.shape[:-1] + (2 * a.shape[-1],), dtype=a.dtype)
    wide[..., ::2] = a
    view = wide[..., ::2]
    assert not view.flags.c_contiguous
    return view


def _h(a):
    return np.conj(np.swapaxes(a, -1, -2))


def _op(a, trans):
    return {"n": a, "t": np.swapaxes(a, -1, -2), "c": _h(a)}[trans]


def _keep(a, lower):
    return np.tril(np.ones(a.shape[-2:], dtype=bool)) if lower else np.triu(np.ones(a.shape[-2:], dtype=bool))


def _poison(a, lower):
    """Keep the `lower`/upper triangle with its diagonal; the strict other triangle becomes POISON."""
    return np.where(_keep(a, lower), a, np.asarray(POISON, dtype=a.dtype))


def _close(got, want, dtype, scale=1.0):
    tol = _tol(dtype) * scale
    want = np.asarray(want)
    np.testing.assert_allclose(np.asarray(got), want, rtol=tol, atol=tol * max(1.0, float(np.abs(want).max())))


def _hpd(rng, n, dtype, batch=BATCH):
    x = _rand(rng, (batch, n, n), dtype)
    return (x @ _h(x) + n * np.eye(n)).astype(dtype)


def _hermitian_with_spectrum(rng, spectra, dtype):
    """Items Q diag(d) Q^H with prescribed eigenvalues d (one row of `spectra` per item)."""
    spectra = np.asarray(spectra, dtype=np.float64)
    q, _ = np.linalg.qr(_rand(rng, spectra.shape + (spectra.shape[-1],), np.complex128
                              if np.issubdtype(dtype, np.complexfloating) else np.float64))
    return (q @ (spectra[..., None] * _h(q))).astype(dtype)


# --- products ----------------------------------------------------------------


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("trans_a", ["n", "t", "c"])
@pytest.mark.parametrize("trans_b", ["n", "c"])
def test_matmul_matches_numpy(dtype, trans_a, trans_b):
    rng = np.random.default_rng(1)
    m, k, n = 5, 4, 3
    a = _rand(rng, (BATCH,) + ((m, k) if trans_a == "n" else (k, m)), dtype)
    b = _rand(rng, (BATCH,) + ((k, n) if trans_b == "n" else (n, k)), dtype)
    alpha = (1.5 - 0.5j) if np.issubdtype(dtype, np.complexfloating) else 1.5
    got = L.matmul(_strided(a), b, alpha=alpha, trans_a=trans_a, trans_b=trans_b)
    assert got.shape == (BATCH, m, n) and got.dtype == dtype
    _close(got, alpha * (_op(a, trans_a) @ _op(b, trans_b)), dtype, scale=10)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("trans", ["n", "t", "c"])
def test_matvec_matches_numpy(dtype, trans):
    rng = np.random.default_rng(2)
    a = _rand(rng, (BATCH, 6, 4), dtype)
    x = _rand(rng, (BATCH, 4 if trans == "n" else 6), dtype)
    got = L.matvec(_strided(a), _strided(x), trans=trans)
    _close(got, np.einsum("bij,bj->bi", _op(a, trans), x), dtype, scale=10)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("trans", ["c", "n"])
def test_gram_fills_both_triangles(dtype, trans):
    rng = np.random.default_rng(3)
    a = _rand(rng, (BATCH, 6, 4), dtype)
    got = L.gram(_strided(a), trans=trans)
    want = _h(a) @ a if trans == "c" else a @ _h(a)
    assert got.shape == want.shape
    _close(got, want, dtype, scale=10)


def test_gram_real_trans_is_the_inner_product():
    rng = np.random.default_rng(4)
    a = _rand(rng, (BATCH, 5, 3), np.float64)
    _close(L.gram(a, trans="t"), np.swapaxes(a, -1, -2) @ a, np.float64)


# --- triangular solve ----------------------------------------------------------


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("trans", ["n", "t", "c"])
@pytest.mark.parametrize("unit", [False, True])
def test_solve_triangular_every_combination(dtype, side, lower, trans, unit):
    rng = np.random.default_rng(5)
    m, n = 5, 3
    order = m if side == "left" else n
    tri = _rand(rng, (BATCH, order, order), dtype) + 4 * np.eye(order, dtype=dtype)
    tri = np.where(_keep(tri, lower), tri, 0).astype(dtype)
    if unit:
        tri[:, np.arange(order), np.arange(order)] = 1
    stored = _poison(tri, lower)
    if unit:  # the diagonal must not be read either
        stored[:, np.arange(order), np.arange(order)] = 7.0
    b = _rand(rng, (BATCH, m, n), dtype)
    alpha = (0.5 + 0.25j) if np.issubdtype(dtype, np.complexfloating) else 0.5
    x = L.solve_triangular(_strided(stored), b, lower=lower, trans=trans, unit_diagonal=unit, side=side,
                           alpha=alpha)
    op = _op(tri, trans)
    lhs = op @ x if side == "left" else x @ op
    _close(lhs, alpha * b, dtype, scale=100)


def test_solve_triangular_accepts_scipy_trans_codes_and_vector_rhs():
    rng = np.random.default_rng(6)
    tri = np.tril(_rand(rng, (4, 4), np.float64)) + 4 * np.eye(4)
    b = _rand(rng, (4,), np.float64)
    x = L.solve_triangular(tri, b, trans=1)
    assert x.shape == (4,)
    _close(tri.T @ x, b, np.float64)


# --- factorisations and solves ---------------------------------------------------


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("lower", [True, False])
def test_cholesky_factor_and_per_item_info(dtype, lower):
    rng = np.random.default_rng(7)
    a = _hpd(rng, 5, dtype)
    a[1] = -a[1]  # not positive definite: fails at the first leading minor
    r = L.cholesky(_strided(_poison(a, lower)), lower=lower)
    assert r.info.dtype == np.int32
    assert list(r.info) == [0, 1, 0]
    for b in (0, 2):
        f = r.factor[b]
        assert np.all(f[~_keep(f, lower)] == 0)
        _close(f @ _h(f) if lower else _h(f) @ f, a[b], dtype, scale=10)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("trans", ["n", "t", "c"])
def test_solve_and_singular_item_info(dtype, trans):
    rng = np.random.default_rng(8)
    a = _rand(rng, (BATCH, 5, 5), dtype) + 3 * np.eye(5, dtype=dtype)
    a[2, :, 0] = 0  # exactly singular: U[0, 0] == 0
    b = _rand(rng, (BATCH, 5, 2), dtype)
    r = L.solve(_strided(a), b, trans=trans)
    assert list(r.info) == [0, 0, 1]
    _close(_op(a[:2], trans) @ r.x[:2], b[:2], dtype, scale=100)


def test_solve_vector_rhs_and_scalar_info():
    rng = np.random.default_rng(9)
    a = _rand(rng, (4, 4), np.float64) + 3 * np.eye(4)
    b = _rand(rng, (4,), np.float64)
    r = L.solve(a, b)
    assert r.x.shape == (4,) and np.ndim(r.info) == 0 and r.info == 0
    _close(r.x, np.linalg.solve(a, b), np.float64)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("lower", [True, False])
def test_solve_spd_and_non_spd_item_info(dtype, lower):
    rng = np.random.default_rng(10)
    a = _hpd(rng, 5, dtype)
    a[0] = -a[0]
    b = _rand(rng, (BATCH, 5, 3), dtype)
    r = L.solve_spd(_strided(_poison(a, lower)), b, lower=lower)
    assert r.info[0] > 0 and list(r.info[1:]) == [0, 0]
    _close(a[1:] @ r.x[1:], b[1:], dtype, scale=100)


def _banded(rng, lower, upper, n, dtype, batch=()):
    """Random band matrices with small diagonals, so that rows get interchanged, and their SciPy band storage
    with NaN in the cells outside the matrix."""
    a = np.tril(np.triu(_rand(rng, (*batch, n, n), dtype), -lower), upper)
    if lower:
        a[..., np.arange(n), np.arange(n)] *= 0.1
    ab = np.full((*batch, lower + upper + 1, n), np.nan, dtype)
    for i in range(n):
        for j in range(max(0, i - lower), min(n, i + upper + 1)):
            ab[..., upper + i - j, j] = a[..., i, j]
    return a, ab


def _backward_stable(a, x, b, dtype):
    size = np.abs(a) @ np.abs(x) + np.abs(b)
    assert np.all(np.abs(a @ x - b) <= _tol(dtype) * size.max(axis=-2, keepdims=True))


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("l_and_u, n", [((1, 1), 1), ((1, 1), 40), ((0, 2), 5), ((3, 0), 40), ((7, 6), 5)])
def test_solve_banded(dtype, l_and_u, n):
    rng = np.random.default_rng(31)
    a, ab = _banded(rng, *l_and_u, n, dtype, (2, 3))
    b = _rand(rng, (2, 3, n, 2), dtype)
    r = L.solve_banded(l_and_u, _strided(ab), b)
    assert r.x.dtype == dtype and r.info.shape == (2, 3) and not r.info.any()
    _backward_stable(a, r.x, b, dtype)
    vectors = L.solve_banded(l_and_u, ab, b[..., 0]).x
    assert vectors.shape == (2, 3, n)
    _backward_stable(a, vectors[..., None], b[..., :1], dtype)


@pytest.mark.parametrize("l_and_u", [(1, 1), (2, 1)])
def test_solve_banded_matches_scipy_and_shares_one_operand(l_and_u):
    scipy_linalg = pytest.importorskip("scipy.linalg")
    rng = np.random.default_rng(32)
    _, ab = _banded(rng, *l_and_u, 6, np.float64, (3,))
    ab = np.nan_to_num(ab)
    b = _rand(rng, (3, 6), np.float64)
    before = ab.copy(), b.copy()
    want = [[scipy_linalg.solve_banded(l_and_u, x, y) for y in b] for x in ab]
    _close(L.solve_banded(l_and_u, ab, b).x, [want[i][i] for i in range(3)], np.float64, 100)
    _close(L.solve_banded(l_and_u, ab, b[1]).x, [want[i][1] for i in range(3)], np.float64, 100)
    _close(L.solve_banded(l_and_u, ab[1], b[..., None]).x[..., 0], want[1], np.float64, 100)
    single = L.solve_banded(l_and_u, ab[0], b[0])
    assert single.x.shape == (6,) and np.ndim(single.info) == 0
    _close(single.x, want[0][0], np.float64, 100)
    assert np.array_equal(ab, before[0]) and np.array_equal(b, before[1])


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("l_and_u", [(1, 1), (2, 1)])
def test_solve_banded_reports_failed_items(dtype, l_and_u):
    rng = np.random.default_rng(33)
    a, ab = _banded(rng, *l_and_u, 6, dtype, (4,))
    b = _rand(rng, (4, 6, 2), dtype)
    upper = l_and_u[1]
    ab[1, upper:, 0] = 0  # an empty first column
    ab[2, upper, 3] = np.inf
    r = L.solve_banded(l_and_u, ab, b)
    assert list(r.info) == [0, 1, -1, 0]
    assert np.isnan(r.x[1:3]).all()
    _backward_stable(a[[0, 3]], r.x[[0, 3]], b[[0, 3]], dtype)


@pytest.mark.parametrize("l_and_u, rows, rhs, error", [
    ((1, 1), 4, 5, "expected kl + ku + 1"), ((2, 0), 2, 5, "expected kl + ku + 1"), ((1, 1), 3, 4, "B has 4 rows"),
    ((-1, 3), 3, 5, "must not be negative"), ((1, 1, 1), 3, 5, "unpack")])
def test_solve_banded_refuses_what_does_not_fit(l_and_u, rows, rhs, error):
    with pytest.raises(ValueError, match=re.escape(error)):
        L.solve_banded(l_and_u, np.ones((2, rows, 5)), np.ones((2, rhs, 1)))


@pytest.mark.parametrize("dtype", ALL)
def test_inv_and_singular_item_info(dtype):
    rng = np.random.default_rng(11)
    a = _rand(rng, (BATCH, 5, 5), dtype) + 3 * np.eye(5, dtype=dtype)
    a[1, :, 0] = 0
    r = L.inv(_strided(a))
    assert list(r.info) == [0, 1, 0]
    for b in (0, 2):
        _close(r.inverse[b] @ a[b], np.eye(5), dtype, scale=100)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("function, scalar", [
    ("sqrt", np.sqrt), ("inv_sqrt", lambda w: 1 / np.sqrt(w)), ("exp", np.exp), ("inverse", lambda w: 1 / w)])
def test_matrix_function(dtype, lower, function, scalar):
    rng = np.random.default_rng(12)
    a = _hermitian_with_spectrum(rng, np.linspace([0.1, 0.5, 1], [3, 4, 5], 6, axis=1), dtype)
    w, v = np.linalg.eigh(a)
    want = (v * scalar(w)[:, None, :]) @ _h(v)
    # Only the named triangle may be read.
    other = np.triu_indices(6, 1) if lower else np.tril_indices(6, -1)
    a[:, other[0], other[1]] = np.nan
    r = L.matrix_function(_strided(a), function, lower=lower)
    assert r.value.dtype == dtype and list(r.info) == [0] * BATCH
    _close(r.value, want, dtype, scale=100)


def test_matrix_function_info_and_refusal():
    a = np.stack([np.diag([4.0, 9.0, 16.0]), np.diag([4.0, -9.0, -16.0])])
    r = L.matrix_function(a, "sqrt")
    assert list(r.info) == [0, 2]
    _close(r.value, np.stack([np.diag([2.0, 3.0, 4.0]), np.diag([2.0, 0.0, 0.0])]), np.float64, scale=10)
    single = L.matrix_function(a[0], "inverse")
    assert single.value.shape == (3, 3) and single.info == 0
    with pytest.raises(ValueError, match="inv_sqrt"):
        L.matrix_function(a, "log")


def _permutation_from_pivots(pivots):
    n = pivots.shape[-1]
    perm = np.arange(n)
    for i, p in enumerate(pivots - 1):
        perm[[i, p]] = perm[[p, i]]
    return perm


@pytest.mark.parametrize("dtype", ALL)
def test_lu_reconstructs_and_pivots_match_getrf(dtype):
    rng = np.random.default_rng(12)
    a = _rand(rng, (BATCH, 5, 5), dtype)
    a[0, :, 0] = 0
    r = L.lu(_strided(a))
    assert r.pivots.dtype == np.int64 and r.pivots.shape == (BATCH, 5)
    assert list(r.info) == [1, 0, 0]
    _, getrf_pivots = bl.getrf(a)
    np.testing.assert_array_equal(r.pivots, getrf_pivots)
    for b in (1, 2):
        low = np.tril(r.lu[b], -1) + np.eye(5)
        up = np.triu(r.lu[b])
        _close((low @ up), a[b][_permutation_from_pivots(r.pivots[b])], dtype, scale=10)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("n, nrhs", [(5, 2), (40, 1), (40, 45), (1, 3)])
def test_lu_solve(dtype, n, nrhs):
    rng = np.random.default_rng(28)
    a, b = _rand(rng, (BATCH, n, n), dtype) + n**0.5 * np.eye(n, dtype=dtype), _rand(rng, (BATCH, n, nrhs), dtype)
    f = L.lu(a)
    assert n == 1 or np.any(f.pivots != np.arange(1, n + 1))  # rows are swapped
    given = L.LUResult(_strided(f.lu), _strided(f.pivots), f.info)
    kept = [x.copy() for x in (*given, b)]
    for trans, code in (("n", 0), ("t", 1), ("c", 2)):
        x = L.lu_solve(given, _strided(b), trans=trans)
        assert type(x) is np.ndarray and x.shape == b.shape and x.dtype == dtype
        _close(_op(a, trans) @ x, b, dtype, scale=1000)
        # Not bit for bit: two calls on a GPU can run different kernels.
        _close(_op(a, trans) @ L.lu_solve(given[:2], b, trans=code), b, dtype, scale=1000)
    for before, after in zip(kept, (*given, b), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("n, nrhs", [(5, 2), (40, 1), (40, 45), (1, 3)])
def test_cho_solve(dtype, lower, n, nrhs):
    rng = np.random.default_rng(29)
    a, b = _hpd(rng, n, dtype), _rand(rng, (BATCH, n, nrhs), dtype)
    r = L.cholesky(a, lower=lower)
    x = L.cho_solve(r, _strided(b), lower=lower)
    assert type(x) is np.ndarray and x.shape == b.shape and x.dtype == dtype
    _close(a @ x, b, dtype, scale=100)
    _close(a @ L.cho_solve(_strided(_poison(r.factor, lower)), b, lower=lower), b, dtype, scale=100)


def test_solves_with_factors_of_one_matrix_or_one_vector():
    rng = np.random.default_rng(30)
    a = _hpd(rng, 4, np.float64, batch=6).reshape(2, 3, 4, 4)
    many, vec = _rand(rng, (2, 3, 4), np.float64), _rand(rng, (4,), np.float64)
    for factor, solve in ((L.lu, L.lu_solve), (L.cholesky, L.cho_solve)):
        x = solve(factor(a), many)
        assert x.shape == (2, 3, 4)
        _close((a @ x[..., None])[..., 0], many, np.float64, scale=10)
        _close((a @ solve(factor(a), vec)[..., None])[..., 0], np.broadcast_to(vec, (2, 3, 4)), np.float64, scale=10)
        single = factor(a[0, 0])
        assert solve(single, vec).shape == (4,)
        _close(a[0, 0] @ solve(single, vec), vec, np.float64, scale=10)
        _close(a[0, 0] @ solve(single, many[..., None]), many[..., None], np.float64, scale=10)


def test_failed_factorisation_leaves_the_other_items_alone():
    rng = np.random.default_rng(31)
    a, b = _hpd(rng, 5, np.float64), _rand(rng, (BATCH, 5, 2), np.float64)
    a[1] = 0
    for factor, solve in ((L.lu, L.lu_solve), (L.cholesky, L.cho_solve)):
        f = factor(a)
        assert list(f.info) == [0, 1, 0]
        _close(a[::2] @ solve(f, b)[::2], b[::2], np.float64, scale=10)


def test_solves_with_factors_refuse_what_does_not_fit():
    a, b = _hpd(np.random.default_rng(32), 4, np.float64), np.ones((BATCH, 4, 2))
    f, r = L.lu(a), L.cholesky(a)
    with pytest.raises(ValueError, match="pivots must be 1-based"):
        L.lu_solve((f.lu, f.pivots - 1), b)  # SciPy's
    with pytest.raises(ValueError, match="pivots have shape"):
        L.lu_solve((f.lu, f.pivots[0]), b)
    with pytest.raises(TypeError, match="pivots must be integers"):
        L.lu_solve((f.lu, f.pivots.astype(np.float64)), b)
    with pytest.raises(TypeError, match="factors must be"):
        L.lu_solve(f.lu, b)
    with pytest.raises(TypeError, match="lower= separately"):
        L.cho_solve((r.factor, True), b)
    for solve, factors in ((L.lu_solve, f), (L.cho_solve, r)):
        with pytest.raises(ValueError, match="batch shapes differ"):
            solve(factors, b[:2])
        with pytest.raises(ValueError):
            solve(factors, b[:, :3])
    with pytest.raises(ValueError):
        L.lu_solve((f.lu[:, :, :3], f.pivots), b)
    with pytest.raises(ValueError):
        L.cho_solve(r.factor[:, :, :3], b)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("shape", [(BATCH, 7, 4), (BATCH, 5, 5), (BATCH, 6, 1), (2, 3, 40, 33), (90, 70)])
def test_qr(dtype, shape):
    m, n = shape[-2:]
    a = _strided(_rand(np.random.default_rng(21), shape, dtype))
    before = a.copy()
    q, r = L.qr(a)
    assert q.shape == shape and r.shape == shape[:-2] + (n, n) and q.dtype == r.dtype == dtype
    np.testing.assert_array_equal(r, np.triu(r))
    _close(q @ r, a, dtype, scale=10)
    _close(_h(q) @ q, np.broadcast_to(np.eye(n), r.shape), dtype, scale=10)
    _close(np.abs(r), np.abs(np.linalg.qr(a).R), dtype, scale=50)
    np.testing.assert_array_equal(a, before)


def test_qr_refuses_wide_matrices():
    with pytest.raises(ValueError, match="needs rows >= cols"):
        L.qr(np.ones((BATCH, 3, 4)))


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("shape", [(BATCH, 5, 5), (2, 3, 1, 1), (2, 40, 33, 33), (90, 90)])
def test_slogdet(dtype, shape):
    a = _strided(_rand(np.random.default_rng(22), shape, dtype))
    before = a.copy()
    got, want = L.slogdet(a), np.linalg.slogdet(a.astype(np.result_type(dtype, np.float64)))
    assert np.shape(got.sign) == np.shape(got.logabsdet) == shape[:-2]
    assert got.sign.dtype == dtype and got.logabsdet.dtype == np.zeros(1, dtype).real.dtype
    _close(got.sign, want.sign, dtype, scale=50)
    _close(got.logabsdet, want.logabsdet, dtype, scale=50)
    np.testing.assert_array_equal(a, before)


@pytest.mark.parametrize("dtype", ALL)
def test_slogdet_signs_singular_items_and_range(dtype):
    n = 40
    a = np.broadcast_to(np.eye(n, dtype=dtype), (5, n, n)).copy()
    a[1, [0, 1]] = a[1, [1, 0]]  # one row swap
    a[2, 7] = 0
    a[3] *= np.asarray(1e30, dtype)  # the determinant itself is 1e1200
    a[4, 3, 3] = -2
    got = L.slogdet(a)
    _close(got.sign, [1, -1, 0, 1, -1], dtype)
    assert got.logabsdet[2] == -np.inf
    _close(got.logabsdet[[0, 1, 3, 4]], [0, 0, 30 * n * np.log(10), np.log(2)], dtype)
    with pytest.raises(ValueError):
        L.slogdet(np.ones((2, 3, 4), dtype))


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("shape", [(BATCH, 9, 4), (BATCH, 5, 5), (BATCH, 4, 9), (2, 3, 80, 40), (40, 90), (BATCH, 6, 1)])
def test_lstsq(dtype, shape):
    m, n = shape[-2:]
    rng = np.random.default_rng(23)
    # Singular values from 1 to 3, so that rounding does not decide the comparison.
    u, _, vh = np.linalg.svd(_rand(rng, shape, np.result_type(dtype, np.float64)), full_matrices=False)
    a = _strided(((u * np.linspace(3, 1, min(m, n))) @ vh).astype(dtype))
    b = _strided(_rand(rng, shape[:-1] + (3,), dtype))
    before = a.copy(), b.copy()
    got = L.lstsq(a, b)
    want = np.linalg.pinv(a) @ b
    assert got.x.dtype == dtype and got.residuals.dtype == np.zeros(1, dtype).real.dtype
    assert got.residuals.shape == shape[:-2] + (3,) and np.shape(got.info) == shape[:-2]
    assert not np.any(got.info)
    _close(got.x, want, dtype, scale=10)
    _close(got.residuals, (np.abs(b - a @ want) ** 2).sum(-2), dtype, scale=10)
    np.testing.assert_array_equal(a, before[0])
    np.testing.assert_array_equal(b, before[1])

    vector = L.lstsq(a, b[..., 0])
    _close(vector.x, want[..., 0], dtype, scale=10)
    assert np.shape(vector.residuals) == shape[:-2]
    first = (0,) * (len(shape) - 2)
    _close(L.lstsq(a, b[first][:, 0]).x[first], want[first][:, 0], dtype, scale=10)  # one b for every item


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("wide", [False, True])
def test_lstsq_reports_dependent_columns(dtype, wide):
    a = _rand(np.random.default_rng(24), (5, 30, 6), dtype)
    a[1, :, 3] = a[1, :, 0] + 2 * a[1, :, 2]
    a[2, :, 4] = 0
    a[3] *= np.asarray(10.0 ** np.arange(-15, 15, 5), a.real.dtype)  # very different scales, but independent
    a[4, 7, 1] = np.nan
    b = np.ones((5, 6 if wide else 30), dtype)
    got = L.lstsq(_h(a) if wide else a, b)
    np.testing.assert_array_equal(got.info, [0, 4, 5, 0, -1])


def test_lstsq_refuses_other_shapes():
    with pytest.raises(ValueError, match="linalg::lstsq: A is 5 x 3"):
        L.lstsq(np.ones((BATCH, 5, 3)), np.ones((BATCH, 4, 2)))


def test_lstsq_empty():
    x, residuals, info = L.lstsq(np.ones((BATCH, 5, 0)), np.full((BATCH, 5, 2), 2.0))
    assert x.shape == (BATCH, 0, 2) and not np.any(info)
    np.testing.assert_array_equal(residuals, np.full((BATCH, 2), 20.0))


# --- eigenvalues -------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("lower", [True, False])
def test_eigh_and_eigvalsh_read_one_triangle(dtype, lower):
    rng = np.random.default_rng(13)
    x = _rand(rng, (BATCH, 6, 6), dtype)
    a = ((x + _h(x)) / 2).astype(dtype)
    stored = _strided(_poison(a, lower))
    want = np.linalg.eigvalsh(a.astype(np.complex128))
    r = L.eigh(stored, lower=lower)
    assert list(r.info) == [0, 0, 0]
    _close(r.eigenvalues, want, dtype, scale=10)
    _close(a @ r.eigenvectors, r.eigenvectors * r.eigenvalues[:, None, :], dtype, scale=100)
    _close(L.eigvalsh(stored, lower=lower), want, dtype, scale=10)


def _by_nearest(got, want):
    """``got`` reordered to pair each value of ``want`` with the nearest one left."""
    out, left = [], list(got)
    for w in want:
        out.append(left.pop(int(np.argmin(np.abs(np.asarray(left) - w)))))
    return np.array(out)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("shape", [(BATCH, 5, 5), (2, 3, 1, 1), (2, 5, 33, 33), (40, 40)])
def test_eigvals(dtype, shape):
    a = _strided(_rand(np.random.default_rng(31), shape, dtype))
    before = a.copy()
    got = L.eigvals(a)
    assert got.shape == shape[:-1] and got.dtype == np.result_type(dtype, np.complex64)
    want = np.linalg.eigvals(a.astype(np.complex128))
    n = shape[-1]
    for g, w in zip(got.reshape(-1, n), want.reshape(-1, n)):
        _close(_by_nearest(g, w), w, dtype, scale=200)
    np.testing.assert_array_equal(a, before)


@pytest.mark.parametrize("dtype", ALL)
def test_eigvals_of_known_and_unusable_matrices(dtype):
    rotation = np.array([[0, -2], [2, 0]], dtype)
    a = np.stack([rotation, np.array([[1, 5], [0, 3]], dtype), np.full((2, 2), np.nan, dtype)])
    got = L.eigvals(a)
    _close(_by_nearest(got[0], [2j, -2j]), [2j, -2j], dtype)
    _close(np.sort_complex(got[1]), [1, 3], dtype)
    assert np.isnan(got[2].real).all() and np.isnan(got[2].imag).all()
    with pytest.raises(ValueError):
        L.eigvals(np.ones((2, 3, 4), dtype))


@pytest.mark.parametrize("dtype", ALL)
def test_eigh_subset_by_index(dtype):
    rng = np.random.default_rng(14)
    spectra = np.array([[1, 2, 3, 4, 5, 6], [-3, -1, 0.5, 2, 7, 9], [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]])
    a = _hermitian_with_spectrum(rng, spectra, dtype)
    r = L.eigh(_strided(_poison(a, True)), subset_by_index=(1, 3))
    assert list(r.count) == [3, 3, 3] and list(r.info) == [0, 0, 0]
    assert r.eigenvectors.shape == (BATCH, 6, 3)
    _close(r.eigenvalues, spectra[:, 1:4], dtype, scale=10)
    _close(a @ r.eigenvectors, r.eigenvectors * r.eigenvalues[:, None, :], dtype, scale=100)
    v = L.eigvalsh(a, subset_by_index=(1, 3))
    _close(v.eigenvalues, spectra[:, 1:4], dtype, scale=10)
    assert list(v.count) == [3, 3, 3]


@pytest.mark.parametrize("dtype", ALL)
def test_eigh_subset_by_value_counts_differ_per_item(dtype):
    rng = np.random.default_rng(15)
    spectra = np.array([[1, 2, 3, 4, 5, 6], [-3, -1, 0.5, 2, 7, 9], [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]])
    a = _hermitian_with_spectrum(rng, spectra, dtype)
    vl, vu = 0.45, 4.5  # (vl, vu]: 4, 2 and 3 eigenvalues
    r = L.eigh(_poison(a, True), subset_by_value=(vl, vu))
    expected = [s[(s > vl) & (s <= vu)] for s in spectra]
    assert list(r.count) == [len(e) for e in expected] == [4, 2, 3]
    assert r.eigenvalues.shape == (BATCH, 6)
    for b, e in enumerate(expected):
        c = len(e)
        _close(r.eigenvalues[b, :c], e, dtype, scale=10)
        assert np.all(np.isnan(r.eigenvalues[b, c:]))
        assert np.all(r.eigenvectors[b, :, c:] == 0)
        vec = r.eigenvectors[b, :, :c]
        _close(a[b] @ vec, vec * e[None, :], dtype, scale=100)
    v = L.eigvalsh(a, subset_by_value=(vl, vu))
    assert list(v.count) == [4, 2, 3]


def test_eigh_subset_rejects_upper_and_both_ranges():
    a = np.eye(4)
    with pytest.raises(ValueError):
        L.eigh(a, lower=False, subset_by_index=(0, 1))
    with pytest.raises(ValueError):
        L.eigh(a, subset_by_index=(0, 1), subset_by_value=(0, 1))


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("lower", [True, False])
def test_eigh_generalized(dtype, lower):
    rng = np.random.default_rng(25)
    x = _rand(rng, (BATCH, 6, 6), dtype)
    a = ((x + _h(x)) / 2).astype(dtype)
    b = _hpd(rng, 6, dtype)
    a_stored, b_stored = _strided(_poison(a, lower)), _strided(_poison(b, lower))
    half = np.linalg.inv(np.linalg.cholesky(b.astype(np.complex128)))
    want = np.linalg.eigvalsh(half @ a @ _h(half))
    r = L.eigh(a_stored, b_stored, lower=lower)
    v = r.eigenvectors
    assert list(r.info) == [0, 0, 0]
    _close(r.eigenvalues, want, dtype, scale=10)
    _close(a @ v, b @ v * r.eigenvalues[:, None, :], dtype, scale=100)
    _close(_h(v) @ b @ v, np.broadcast_to(np.eye(6), b.shape), dtype, scale=10)
    _close(L.eigvalsh(a_stored, b_stored, lower=lower), want, dtype, scale=10)
    _close(L.eigvalsh(a, b[0]), L.eigvalsh(a, np.stack([b[0]] * BATCH)), dtype)


def test_eigh_generalized_info_and_refusals():
    rng = np.random.default_rng(26)
    a, b = _hpd(rng, 5, np.float64), _hpd(rng, 5, np.float64)
    b[1] = -b[1]
    info = L.eigh(a, b).info
    assert info[1] > 5 and info[0] == info[2] == 0
    with pytest.raises(ValueError):
        L.eigh(a, b, subset_by_index=(0, 1))
    with pytest.raises(ValueError):
        L.eigh(a, b[:, :4, :4])


# --- SVD ------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("shape", [(6, 4), (4, 6)])
@pytest.mark.parametrize("full", [True, False])
def test_svd_full_and_thin(dtype, shape, full):
    rng = np.random.default_rng(16)
    m, n = shape
    k = min(m, n)
    a = _rand(rng, (BATCH,) + shape, dtype)
    r = L.svd(_strided(a), full_matrices=full)
    assert r.U.shape == (BATCH, m, m if full else k) and r.Vh.shape == (BATCH, n if full else k, n)
    assert list(r.info) == [0, 0, 0]
    _close(r.S, np.linalg.svd(a, compute_uv=False), dtype, scale=10)
    _close((r.U[..., :k] * r.S[:, None, :]) @ r.Vh[:, :k, :], a, dtype, scale=100)
    if full:
        _close(_h(r.U) @ r.U, np.broadcast_to(np.eye(m), (BATCH, m, m)), dtype, scale=100)


@pytest.mark.parametrize("dtype", ALL)
def test_svd_values_only_and_independent_jobs(dtype):
    rng = np.random.default_rng(17)
    a = _rand(rng, (BATCH, 6, 4), dtype)
    want = np.linalg.svd(a, compute_uv=False)
    r = L.svd(a, compute_uv=False)
    assert r.U is None and r.Vh is None and list(r.info) == [0, 0, 0]
    _close(r.S, want, dtype, scale=10)
    r = L.svd(a, jobu="thin", jobvh="none")
    assert r.U.shape == (BATCH, 6, 4) and r.Vh is None
    _close(np.abs(_h(r.U) @ a), np.abs(r.S[:, :, None] * np.linalg.svd(a)[2][:, :4, :]), dtype, scale=100)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("uplo", ["lower", "upper"])
def test_svd_hermitian_uplo_reads_one_triangle(dtype, uplo):
    rng = np.random.default_rng(18)
    spectra = np.array([[-4, -1, 0.5, 2, 3], [1, 2, 3, 4, 5], [-6, -5, 1, 1.5, 8]])
    a = _hermitian_with_spectrum(rng, spectra, dtype)
    r = L.svd(_poison(a, uplo == "lower"), hermitian_uplo=uplo)
    _close(r.S, np.sort(np.abs(spectra), axis=-1)[:, ::-1], dtype, scale=10)
    _close((r.U * r.S[:, None, :]) @ r.Vh, a, dtype, scale=100)


# --- masks, transpose, norms --------------------------------------------------------


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("k", [-1, 0, 2])
def test_triu_tril_match_numpy(dtype, k):
    rng = np.random.default_rng(19)
    a = _rand(rng, (BATCH, 4, 6), dtype)
    np.testing.assert_array_equal(L.triu(_strided(a), k), np.triu(a, k))
    np.testing.assert_array_equal(L.tril(_strided(a), k), np.tril(a, k))


@pytest.mark.parametrize("dtype", REAL)
def test_transpose_real(dtype):
    rng = np.random.default_rng(20)
    a = _rand(rng, (BATCH, 4, 6), dtype)
    np.testing.assert_array_equal(L.transpose(_strided(a)), np.swapaxes(a, -1, -2))


def test_transpose_and_cond_reject_complex():
    a = np.eye(3, dtype=np.complex128)
    with pytest.raises(NotImplementedError):
        L.transpose(a)
    with pytest.raises(NotImplementedError):
        L.cond(a)


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("ord", ["fro", 1, np.inf, "max"])
def test_norm_matches_numpy(dtype, ord):
    rng = np.random.default_rng(21)
    a = _rand(rng, (BATCH, 4, 6), dtype)
    got = L.norm(_strided(a), ord)
    want = np.abs(a).max(axis=(-2, -1)) if ord == "max" else np.linalg.norm(a, ord=ord, axis=(-2, -1))
    assert got.shape == (BATCH,)
    _close(got, want, dtype, scale=10)


@pytest.mark.parametrize("dtype", REAL)
@pytest.mark.parametrize("ord", ["fro", 1, np.inf])
def test_cond_matches_numpy(dtype, ord):
    rng = np.random.default_rng(22)
    a = _rand(rng, (BATCH, 5, 5), dtype) + 3 * np.eye(5, dtype=dtype)
    _close(L.cond(_strided(a), ord), np.linalg.cond(a.astype(np.float64), ord), dtype, scale=100)


@pytest.mark.parametrize("dtype", REAL)
@pytest.mark.parametrize("n", [2, 7, 40])
def test_cond_2_and_norm_2_match_numpy(dtype, n):
    rng = np.random.default_rng(24)
    a = _rand(rng, (BATCH, n, n), dtype) + 3 * np.eye(n, dtype=dtype)
    wide = a.astype(np.float64)
    want = np.linalg.cond(wide, 2)
    np.testing.assert_allclose(L.cond(_strided(a), 2), want, rtol=100 * _tol(dtype) * want.max())
    np.testing.assert_allclose(bl.cond(a), want, rtol=100 * _tol(dtype) * want.max())
    _close(L.norm(a, 2), np.linalg.norm(wide, 2, axis=(-2, -1)), dtype, scale=100)


@pytest.mark.parametrize("dtype", REAL)
def test_cond_2_is_the_symmetric_eigenvalue_ratio(dtype):
    rng = np.random.default_rng(23)
    spectra = np.array([[1, 2, 3, 4], [-8, -1, 0.5, 2], [0.1, 1, 10, 100]])
    a = _hermitian_with_spectrum(rng, spectra, dtype)
    want = np.abs(spectra).max(-1) / np.abs(spectra).min(-1)
    np.testing.assert_allclose(L.cond(a, 2), want, rtol=100 * _tol(dtype))


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("uplo", ["lower", "upper"])
def test_norm_and_cond_of_one_triangle(dtype, uplo):
    full = _hpd(np.random.default_rng(25), 6, dtype)
    half = full.copy()
    half[(slice(None), *(np.triu_indices(6, 1) if uplo == "lower" else np.tril_indices(6, -1)))] = np.nan
    wide = full.astype(np.result_type(dtype, np.float64))
    for ord, name in ((2, "spectral"), (1, "one")):
        want = np.linalg.norm(wide, ord, axis=(-2, -1))
        _close(L.norm(half, ord, hermitian_uplo=uplo), want, dtype, scale=100)
        _close(bl.norm(half, name, uplo=uplo), want, dtype, scale=100)
    want = np.linalg.cond(wide, 2)
    np.testing.assert_allclose(bl.cond(half, uplo=uplo), want, rtol=100 * _tol(dtype) * want.max())
    if dtype in REAL:
        np.testing.assert_allclose(L.cond(half, 2, hermitian_uplo=uplo), want, rtol=100 * _tol(dtype) * want.max())
    with pytest.raises(ValueError):
        bl.cond(half, uplo="both")


# --- shapes and dtypes ------------------------------------------------------------------


def test_batch_shape_follows_the_input():
    rng = np.random.default_rng(24)
    a = _hpd(rng, 4, np.float64, batch=6).reshape(2, 3, 4, 4)
    r = L.eigh(a)
    assert r.eigenvalues.shape == (2, 3, 4) and r.eigenvectors.shape == (2, 3, 4, 4) and r.info.shape == (2, 3)
    _close(r.eigenvalues, np.linalg.eigvalsh(a), np.float64)
    single = L.cholesky(a[0, 0])
    assert single.factor.shape == (4, 4) and np.ndim(single.info) == 0 and single.info == 0
    one = L.inv(a[:1, 0])
    assert one.inverse.shape == (1, 4, 4) and one.info.shape == (1,)
    assert L.norm(a).shape == (2, 3) and np.ndim(L.norm(a[0, 0])) == 0


@pytest.mark.parametrize("dtype", ALL)
def test_one_operand_is_shared_by_the_batch(dtype):
    rng = np.random.default_rng(27)
    a, spd = _rand(rng, (2, 3, 4, 4), dtype), _hpd(rng, 4, dtype)
    one, rhs, vec = _rand(rng, (4, 4), dtype), _rand(rng, (4, 2), dtype), _rand(rng, (4,), dtype)
    many = _rand(rng, (BATCH, 4, 2), dtype)
    _close(L.matmul(a, _strided(one)), a @ one, dtype, scale=10)
    _close(L.matmul(one, many), one @ many, dtype, scale=10)
    _close(L.matvec(a, vec), a @ vec, dtype, scale=10)
    _close(L.matvec(one, many[..., 0]), many[..., 0] @ one.T, dtype, scale=10)
    _close(spd[0] @ L.solve(spd[0], many).x, many, dtype, scale=100)
    _close(spd @ L.solve_spd(spd, vec).x[..., None], np.stack([vec[:, None]] * BATCH), dtype, scale=100)
    tri = np.tril(spd)
    _close(tri[0] @ L.solve_triangular(spd[0], many), many, dtype, scale=100)
    _close(tri @ L.solve_triangular(spd, rhs[:, :1][None].repeat(BATCH, 0)), np.stack([rhs[:, :1]] * BATCH), dtype,
           scale=100)


def test_different_batches_are_still_refused():
    a = np.eye(4)
    with pytest.raises(ValueError, match="batch shapes differ"):
        L.matmul(np.stack([a] * 3), np.stack([a] * 2))
    with pytest.raises(ValueError, match="batch shapes differ"):
        L.matmul(np.stack([a] * 3), a[None])
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        L.matmul(np.stack([a] * 3), a[0])


def test_dtype_promotion():
    a = np.array([[2, 1], [1, 3]])
    assert L.matmul(a, a).dtype == np.float64
    assert L.matmul(a.astype(np.float32), a.astype(np.float64)).dtype == np.float64
    _close(L.solve(a, np.array([1, 2])).x, np.linalg.solve(a, [1, 2]), np.float64)


def test_elementwise_family_is_reexported():
    a = np.arange(6.0).reshape(2, 3)
    np.testing.assert_array_equal(L.add(a, a), 2 * a)
    np.testing.assert_array_equal(L.scale(a, 3.0), 3 * a)
    assert L.multiply is bl.multiply and "linalg" in bl.__all__
