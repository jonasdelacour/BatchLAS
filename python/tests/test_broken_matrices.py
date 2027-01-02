# SPDX-License-Identifier: MIT
"""A matrix that cannot be solved gives NaN in its own results only, and a call that makes no sense raises."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import batchlas as bl

linalg = bl.linalg
BATCH, BAD = 3, 1


def _inputs(n: int, dtype: str):
    rng = np.random.default_rng(3)
    a = rng.standard_normal((BATCH, n, n))
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal(a.shape)
    adjoint = a.conj().swapaxes(1, 2)
    general, hermitian, spd = a + 2 * n * np.eye(n), a + adjoint, a @ adjoint + n * np.eye(n)
    return general.astype(dtype), hermitian.astype(dtype), spd.astype(dtype)


def _break(a: np.ndarray, value: float) -> np.ndarray:
    a = a.copy()
    a[BAD, -1, 0] = value
    return a


CALLS = {
    "eigh": lambda g, h, s, x: linalg.eigh(_break(h, x)),
    "eigvalsh": lambda g, h, s, x: (linalg.eigvalsh(_break(h, x)),),
    "eigh_a_b": lambda g, h, s, x: linalg.eigh(h, _break(s, x)),
    "eigvalsh_a_b": lambda g, h, s, x: (linalg.eigvalsh(h, _break(s, x)),),
    "eigh_subset": lambda g, h, s, x: linalg.eigh(_break(h, x), subset_by_index=(0, 1)),
    "solve": lambda g, h, s, x: linalg.solve(_break(g, x), np.ones_like(g)),
    "solve_spd": lambda g, h, s, x: linalg.solve_spd(_break(s, x), np.ones_like(g)),
    "lu_solve": lambda g, h, s, x: (linalg.lu_solve(linalg.lu(_break(g, x)), np.ones_like(g)),),
    "cho_solve": lambda g, h, s, x: (linalg.cho_solve(linalg.cholesky(_break(s, x)), np.ones_like(g)),),
    "inv": lambda g, h, s, x: linalg.inv(_break(g, x)),
    "slogdet": lambda g, h, s, x: linalg.slogdet(_break(g, x)),
    "cholesky": lambda g, h, s, x: linalg.cholesky(_break(s, x)),
    "svd": lambda g, h, s, x: linalg.svd(_break(g, x)),
    "svd_values": lambda g, h, s, x: linalg.svd(_break(g, x), compute_uv=False),
    "matrix_function": lambda g, h, s, x: linalg.matrix_function(_break(s, x), "sqrt"),
}


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("n", [4, 40])
@pytest.mark.parametrize("broken", [np.nan, np.inf])
@pytest.mark.parametrize("name", CALLS)
def test_a_nan_or_infinity_reaches_every_result_of_its_own_item_only(name, broken, n, dtype):
    result = CALLS[name](*_inputs(n, dtype), broken)
    if hasattr(result, "info"):
        assert result.info[BAD] == -1 and not np.delete(result.info, BAD).any()
    checked = 0
    for value in result:
        if value is None or np.asarray(value).dtype.kind not in "fc":
            continue
        checked += 1
        assert np.isnan(value[BAD]).all()
        assert np.isfinite(np.delete(value, BAD, axis=0)).all()
    assert checked


PLAIN_CALLS = {
    "potrf": lambda g, h, s, x: bl.potrf(_break(s, x), return_info=True),
    "gesv": lambda g, h, s, x: bl.gesv(_break(g, x), np.ones_like(g), return_info=True),
    "posv": lambda g, h, s, x: bl.posv(_break(s, x), np.ones_like(g), return_info=True),
    "syev": lambda g, h, s, x: bl.syev(_break(h, x), return_info=True),
    "syev_values": lambda g, h, s, x: bl.syev(_break(h, x), compute_vectors=False, return_info=True),
    "gesvd": lambda g, h, s, x: bl.gesvd(_break(g, x), return_info=True),
    "gesvd_values": lambda g, h, s, x: bl.gesvd(_break(g, x), compute_vectors=False, return_info=True),
    "syevx": lambda g, h, s, x: bl.syevx(_break(h, x), 2, return_info=True),
}


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
@pytest.mark.parametrize("n", [4, 40])
@pytest.mark.parametrize("broken", [np.nan, np.inf])
@pytest.mark.parametrize("name", PLAIN_CALLS)
def test_the_plain_calls_report_a_nan_or_infinity(name, broken, n, dtype):
    info = PLAIN_CALLS[name](*_inputs(n, dtype), broken)[-1]
    assert info.tolist() == [-1 if item == BAD else 0 for item in range(BATCH)]


def test_a_nan_in_the_triangle_that_is_not_read_changes_nothing():
    _, h, s = _inputs(6, "float64")
    h_upper, s_upper = h.swapaxes(1, 2).copy(), s.swapaxes(1, 2).copy()
    h_upper[:, 0, -1] = s_upper[:, 0, -1] = np.nan
    for result in (linalg.eigh(h_upper), linalg.eigh(h_upper, s_upper), linalg.solve_spd(s_upper, h),
                   linalg.cholesky(s_upper)):
        assert all(np.isfinite(value).all() for value in result)


def test_failed_items_without_a_nan_give_nan_too():
    g, _, s = _inputs(5, "float64")
    g[BAD], s[BAD] = 0, -s[BAD]
    for result in (linalg.solve(g, np.ones_like(g)), linalg.inv(g), linalg.solve_spd(s, np.ones_like(s)),
                   linalg.cholesky(s)):
        assert result.info[BAD] > 0
        assert np.isnan(result[0][BAD]).all()
        assert np.isfinite(np.delete(result[0], BAD, axis=0)).all()


@pytest.mark.parametrize("rhs", [0.0, 1.0])
def test_solves_with_failed_factors_give_nan(rhs):
    g, _, s = _inputs(5, "float64")
    g[BAD], s[BAD] = 1, -s[BAD]
    b = np.full_like(g, rhs)
    for x in (linalg.lu_solve(linalg.lu(g), b), linalg.lu_solve(linalg.lu(g), b, trans="t"),
              linalg.cho_solve(linalg.cholesky(s), b)):
        assert np.isnan(x[BAD]).all()
        assert np.isfinite(np.delete(x, BAD, axis=0)).all()


def test_lu_of_a_nan_item_still_has_usable_pivots():
    g, _, _ = _inputs(5, "float64")
    singular = g.copy()
    singular[BAD] = 1
    kept = linalg.lu(singular)  # info > 0 is a finished factorization
    assert kept.info[BAD] > 0 and np.isfinite(kept.lu).all()
    broken = linalg.lu(_break(g, np.nan))
    assert broken.pivots.min() >= 1 and broken.pivots.max() <= 5
    assert np.isnan(broken.lu[BAD]).any()
    assert np.isfinite(np.delete(broken.lu, BAD, axis=0)).all()


def test_a_nan_in_b_reaches_its_own_column_only():
    g, h, s = _inputs(5, "float64")
    b = np.ones((BATCH, 5, 3))
    b[BAD, 2, 1] = np.nan
    for x in (linalg.solve(g, b).x, linalg.solve_spd(s, b).x, linalg.lu_solve(linalg.lu(g), b),
              linalg.cho_solve(linalg.cholesky(s), b)):
        assert np.isnan(x[BAD, :, 1]).any()
        assert np.isfinite(x[BAD][:, [0, 2]]).all()
        assert np.isfinite(np.delete(x, BAD, axis=0)).all()


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_a_nan_is_not_lost_in_a_qr_factorization(dtype):
    a = _break(_inputs(6, dtype)[0], np.nan)
    factors, tau = bl.geqrf(a)
    q = bl.orgqr(factors, tau)
    applied = bl.ormqr(factors, np.ones_like(a), tau, trans="c")
    for value in (factors, q, applied, *linalg.qr(a)):
        assert np.isnan(value[BAD]).any()
        assert np.isfinite(np.delete(value, BAD, axis=0)).all()


def test_svd_of_an_infinite_item_ends():
    # In its own process: LAPACK loops for ever on it.
    code = ("import numpy as np, batchlas; a = np.ones((2, 6, 6)) + np.eye(6); a[1, 5, 0] = np.inf\n"
            "r = batchlas.linalg.svd(a); assert np.isnan(r.S[1]).all() and np.isfinite(r.S[0]).all() and r.info[1] == -1")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize("compute_vectors", [True, False])
def test_syevx_refuses_more_eigenvalues_than_there_are(compute_vectors):
    a = np.diag([1.0, 2.0, 3.0])[None]
    with pytest.raises(ValueError, match="neigs is 5, but an n = 3 matrix"):
        bl.syevx(a, 5, compute_vectors=compute_vectors)
    values = bl.syevx(a, 3, compute_vectors=False)
    np.testing.assert_allclose(np.sort(np.ravel(values)), [1, 2, 3])


@pytest.mark.parametrize("algorithm", ["chol2", "cgs2", "householder"])
def test_ortho_refuses_more_vectors_than_their_length(algorithm):
    wide = np.random.default_rng(0).standard_normal((2, 3, 5))
    with pytest.raises(ValueError, match="5 columns of length 3 cannot be orthonormal"):
        bl.ortho(wide, algorithm=algorithm)
    with pytest.raises(ValueError, match="5 rows of length 3 cannot be orthonormal"):
        bl.ortho(wide.swapaxes(1, 2), trans_a="t", algorithm=algorithm)


def test_ortho_metric_refuses_vectors_of_another_length():
    with pytest.raises(ValueError, match="length 5, those of M 4"):
        bl.ortho_metric(np.ones((1, 5, 2)), np.eye(4)[None, :, :1])
