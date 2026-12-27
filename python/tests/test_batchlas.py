# SPDX-License-Identifier: MIT
from __future__ import annotations

import numpy as np
import pytest

import batchlas as bl

try:
    import scipy.sparse as sp
except ImportError:  # pragma: no cover - only the sparse tests need SciPy
    sp = None

requires_scipy = pytest.mark.skipif(sp is None, reason="SciPy is required for the sparse wrappers")

# What the library raises when a routine is genuinely absent from this build or device. Anything
# else (a wrong answer, a device fault, a bad argument) must fail the test, not skip it.
#   NotImplementedError       a backend not compiled in, or a dtype a binding does not instantiate
#   "no route for"            batchlas::NoRouteError (vendor-free build, nothing runnable)
#   "subgroup size 32" etc.   a CTA kernel on a device without 32-wide sub-groups
_UNAVAILABLE_MARKERS = (
    "not available in this build",
    "no route for",
    "does not support subgroup size 32",
    "does not offer sub-group size 32",
)


def _is_unavailable(exc: Exception) -> bool:
    if isinstance(exc, NotImplementedError) or type(exc).__name__ == "NoRouteError":
        return True
    return isinstance(exc, RuntimeError) and any(marker in str(exc) for marker in _UNAVAILABLE_MARKERS)


def _skip_if_unavailable(exc: Exception) -> None:
    if _is_unavailable(exc):
        pytest.skip(str(exc))
    raise exc


def _available_device_types() -> set[str]:
    return {
        str(device.get("type", "")).lower()
        for device in bl.available_devices()
        if isinstance(device, dict)
    }


def test_import_surface():
    features = bl.compiled_features()
    assert isinstance(bl.available_backends(), list)
    assert isinstance(bl.available_devices(), list)
    assert isinstance(features, dict)
    assert "backends" in features


def test_gemm_and_out_contract():
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    b = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
    out = np.empty((2, 2), dtype=np.float64)

    result = bl.gemm(a, b, backend="netlib", out=out)

    assert result is out
    np.testing.assert_allclose(out, a @ b)
    np.testing.assert_allclose(a, np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_allclose(b, np.array([[5.0, 6.0], [7.0, 8.0]]))


def test_norm_batch_shape_is_vector():
    batch = np.stack([np.eye(2), 2.0 * np.eye(2)]).astype(np.float64)

    values = bl.norm(batch, "fro")

    assert values.shape == (2,)
    np.testing.assert_allclose(values, np.array([np.sqrt(2.0), np.sqrt(8.0)]))


def test_getrf_getrs_roundtrip():
    a = np.array([[4.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    b = np.array([[1.0], [0.0]], dtype=np.float64)

    lu, pivots = bl.getrf(a, backend="netlib")
    x = bl.getrs(lu, b, pivots, backend="netlib")

    np.testing.assert_allclose(a @ x, b, rtol=1e-10, atol=1e-10)


def test_gemm_heterogeneous_returns_python_list():
    a = [
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        np.array([[2.0, 0.0, 1.0]], dtype=np.float64),
    ]
    b = [
        np.array([[1.0], [2.0]], dtype=np.float64),
        np.array([[1.0], [0.0], [1.0]], dtype=np.float64),
    ]

    result = bl.gemm_heterogeneous(a, b, backend="netlib")

    assert isinstance(result, list)
    assert len(result) == 2
    np.testing.assert_allclose(result[0], a[0] @ b[0])
    np.testing.assert_allclose(result[1], a[1] @ b[1])


@requires_scipy
def test_sparse_spmm_and_transpose():
    a = sp.csr_matrix(np.array([[2.0, 0.0], [1.0, 3.0]], dtype=np.float64))
    b = np.array([[1.0], [2.0]], dtype=np.float64)

    try:
        c = bl.spmm(a, b, backend="auto")
        at = bl.transpose(a)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_allclose(c, a.toarray() @ b)
    np.testing.assert_allclose(at.toarray(), a.toarray().T)


def test_syevx_history_contract():
    a = np.array([[3.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    options = bl.SyevxOptions(iterations=4, store_every=1)

    try:
        values, vectors, history = bl.syevx(
            a,
            1,
            compute_vectors=True,
            options=options,
            backend="auto",
            return_history=True,
        )
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    assert values.shape == (1,)
    assert vectors.shape == (2, 1)
    assert history["best_residual_history"].shape == (4, 1, 1)
    assert history["iterations_done"].shape == (1,)


@requires_scipy
def test_iluk_identity_apply():
    a = sp.csr_matrix(np.eye(3, dtype=np.float64))
    rhs = np.array([[1.0], [2.0], [3.0]], dtype=np.float64)

    try:
        handle = bl.iluk_factorize(a, backend="auto")
        out = bl.iluk_apply(handle, rhs, backend="auto")
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_allclose(out, rhs, rtol=1e-10, atol=1e-10)


@requires_scipy
def test_sparse_syevx_accepts_iluk_preconditioner():
    if "cuda" not in {name.lower() for name in bl.available_backends()}:
        pytest.skip("CUDA backend unavailable")
    if "gpu" not in _available_device_types():
        pytest.skip("GPU device unavailable")

    n = 16
    base = 4.0 * np.eye(n, dtype=np.float64)
    offdiag = -0.25 * np.ones(n - 1, dtype=np.float64)
    base[np.arange(n - 1), np.arange(1, n)] = offdiag
    base[np.arange(1, n), np.arange(n - 1)] = offdiag

    matrices = [sp.csr_matrix(base), sp.csr_matrix(base + 0.1 * np.eye(n, dtype=np.float64))]
    # ILU(k) approximates A^-1, so it is only a valid preconditioner for the
    # smallest eigenpairs; syevx rejects find_largest=True with a preconditioner.
    options = bl.SyevxOptions(iterations=2, extra_directions=1, find_largest=False)

    try:
        handle = bl.iluk_factorize(matrices, backend="cuda", device="gpu")
        values = bl.syevx(
            matrices,
            2,
            compute_vectors=False,
            options=options,
            backend="cuda",
            device="gpu",
            preconditioner=handle,
        )
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    values = np.asarray(values)
    assert values.shape == (2, 2)
    assert np.isfinite(values).all()


def test_gesvd_accepts_hermitian_uplo_for_complex_input():
    a = np.array(
        [
            [2.0 + 0.0j, 1.0 - 2.0j],
            [1.0 + 2.0j, -3.0 + 0.0j],
        ],
        dtype=np.complex64,
    )

    try:
        u, s, vh = bl.gesvd(a, uplo="lower", backend="auto")
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    assert s.shape == (2,)
    assert u.shape == (2, 2)
    assert vh.shape == (2, 2)

    _, ref_s, _ = np.linalg.svd(a, full_matrices=True)
    np.testing.assert_allclose(np.asarray(s), ref_s, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(u) @ np.diag(np.asarray(s)) @ np.asarray(vh), a, rtol=5e-4, atol=5e-4)


def _symmetric_batch(batch: int, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((batch, n, n))
    return (a + a.transpose(0, 2, 1)) / 2.0


def _tridiagonal(d: np.ndarray, e: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.diag(d[i]) + np.diag(e[i], -1) + np.diag(e[i], 1) for i in range(d.shape[0])]
    )


def _gpu_device_or_skip() -> str:
    if "gpu" not in _available_device_types():
        pytest.skip("CTA routines require a GPU with sub-group width 32")
    return "gpu"


def test_beta_requires_an_out_operand():
    a = np.eye(2)
    with pytest.raises(ValueError):
        bl.gemm(a, a, beta=1.0)


def test_gemm_applies_beta_to_the_out_operand():
    rng = np.random.default_rng(0)
    a, b, c = (rng.standard_normal((2, 3, 3)) for _ in range(3))

    got = bl.gemm(a, b, alpha=2.0, beta=0.5, out=c.copy())

    np.testing.assert_allclose(got, 2.0 * (a @ b) + 0.5 * c, rtol=1e-10, atol=1e-10)


def test_gemv_applies_beta_to_the_out_operand():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((2, 3, 3))
    x = rng.standard_normal((2, 3))
    y = rng.standard_normal((2, 3))

    got = bl.gemv(a, x, alpha=2.0, beta=-1.0, out=y.copy())

    expected = 2.0 * np.einsum("bij,bj->bi", a, x) - y
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)


def test_syev_without_eigenvectors_returns_the_full_spectrum():
    a = _symmetric_batch(3, 8, seed=2)

    try:
        values = bl.syev(a, compute_vectors=False)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    assert np.asarray(values).shape == (3, 8)
    np.testing.assert_allclose(np.sort(values, axis=-1), np.linalg.eigvalsh(a), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("name", ["stedc", "steqr", "steqr_cta"])
def test_tridiagonal_solvers_without_eigenvectors(name):
    rng = np.random.default_rng(3)
    d = rng.standard_normal((2, 16))
    e = rng.standard_normal((2, 15))
    reference = np.linalg.eigvalsh(_tridiagonal(d, e))

    try:
        values = getattr(bl, name)(d, e, compute_vectors=False)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_allclose(np.sort(values, axis=-1), reference, rtol=1e-8, atol=1e-8)


def test_syev_two_stage_without_eigenvectors():
    a = _symmetric_batch(2, 48, seed=4)

    try:
        values = bl.syev_two_stage(a, compute_vectors=False)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_allclose(np.sort(values, axis=-1), np.linalg.eigvalsh(a), rtol=1e-8, atol=1e-8)


def test_nested_option_dataclasses_are_accepted():
    a = _symmetric_batch(2, 32, seed=5)
    options = bl.StedcOptions(recursion_threshold=8, leaf_steqr_params=bl.SteqrOptions(max_sweeps=200))

    try:
        values = bl.syev_blocked(a, compute_vectors=False, options=options)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_allclose(np.sort(values, axis=-1), np.linalg.eigvalsh(a), rtol=1e-8, atol=1e-8)


def test_syev_jacobi_cta_matches_reference():
    device = _gpu_device_or_skip()
    a = _symmetric_batch(4, 16, seed=6)

    try:
        values, vectors = bl.syev_jacobi_cta(a, device=device)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_allclose(np.sort(values, axis=-1), np.linalg.eigvalsh(a), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(a @ vectors, vectors * values[:, None, :], rtol=1e-9, atol=1e-9)


def test_syev_jacobi_cta_keeps_relative_accuracy_on_graded_input():
    device = _gpu_device_or_skip()
    rng = np.random.default_rng(7)
    n = 16
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    core = q @ np.diag(np.linspace(1.0, 2.0, n)) @ q.T
    scale = np.diag(np.logspace(0, -8, n))
    a = (scale @ ((core + core.T) / 2.0) @ scale)[None, ...]
    reference = np.linalg.eigvalsh(a)

    try:
        values = bl.syev_jacobi_cta(a, compute_vectors=False, device=device)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    relative = np.abs(np.sort(values, axis=-1) - reference) / np.abs(reference)
    assert relative.max() < 1e-10


def test_syev_variant_support_reports_capabilities():
    a = _symmetric_batch(2, 16, seed=8)

    support = bl.syev_variant_support(a)

    for key in ("device", "is_gpu", "max_sub_group", "cta", "blocked", "two_stage"):
        assert key in support
    assert isinstance(support["cta"], bool)


@pytest.mark.parametrize(
    "call",
    [
        lambda a, device: bl.sytrd_cta(a, device=device),
        lambda a, device: bl.sytrd_blocked(a, block_size=16, device=device),
    ],
)
def test_sytrd_preserves_the_spectrum(call):
    device = _gpu_device_or_skip()
    a = _symmetric_batch(2, 32, seed=9)

    try:
        _, d, e, _ = call(a, device)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    got = np.linalg.eigvalsh(_tridiagonal(np.asarray(d), np.asarray(e)))
    np.testing.assert_allclose(got, np.linalg.eigvalsh(a), rtol=1e-8, atol=1e-8)


def test_two_stage_band_reduction_pipeline():
    device = _gpu_device_or_skip()
    a = _symmetric_batch(2, 64, seed=10)
    kd = 8
    reference = np.linalg.eigvalsh(a)

    try:
        _, ab, _ = bl.sytrd_sy2sb(a, kd, device=device)
        d, e, _ = bl.sytrd_sb2st(ab, kd, block_size=16, device=device)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    assert ab.shape == (2, kd + 1, 64)
    got = np.linalg.eigvalsh(_tridiagonal(np.asarray(d), np.asarray(e)))
    np.testing.assert_allclose(got, reference, rtol=1e-7, atol=1e-7)

    d_alias, e_alias, _ = bl.hetrd_hb2st(ab, kd, block_size=16, device=device)
    np.testing.assert_array_equal(np.asarray(d), np.asarray(d_alias))
    np.testing.assert_array_equal(np.asarray(e), np.asarray(e_alias))

    d_band, e_band, _ = bl.sytrd_band_reduction(
        ab, kd, options=bl.SytrdBandReductionOptions(block_size_seq=[16]), device=device
    )
    got = np.linalg.eigvalsh(_tridiagonal(np.asarray(d_band), np.asarray(e_band)))
    np.testing.assert_allclose(got, reference, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("name", ["gebrd_cta", "gebrd_blocked"])
def test_gebrd_variants_preserve_singular_values(name):
    device = _gpu_device_or_skip()
    rng = np.random.default_rng(11)
    a = rng.standard_normal((2, 16, 16))

    try:
        _, d, e, tauq, taup = getattr(bl, name)(a, device=device)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    assert np.asarray(tauq).shape == (2, 16)
    assert np.asarray(taup).shape == (2, 16)
    bidiagonal = np.stack(
        [np.diag(np.asarray(d)[i]) + np.diag(np.asarray(e)[i], 1) for i in range(2)]
    )
    got = np.sort(np.linalg.svd(bidiagonal, compute_uv=False))[:, ::-1]
    np.testing.assert_allclose(got, np.linalg.svd(a, compute_uv=False), rtol=1e-8, atol=1e-8)


def test_gesvd_cta_reconstructs_the_input():
    device = _gpu_device_or_skip()
    rng = np.random.default_rng(12)
    a = rng.standard_normal((2, 16, 16))

    try:
        u, s, vh = bl.gesvd_cta(a, device=device)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_allclose(
        np.sort(s, axis=-1)[:, ::-1], np.linalg.svd(a, compute_uv=False), rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(u @ (s[:, :, None] * vh), a, rtol=1e-8, atol=1e-8)

    values_only = bl.gesvd_cta(a, compute_vectors=False, device=device)
    np.testing.assert_allclose(np.sort(values_only, axis=-1), np.sort(s, axis=-1), rtol=1e-8, atol=1e-8)


def test_triangular_generator_fills_every_element():
    n = 6
    lower = bl.triangular(n, uplo="lower", diagonal_value=2.0, non_diagonal_value=1.0)

    np.testing.assert_array_equal(lower, np.tril(lower))
    np.testing.assert_array_equal(np.diag(lower), np.full(n, 2.0))
    np.testing.assert_array_equal(lower[np.tril_indices(n, -1)], np.ones(n * (n - 1) // 2))

    upper = bl.triangular(n, uplo="upper", diagonal_value=2.0, non_diagonal_value=1.0)
    np.testing.assert_array_equal(upper, np.triu(upper))
    np.testing.assert_array_equal(upper[np.triu_indices(n, 1)], np.ones(n * (n - 1) // 2))

    batched = bl.triangular(n, batch_size=3, diagonal_value=2.0, non_diagonal_value=1.0)
    assert batched.shape == (3, n, n)
    np.testing.assert_array_equal(batched[0], batched[2])


def test_tridiagonal_solver_handles_batches_consistently():
    rng = np.random.default_rng(13)
    n = 8
    d = rng.standard_normal((1, n))
    e = rng.standard_normal((1, n - 1))
    batched_d = np.repeat(d, 3, axis=0)
    batched_e = np.repeat(e, 3, axis=0)

    try:
        single = bl.tridiagonal_solver(d, e, compute_vectors=False)
        batched = bl.tridiagonal_solver(batched_d, batched_e, compute_vectors=False)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    # Every batch entry solves the same problem, so they must agree with the
    # single-matrix call; a stride bug in the beta buffer shows up here.
    for index in range(3):
        np.testing.assert_allclose(
            np.sort(np.asarray(batched)[index]), np.sort(np.ravel(single)), rtol=1e-8, atol=1e-8
        )


def test_lanczos_without_eigenvectors_runs():
    a = _symmetric_batch(2, 32, seed=14)

    try:
        with pytest.warns(DeprecationWarning, match="syevx"):
            values = bl.lanczos(a, compute_vectors=False)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    assert np.asarray(values).shape == (2, 32)
    assert np.isfinite(np.asarray(values)).all()


# --- elementwise arithmetic (batchlas::linalg) ------------------------------


@pytest.mark.parametrize(
    "op, reference",
    [
        (bl.add, lambda a, b: a + b),
        (bl.subtract, lambda a, b: a - b),
        (bl.multiply, lambda a, b: a * b),
        (bl.divide, lambda a, b: a / b),
    ],
)
def test_elementwise_matches_numpy(op, reference):
    rng = np.random.default_rng(0)
    # Non-square and batched: a shape bug that only shows up off the diagonal
    # would pass unnoticed on square single-batch inputs.
    a = rng.random((4, 3, 5)).astype(np.float64) + 1.0
    b = rng.random((4, 3, 5)).astype(np.float64) + 1.0
    np.testing.assert_allclose(op(a, b), reference(a, b), rtol=1e-12)


def test_elementwise_two_dimensional_keeps_shape():
    a = np.arange(12, dtype=np.float32).reshape(3, 4) + 1.0
    b = np.full((3, 4), 2.0, dtype=np.float32)
    result = bl.add(a, b)
    assert result.shape == (3, 4)
    np.testing.assert_allclose(result, a + b, rtol=1e-6)


def test_multiply_is_hadamard_not_matmul():
    # Square operands make both interpretations shape-valid, so only the values
    # distinguish them.
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    b = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
    np.testing.assert_allclose(bl.multiply(a, b), a * b)
    assert not np.allclose(bl.multiply(a, b), a @ b)


def test_axpby_and_scale():
    rng = np.random.default_rng(1)
    a = rng.random((2, 4, 4)).astype(np.float64)
    b = rng.random((2, 4, 4)).astype(np.float64)
    np.testing.assert_allclose(bl.axpby(2.0, a, -3.0, b), 2.0 * a - 3.0 * b, rtol=1e-12)
    np.testing.assert_allclose(bl.scale(a, 0.25), 0.25 * a, rtol=1e-12)


def test_scale_leaves_the_caller_array_untouched():
    a = np.ones((3, 3), dtype=np.float64)
    original = a.copy()
    bl.scale(a, 5.0)
    np.testing.assert_array_equal(a, original)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_elementwise_supports_all_dtypes(dtype):
    rng = np.random.default_rng(2)
    shape = (3, 3)
    if np.issubdtype(dtype, np.complexfloating):
        a = (rng.random(shape) + 1j * rng.random(shape)).astype(dtype)
        b = (rng.random(shape) + 1j * rng.random(shape)).astype(dtype)
    else:
        a = rng.random(shape).astype(dtype)
        b = rng.random(shape).astype(dtype)
    tol = 1e-6 if np.dtype(dtype).itemsize <= 8 else 1e-12
    np.testing.assert_allclose(bl.multiply(a, b), a * b, rtol=tol)


def test_elementwise_rejects_mismatched_shapes():
    a = np.ones((3, 4), dtype=np.float32)
    b = np.ones((3, 5), dtype=np.float32)
    with pytest.raises(ValueError):
        bl.add(a, b)


def test_elementwise_out_parameter_is_written():
    a = np.ones((2, 2), dtype=np.float64)
    b = np.full((2, 2), 3.0, dtype=np.float64)
    out = np.zeros((2, 2), dtype=np.float64)
    bl.add(a, b, out=out)
    np.testing.assert_allclose(out, a + b)


# ---------------------------------------------------------------------------
# syevx range selection (LAPACK ?syevx's RANGE = 'I' and 'V')
#
# These mirror tests/syevx_tests.cc's range suites. The oracle here is
# numpy.linalg.eigvalsh, which is exactly the "run a full solve on the host,
# sort ascending, then select in plain code" oracle -- trivially correct, which
# is what makes it worth trusting.
# evidence: docs/design/syevx.md#syevx-range-the-host-reference-oracle
# ---------------------------------------------------------------------------


def _tridiag_toeplitz(n: int, diag: float, off: float) -> np.ndarray:
    """Symmetric tridiagonal Toeplitz matrix with a closed-form spectrum.

    Eigenvalues are ``diag + 2*off*cos(j*pi/(n+1))`` for ``j = 1..n``, so both
    the values and the exact count in any interval are known analytically. That
    lets a value-range test place vl and vu in genuine spectral GAPS, where the
    count is unambiguous and cannot move by one under rounding.
    """
    return (
        np.diag(np.full(n, float(diag)))
        + np.diag(np.full(n - 1, float(off)), 1)
        + np.diag(np.full(n - 1, float(off)), -1)
    )


def _toeplitz_eigenvalues(n: int, diag: float, off: float) -> np.ndarray:
    j = np.arange(1, n + 1, dtype=np.float64)
    return np.sort(diag + 2.0 * off * np.cos(j * np.pi / (n + 1)))


def test_syevx_index_range_matches_numpy_oracle():
    n = 16
    a = _symmetric_batch(2, n, seed=21).astype(np.float64)
    il, iu = 5, 8

    try:
        result = bl.syevx_range(a, select="index", il=il, iu=iu, compute_vectors=False)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    # An index range has a statically known count, so m is neigs for every item
    # and nothing can be truncated.
    assert result.capacity == iu - il + 1
    np.testing.assert_array_equal(result.counts, np.full(2, iu - il + 1))
    assert result.truncated is False
    assert result.vectors is None

    for item in range(2):
        expected = np.sort(np.linalg.eigvalsh(a[item]))[il : iu + 1]
        assert result.values[item].shape == (iu - il + 1,)
        np.testing.assert_allclose(result.values[item], expected, rtol=1e-8, atol=1e-8)


def test_syevx_index_range_at_the_top_reproduces_find_largest():
    # A block touching an end must reproduce the extremal answer: normalization
    # turns Extremal into exactly this index block, so a difference here is a
    # bug in the resolver rather than in either solver.
    n = 12
    k = 4
    a = _symmetric_batch(1, n, seed=22).astype(np.float64)

    try:
        largest = bl.syevx(
            a,
            k,
            compute_vectors=False,
            options=bl.SyevxOptions(find_largest=True),
        )
        block = bl.syevx_range(a, select="index", il=n - k, iu=n - 1, compute_vectors=False)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    # find_largest returns DESCENDING; an explicit index range defaults to
    # ascending (LAPACK's order). That asymmetry is the documented contract, so
    # compare after sorting both.
    np.testing.assert_allclose(
        np.sort(np.ravel(np.asarray(largest))),
        np.sort(block.values[0]),
        rtol=1e-8,
        atol=1e-8,
    )


def test_syevx_index_range_with_eigenvectors_satisfies_the_residual():
    n = 12
    il, iu = 3, 6
    a = _symmetric_batch(1, n, seed=23).astype(np.float64)

    try:
        result = bl.syevx_range(a, select="index", il=il, iu=iu, compute_vectors=True)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    values = result.values[0]
    vectors = result.vectors[0]
    assert vectors.shape == (n, iu - il + 1)
    # A*V - V*diag(w) is the only check that catches a selection kernel that
    # picked the right eigenvalues and the wrong columns.
    residual = a[0] @ vectors - vectors * values[np.newaxis, :]
    assert np.abs(residual).max() < 1e-7


def test_syevx_value_range_counts_a_known_spectrum():
    # Boundaries placed in spectral GAPS, so the expected count is exact and
    # cannot move by one under rounding.
    n = 24
    diag, off = 2.0, -1.0
    exact = _toeplitz_eigenvalues(n, diag, off)
    vl = float((exact[7] + exact[8]) / 2.0)
    vu = float((exact[15] + exact[16]) / 2.0)
    expected = exact[8:16]

    a = np.stack([_tridiag_toeplitz(n, diag, off)] * 2)

    try:
        result = bl.syevx_range(a, select="value", neigs=n, vl=vl, vu=vu, compute_vectors=False)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_array_equal(result.counts, np.full(2, len(expected)))
    assert result.truncated is False
    for item in range(2):
        np.testing.assert_allclose(result.values[item], expected, rtol=1e-7, atol=1e-7)


def test_syevx_value_range_empty_interval_reports_zero():
    n = 16
    diag, off = 2.0, -1.0
    exact = _toeplitz_eigenvalues(n, diag, off)
    # Entirely above the spectrum.
    vl = float(exact[-1] + 1.0)
    vu = float(exact[-1] + 2.0)

    a = np.stack([_tridiag_toeplitz(n, diag, off)])

    try:
        result = bl.syevx_range(a, select="value", neigs=n, vl=vl, vu=vu, compute_vectors=False)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_array_equal(result.counts, np.zeros(1, dtype=np.int64))
    assert result.values[0].size == 0
    assert result.truncated is False


def test_syevx_value_range_batch_items_may_disagree_on_the_count():
    # THE test for the per-item count: item 0's entire spectrum sits inside the
    # interval and item 1's sits entirely outside it. Run with eigenvectors,
    # because the failure this catches is stein reorthogonalizing a genuine
    # vector against a garbage neighbour, not a wrong count.
    n = 12
    diag, off = 0.0, -1.0
    inside = _tridiag_toeplitz(n, diag, off)
    outside = _tridiag_toeplitz(n, diag + 100.0, off)
    exact = _toeplitz_eigenvalues(n, diag, off)
    vl = float(exact[0] - 1.0)
    vu = float(exact[-1] + 1.0)

    a = np.stack([inside, outside])

    try:
        result = bl.syevx_range(a, select="value", neigs=n, vl=vl, vu=vu, compute_vectors=True)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_array_equal(result.counts, np.array([n, 0]))
    assert result.values[0].shape == (n,)
    assert result.values[1].size == 0
    assert result.vectors[0].shape == (n, n)
    assert result.vectors[1].shape == (n, 0)
    np.testing.assert_allclose(result.values[0], exact, rtol=1e-7, atol=1e-7)
    residual = inside @ result.vectors[0] - result.vectors[0] * result.values[0][np.newaxis, :]
    assert np.abs(residual).max() < 1e-6


def test_syevx_value_range_overflow_is_reported_not_silently_truncated():
    # capacity 5 against an interval holding 12: m must carry the TRUE count,
    # and the 5 kept must be the 5 LOWEST of the interval.
    n = 24
    diag, off = 2.0, -1.0
    exact = _toeplitz_eigenvalues(n, diag, off)
    vl = float((exact[3] + exact[4]) / 2.0)
    vu = float((exact[15] + exact[16]) / 2.0)
    contained = exact[4:16]
    capacity = 5

    a = np.stack([_tridiag_toeplitz(n, diag, off)])

    try:
        result = bl.syevx_range(
            a, select="value", neigs=capacity, vl=vl, vu=vu, compute_vectors=False
        )
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    np.testing.assert_array_equal(result.counts, np.full(1, len(contained)))
    assert result.truncated is True
    assert result.values[0].shape == (capacity,)
    np.testing.assert_allclose(result.values[0], contained[:capacity], rtol=1e-7, atol=1e-7)


def test_syevx_raw_binding_returns_the_count_array_for_a_range():
    # syevx_range slices; the raw entry point returns the uniform-width buffers
    # plus m, and this pins that shape. w[b, m[b]:] is undefined, so only the
    # first m[b] entries are ever looked at.
    n = 10
    il, iu = 2, 5
    a = _symmetric_batch(3, n, seed=24).astype(np.float64)
    options = bl.SyevxOptions(select="index", il=il, iu=iu)

    try:
        values, counts = bl.syevx(a, iu - il + 1, compute_vectors=False, options=options)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    values = np.asarray(values)
    counts = np.asarray(counts)
    assert values.shape == (3, iu - il + 1)
    assert counts.shape == (3,)
    np.testing.assert_array_equal(counts, np.full(3, iu - il + 1))


def test_syevx_extremal_return_shape_is_unchanged_by_the_range_work():
    # The compatibility claim, asserted rather than assumed: an extremal call
    # gets no count array appended, so no existing caller's unpacking breaks.
    a = _symmetric_batch(2, 8, seed=25).astype(np.float64)

    try:
        values = bl.syevx(a, 3, compute_vectors=False)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    assert isinstance(values, np.ndarray)
    assert values.shape == (2, 3)


def test_syevx_range_rejects_malformed_requests():
    # Pure host-side argument checking in _api.py -- no device needed, so these
    # do not skip on an unavailable backend.
    a = _symmetric_batch(1, 8, seed=26).astype(np.float64)

    with pytest.raises(ValueError):
        bl.syevx_range(a, select="extremal", neigs=2)
    with pytest.raises(ValueError):
        bl.syevx_range(a, select="index", il=1, iu=4, neigs=2)
    with pytest.raises(ValueError):
        bl.syevx_range(a, select="value", vl=0.0, vu=1.0)


def test_syevx_inverted_value_interval_raises():
    # vl >= vu is almost always swapped arguments, and the cost of being wrong
    # is a full O(n^3) reduction that returns nothing, so the C++ validator
    # throws host-side before any device work.
    a = _symmetric_batch(1, 8, seed=27).astype(np.float64)

    try:
        bl.syevx_range(a, select="value", neigs=4, vl=1.0, vu=1.0)
    except (ValueError, RuntimeError):
        return
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)
    pytest.fail("an empty (vl, vu] interval must be rejected")


def test_syev_return_info_reports_a_converged_batch():
    # The default shape must not move -- that is the compatibility claim -- and
    # `return_info=True` must append an int32 array of batch_size entries whose
    # every element is 0 on a batch that converges.
    a = _symmetric_batch(3, 8, seed=41)

    try:
        values = bl.syev(a, compute_vectors=False)
        values_and_info = bl.syev(a, compute_vectors=False, return_info=True)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    assert isinstance(values, np.ndarray), "return_info=False must keep the bare-array shape"

    got_values, info = values_and_info
    assert isinstance(info, np.ndarray)
    assert info.dtype == np.int32
    assert info.shape == (3,)
    np.testing.assert_array_equal(info, np.zeros(3, dtype=np.int32))
    # Asking for status must not perturb the answer.
    np.testing.assert_allclose(np.asarray(got_values), np.asarray(values), rtol=0, atol=0)


def test_gesvd_return_info_appends_without_moving_the_other_outputs():
    a = _symmetric_batch(2, 8, seed=42)

    try:
        u, s, vh = bl.gesvd(a, uplo="lower")
        u2, s2, vh2, info = bl.gesvd(a, uplo="lower", return_info=True)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    # `info` is appended, so u/s/vh keep their positions.
    assert np.asarray(u2).shape == np.asarray(u).shape
    assert np.asarray(vh2).shape == np.asarray(vh).shape
    np.testing.assert_allclose(np.asarray(s2), np.asarray(s), rtol=1e-10, atol=1e-10)
    assert isinstance(info, np.ndarray)
    assert info.dtype == np.int32
    assert info.shape == (2,)
    np.testing.assert_array_equal(info, np.zeros(2, dtype=np.int32))


def test_syevx_return_info_sits_after_the_count_array():
    # syevx's return layout is (values[, vectors][, m][, info][, history]). An
    # extremal request reports no `m`, so the two-element form is (values, info)
    # -- and the without-info call must still be a bare array.
    a = _symmetric_batch(2, 8, seed=43).astype(np.float64)

    try:
        values = bl.syevx(a, 3, compute_vectors=False)
        values_and_info = bl.syevx(a, 3, compute_vectors=False, return_info=True)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    assert isinstance(values, np.ndarray)
    got_values, info = values_and_info
    assert isinstance(info, np.ndarray)
    assert info.dtype == np.int32
    assert info.shape == (2,)
    assert np.asarray(got_values).shape == np.asarray(values).shape


@requires_scipy
def test_syevx_return_info_flags_an_exhausted_iteration_budget():
    # The direction that matters. A test that only ever sees info == 0 cannot
    # tell a working implementation from one that fills the array with zeros --
    # and for syevx it could not tell a correct copy from one that forgot to
    # invert LOBPCG's polarity either (LOBPCG's own flag uses 1 for CONVERGED,
    # the opposite of LAPACK).
    #
    # The input is SPARSE on purpose. `iterations` only caps the iterative
    # routes, and a small dense matrix is answered by the Direct route, where the
    # cap is inert -- a dense version of this test would report universal
    # convergence and look like a passing guard. Sparse always routes to LOBPCG,
    # and Python has no way to pin the algorithm (parse_syevx_params reads
    # "algorithm" as the ORTHOGONALISATION algorithm, not SyevxParams::method).
    n = 32
    base = 4.0 * np.eye(n, dtype=np.float64)
    offdiag = -0.25 * np.ones(n - 1, dtype=np.float64)
    base[np.arange(n - 1), np.arange(1, n)] = offdiag
    base[np.arange(1, n), np.arange(n - 1)] = offdiag
    matrices = [sp.csr_matrix(base), sp.csr_matrix(base + 0.1 * np.eye(n, dtype=np.float64))]
    options = bl.SyevxOptions(
        iterations=1, absolute_tolerance=1e-12, relative_tolerance=1e-12
    )

    try:
        _, info = bl.syevx(matrices, 2, compute_vectors=False, options=options, return_info=True)
    except Exception as exc:  # pragma: no cover - backend/runtime dependent
        _skip_if_unavailable(exc)

    assert np.asarray(info).shape == (2,)
    assert int(np.count_nonzero(info)) > 0, (
        "a single LOBPCG iteration at 1e-12 reported universal convergence; either the "
        "status is not written, or its polarity is inverted"
    )
    assert int(np.min(info)) >= 0, "info is LAPACK-like: 0 or a positive count, never negative"
