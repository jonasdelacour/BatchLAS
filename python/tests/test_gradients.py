# SPDX-License-Identifier: MIT
"""PyTorch gradients through batchlas.linalg: against finite differences, and against PyTorch's own functions.

On the CPU this needs only PyTorch; the CUDA job has a GPU as well and runs both.
"""

from __future__ import annotations

import os

import pytest

import batchlas as bl

GATE = os.environ.get("BATCHLAS_GATE_PYTHON")  # the CUDA job, which must not skip these
try:
    import torch
except ImportError:
    if GATE:
        raise
    pytest.skip("needs PyTorch", allow_module_level=True)

L = bl.linalg
DOUBLE = [torch.float64, torch.complex128]
ALL = [torch.float32, torch.complex64, *DOUBLE]


@pytest.fixture(params=["cpu", "cuda"])
def where(request):
    """(the device of the tensors, options of the calls)"""
    if request.param == "cuda":
        if not (bl.compiled_features()["has_cuda_backend"] and torch.cuda.is_available()):
            if GATE:
                pytest.fail("no GPU, or a build without CUDA")
            pytest.skip("needs an NVIDIA GPU and a build with CUDA")
        return torch.device("cuda", 0), {}
    try:
        L.triu(torch.eye(2).numpy(), device="cpu")
    except (RuntimeError, bl.BatchLASException) as error:
        pytest.skip(f"this build cannot run on this machine's CPU device: {error}")
    return torch.device("cpu"), {"device": "cpu"}


def _rand(shape, dtype, device, seed=0):
    return torch.randn(shape, dtype=dtype, generator=torch.Generator().manual_seed(seed)).to(device)


def _leaf(shape, dtype, device, seed=0):
    return _rand(shape, dtype, device, seed).requires_grad_()


def _hermitian(x):
    return (x + x.mH) / 2


def _spd(x):
    return x @ x.mH + x.shape[-1] * torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)


def _gradients(loss, *leaves):
    got = torch.autograd.grad(loss, leaves)
    assert all(g.shape == leaf.shape and g.dtype == leaf.dtype and g.device == leaf.device
               for g, leaf in zip(got, leaves))
    return got


def _close(got, want):
    tol = 2e-3 if got[0].dtype in (torch.float32, torch.complex64) else 1e-9
    for g, w in zip(got, want, strict=True):
        assert torch.linalg.vector_norm(w) > 1e-3  # a comparison of zeros proves nothing
        torch.testing.assert_close(g, w, rtol=0, atol=tol * float(w.abs().max()))


def _weigh(result, seed=9):
    """A real loss in which every entry counts differently."""
    return (result * _rand(result.shape, result.dtype, result.device, seed)).sum().real


@pytest.mark.parametrize("dtype", DOUBLE)
@pytest.mark.parametrize("lower", [True, False])
def test_finite_differences(where, dtype, lower):
    device, options = where
    a, b = _leaf((2, 4, 4), dtype, device), _leaf((2, 4, 3), dtype, device, 1)

    def projector(x):  # does not depend on the sign or the phase of the vectors
        values, vectors, _ = L.eigh(_hermitian(x), lower=lower, **options)
        some = vectors[..., :2]
        return values, some @ some.mH

    assert torch.autograd.gradcheck(lambda x: L.cholesky(_spd(x), lower=lower, **options).factor, a)
    assert torch.autograd.gradcheck(projector, a)
    for trans in "ntc":
        assert torch.autograd.gradcheck(lambda x, y: L.solve(x, y, trans=trans, **options).x, (a, b))


@pytest.mark.parametrize("dtype", ALL)
@pytest.mark.parametrize("batch", [(), (3,), (2, 3)])
def test_against_pytorch(where, dtype, batch):
    device, options = where
    a, b = _leaf((*batch, 6, 6), dtype, device), _leaf((*batch, 6, 2), dtype, device, 1)

    for lower in (True, False):
        factor, info = L.cholesky(_spd(a), lower=lower, **options)
        assert info.shape == batch and not info.any()
        want = torch.linalg.cholesky(_spd(a), upper=not lower)
        _close(_gradients(_weigh(factor), a), _gradients(_weigh(want), a))

    def loss(values, vectors):
        return _weigh(values) + _weigh(vectors.abs() ** 2)

    got, want = L.eigh(_hermitian(a), **options), torch.linalg.eigh(_hermitian(a))
    _close(_gradients(loss(got.eigenvalues, got.eigenvectors), a), _gradients(loss(*want), a))

    matrix = _hermitian(a.detach()).requires_grad_()  # a step along the gradient must leave it Hermitian
    gradient, = _gradients(loss(*L.eigh(matrix, **options)[:2]), matrix)
    _close([gradient], [gradient.mH])

    for right in (b, b[..., 0]):
        for trans, op in (("n", a), ("t", a.mT), (2, a.mH)):
            x, info = L.solve(a, right, trans=trans, **options)
            assert x.shape == right.shape and info.shape == batch and not info.any()
            want = torch.linalg.solve(op, right[..., None] if right is not b else b).reshape(right.shape)
            _close(_gradients(_weigh(x), a, b), _gradients(_weigh(want), a, b))


@pytest.mark.parametrize("dtype", DOUBLE)
def test_one_against_a_batch(where, dtype):
    device, options = where
    one, many, vector = (_leaf(shape, dtype, device, seed) for seed, shape in enumerate([(4, 4), (2, 5, 4, 4), (4,)]))
    for a, b in ((one, many), (many, one), (many, vector)):
        x, info = L.solve(a, b, **options)
        assert info.shape == (2, 5)
        want = torch.linalg.solve(a, b if b.ndim > 1 else b.expand(2, 5, 4)[..., None]).reshape(x.shape)
        _close(_gradients(_weigh(x), a, b), _gradients(_weigh(want), a, b))


def test_only_one_operand_needs_gradients(where):
    device, options = where
    a, b = _rand((3, 4, 4), torch.float64, device), _rand((3, 4, 2), torch.float64, device, 1)
    for needs_a in (True, False):
        leaf = (a if needs_a else b).clone().requires_grad_()
        pair = (leaf, b) if needs_a else (a, leaf)
        _close(_gradients(_weigh(L.solve(*pair, **options).x), leaf),
               _gradients(_weigh(torch.linalg.solve(*pair)), leaf))


def test_a_model_learns(where):
    device, options = where
    target, x = _spd(_rand((3, 3), torch.float64, device)), _rand((32, 3), torch.float64, device, 1)
    weights = torch.eye(3, dtype=torch.float64, device=device).requires_grad_()
    optimizer = torch.optim.Adam([weights], lr=0.1)
    want, losses = torch.linalg.solve(target, x.mT), []
    for _ in range(200):
        optimizer.zero_grad()
        loss = ((L.solve(_spd(weights), x.mT, **options).x - want) ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.05 * losses[0]


def test_failed_items_stay_out(where):
    device, options = where
    shift = torch.ones((), dtype=torch.float64, device=device, requires_grad=True)  # shared by the batch
    eye = torch.eye(3, dtype=torch.float64, device=device)
    bad = torch.stack([2 * eye, -5 * eye, 3 * eye])

    factor, info = L.cholesky(bad + shift * eye, **options)
    assert info.tolist() == [0, 1, 0]
    got, = _gradients(factor[info == 0].sum(), shift)
    torch.testing.assert_close(got, 1.5 * (3 ** -0.5 + 4 ** -0.5) * torch.ones_like(got))

    singular = torch.stack([2 * eye, 0 * eye, 3 * eye]) * shift
    x, info = L.solve(singular, eye[0], **options)
    assert info.tolist() == [0, 1, 0]
    got, = _gradients(x[info == 0].sum(), shift)
    torch.testing.assert_close(got, -torch.full_like(got, 1 / 2 + 1 / 3))

    spread = torch.diag(torch.arange(3.0, dtype=torch.float64, device=device))
    broken = torch.stack([spread] * 3) * shift + torch.stack([0 * eye, float("nan") * eye, 0 * eye])
    values, vectors, info = L.eigh(broken, **options)
    assert info.tolist()[::2] == [0, 0] and info[1] != 0
    good = info == 0
    got, = _gradients(values[good].sum() + (vectors[good] ** 2).sum(), shift)
    torch.testing.assert_close(got, torch.full_like(got, 6))


def test_equal_eigenvalues(where):
    device, options = where
    a = (2 * torch.eye(4, dtype=torch.float64, device=device)).requires_grad_()
    got, = _gradients(L.eigh(a, **options).eigenvalues.sum(), a)
    torch.testing.assert_close(got, torch.eye(4, dtype=torch.float64, device=device))


def test_without_gradients(where):
    """A parameter under no_grad, as when a model is evaluated, gives plain tensors."""
    device, options = where
    a = _spd(_rand((2, 4, 4), torch.float32, device)).requires_grad_()
    with torch.no_grad():
        results = (*L.cholesky(a, **options), *L.eigh(a, **options), *L.solve(a, a[..., 0], **options))
    assert all(isinstance(r, torch.Tensor) and r.device == device and not r.requires_grad for r in results)


def test_refused(where):
    device, options = where
    a, c = _leaf((3, 4, 4), torch.float64, device), _leaf((3, 4, 4), torch.complex128, device)
    with pytest.raises(NotImplementedError, match="subset"):
        L.eigh(a, b=a, **options)
    with pytest.raises(NotImplementedError, match="subset"):
        L.eigh(a, subset_by_index=(0, 1), **options)
    with pytest.raises(ValueError, match="one dtype on one device"):
        L.solve(a, c, **options)
    with pytest.raises(ValueError, match="one dtype on one device"):
        L.solve(a, a.detach().cpu().numpy(), **options)
    with pytest.raises(RuntimeError, match="phase"):
        L.eigh(_hermitian(c), **options).eigenvectors.sum().real.backward()
    for result in (L.cholesky(_spd(a), **options)[0], L.eigh(a, **options)[0], L.solve(a, a, **options)[0]):
        with pytest.raises(RuntimeError, match="second derivatives"):
            torch.autograd.grad(result.sum(), a, create_graph=True)
    with pytest.raises((RuntimeError, BufferError), match="detach"):
        L.inv(a, **options)
