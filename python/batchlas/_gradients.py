# SPDX-License-Identifier: MIT
"""Gradients of ``batchlas.linalg`` for PyTorch. linalg.py imports this module, and so PyTorch, only
when an operand is a tensor that needs gradients.

The gradients follow PyTorch's conventions: for a Hermitian operand, of which one triangle is read,
the gradient is Hermitian, and for a complex one it is that of the real and imaginary parts.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import torch
from torch.autograd import Function

from . import linalg


def _run(function: Any, *tensors: torch.Tensor, **options: Any) -> Any:
    """``function`` of tensors, with its results as tensors on the same device, also on the CPU."""
    given = [tensor.detach().resolve_conj().resolve_neg() for tensor in tensors]
    if given[0].device.type != "cpu":
        return function(*given, **options)
    result = function(*(tensor.numpy() for tensor in given), **options)
    if isinstance(result, tuple):
        return tuple(torch.from_numpy(np.asarray(field)) for field in result)
    return torch.from_numpy(result)


def _for_used_items(gradient: torch.Tensor, *incoming: torch.Tensor | None) -> torch.Tensor:
    """0 for an item whose results the loss leaves out. Without this, the NaN of one failed item would
    reach every parameter that the batch shares."""
    used = [(g != 0).any(-1).any(-1) for g in incoming if g is not None]
    return torch.where(torch.stack(used).any(0)[..., None, None], gradient, 0)


def _first_derivative_only(backward: Any) -> Any:
    """PyTorch's once_differentiable lets a loss with a constant gradient through, with a wrong second derivative."""

    @functools.wraps(backward)
    def call(ctx: Any, *incoming: Any) -> Any:
        if torch.is_grad_enabled():
            raise RuntimeError("batchlas.linalg has no second derivatives: leave out create_graph=True")
        return backward(ctx, *incoming)

    return call


class _Cholesky(Function):
    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, lower: bool, options: dict[str, Any]) -> Any:
        factor, info = _run(linalg.cholesky, a, lower=lower, **options)
        ctx.save_for_backward(factor)
        ctx.mark_non_differentiable(info)
        ctx.lower, ctx.options = lower, options
        return factor, info

    @staticmethod
    @_first_derivative_only
    def backward(ctx: Any, grad: torch.Tensor, _: Any) -> Any:
        factor, = ctx.saved_tensors
        low, grad_low = (factor, grad) if ctx.lower else (factor.mH, grad.mH)
        half = (low.mH @ grad_low).tril()
        half.diagonal(dim1=-2, dim2=-1).mul_(0.5)
        x = _run(linalg.solve_triangular, low, (half + half.mH) / 2, trans="c", **ctx.options)
        x = _run(linalg.solve_triangular, low, x, side="right", **ctx.options)
        return _for_used_items(x, grad), None, None


def cholesky(a: torch.Tensor, lower: bool = True, **options: Any) -> linalg.CholeskyResult:
    return linalg.CholeskyResult(*_Cholesky.apply(a, lower, options))


class _Eigh(Function):
    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, options: dict[str, Any]) -> Any:
        values, vectors, info = _run(linalg.eigh, a, **options)
        ctx.save_for_backward(values, vectors)
        ctx.mark_non_differentiable(info)
        ctx.set_materialize_grads(False)  # equal eigenvalues are fine for a loss without the vectors
        return values, vectors, info

    @staticmethod
    @_first_derivative_only
    def backward(ctx: Any, grad_values: torch.Tensor | None, grad_vectors: torch.Tensor | None, _: Any) -> Any:
        values, vectors = ctx.saved_tensors
        if grad_vectors is None:
            if grad_values is None:
                return None, None
            gradient = (vectors * grad_values[..., None, :]) @ vectors.mH
            return _for_used_items(gradient, grad_values[..., None]), None
        inner = vectors.mH @ grad_vectors
        if inner.is_complex():
            turn = inner.diagonal(dim1=-2, dim2=-1).imag.abs()
            if (turn > 1e-2 * torch.linalg.vector_norm(grad_vectors, dim=-2)).any():
                raise RuntimeError("eigh: the loss depends on the phase of the complex eigenvectors, which is "
                                   "arbitrary, so it has no gradient")
        inner = (inner - inner.mH) / 2 / (values[..., None, :] - values[..., None])
        inner.diagonal(dim1=-2, dim2=-1).copy_(torch.zeros_like(values) if grad_values is None else grad_values)
        gradient = vectors @ inner @ vectors.mH
        return _for_used_items(gradient, None if grad_values is None else grad_values[..., None], grad_vectors), None


def eigh(a: torch.Tensor, b: Any = None, subset_by_index: Any = None, subset_by_value: Any = None,
         **options: Any) -> linalg.EighResult:
    if b is not None or subset_by_index is not None or subset_by_value is not None:
        raise NotImplementedError("eigh: no gradients with b or a subset; give tensors without gradients (detach())")
    return linalg.EighResult(*_Eigh.apply(a, options))


class _Solve(Function):
    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, b: torch.Tensor, trans: str, options: dict[str, Any]) -> Any:
        factors, pivots, info = _run(linalg.lu, a, **options)
        x = _run(linalg._lu_solve, factors, pivots, b, trans=trans, **options)
        info = info.expand(x.shape[:-2]).clone()  # one matrix for many right-hand sides
        ctx.save_for_backward(factors, pivots, x)
        ctx.mark_non_differentiable(info)
        ctx.plain, ctx.options = trans.lower().startswith("n"), options
        return x, info

    @staticmethod
    @_first_derivative_only
    def backward(ctx: Any, grad: torch.Tensor, _: Any) -> Any:
        factors, pivots, x = ctx.saved_tensors
        grad_b = _run(linalg._lu_solve, factors, pivots, grad, trans="c" if ctx.plain else "n", **ctx.options)
        grad_b = _for_used_items(grad_b, grad)
        grad_a = None
        if ctx.needs_input_grad[0]:
            grad_a = -(grad_b @ x.mH if ctx.plain else x @ grad_b.mH)
            grad_a = _for_used_items(grad_a, grad)
        return grad_a, grad_b, None, None  # PyTorch sums over the batch for an operand that it shares


def solve(a: torch.Tensor, b: torch.Tensor, trans: Any = "n", **options: Any) -> linalg.SolveResult:
    same = all(isinstance(operand, torch.Tensor) for operand in (a, b)) and (a.dtype, a.device) == (b.dtype, b.device)
    if not same:
        raise ValueError("solve: for gradients, a and b must be PyTorch tensors of one dtype on one device")
    vector = b.ndim in (1, a.ndim - 1)
    if vector:
        b = (b.expand(a.shape[:-1]) if b.ndim == 1 else b)[..., None]
    trans = linalg._trans(trans)
    flip = a.is_complex() and trans.lower() in ("t", "trans", "transpose")  # a^T x = b is a^H conj(x) = conj(b)
    x, info = _Solve.apply(a, b.conj() if flip else b, "c" if flip else trans, options)
    x = x.conj().resolve_conj() if flip else x
    return linalg.SolveResult(x[..., 0] if vector else x, info)
