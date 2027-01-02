# SPDX-License-Identifier: MIT
"""NumPy/SciPy-flavoured front end of the C++ ``batchlas::linalg`` layer.

Every function runs the matching ``batchlas::linalg`` wrapper on the device and
returns NumPy arrays. Conventions:

- **Arrays on an NVIDIA GPU.** Give a PyTorch, JAX or CuPy array that is on the GPU and the call
  runs on that GPU and returns arrays of the same library there; nothing goes through main memory.
  Leave out ``device=``, and give every operand the same dtype. Arrays on
  the CPU come back as NumPy arrays. The elementwise functions below take NumPy arrays only.
- **Training with PyTorch.** ``eigh``, ``solve`` and ``cholesky`` work inside a model, on the GPU and on the CPU:
  ``linalg.solve(a, b).x.sum().backward()``. If some items can fail, leave them out of the loss: ``x[info == 0]``.

- **Batching.** The last two axes are the matrix; any leading axes are the batch
  (``(m, n)``, ``(batch, m, n)`` or ``(b1, b2, m, n)``). Outputs keep the input's
  leading axes, and per-item scalars (``info``, ``count``, ``norm``, ``cond``) have
  exactly the batch shape, so a 2-D input gives a NumPy scalar.
  With two operands, one without batch axes is used for every item of the other.
- **Matrices of different sizes.** Give a list of them, and a list for the second operand:
  ``solve([a3, a5], [b3, b5])``. Each result is then a list too, one array per matrix;
  ``info`` and the other per-item numbers stay one array. Matrices of similar size are padded and
  share a call, so the results can differ from separate calls in the last digits. ``cond``,
  ``eigvals`` and ``subset_by_value`` make one call per size. A list of equal sizes gives one stacked array, as always.
  NumPy arrays only, and not for the elementwise functions.
- **dtypes.** float32, float64, complex64, complex128. Integer and bool input is
  promoted to float64; two operands are promoted to their common dtype.
- **info is always returned.** The C++ layer always fills a per-item status, so
  every factorisation and solve returns a named tuple whose last field is ``info``
  (``0`` = success, ``i > 0`` as LAPACK, ``-1`` = a NaN or an infinity in the matrix) rather
  than raising: one bad item does not discard the rest of the batch. Check it, e.g.
  ``np.all(result.info == 0)``. An item that failed, for example because its matrix holds a NaN
  or is singular, is NaN in every result. ``qr`` cannot fail and has no ``info``; ``slogdet``
  gives sign 0 for a singular item. ``lu_solve`` and ``cho_solve`` return ``x`` alone: ``info``
  came with the factors.
- **Many solves with the same matrices.** Factor them once with ``lu`` or ``cholesky``, then call
  ``lu_solve`` or ``cho_solve`` for every new right-hand side. On a GPU, give ``lu`` or ``cholesky`` a
  PyTorch, JAX or CuPy array, so that the factors stay there; NumPy ones are copied for every call.
- **Triangles.** ``lower=True`` (the default) reads the lower triangle.
- ``backend=`` and ``device=`` mean what they mean everywhere else in ``batchlas``.
- **All graphics cards at once.** ``device="gpus"`` cuts the batch into equal parts, runs one on
  every GPU of the same model as the first, and returns the results in the usual order. It pays off
  when one GPU needs several milliseconds for the batch; below that ``"gpu"`` can be faster. For
  NumPy arrays, and not for the elementwise functions.
- **Batches larger than the GPU's memory.** NumPy arrays that need more than the free memory of an NVIDIA GPU
  are cut into parts that run one after another; the results are the same. Arrays already on a GPU, and the
  elementwise functions, are not cut.
- **Threads.** Calls from several Python threads run at the same time. Each thread keeps its own
  workspace memory on the device.

Elementwise ``add``, ``subtract``, ``multiply``, ``divide``, ``axpby`` and ``scale``
are the top-level functions, re-exported here.
"""

from __future__ import annotations

import functools
import inspect
import itertools
import math
import operator
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, NamedTuple

import numpy as np

from . import _batchlas as _ext
from ._api import (
    _normalize_backend,
    _normalize_device,
    add,
    axpby,
    divide,
    multiply,
    scale,
    subtract,
)
from ._sizes import (
    LU,
    QR,
    SVD,
    Banded,
    Determinant,
    Eigh,
    Exact,
    FromLU,
    Function,
    Identity,
    Lstsq,
    Product,
    Zeros,
    takes_sizes,
)

__all__ = [
    "CholeskyResult",
    "EighResult",
    "EighSubsetResult",
    "EigvalshSubsetResult",
    "InvResult",
    "LUResult",
    "LstsqResult",
    "MatrixFunctionResult",
    "QRResult",
    "SVDResult",
    "SlogdetResult",
    "SolveResult",
    "add",
    "axpby",
    "cho_solve",
    "cholesky",
    "cond",
    "divide",
    "eigh",
    "eigvals",
    "eigvalsh",
    "gram",
    "inv",
    "lstsq",
    "lu",
    "lu_solve",
    "matmul",
    "matrix_function",
    "matvec",
    "multiply",
    "norm",
    "qr",
    "scale",
    "slogdet",
    "solve",
    "solve_banded",
    "solve_spd",
    "solve_triangular",
    "subtract",
    "svd",
    "transpose",
    "tril",
    "triu",
]


class CholeskyResult(NamedTuple):
    factor: np.ndarray
    info: Any


class EighResult(NamedTuple):
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    info: Any


class EighSubsetResult(NamedTuple):
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    count: Any
    info: Any


class EigvalshSubsetResult(NamedTuple):
    eigenvalues: np.ndarray
    count: Any
    info: Any


class SolveResult(NamedTuple):
    x: np.ndarray
    info: Any


class LstsqResult(NamedTuple):
    x: np.ndarray
    residuals: np.ndarray
    info: np.ndarray


class InvResult(NamedTuple):
    inverse: np.ndarray
    info: Any


class MatrixFunctionResult(NamedTuple):
    value: np.ndarray
    info: Any


class QRResult(NamedTuple):
    Q: np.ndarray
    R: np.ndarray


class SlogdetResult(NamedTuple):
    sign: Any
    logabsdet: Any


class SVDResult(NamedTuple):
    U: np.ndarray | None
    S: np.ndarray
    Vh: np.ndarray | None
    info: Any


class LUResult(NamedTuple):
    lu: np.ndarray
    pivots: np.ndarray
    info: Any


_SUPPORTED = (np.float32, np.float64, np.complex64, np.complex128)


def _dtype(*arrays: np.ndarray) -> np.dtype:
    dtype = np.result_type(*arrays)
    if dtype.kind in "biu":
        return np.dtype(np.float64)
    if dtype == np.float16:
        return np.dtype(np.float32)
    if dtype.type not in _SUPPORTED:
        raise TypeError(f"unsupported dtype {dtype}; expected float32, float64, complex64 or complex128")
    return dtype


_GPU_TYPES = (2, 13)  # DLPack's kDLCUDA and kDLCUDAManaged


def _on_gpu(array: Any) -> bool:
    if isinstance(array, np.ndarray) or not hasattr(array, "__dlpack_device__"):
        return False
    try:
        return array.__dlpack_device__()[0] in _GPU_TYPES
    except Exception:  # not on one device DLPack knows, such as a sharded JAX array
        return False


def _asarray(value: Any) -> Any:
    return value if _on_gpu(value) else np.asarray(value)


class _GpuLibrary:
    """Hands GPU arrays to the extension and its results back to the library they came from."""

    def __init__(self, array: Any):
        self.device = _ext._dlpack_device(*map(int, array.__dlpack_device__()))
        if hasattr(array, "__array_namespace__"):
            self.from_dlpack = array.__array_namespace__().from_dlpack
        else:  # torch.Tensor and its subclasses
            roots = (sys.modules.get(cls.__module__.partition(".")[0]) for cls in type(array).__mro__)
            self.from_dlpack = next(m.from_dlpack for m in roots if hasattr(m, "from_dlpack"))

    def load(self, load: Any, array: Any, queue: tuple[str, str], batch_shape: tuple[int, ...]) -> Any:
        return load(array.__dlpack__(stream=1), *queue, batch_shape)  # 1: the default CUDA stream


class _Batched:
    """One operand flattened to the ``(batch, m, n)`` layout the extension takes.

    It is loaded where the call runs: on ``queue``, the extension's ``(backend, device)``. A GPU array
    without batch axes is repeated over ``batch_shape``; _share() does that for NumPy.
    """

    def __init__(self, value: Any, backend: str, device: str | None, dtype: np.dtype | None = None, name: str = "a",
                 batch_shape: tuple[int, ...] = ()):
        array = _asarray(value)
        if array.ndim < 2:
            raise ValueError(f"{name} must have at least 2 dimensions, got shape {tuple(array.shape)}")
        self.gpu = _GpuLibrary(array) if _on_gpu(array) else None
        if self.gpu and device is not None:
            raise ValueError("a call on a GPU array runs on that GPU; leave out device=")
        self.device = self.gpu.device if self.gpu else _normalize_device(device)
        self.queue = _normalize_backend(backend, device), self.device
        if self.gpu:
            self.batch_shape = tuple(array.shape[:-2]) or batch_shape
            if 0 in self.batch_shape:
                raise ValueError(f"{name} has an empty batch")
            self.handle = self.gpu.load(_ext._linalg_from_dlpack, array, self.queue, self.batch_shape)
            return
        array = array.astype(dtype if dtype is not None else _dtype(array), copy=False)
        self.batch_shape = array.shape[:-2]
        if array.ndim > 3:
            array = array.reshape((-1,) + array.shape[-2:])
        if array.ndim == 3 and array.shape[0] == 0:
            raise ValueError(f"{name} has an empty batch")
        self.handle = _ext._linalg_from_numpy(array, *self.queue)

    def out(self, value: Any, core_ndim: int) -> Any:
        if value is None:
            return None
        if self.gpu:
            return self.gpu.from_dlpack(value.reshape(self.batch_shape + value.shape[1:]))
        array = np.asarray(value)
        reshaped = array.reshape(self.batch_shape + array.shape[array.ndim - core_ndim:])
        return reshaped[()] if core_ndim == 0 else reshaped


def _share(a: np.ndarray, b: np.ndarray, b_core: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Repeat an operand without batch axes for every item of the other one."""
    if a.ndim == 2 and b.ndim > b_core:
        a = np.broadcast_to(a, b.shape[:-b_core] + a.shape)
    elif b.ndim == b_core and a.ndim > 2:
        b = np.broadcast_to(b, a.shape[:-2] + b.shape)
    return a, b


def _any_on_gpu(a: Any, b: Any) -> bool:
    on_gpu = _on_gpu(a), _on_gpu(b)
    if any(on_gpu) and (not all(on_gpu) or a.__dlpack_device__()[1] != b.__dlpack_device__()[1]):
        raise ValueError("one operand is on a GPU and the other is not on the same one")
    return any(on_gpu)


def _pair(a: Any, b: Any, backend: str, device: str | None) -> tuple[_Batched, _Batched]:
    if _any_on_gpu(a, b):
        left = _Batched(a, backend, device, None, "a", tuple(b.shape[:-2]))
        right = _Batched(b, backend, device, None, "b", left.batch_shape)
        if left.batch_shape != right.batch_shape:
            raise ValueError(f"batch shapes differ: a {left.batch_shape}, b {right.batch_shape}")
        return left, right
    a_array, b_array = _share(np.asarray(a), np.asarray(b))
    dtype = _dtype(a_array, b_array)
    left = _Batched(a_array, backend, device, dtype, "a")
    right = _Batched(b_array, backend, device, dtype, "b")
    if left.batch_shape != right.batch_shape:
        raise ValueError(f"batch shapes differ: a {left.batch_shape}, b {right.batch_shape}")
    return left, right


def _rhs(a: Any, b: Any, backend: str, device: str | None) -> tuple[_Batched, _Batched, bool]:
    """``b`` as a matrix; a vector right-hand side (1-D, or ``b.ndim == a.ndim - 1``) becomes one column."""
    a_array, b_array = _asarray(a), _asarray(b)
    vector = b_array.ndim in (1, a_array.ndim - 1)
    if vector:
        b_array = b_array[..., None]
    left, right = _pair(a_array, b_array, backend, device)
    return left, right, vector


def _squeeze_column(x: np.ndarray, vector: bool) -> np.ndarray:
    return x[..., 0] if vector else x


@functools.cache
def _gpu_worker(index: int) -> ThreadPoolExecutor:
    """The one thread that calls GPU ``index``: a queue belongs to its thread, so calls reuse it."""
    return ThreadPoolExecutor(1, thread_name_prefix=f"batchlas-gpu-{index}")


def _run_parts(jobs: list[Callable[[], Any]]) -> list[Any]:
    """Run job ``i`` on the thread of GPU ``i``; wait for all of them before raising an error."""
    futures = [_gpu_worker(index).submit(job) for index, job in enumerate(jobs)]
    for future in futures:
        future.exception()
    return [future.result() for future in futures]


class _SharedResults:
    """The result arrays of a split call: every part gets its slice of the same ones, in the order it asks."""

    def __init__(self, count: int):
        self.count = count
        self.arrays: list[np.ndarray] = []
        self.lock = threading.Lock()

    def run(self, function: Any, operands: list[np.ndarray], start: int, stop: int, options: dict[str, Any]) -> Any:
        order = itertools.count()

        def slice_of_next(size: int, dtype: np.dtype) -> np.ndarray:
            per_item = size // (stop - start)
            with self.lock:
                index = next(order)
                if index == len(self.arrays):
                    self.arrays.append(np.empty(per_item * self.count, dtype))
            return self.arrays[index][start * per_item:stop * per_item]

        _ext._make_results_with(slice_of_next)
        try:
            return function(*(array[start:stop] for array in operands), **options)
        finally:
            _ext._make_results_with(None)

    def join(self, parts: list[np.ndarray] | list[None], batch_shape: tuple[int, ...]) -> Any:
        first = parts[0]
        if first is None:
            return None
        whole = next((array for array in self.arrays if all(part.base is array for part in parts)), None)
        if whole is None:
            joined = np.concatenate(parts)
        else:  # the first part starts the array, and the others follow it
            offset = first.__array_interface__["data"][0] - whole.__array_interface__["data"][0]
            joined = np.ndarray((self.count,) + first.shape[1:], first.dtype, whole, offset, first.strides)
        return joined.reshape(batch_shape + joined.shape[1:])


# A call that needs less than this much GPU memory by the estimate below runs whole, without asking how much is free.
_ALWAYS_FITS = 256 << 20
# GPU bytes that a call takes at most for each byte of its operands (and of results larger than those): copies,
# results and workspace. Measured: at most 12.5, svd at n = 1024. Too high only means more parts, and
# parts of 0.2 GB already run at full speed.
_ROOM = 16


def _larger_result(name: str, shapes: list[tuple[int, ...]], options: dict[str, Any]) -> int:
    """Elements per item of the results that can be much larger than the operands."""
    rows, cols = shapes[0]
    if name == "matmul":
        left = cols if _transposed(options.get("trans_a", "n")) else rows
        return left * shapes[1][0 if _transposed(options.get("trans_b", "n")) else 1]
    if name == "gram":
        return (cols if _transposed(options.get("trans", "c")) else rows) ** 2
    if name == "lstsq":
        return cols * math.prod(shapes[1][1:])
    if name == "svd":
        default = "all" if options.get("full_matrices", True) and options.get("compute_uv", True) else "none"
        return sum(size**2 for size, job in ((rows, "jobu"), (cols, "jobvh")) if (options.get(job) or default) == "all")
    return 0


def _transposed(trans: Any) -> bool:
    return not str(trans).lower().startswith("n")


def _items_that_fit(item_bytes: int, count: int, backend: str, device: str | None) -> int:
    """How many of ``count`` items one call on ``device`` can take without running out of GPU memory."""
    if count * item_bytes * _ROOM <= _ALWAYS_FITS:
        return count
    queue = _normalize_backend(backend, device), _normalize_device(device)
    free = _ext._free_gpu_memory(*queue, False)
    if free is None or count * item_bytes * _ROOM <= free:
        return count
    return min(count, max(1, _ext._free_gpu_memory(*queue, True) // (item_bytes * _ROOM)))


def _split_over(devices: list[str | None], function: Any, operands: list[Any], cores: list[int],
                options: dict[str, Any]) -> Any:
    """``function`` on equal parts of the batch, one per device, each cut again where it does not fit in the
    GPU's memory. ``cores``: the matrix or vector axes of each operand."""
    arrays = [np.asarray(operand) for operand in operands]
    batches = {array.shape[:array.ndim - core] for array, core in zip(arrays, cores)} - {()}
    count = int(np.prod(next(iter(batches), (1,))))
    if count < 2 or len(batches) > 1 or any(array.ndim < core for array, core in zip(arrays, cores)):
        return function(*operands, device=devices[0], **options)  # which also reports what is wrong with the operands
    core_shapes = [array.shape[array.ndim - core:] for array, core in zip(arrays, cores)]
    elements = sum(map(math.prod, core_shapes)) + _larger_result(function.__name__, core_shapes, options)
    item_bytes = _dtype(*arrays).itemsize * elements
    fitting = functools.partial(_items_that_fit, item_bytes, backend=options.get("backend", "auto"))
    if len(devices) == 1 and fitting(count, device=devices[0]) >= count:
        return function(*operands, device=devices[0], **options)

    batch_shape = batches.pop()
    flat = [
        np.broadcast_to(array, (count,) + shape) if array.ndim == core else array.reshape((count,) + shape)
        for array, core, shape in zip(arrays, cores, core_shapes)
    ]
    shared = _SharedResults(count)

    def run(device: str | None, start: int, stop: int) -> list[Any]:
        step = fitting(stop - start, device=device)
        return [shared.run(function, flat, first, min(first + step, stop), {**options, "device": device})
                for first in range(start, stop, step)]

    parts = min(len(devices), count)
    cuts = [count * part // parts for part in range(parts + 1)]
    jobs = [functools.partial(run, *job) for job in zip(devices, cuts, cuts[1:])]
    results = list(itertools.chain.from_iterable(_run_parts(jobs) if parts > 1 else [jobs[0]()]))
    if isinstance(results[0], tuple):
        return type(results[0])(*(shared.join(list(field), batch_shape) for field in zip(*results)))
    return shared.join(results, batch_shape)


def _may_be_large(values: Any) -> bool:
    """A quick upper bound on what _split_over() estimates, so that small calls skip the rest."""
    arrays = [value for value in values if isinstance(value, np.ndarray) and value.ndim]
    vectors = len(arrays) > 1 and min(array.ndim for array in arrays) < 3  # perhaps, one for each item
    count = max((math.prod(array.shape[:-1 if vectors else -2]) for array in arrays), default=0)
    side = sum(sum(array.shape[-2:]) for array in arrays)  # no operand or result has more elements than its square
    return count * _ROOM * 2 * side**2 * max((8, *(array.itemsize for array in arrays))) > _ALWAYS_FITS


def _splits(*others: str) -> Any:
    """Gives a function ``device="gpus"``, and cuts a batch that does not fit in the GPU's memory. ``others``
    names its operands besides ``a``."""

    def decorate(function: Any) -> Any:
        signature = inspect.signature(function)

        @functools.wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            device = kwargs.get("device")
            if device != "gpus" and not _may_be_large(itertools.chain(args, kwargs.values())):
                return function(*args, **kwargs)
            options = signature.bind(*args, **kwargs).arguments
            options.pop("device", None)
            names = [name for name in ("a", *others) if options.get(name) is not None]
            operands = [options.pop(name) for name in names]
            if any(map(_on_gpu, operands)):
                if device != "gpus":
                    return function(*args, **kwargs)
                raise ValueError("a call on a GPU array runs on that GPU; leave out device=")
            cores = [1 if name in ("x", "pivots") else 2 for name in names]
            solves = function.__name__.startswith(("solve", "lstsq", "_lu_solve", "_cho_solve", "_solve_banded"))
            if solves and len(operands) > 1 and np.ndim(operands[-1]) in (1, np.ndim(operands[0]) - 1):
                cores[-1] = 1
            devices = [device]
            if device == "gpus":
                gpus = _ext._equal_gpus()
                devices = gpus if len(gpus) > 1 else ["gpu"]
            return _split_over(devices, function, operands, cores, options)

        return call

    return decorate


def _trains(function: Any) -> Any:
    """Sends PyTorch tensors that need gradients to the function of the same name in _gradients.py."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def call(*args: Any, **kwargs: Any) -> Any:
        if not any(getattr(value, "requires_grad", False) is True for value in itertools.chain(args, kwargs.values())):
            return function(*args, **kwargs)
        from . import _gradients

        return getattr(_gradients, function.__name__)(**signature.bind(*args, **kwargs).arguments)

    return call


def _trans(value: Any) -> str:
    return {0: "n", 1: "t", 2: "c"}.get(value, value) if isinstance(value, int) else str(value)


def _same_shape(a: Any, options: dict[str, Any]) -> tuple[Any, Any]:
    return a.rows, a.cols


def _gram_shape(a: Any, options: dict[str, Any]) -> tuple[Any, Any]:
    return (a.rows, a.rows) if str(options.get("trans", "c")).lower().startswith("n") else (a.cols, a.cols)


def _uplo(lower: bool) -> str:
    return "lower" if lower else "upper"


@takes_sizes(Product(), "b")
@_splits("b")
def matmul(
    a: Any,
    b: Any,
    *,
    alpha: Any = 1,
    trans_a: str = "n",
    trans_b: str = "n",
    compute_precision: str = "default",
    backend: str = "auto",
    device: str | None = None,
) -> np.ndarray:
    """``alpha * op(a) @ op(b)`` per item; ``trans_*`` is ``"n"``, ``"t"`` or ``"c"``."""
    left, right = _pair(a, b, backend, device)
    return left.out(
        _ext._linalg_matmul(left.handle, right.handle, alpha, trans_a, trans_b, compute_precision,
                            *left.queue),
        2,
    )


@takes_sizes(Product(vector=True), "x")
@_splits("x")
def matvec(a: Any, x: Any, *, trans: str = "n", backend: str = "auto", device: str | None = None) -> np.ndarray:
    """``op(a) @ x`` per item; ``x`` has the batch shape of ``a`` plus one axis, or either has none."""
    if _any_on_gpu(a, x):
        left = _Batched(a, backend, device, None, "a", tuple(x.shape[:-1]))
        if x.ndim > 1 and tuple(x.shape[:-1]) != left.batch_shape:
            raise ValueError(f"x has shape {tuple(x.shape)}; expected batch shape {left.batch_shape} plus one axis")
        vector = left.gpu.load(_ext._linalg_vector_from_dlpack, x, left.queue, left.batch_shape)
        return left.out(_ext._linalg_matvec(left.handle, vector, trans, *left.queue), 1)
    a_array, x_array = _share(np.asarray(a), np.asarray(x), b_core=1)
    dtype = _dtype(a_array, x_array)
    left = _Batched(a_array, backend, device, dtype)
    if x_array.shape[:-1] != left.batch_shape:
        raise ValueError(f"x has shape {x_array.shape}; expected batch shape {left.batch_shape} plus one axis")
    x_flat = x_array.astype(dtype, copy=False)
    if x_flat.ndim > 2:
        x_flat = x_flat.reshape(-1, x_flat.shape[-1])
    vector = _ext._vector_from_numpy(x_flat)
    return left.out(_ext._linalg_matvec(left.handle, vector, trans, *left.queue), 1)


@takes_sizes(Zeros(_gram_shape))
@_splits()
def gram(a: Any, *, trans: str = "c", backend: str = "auto", device: str | None = None) -> np.ndarray:
    """Gram matrix with both triangles filled: ``a^H a`` (``trans="c"`` or ``"t"``, n x n) or
    ``a a^H`` (``trans="n"``, m x m). Complex input needs the vendor ``herk``."""
    left = _Batched(a, backend, device)
    return left.out(_ext._linalg_gram(left.handle, trans, *left.queue), 2)


@takes_sizes(Identity(status=False, second=True), "b")
@_splits("b")
def solve_triangular(
    a: Any,
    b: Any,
    *,
    lower: bool = True,
    trans: Any = "n",
    unit_diagonal: bool = False,
    side: str = "left",
    alpha: Any = 1,
    backend: str = "auto",
    device: str | None = None,
) -> np.ndarray:
    """``x`` with ``op(a) x = alpha b`` (``side="left"``) or ``x op(a) = alpha b`` (``"right"``).

    Only the ``lower`` triangle of ``a`` is read. ``trans`` is ``"n"``/``"t"``/``"c"`` or SciPy's
    0/1/2. No status: a zero diagonal gives infinities in that item. A vector ``b`` is a column.
    """
    left, right, vector = _rhs(a, b, backend, device)
    x = _ext._linalg_solve_triangular(
        left.handle, right.handle, alpha, side, _uplo(lower), _trans(trans),
        "unit" if unit_diagonal else "non_unit", *left.queue,
    )
    return _squeeze_column(right.out(x, 2), vector)


@_trains
@takes_sizes(Identity())
@_splits()
def cholesky(a: Any, *, lower: bool = True, backend: str = "auto", device: str | None = None) -> CholeskyResult:
    """Cholesky factor (``a = L L^H`` or ``U^H U``), the other triangle zero.

    ``info[b] = i > 0``: the leading minor of order ``i`` is not positive definite.
    """
    left = _Batched(a, backend, device)
    factor, info = _ext._linalg_cholesky(left.handle, _uplo(lower), *left.queue)
    return CholeskyResult(left.out(factor, 2), left.out(info, 0))


def _subset(subset_by_index: Any, subset_by_value: Any, lower: bool) -> dict[str, Any] | None:
    if subset_by_index is None and subset_by_value is None:
        return None
    if subset_by_index is not None and subset_by_value is not None:
        raise ValueError("give subset_by_index or subset_by_value, not both")
    if not lower:
        raise ValueError("a subset reads the lower triangle only; pass lower=True")
    if subset_by_index is not None:
        il, iu = subset_by_index
        return {"select": "index", "il": int(il), "iu": int(iu)}
    vl, vu = subset_by_value
    return {"select": "value", "vl": float(vl), "vu": float(vu)}


def _subset_call(left: _Batched, subset: dict[str, Any], vectors: bool):
    values, vecs, count, info = _ext._linalg_eigh_subset(left.handle, subset, vectors, *left.queue)
    return left.out(values, 1), left.out(vecs, 2), left.out(count, 0), left.out(info, 0)


def _eigh_generalized(a: Any, b: Any, vectors: bool, lower: bool, subset: dict[str, Any] | None,
                      backend: str, device: str | None):
    if subset is not None:
        raise ValueError("a subset is not available for the generalized problem; leave out b or the subset")
    left, right = _pair(a, b, backend, device)
    values, vecs, info = _ext._linalg_eigh_generalized(left.handle, right.handle, vectors, _uplo(lower), *left.queue)
    return left.out(values, 1), left.out(vecs, 2), left.out(info, 0)


@_trains
@takes_sizes(Eigh(vectors=True), "b")
@_splits("b")
def eigh(
    a: Any,
    b: Any = None,
    *,
    lower: bool = True,
    subset_by_index: tuple[int, int] | None = None,
    subset_by_value: tuple[float, float] | None = None,
    backend: str = "auto",
    device: str | None = None,
) -> EighResult | EighSubsetResult:
    """Eigenvalues (ascending) and eigenvectors (columns) of Hermitian ``a``.

    ``subset_by_index=(il, iu)`` (0-based, inclusive) or ``subset_by_value=(vl, vu)``
    (half-open ``(vl, vu]``) runs syevx and returns ``EighSubsetResult``: ``k`` value slots per
    item (``iu - il + 1``, or ``n`` for a value range), of which the first ``count`` are
    found; the rest are NaN and their vector columns zero.

    With ``b`` (Hermitian positive definite) it solves ``a x = lambda b x``, as SciPy's ``eigh(a, b)``:
    the vectors satisfy ``x^H b x = I``, and ``info[i] > n`` marks an item whose ``b`` is not
    positive definite. It takes no subset.
    """
    subset = _subset(subset_by_index, subset_by_value, lower)
    if b is not None:
        return EighResult(*_eigh_generalized(a, b, True, lower, subset, backend, device))
    left = _Batched(a, backend, device)
    if subset is not None:
        return EighSubsetResult(*_subset_call(left, subset, True))
    values, vectors, info = _ext._linalg_eigh(left.handle, _uplo(lower), *left.queue)
    return EighResult(left.out(values, 1), left.out(vectors, 2), left.out(info, 0))


@takes_sizes(Eigh(vectors=False), "b")
@_splits("b")
def eigvalsh(
    a: Any,
    b: Any = None,
    *,
    lower: bool = True,
    subset_by_index: tuple[int, int] | None = None,
    subset_by_value: tuple[float, float] | None = None,
    backend: str = "auto",
    device: str | None = None,
) -> np.ndarray | EigvalshSubsetResult:
    """Eigenvalues of Hermitian ``a``, ascending. The full form returns an array (C++
    ``linalg::eigvalsh`` reports no status), with NaN for an item that failed; a subset returns
    ``EigvalshSubsetResult``. ``b`` as eigh()."""
    subset = _subset(subset_by_index, subset_by_value, lower)
    if b is not None:
        return _eigh_generalized(a, b, False, lower, subset, backend, device)[0]
    left = _Batched(a, backend, device)
    if subset is not None:
        values, _, count, info = _subset_call(left, subset, False)
        return EigvalshSubsetResult(values, count, info)
    return left.out(_ext._linalg_eigvalsh(left.handle, _uplo(lower), *left.queue), 1)


@takes_sizes(Exact(vector=True))
@_splits()
def eigvals(a: Any, *, backend: str = "auto", device: str | None = None) -> np.ndarray:
    """Eigenvalues of general square ``a``, as ``numpy.linalg.eigvals`` but always complex. Their order is
    not specified. Values that were not found, and all of an item with a NaN or an infinity, are NaN.
    For Hermitian ``a`` use ``eigvalsh``, which is faster and more accurate."""
    left = _Batched(a, backend, device)
    return left.out(_ext._linalg_eigvals(left.handle, *left.queue), 1)


@_trains
@takes_sizes(Identity(second=True), "b")
@_splits("b")
def solve(a: Any, b: Any, *, trans: Any = "n", backend: str = "auto", device: str | None = None) -> SolveResult:
    """``x`` with ``op(a) x = b`` by LU with partial pivoting. ``info[b] = i > 0``: ``U[i-1, i-1]``
    is exactly zero and that item's ``x`` is NaN. A vector ``b`` is a column."""
    left, right, vector = _rhs(a, b, backend, device)
    x, info = _ext._linalg_solve(left.handle, right.handle, _trans(trans), *left.queue)
    return SolveResult(_squeeze_column(right.out(x, 2), vector), left.out(info, 0))


@takes_sizes(Identity(second=True), "b")
@_splits("b")
def solve_spd(a: Any, b: Any, *, lower: bool = True, backend: str = "auto", device: str | None = None) -> SolveResult:
    """``x`` with ``a x = b`` for Hermitian positive-definite ``a`` by Cholesky; ``info`` as cholesky()."""
    left, right, vector = _rhs(a, b, backend, device)
    x, info = _ext._linalg_solve_spd(left.handle, right.handle, _uplo(lower), *left.queue)
    return SolveResult(_squeeze_column(right.out(x, 2), vector), left.out(info, 0))


@takes_sizes(Banded(), "b")
@_splits("b")
def _solve_banded(a: Any, b: Any, *, kl: int, ku: int, backend: str = "auto", device: str | None = None) -> SolveResult:
    left, right, vector = _rhs(a, b, backend, device)
    x, info = _ext._linalg_solve_banded(left.handle, right.handle, kl, ku, *left.queue)
    return SolveResult(_squeeze_column(right.out(x, 2), vector), left.out(info, 0))


def solve_banded(l_and_u: tuple[int, int], ab: Any, b: Any, *, backend: str = "auto",
                 device: str | None = None) -> SolveResult:
    """``x`` with ``a x = b`` for banded ``a``, given by its diagonals as in SciPy's ``solve_banded``.

    ``l_and_u = (l, u)`` counts the diagonals below and above the main one; ``(1, 1)`` is tridiagonal and has
    a faster solver. ``ab`` is ``(..., l + u + 1, n)``, the highest diagonal first: ``ab[u + i - j, j] == a[i, j]``.
    The unused corners of ``ab`` are not read. Partial pivoting; ``info`` and a vector ``b`` as solve().
    """
    lower, upper = map(operator.index, l_and_u)
    if min(lower, upper) < 0:
        raise ValueError(f"l_and_u must not be negative, got {(lower, upper)}")
    return _solve_banded(ab, b, kl=lower, ku=upper, backend=backend, device=device)


@takes_sizes(Lstsq(), "b")
@_splits("b")
def lstsq(a: Any, b: Any, *, backend: str = "auto", device: str | None = None) -> LstsqResult:
    """Least squares: the ``x`` that minimises ``|b - a x|``, by QR, for ``a`` (m x n) of full rank. With
    ``m < n``, the shortest ``x`` with ``a x = b``. A vector ``b`` is a column.

    ``residuals`` holds ``|b - a x|**2`` per column of ``b``, 0 for ``m <= n``. ``info[b] = i > 0``: column
    ``i`` of that item (row ``i`` for ``m < n``) depends on the ones before it, and its ``x``
    is meaningless, as it is where ``info`` is -1: that item holds a NaN or an infinity. ``numpy.linalg.lstsq`` uses the SVD instead and also takes such matrices.
    """
    left, right, vector = _rhs(a, b, backend, device)
    x, residuals, info = _ext._linalg_lstsq(left.handle, right.handle, *left.queue)
    return LstsqResult(_squeeze_column(right.out(x, 2), vector), _squeeze_column(right.out(residuals, 1), vector),
                       left.out(info, 0))


@takes_sizes(Identity())
@_splits()
def inv(a: Any, *, backend: str = "auto", device: str | None = None) -> InvResult:
    """Inverse by LU (getrf + getri); ``info`` as solve()."""
    left = _Batched(a, backend, device)
    inverse, info = _ext._linalg_inv(left.handle, *left.queue)
    return InvResult(left.out(inverse, 2), left.out(info, 0))


@takes_sizes(Function())
@_splits()
def matrix_function(a: Any, function: str, *, lower: bool = True, backend: str = "auto",
                    device: str | None = None) -> MatrixFunctionResult:
    """``f(a)`` for Hermitian ``a``: ``"sqrt"``, ``"inv_sqrt"``, ``"exp"`` or ``"inverse"`` as a matrix
    function, not element by element.

    ``info[b] = i`` with ``1 <= i <= n``: ``i`` eigenvalues lie outside the function's domain (negative
    for ``"sqrt"``, not positive for ``"inv_sqrt"``, zero for ``"inverse"``) and are left out of the
    result. ``i > n``: the eigensolver did not converge.
    """
    left = _Batched(a, backend, device)
    value, info = _ext._linalg_matrix_function(left.handle, function, _uplo(lower), *left.queue)
    return MatrixFunctionResult(left.out(value, 2), left.out(info, 0))


@takes_sizes(SVD())
@_splits()
def svd(
    a: Any,
    *,
    full_matrices: bool = True,
    compute_uv: bool = True,
    hermitian_uplo: str | None = None,
    jobu: str | None = None,
    jobvh: str | None = None,
    backend: str = "auto",
    device: str | None = None,
) -> SVDResult:
    """``a = U diag(S) Vh``, ``S`` descending, ``k = min(m, n)`` values per item.

    ``full_matrices`` picks ``"all"`` (U m x m, Vh n x n) or ``"thin"`` (m x k, k x n);
    ``compute_uv=False`` computes values only (U and Vh are None). ``jobu`` / ``jobvh``
    (``"all"``, ``"thin"``, ``"none"``) override either side independently.
    ``hermitian_uplo="lower"``/``"upper"`` treats square ``a`` as Hermitian and reads that triangle.
    """
    default = ("all" if full_matrices else "thin") if compute_uv else "none"
    left = _Batched(a, backend, device)
    u, s, vh, info = _ext._linalg_svd(left.handle, jobu or default, jobvh or default, hermitian_uplo,
                                     *left.queue)
    return SVDResult(left.out(u, 2), left.out(s, 1), left.out(vh, 2), left.out(info, 0))


@takes_sizes(LU())
@_splits()
def lu(a: Any, *, backend: str = "auto", device: str | None = None) -> LUResult:
    """Packed LU factors (L's unit diagonal implicit) and 1-based LAPACK pivots (int64), the
    format ``batchlas.getrs``/``getri`` take. ``info[b] = i > 0``: ``U[i-1, i-1]`` is zero; the
    factors are still complete."""
    left = _Batched(a, backend, device)
    factors, pivots, info = _ext._linalg_lu(left.handle, *left.queue)
    return LUResult(left.out(factors, 2), left.out(pivots, 1), left.out(info, 0))


@takes_sizes(FromLU(), "b")
@_splits("pivots", "b")
def _lu_solve(a: Any, pivots: Any, b: Any, *, trans: Any = "n", backend: str = "auto", device: str | None = None) -> Any:
    on_gpu = _any_on_gpu(a, pivots)
    left, right, vector = _rhs(a, b, backend, device)
    expected = tuple(_asarray(a).shape[:-1])
    rows = _ext._linalg_integers_from_dlpack(pivots.__dlpack__(stream=1), *left.queue) if on_gpu else np.asarray(pivots)
    if rows.shape != expected:
        raise ValueError(f"pivots have shape {rows.shape}; expected {expected}, one per row of every factor")
    if rows.dtype.kind not in "iu":
        raise TypeError(f"pivots must be integers, got {rows.dtype}")
    rows = np.broadcast_to(rows, left.batch_shape + expected[-1:]).reshape(math.prod(left.batch_shape), expected[-1])
    x = _ext._linalg_lu_solve(left.handle, rows, right.handle, _trans(trans), *left.queue)
    return _squeeze_column(right.out(x, 2), vector)


def lu_solve(factors: LUResult | tuple[Any, Any], b: Any, *, trans: Any = "n", backend: str = "auto",
             device: str | None = None) -> np.ndarray:
    """``x`` with ``op(a) x = b`` from ``factors = lu(a)``, without factoring ``a`` again.

    ``factors`` can also be the pair ``(lu, pivots)``; SciPy's 0-based pivots need ``+ 1``. ``b`` and
    ``trans`` as solve(). ``x`` is NaN for an item that ``lu`` reported in ``info``.
    """
    if not isinstance(factors, tuple) or len(factors) < 2:
        raise TypeError("factors must be what lu() returned, or the pair (lu, pivots)")
    return _lu_solve(factors[0], factors[1], b, trans=trans, backend=backend, device=device)


@takes_sizes(Identity(status=False, second=True), "b")
@_splits("b")
def _cho_solve(a: Any, b: Any, *, lower: bool = True, backend: str = "auto", device: str | None = None) -> Any:
    left, right, vector = _rhs(a, b, backend, device)
    x = _ext._linalg_cho_solve(left.handle, right.handle, _uplo(lower), *left.queue)
    return _squeeze_column(right.out(x, 2), vector)


def cho_solve(factor: CholeskyResult | Any, b: Any, *, lower: bool = True, backend: str = "auto",
              device: str | None = None) -> np.ndarray:
    """``x`` with ``a x = b`` from ``factor = cholesky(a)``, without factoring ``a`` again.

    ``factor`` can also be the triangular array alone. Give the same ``lower`` as to cholesky(): only
    that triangle is read, so the other value gives a wrong ``x`` without an error. ``b`` as solve_spd().
    ``x`` is NaN for an item that ``cholesky`` reported in ``info``.
    """
    if isinstance(factor, CholeskyResult):
        factor = factor.factor
    elif isinstance(factor, tuple):
        raise TypeError("factor must be what cholesky() returned or its array; give lower= separately")
    return _cho_solve(factor, b, lower=lower, backend=backend, device=device)


@takes_sizes(Determinant())
@_splits()
def slogdet(a: Any, *, backend: str = "auto", device: str | None = None) -> SlogdetResult:
    """Sign and natural logarithm of ``|det(a)|`` per item, as ``numpy.linalg.slogdet``: the determinant is
    ``sign * exp(logabsdet)``. A singular item gives 0 and ``-inf``; for complex ``a`` the sign has modulus 1."""
    left = _Batched(a, backend, device)
    sign, logabsdet = _ext._linalg_slogdet(left.handle, *left.queue)
    return SlogdetResult(left.out(sign, 0), left.out(logabsdet, 0))


@takes_sizes(QR())
@_splits()
def qr(a: Any, *, backend: str = "auto", device: str | None = None) -> QRResult:
    """``a = Q R`` with orthonormal columns in ``Q`` (m x n) and upper triangular ``R`` (n x n), as
    ``numpy.linalg.qr``; the diagonal of ``R`` can be negative. ``a`` needs at least as many rows as columns."""
    left = _Batched(a, backend, device)
    q, r = _ext._linalg_qr(left.handle, *left.queue)
    return QRResult(left.out(q, 2), left.out(r, 2))


@takes_sizes(Zeros(_same_shape))
@_splits()
def triu(a: Any, k: int = 0, *, device: str | None = None) -> np.ndarray:
    """Copy of ``a`` with everything below diagonal ``k`` zeroed (``numpy.triu``)."""
    left = _Batched(a, "auto", device)
    return left.out(_ext._linalg_triu(left.handle, int(k), left.device), 2)


@takes_sizes(Zeros(_same_shape))
@_splits()
def tril(a: Any, k: int = 0, *, device: str | None = None) -> np.ndarray:
    """Copy of ``a`` with everything above diagonal ``k`` zeroed (``numpy.tril``)."""
    left = _Batched(a, "auto", device)
    return left.out(_ext._linalg_tril(left.handle, int(k), left.device), 2)


@takes_sizes(Zeros(lambda a, options: (a.cols, a.rows)))
@_splits()
def transpose(a: Any, *, device: str | None = None) -> np.ndarray:
    """``a^T`` per item. Real dtypes only: nothing conjugates, so complex raises NotImplementedError."""
    left = _Batched(a, "auto", device)
    return left.out(_ext._linalg_transpose(left.handle, left.device), 2)


def _norm_name(ord: Any) -> str:
    if ord is None or ord == "fro":
        return "fro"
    if ord in (1, "1", "one"):
        return "one"
    if ord in (np.inf, "inf"):
        return "inf"
    if ord in (2, "2", "spectral"):
        return "spectral"
    if ord == "max":
        return "max"
    raise ValueError(f"unsupported ord {ord!r}; expected 'fro', 1, inf, 2 or 'max'")


@takes_sizes(Zeros(None))
@_splits()
def norm(a: Any, ord: Any = "fro", *, hermitian_uplo: str | None = None, device: str | None = None) -> Any:
    """Per-item matrix norm: ``"fro"``, ``1`` (max column sum), ``inf`` (max row sum), ``2`` or ``"max"``.

    ``hermitian_uplo="lower"``/``"upper"`` treats square ``a`` as Hermitian and reads only that triangle.
    """
    left = _Batched(a, "auto", device)
    return left.out(_ext._linalg_norm(left.handle, _norm_name(ord), hermitian_uplo, left.device), 0)


@takes_sizes(Exact())
@_splits()
def cond(a: Any, ord: Any = "fro", *, hermitian_uplo: str | None = None, backend: str = "auto",
         device: str | None = None) -> Any:
    """Per-item ``||a|| * ||a^-1||`` (real dtypes). ``ord=2`` is the ratio of the largest to
    the smallest singular value, as in NumPy. ``hermitian_uplo`` as in ``norm``."""
    left = _Batched(a, backend, device)
    return left.out(_ext._linalg_cond(left.handle, _norm_name(ord), hermitian_uplo, *left.queue), 0)
