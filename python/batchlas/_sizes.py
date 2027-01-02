# SPDX-License-Identifier: MIT
"""Lists of matrices of different sizes for ``batchlas.linalg``.

``takes_sizes(rule)`` wraps a function that takes one padded batch. A list whose matrices differ in
size is sorted into groups of similar size; the rule pads a group so that the added rows and columns
cannot change the answer, calls the function once, and says which part of the results is real.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Iterable

import numpy as np

# A padded group holds sizes down to 1 / _SPREAD of its largest one, on every axis. On an RTX 4090 1.25
# beat 1, 1.5, 2, 4 and no limit in 7 of 10 mixes of sizes; the worst of the other three lost 17% to 1.
_SPREAD = 1.25


def _differ(value: Any) -> bool:
    """Whether ``value`` is a list of matrices or vectors that numpy cannot stack."""
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return False
    shapes = {tuple(np.shape(item)) for item in value}
    return len(shapes) > 1 and () not in shapes


def _items(value: Any, differs: bool, core: int, name: str) -> tuple[list[np.ndarray], bool]:
    """The matrices (``core`` 2) or vectors (1) of an operand, and whether it is one for all items."""
    from .linalg import _on_gpu

    if _on_gpu(value) or (isinstance(value, (list, tuple)) and any(map(_on_gpu, value))):
        raise ValueError(f"{name}: a list of different sizes takes NumPy arrays; pad GPU arrays into one batch")
    if not differs:
        array = np.asarray(value)
        if array.ndim not in (core, core + 1):
            raise ValueError(f"{name} has shape {array.shape}; next to a list of different sizes it needs "
                             f"{core} or {core + 1} dimensions")
        return ([array], True) if array.ndim == core else (list(array), False)
    items = [np.asarray(item) for item in value]
    for index, item in enumerate(items):
        if item.ndim != core:
            raise ValueError(f"{name}[{index}] has shape {item.shape}; expected {core} dimensions")
    return items, False


class _Stack:
    """Items padded with zeros to one shape: at the end, or in front with ``lead``."""

    def __init__(self, items: list[np.ndarray], dtype: np.dtype, lead: bool = False):
        self.rows, self.cols = np.array([item.shape for item in items], np.int32).T
        self.shape = int(self.rows.max()), int(self.cols.max())
        self.lead = lead
        self.group: list[int] = []  # where the items stand in the caller's list
        self.vector = False  # vectors given as one column each
        self.array = np.zeros((len(items),) + self.shape, dtype)
        for shape in {item.shape for item in items}:
            same = [index for index, item in enumerate(items) if item.shape == shape]
            rows, cols = (slice(full - size, full) if lead else slice(size)
                          for full, size in zip(self.shape, shape))
            self.array[same, rows, cols] = np.stack([items[index] for index in same])

    def grow(self, shape: tuple[int, int]) -> None:
        self.array = np.pad(self.array, [(0, 0), *((0, new - old) for new, old in zip(shape, self.shape))])
        self.shape = shape

    def fill(self, values: Any) -> None:
        """Put ``values`` (one per item) on the diagonal of the added block."""
        added = np.minimum(self.shape[0] - self.rows, self.shape[1] - self.cols)
        item, step = np.nonzero(np.arange(self.shape[1]) < added[:, None])
        rows, cols = (step, step) if self.lead else (self.rows[item] + step, self.cols[item] + step)
        values = np.minimum(values, np.finfo(self.array.dtype).max)  # an infinity would mark the item as broken
        self.array[item, rows, cols] = np.broadcast_to(values, len(self.array))[item]

    def diagonal(self) -> np.ndarray:
        return np.diagonal(self.array, axis1=1, axis2=2).real


def _first(lengths: Iterable[int]) -> list[slice]:
    return [slice(length) for length in lengths]


def _last(lengths: Iterable[int], size: int) -> list[slice]:
    return [slice(size - length, size) for length in lengths]


def _row_sums(array: np.ndarray, lower: bool) -> np.ndarray:
    """Sums of the absolute off-diagonal values in each row of a Hermitian matrix, from one triangle."""
    half = np.abs(np.tril(array, -1) if lower else np.triu(array, 1))
    return half.sum(-1) + half.sum(-2)


def _above_spectrum(array: np.ndarray, lower: bool) -> np.ndarray:
    """A value a little above every eigenvalue (Gershgorin), of the size of the matrix itself."""
    sums, diagonal = _row_sums(array, lower), np.diagonal(array, axis1=1, axis2=2).real
    top, size = (diagonal + sums).max(-1, initial=0), (np.abs(diagonal) + sums).max(-1, initial=0)
    return np.where(size == 0, 1, top + size / 8)


class Rule:
    """How one function is padded. ``together``: which shapes may share a call: "any", "side" (all
    wide or none), "offset" (equal rows - columns) or "exact" (equal shapes)."""

    square = False
    vectors = False  # the second operand may be, or is, a vector
    lead = False

    def together(self, options: dict[str, Any]) -> str:
        return "any"

    def check(self, a: tuple[int, ...], b: tuple[int, ...] | None, options: dict[str, Any]) -> str | None:
        """What is wrong with one item's shapes."""
        return None

    def solve(self, call: Callable[..., Any], a: _Stack, b: _Stack | None, options: dict[str, Any]) -> tuple[Any, Any]:
        """What the function returned for one group, and how to cut item i out of each field: a list of
        slices per axis, or None for a field with one number per item."""
        raise NotImplementedError


def _starts(value: Any, letter: str) -> bool:
    """Whether an option such as side="Right" or "r" means the word that starts with ``letter``."""
    return str(value).lower().startswith(letter)


class Product(Rule):
    """matmul, matvec: added zeros add nothing."""

    def __init__(self, vector: bool = False):
        self.vectors = vector

    def _ops(self, options: dict[str, Any]) -> tuple[bool, bool]:
        return (not _starts(options.get("trans" if self.vectors else "trans_a", "n"), "n"),
                not _starts(options.get("trans_b", "n"), "n"))

    def check(self, a, b, options):
        op_a, op_b = self._ops(options)
        if a[0 if op_a else 1] != b[1 if op_b else 0]:
            return "the inner dimensions differ"

    def solve(self, call, a, b, options):
        op_a, op_b = self._ops(options)
        rows, cols = a.cols if op_a else a.rows, b.rows if op_b else b.cols
        if self.vectors:
            return call(a.array, b.array[..., 0], **options), [(_first(rows),)]
        return call(a.array, b.array, **options), [(_first(rows), _first(cols))]


class Zeros(Rule):
    """Functions that give zeros for added zeros. ``cut``: the result's rows and columns, if it is a matrix."""

    def __init__(self, cut: Callable[[_Stack, dict[str, Any]], tuple[Any, Any]] | None):
        self.cut = cut

    def solve(self, call, a, b, options):
        cut = self.cut and tuple(map(_first, self.cut(a, options)))
        return call(a.array, **options), [cut]


class Exact(Rule):
    """Functions whose answer any padding would change, or whose real values it would hide."""

    def __init__(self, vector: bool = False):
        self.vector_result = vector

    def together(self, options):
        return "exact"

    def solve(self, call, a, b, options):
        return call(a.array, **options), [(_first(a.rows),) if self.vector_result else None]


class Identity(Rule):
    """cholesky, inv and the solvers: an added identity block stays an identity block."""

    square = True

    def __init__(self, status: bool = True, second: bool = False):
        self.status, self.vectors = status, second

    def check(self, a, b, options):
        if b is not None and b[1 if _starts(options.get("side", "left"), "r") else 0] != a[0]:
            return "b does not fit a"

    def solve(self, call, a, b, options):
        a.fill(1)
        operands, like = ([a.array], a) if b is None else ([a.array, b.array], b)
        cuts = [(_first(like.rows), [0] * len(like.rows) if like.vector else _first(like.cols))]
        return call(*operands, **options), cuts + [None] * self.status


class Banded(Identity):
    """solve_banded: one row per diagonal, so only columns are added. Cells outside a small matrix lie inside
    the padded one."""

    square = False

    def __init__(self):
        super().__init__(second=True)

    def check(self, a, b, options):
        if a[0] != options["kl"] + options["ku"] + 1:
            return "ab needs one row for each of the l + u + 1 diagonals"
        if b[0] != a[1]:
            return "b does not fit ab"

    def solve(self, call, a, b, options):
        rows, cols = np.ogrid[:a.shape[0], :a.shape[1]]
        size = a.cols[:, None, None]
        a.array[cols + rows - options["ku"] >= size] = 0
        a.array[:, options["ku"]][np.arange(a.shape[1]) >= a.cols[:, None]] = 1
        cuts = (_first(b.rows), [0] * len(b.rows) if b.vector else _first(b.cols))
        return call(a.array, b.array, **options), [cuts, None]


class FromLU(Identity):
    """lu_solve: the added rows stay where they are, so each is its own pivot."""

    def __init__(self):
        super().__init__(status=False, second=True)

    def solve(self, call, a, b, options):
        options = dict(options)
        pivots = options.pop("pivots")
        if not _differ(pivots):
            pivots = np.asarray(pivots)
            if pivots.ndim == 1:
                pivots = [pivots] * (max(a.group) + 1)
        rows = np.tile(np.arange(1, a.shape[0] + 1), (len(a.group), 1))
        for row, index, size in zip(rows, a.group, a.rows):
            own = np.asarray(pivots[index]) if index < len(pivots) else np.empty(0, int)
            if own.shape != (size,):
                raise ValueError(f"item {index}: pivots have shape {own.shape}; expected {(int(size),)}")
            if own.dtype.kind not in "iu":
                raise TypeError(f"pivots must be integers, got {own.dtype}")
            if size and not 1 <= own.min() <= own.max() <= size:
                raise ValueError(f"item {index}: pivots must lie between 1 and {size}")
            row[:size] = own
        return super().solve(lambda a, b, **rest: call(a, rows, b, **rest), a, b, options)


class Determinant(Identity):
    def solve(self, call, a, b, options):
        a.fill(1)
        return call(a.array, **options), [None, None]


class QR(Rule):
    """The first columns of both factors depend on nothing to their right. The added columns only have
    to be nonzero, in rows that exist for any mix of shapes."""

    def check(self, a, b, options):
        if a[0] < a[1]:
            return "qr needs at least as many rows as columns"

    def solve(self, call, a, b, options):
        item, col = np.nonzero(np.arange(a.shape[1]) >= a.cols[:, None])
        a.array[item, col, col] = 1
        cols = _first(a.cols)
        return call(a.array, **options), [(_first(a.rows), cols), (cols, cols)]


class Lstsq(Rule):
    """The added block is an identity, which needs room below a tall matrix and beside a wide one."""

    vectors = True

    def together(self, options):
        return "side"

    def check(self, a, b, options):
        if a[0] != b[0]:
            return "b does not fit a"

    def solve(self, call, a, b, options):
        rows, cols = a.shape
        if a.rows[0] >= a.cols[0]:
            rows = int((a.rows + cols - a.cols).max())
            b.grow((rows, b.shape[1]))
        else:
            cols = int((a.cols + rows - a.rows).max())
        a.grow((rows, cols))
        a.fill(1)
        result = call(a.array, b.array, **options)
        exact = (a.rows <= a.cols)[:, None]  # rounding only
        result = result._replace(residuals=np.where(exact, 0, result.residuals).astype(result.residuals.dtype))
        if b.vector:
            return result._replace(residuals=result.residuals[:, 0]), [(_first(a.cols), [0] * len(a.rows)), None, None]
        return result, [(_first(a.cols), _first(b.cols)), (_first(b.cols),), None]


class LU(Rule):
    """The identity goes in front: behind a tall matrix its rows would be taken as pivots."""

    lead = True

    def together(self, options):
        return "offset"

    def solve(self, call, a, b, options):
        a.fill(1)
        added, steps = a.shape[0] - a.rows, np.minimum(a.rows, a.cols)
        result = call(a.array, **options)
        info = np.where(result.info > 0, result.info - added, result.info)
        result = result._replace(pivots=result.pivots - added[:, None], info=info)
        return result, [(_last(a.rows, a.shape[0]), _last(a.cols, a.shape[1])), (_last(steps, min(a.shape)),), None]


class SVD(Rule):
    """The added singular values lie above the real ones, because zeros would mix with the null space
    of a singular matrix. Without vectors zeros do, for any mix of shapes."""

    @staticmethod
    def _jobs(options: dict[str, Any]) -> tuple[str, str]:
        default = ("all" if options.get("full_matrices", True) else "thin") if options.get("compute_uv", True) else "none"
        first, second = (str(options.get(name) or default).lower()[0] for name in ("jobu", "jobvh"))
        return first, second

    def together(self, options):
        return "any" if self._jobs(options) == ("n", "n") else "offset"

    def solve(self, call, a, b, options):
        count, uplo = np.minimum(a.rows, a.cols), options.get("hermitian_uplo")
        if self.together(options) == "any":
            return call(a.array, **options), [None, (_first(count),), None, None]
        if uplo:
            sums = _row_sums(a.array, _starts(uplo, "l")) + np.abs(a.diagonal())
            size = sums.max(-1, initial=0)
        else:
            values = np.abs(a.array)
            size = np.sqrt(values.sum(-1).max(-1, initial=0)) * np.sqrt(values.sum(-2).max(-1, initial=0))
        a.fill(np.where(size == 0, 1, size * 1.125))
        result = call(a.array, **options)
        left, right = (full if job == "a" else count for job, full in zip(self._jobs(options), (a.rows, a.cols)))
        u = None if result.U is None else (_first(a.rows), _last(left, result.U.shape[-1]))
        vh = None if result.Vh is None else (_last(right, result.Vh.shape[-2]), _first(a.cols))
        return result, [u, (_last(count, min(a.shape)),), vh, None]


class Function(Rule):
    """matrix_function: the added eigenvalue lies among the real ones, so its value cannot dominate."""

    square = True

    def solve(self, call, a, b, options):
        size, diagonal = a.shape[0], a.diagonal()
        if options["function"] == "exp":
            real = np.arange(size) < a.rows[:, None]
            value = np.where(real, diagonal, -np.inf).max(-1, initial=-np.inf)
            value = np.where(a.rows == 0, 0, value)
        else:
            value = np.abs(diagonal).max(-1, initial=0)
            value = np.where(value == 0, _above_spectrum(a.array, options.get("lower", True)), value)
        a.fill(value)
        result = call(a.array, **options)
        info = np.where(result.info > size, result.info - size + a.rows, result.info)
        return result._replace(info=info), [(_first(a.rows), _first(a.cols)), None]


class Eigh(Rule):
    """The added eigenvalues lie above the real ones, so they come last."""

    square = True

    def __init__(self, vectors: bool):
        self.with_vectors = vectors

    def together(self, options):  # an added value could fall inside a range of values
        return "any" if options.get("subset_by_value") is None else "exact"

    def check(self, a, b, options):
        if b is not None and a != b:
            return "b does not fit a"
        subset = options.get("subset_by_index")
        if subset is not None and subset[1] >= a[0]:
            return f"subset_by_index={tuple(subset)} asks for more eigenvalues than it has"

    def solve(self, call, a, b, options):
        lower = options.get("lower", True)
        if b is not None:
            result = self._generalized(call, a, b, options)
        else:
            a.fill(_above_spectrum(a.array, lower))
            result = call(a.array, **options)
        subset = options.get("subset_by_index") is not None or options.get("subset_by_value") is not None
        found = [slice(None)] * len(a.rows) if subset else _first(a.rows)
        cuts = [(found,)] + [(_first(a.rows), found)] * self.with_vectors
        return result, cuts + [None] * (2 * subset or self.with_vectors)

    def _generalized(self, call, a, b, options):
        """No cheap bound holds here, so guess one, look, and solve again what came out above it."""
        b.fill(1)
        size, diagonal = a.shape[0], b.diagonal()
        scale = 1 / np.sqrt(np.where(diagonal > 0, diagonal, 1))
        above = _above_spectrum(a.array * scale[:, :, None] * scale[:, None, :], options.get("lower", True))
        a.fill(above)
        result = call(a.array, b.array, **options)
        fields = [np.asarray(field) for field in (result if isinstance(result, tuple) else (result,))]
        if size:
            last = np.take_along_axis(fields[0], np.maximum(a.rows - 1, 0)[:, None], 1)[:, 0]
            again = (a.rows > 0) & (a.rows < size) & (last >= above * 15 / 16) & np.isfinite(fields[0][:, -1])
            if self.with_vectors:
                again &= fields[2] == 0
            if again.any():
                a.fill(np.where(again, fields[0][:, -1] * 1.25, above))
                second = call(a.array[again], b.array[again], **options)
                fields = [np.array(field) for field in fields]
                for field, new in zip(fields, second if isinstance(second, tuple) else (second,)):
                    field[again] = new
        if not self.with_vectors:
            return fields[0]
        fields[2] = np.where(fields[2] > size, fields[2] - size + a.rows, fields[2])
        return type(result)(*fields)


def _classes(lengths: set[int]) -> dict[int, int]:
    """The largest length of the group that each length belongs to."""
    classes: dict[int, int] = {}
    top = -1
    for length in sorted(lengths, reverse=True):
        if top < 0 or length * _SPREAD < top:
            top = length
        classes[length] = top
    return classes


def _groups(shapes: list[tuple[int, ...]], together: str) -> list[list[int]]:
    """Indices of the items that share a call."""
    if together == "exact":
        keys = {shape: shape for shape in shapes}
    else:
        axes = [_classes(set(lengths)) for lengths in zip(*set(shapes))]
        keys = {shape: tuple(axis[length] for axis, length in zip(axes, shape)) for shape in shapes}
        if together != "any":
            offsets = {shape: shape[0] - shape[1] for shape in keys}
            keys = {shape: (*key, offsets[shape] if together == "offset" else offsets[shape] < 0)
                    for shape, key in keys.items()}
    groups: dict[tuple[int, ...], list[int]] = {}
    for index, shape in enumerate(shapes):
        groups.setdefault(keys[shape], []).append(index)
    return list(groups.values())


def _solve(function: Any, rule: Rule, a: Any, b: Any, differs: tuple[bool, bool], options: dict[str, Any]) -> Any:
    from .linalg import _dtype

    a_items, a_shared = _items(a, differs[0], 2, "a")
    vector, b_items, b_shared = False, None, True
    if b is not None:
        # As without a list: next to a batch of matrices, a 2-D array holds one vector per item.
        looks_vector = np.ndim(b[0]) == 1 if differs[1] else np.ndim(b) <= 2
        vector = rule.vectors and (isinstance(rule, Product) or looks_vector)
        b_items, b_shared = _items(b, differs[1], 1 if vector else 2, "b")
        if vector:
            b_items = [item[:, None] for item in b_items]
    count = max(len(a_items), len(b_items or ()))
    if not a_shared and not b_shared and len(a_items) != len(b_items):
        raise ValueError(f"a has {len(a_items)} matrices and the other operand {len(b_items)}")
    if a_shared:
        a_items = a_items * count
    if b_items and b_shared:
        b_items = b_items * count
    for index, item in enumerate(a_items):
        other = b_items[index].shape if b_items else None
        wrong = "a is not square" if rule.square and item.shape[0] != item.shape[1] else rule.check(
            item.shape, other, options)
        if wrong:
            shapes = f"a {item.shape}" + (f", the other operand {other[:1] if vector else other}" if other else "")
            raise ValueError(f"item {index}: {wrong} ({shapes})")
    dtype = _dtype(*{item.dtype for item in a_items + (b_items or [])})

    fields: list[Any] = []
    kind: Any = None
    shapes = [item.shape + (b_items[index].shape if b_items else ()) for index, item in enumerate(a_items)]
    for group in _groups(shapes, rule.together(options)):
        with np.errstate(all="ignore"):
            left = _Stack([a_items[index] for index in group], dtype, rule.lead)
            right = _Stack([b_items[index] for index in group], dtype) if b_items else None
            left.group = group
            if right:
                right.vector = vector
            result, cuts = rule.solve(function, left, right, options)
        kind = type(result) if isinstance(result, tuple) else None
        parts = result if kind else (result,)
        fields = fields or [None] * len(parts)
        for number, (part, cut) in enumerate(zip(parts, cuts)):
            if part is None:
                continue
            if cut is None:
                if fields[number] is None:
                    fields[number] = np.empty(count, part.dtype)
                fields[number][group] = part
                continue
            fields[number] = fields[number] or [None] * count
            for index, item, *axes in zip(group, part, *cut):
                fields[number][index] = item[tuple(axes)]
    return kind(*fields) if kind else fields[0]


def takes_sizes(rule: Rule, second: str | None = None) -> Any:
    """Lets a function take lists of matrices of different sizes. ``second`` names its other operand."""

    def decorate(function: Any) -> Any:
        signature = inspect.signature(function)

        @functools.wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            if any(isinstance(value, (list, tuple)) for value in (*args, *kwargs.values())):
                options = dict(signature.bind(*args, **kwargs).arguments)
                a, b = options.pop("a"), options.pop(second, None)
                differs = _differ(a), _differ(b)
                if any(differs):
                    return _solve(function, rule, a, b, differs, options)
            return function(*args, **kwargs)

        return call

    return decorate
