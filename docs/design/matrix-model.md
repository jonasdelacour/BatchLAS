# Matrix model {#design_matrix_model}

> **Status:** current

Entry points take a `MatrixView`: a pointer, shape, leading dimension and batch stride over memory
the caller owns. `Matrix` owns memory and is a `MatrixView` of it. `KernelMatrixView` is the struct a
kernel captures. The user contract is in [the C++ API guide](../cpp-api.md#column-major-always);
implementation checks in [runtime internals](runtime-internals.md#runtime-internals-matrix-layout-checks).

## Matrix model: column-major storage

Dense storage is column-major, as in LAPACK and the vendor libraries, so view pointers, `ld` and
stride pass to vendor kernels unchanged. There is no row-major `Matrix`: adopt a row-major buffer packed and convert it with
`to_column_major()`, or swap the operands of a `gemm`, \f$C^T = B^T A^T\f$.

## Matrix model: the element address and its 64-bit batch term

Element \f$(i, j)\f$ of item \f$b\f$ is at \f$\mathtt{data}[\,b \cdot \mathtt{stride} + j \cdot \mathtt{ld} + i\,]\f$.
`rows`, `cols`, `ld`, `stride` and `batch_size` are `int`, but every accessor (including `batch_item`)
evaluates the batch term in `int64_t`. A \f$512 \times 512\f$ `float` item has `stride == 262144`, so the product
wraps in `int` at \f$b = 8192\f$. The in-item offset cannot overflow for an allocatable matrix.

> **Note:** debug asserts must compare in `int64_t`. An `int` index has already wrapped, and a negative
> one converted to `size_t` passes the check (`VectorView::at`).

## Matrix model: how ld and stride resolve

`0` means packed:

| Argument | `0` resolves to | Constraint |
| --- | --- | --- |
| `ld` | `rows` | resolved `ld >= rows` |
| `stride` | resolved `ld * cols` | `Matrix`: resolved `stride >= ld * cols` |

- The stride resolves against the **resolved** `ld`.
- `stride = 0` is not a broadcast. A `batch_size > 1` view over one matrix reads past the buffer.
- `Matrix(rows, cols, batch, ld, stride)` allocates `stride * batch` elements; the copying constructor packs the copy.

## Matrix model: what each constructor validates

Every rejection throws `batchlas::invalid_argument` (@ref design_error_model).

- `Matrix` rejects negative arguments, resolved `ld < rows` and resolved `stride < ld * cols`.
- The copying forms also reject null data, non-positive extents and a `Span` shorter than the layout.
- `MatrixView` rejects negative arguments and resolved `ld < rows`. It accepts null data, zero extents and `stride < ld * cols`: shape-only
  views go to the `*_buffer_size` queries.

The `ld < rows` check catches an argument-order trap: `MatrixView<float> V(p, n, n, batch)` means `ld = batch`.

## Matrix model: owning Matrix versus MatrixView

- `Matrix<T, F>` owns a USM-shared `UnifiedVector<T>`, copies deeply, and frees on destruction.
  Factories (`Identity`, `Random`, `Zeros`, ...) wait before returning, so the host can read elements.
- `MatrixView<T, F>` aliases caller memory and must not outlive it, including in-flight kernels. A view
  over `sycl::malloc_device` memory is not host-dereferenceable.
- Queue-less helpers run on `Device::default_device_for<T>()`: the default device, or the first CPU for double on a GPU without fp64.

## Matrix model: the pointer array and sliced views

Pointer-array vendor calls (cuBLAS `*Batched`) need one base pointer per item. A `Matrix` with
`batch_size > 1` allocates that array; `data_ptrs(ctx)` refills it from the view and waits. A sliced
view inherits its parent's array, which holds the **unsliced** addresses until `data_ptrs(ctx)` is
called on the slice. Fill it for the view immediately before the call.

## Matrix model: KernelMatrixView, the device-side view

`KernelMatrixView<T, F>` is an aggregate of raw pointers and `int` extents, built by `kernel_view()` and
passed by value, with no ownership or backend handle.

- Dense `operator()(i, j, b)` computes the address above. Its checks are debug asserts only.
- CSR `get(i, j, b)` searches row \f$i\f$ linearly and returns zero for an absent entry.
- Host slices throw `batchlas::invalid_argument` for an empty slice and `batchlas::out_of_range` past a dimension.

## Matrix model: heterogeneous batches

Per-item **active extents** (`Matrix::set_active_dims`, `MatrixView::with_active_dims`) give item
\f$b\f$ a leading `active_rows[b] x active_cols[b]` block. `ld` and `stride` are unchanged. `rows()` and
`cols()` report capacity; `rows(b)` and `cols(b)` report the active extents.

## Matrix model: CSR storage and the nnz capacity

Per item, CSR stores `rows + 1` offsets (`offset_stride`) and values and column indices (`matrix_stride`).

`nnz()` is a per-item **capacity**, the largest item's count, because vendor SpMM descriptors take one count for a strided batch. Use `nnz(b)`
for an item's count.

## Matrix model: strong types for positional integers

CSR `Matrix(rows, cols, nnz)` and dense `Matrix(rows, cols, batch)` take the same third `int`, so the CSR count is `NonZeros{nnz}` and the bare-`int`
overload is deleted. `Vector` takes `Stride{}` and `Inc{}` for the same reason. The tags do not convert back to `int`.

## Matrix model: vectors, inc and stride

Entry \f$i\f$ of item \f$b\f$ is at \f$b \cdot \mathtt{stride} + i \cdot \mathtt{inc}\f$; `stride = 0` means
`size * inc`. A matrix row is a `VectorView` with `inc = ld`; a column has `inc = 1`.

## Matrix model: Span and UnifiedVector

`Span<T>` is the 1-D argument type (eigenvalues, pivots, `tau`, `info`, workspace). Its single-element
constructor `Span(T&)` is `explicit`: an implicit one let `syev(q, A, W[i * n], ...)` compile and overrun the caller's array.
`UnifiedVector<T>` is the owning USM-shared array behind `Matrix` and `Vector`. It reallocates on growth, which invalidates earlier spans.

## Matrix model: USM hints need the caller's Queue

Advice calls (`set_access_device`, `prefetch`, ...) on `Matrix`/`MatrixView` take a mandatory
`const Queue&`. A default `Queue` is on `Device::default_device()`, the wrong device in a multi-GPU
process.

## Matrix model: open debts

- `MatrixView::transpose(ctx, conjugate)` is declared but not defined. A call fails to link.
- `fill_triangular_random` and `fill_tridiag_toeplitz` address items as packed \f$n \times n\f$, ignoring `ld`
  and `stride`. `fill_triangular_random` seeds by position, so every item gets the same matrix.
- `fill_random` writes all of `data()`, padding included, so on a sub-block view it writes neighbours.
