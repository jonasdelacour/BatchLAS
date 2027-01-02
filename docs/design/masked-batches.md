# Masked batches {#design_masked_batches}

> **Status:** current · every native family honours the batch mask; the vendor families refuse it.

An SCC loop solves one eigenproblem per molecule per iteration, and the molecules converge at different iterations. The caller wants
to re-solve only the items still iterating and keep its batch as it is. The answer is a per-item mask on the view:
`syev(A.with_batch_mask(m), ...)`. Every kernel skips its inactive items itself; the mask may be device-only, and the library never
reads it on the host.

## The design {#masked-batches-design}

- **Representation.** `Span<const std::uint8_t>`, one byte per item, nonzero meaning active: a device kernel can produce it without
  atomics.
- **On a view.** `MatrixView` (dense and CSR) and `VectorView` carry a non-owning `batch_mask_`;
  empty means unmasked.
  `with_batch_mask(mask)` checks only the span's length and throws `invalid_argument` otherwise; an empty span clears the mask.
- **In a kernel.** `KernelMatrixView` has `const std::uint8_t* mask_` (null when unmasked) and
  `active(b)`, which is `mask_ == nullptr || mask_[b] != 0`. A device `batch_item(b)` points the
  mask at item \f$b\f$, so `batch_item(b).active(0) == active(b)`. `VectorView::active(b)` is the same
  test.
- **Owned by a Matrix.** `Matrix::enable_batch_mask()` allocates a `UnifiedVector<uint8_t>`, sets
  every byte to 1, binds it, and returns it writable. Caller-owned device memory goes through `with_batch_mask`.
- **Propagation.** Slices, `batch_range`, `batch_item`, `with_active_dims`, `astype<U>()` and `kernel_view()` carry it. The raw-pointer
  constructors start unmasked: an op that rebuilds a view from `data_ptr()` must re-attach `mask.subspan(b0, count)` itself.
- **One mask per call.** `detail::call_mask(op, views...)` (`src/util/batch_mask.hh`) returns the
  one span the masked operands share, or empty; unmasked operands adopt it. Two different spans throw, and so does a masked broadcast
  operand.
- **Per-item spans** (`info`, eigenvalues, `tau`, pivots) follow the call mask: an inactive slot is left untouched.
- **Utilities** (`fill*`, `copy`, `transpose`, `all_close` and the rest) and the `linalg` layer honour it. A `linalg` result is a new matrix,
  so an inactive item reads 0.

## The kernel contract {#masked-batches-kernel-contract}

**An inactive item's outputs are bit-for-bit untouched:** its matrices, `w`, `info`, pivots, `tau`,
and C even when `beta = 0`. Its scratch is unspecified, and no active item may read it.

A kernel takes the mask as an explicit argument. Four idioms cover the kernels:

- **I1, one item per work-group** (grid z, or G work-groups per item): return on
  `!active(b)` before the first barrier or group collective. The return is uniform per work-group.
- **I2, several items per work-group or sub-group** (the tiny and CTA kernels, `lpanel`, gemm
  `small`, trsm `sg_left`): never return early. Fold `active(prob)` into the existing `live`
  predicate, load an identity pad for a dead item as a dead tail partition does today, run every
  collective on every lane, and store only when live.
- **I3, flat or grid-stride loops:** `continue` on the item of each index.
- **I4, host-task loops** (NETLIB): read the mask inside the `host_task`. The in-order queue orders
  it after the mask's producer, and CPU USM is host-addressable there.

The early return is free; the fold costs 2-4.5% on float `potrf_tiny`, so packed families get a `template <bool Masked>` instance.
Placement traps: split-k's slice and reduce kernels skip by item (`z / s`), not by \f$z\f$, and a return per partition before a barrier is
undefined.

## Refusal policy {#masked-batches-refusal-policy}

**An op family that does not honour the mask refuses a masked view**, so no op can silently ignore one.

- **Vendor families refuse permanently.** Batched vendor calls cannot skip an item. Auto walks on to a native family; a pin on the
  vendor throws.
- **Routing stays on `batch_size()`, the capacity.** The active count is unknowable on the host.
- **`<op>_buffer_size`** does not depend on the mask's contents, so an SCC loop queries it once. Query with the masked view: it can choose
  another family than the unmasked one.
- **Host readbacks** of cross-item values stay where they are: the kernel that produces the value writes a neutral one for an inactive
  item.
- With zero active items a masked call still pays every launch and host sync.

## Bit-identity with the unmasked call {#masked-batches-bit-identity}

An active item's result is **bit-identical to the unmasked whole-batch call on the same pinned route**. Auto may route a masked call
elsewhere, since it refuses the vendor families. The exceptions are checked within a bound: spmm's scatter (atomics), the cross-item
host decisions (the gesvd tiny-singular-value path, the bdsqr fold, the syevx iteration counts, `Filtered`'s filter degree), and an
ILU(k) pattern, which is the union over active items.

## What the tests pin {#masked-batches-tests}

- **The view and the utilities:** `tests/batch_mask_view_tests.cc`.
- **Cross-op** (`BatchPolicy` in `tests/select_tests.cc`): every op, on Auto and on every candidate, refuses a masked batch or leaves every
  output of the inactive items bit-identical; operands must share one mask; its length is checked.
- **Per op and family** (`tests/masked_contract.hh`, used by the `*_mask_tests.cc` files): `masked_contract::check` pins the family, requires
  that it was reached, and runs these patterns: none, all active, alternating, single, holes inside a packed work-group, part edges, and
  one part wholly inactive. Inactive outputs must equal the poisoned input, active ones the unmasked call on the same pin. Masks are
  device-only, `buffer_size` must not move with the pattern, and the workspace arrives poisoned.

Traps these tests found:

- On CUDA an unmasked reference may route a composite's children to the vendor, which a masked call refuses. Pin the children `native`
  in both runs, or compare with the all-active masked call (`masked_reference`).
- A uniform poison hides an unmasked `sort`: poison W and V with distinct unsorted values. A zeroed workspace hides a dropped steqr guard.
- On AdaptiveCpp a guard tests a captured bool, not the pointer: a captured null mask read as non-null in a Metal kernel.
- The barrier fixes of `gebrd_cta` and `ormqx_cta` stay green when reverted, so source scans hold them.

## Rejected alternatives {#masked-batches-rejected}

- **Central compaction.** With a device-only mask there is no host count, so the children still run at full capacity; it adds a gather
  and a scatter.
- **Templating every kernel on `Masked`.** It doubles device code.
- **Redirecting vendor pointers to a dummy item.** `info` and pivots are still written, and it saves no work.
- **Loops over an active-index list.** 15% slower at saturation.
- **A thread-local or Queue-carried "current mask".** It leaks into unrelated calls.
