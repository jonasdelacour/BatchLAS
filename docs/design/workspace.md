# Workspace {#design_workspace}

> **Status:** current

Per-call scratch comes from an arena owned by each `Queue`, borrowed through `WorkspaceLease`. Sizing uses `BumpAllocator::measuring()` and
`required_bytes()`, which replay the solve's allocation sequence. User summary:
[Workspaces come from the queue's arena](../cpp-api.md#workspaces-come-from-the-queues-arena); internals:
[runtime internals](runtime-internals.md#runtime-internals-the-per-queue-workspace-arena).

## workspace: leases, not local UnifiedVectors

A local `UnifiedVector` frees on return while the kernels that use it are only enqueued. A lease frees
nothing: the memory belongs to the `Queue`, so the pointer stays valid, but the next lease reuses the
released bytes, so in-flight work can be overwritten. That is safe on an in-order queue; for
out-of-order queues see [release on out-of-order queues](#workspace-release-on-out-of-order-queues).

## workspace: lease nesting and release order

Leases nest, and the arena never moves leased memory. Releasing in reverse acquisition order returns
bytes at once; any other order is safe but holds the bytes until the later leases are released. A lease belongs to one `Queue` and is not
thread-safe.

## workspace: the reassignment ratchet

```cpp
ws = ctx.workspace(bigger);   // the new loan stacks on the old one
```

The old bytes are reclaimed only when the new lease dies, so a loop that reassigns stacks one loan per
iteration. Call `ws.release()` first to reuse them. Move assignment does not diagnose this.

## workspace: lvalue-only lease accessors

`span()`, the conversion to `Span<std::byte>`, and `data()` are lvalue-only; the rvalue overloads are
deleted, because a pointer from a temporary lease is stale on the next line: write `auto ws = ctx.workspace(n);`, not
`Span<std::byte> ws = ctx.workspace(n);`.

## workspace: release on out-of-order queues

`release()` is idempotent and never throws. On an in-order queue it is free. On an out-of-order queue
it blocks until the queue is idle, but only when the release hands bytes back (the innermost live
lease); otherwise the next borrow could be written while earlier work still reads those bytes. To avoid
the stall, keep the lease alive until you have waited on the work, or pass your own span.

The drain covers only the queue the lease came from:

- **Derived queues.** Multi-launch drivers run on an in-order queue derived from an out-of-order `ctx`. On return, `ctx` is ordered after its last
  event, so `ctx.wait()` covers it; a lease on `ctx` released *inside* the derived run is not covered.
- **Option-struct overloads** hold innermost leases, so on an out-of-order `Queue` those calls block at scope exit.

## workspace: the arena keeps its peak

The arena grows geometrically and never shrinks until `trim_workspace()` or `~Queue`. An op that leases internal scratch with no
`*_buffer_size` (symm and trmm `expand`, gemm `splitk`) therefore pins its peak in the `Queue`, so each such family's `can_run` caps its lease:
a quarter of device memory for `expand` (lowered by `BATCHLAS_EXPAND_MAX_BYTES`), `select::Device::scratch_budget` for `splitk`.

## workspace: forward declarations in workspace.hh

`workspace.hh` cannot include `util/sycl-span.hh`, which includes it back. `Span` and `Queue` are
forward declared inside `namespace batchlas`, and the accessors that name `Span` are defined out of line. A forward declaration in another
namespace names a different type.

## workspace: BumpAllocator sizing mode

`BumpAllocator::measuring()` runs the same bump arithmetic over a fictitious, unbounded region based at
\f$2^{32}\f$. `required_bytes()` serves the same sequence from a real base of *any* alignment: the rounded high-water mark plus one quantum. The
allocation's own alignment is never trusted: AdaptiveCpp on Metal reports 512 B and returns 256 B-aligned pointers.

- Sizing pointers are non-null and aligned; dereferencing one faults. Sizing code must not touch
  contents or launch kernels.
- `remaining()` on a sizing pool and `required_bytes()` on a real pool throw `batchlas::api_misuse`. A
  real pool that is too small throws `batchlas::workspace_error`.
- Never test `ws.data() != nullptr` to mean "the caller passed a workspace". Use separate overloads.

## workspace: the BumpAllocator alignment trap

`allocate<T>()` checks the rounded size against the bytes left from the unaligned cursor, but advances
the cursor by the raw extent, so summing the advances undersizes a pool. Sizing mode keeps the larger
of the check's need and the data's need for each allocation and takes the high-water mark.

Size with `measuring()` and `required_bytes()`, never by hand, and make a `*_buffer_size` and its run path branch identically.

## workspace: layout functions

Each algorithm describes its workspace once, in a `*_layout` function that both its `*_buffer_size`
and its implementation call:

```cpp
template <Backend B, typename T>
FooWorkspace<T> foo_layout(Queue& ctx, BumpAllocator& pool, /* shape args */) {
    return { pool.allocate<T>(ctx, n * batch), /* ... */ };
}

size_t foo_buffer_size(Queue& ctx, /* ... */) {
    return workspace_bytes([&](BumpAllocator& p) { return foo_layout<B, T>(ctx, p, /* ... */); });
}
```

A layout function never reads workspace memory and never launches a kernel. Spell `batchlas::workspace_bytes` in full: it takes only a lambda,
so argument-dependent lookup cannot find it.
