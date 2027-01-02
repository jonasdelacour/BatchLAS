# Dispatch and coverage {#perf_dispatch}

> **Status:** current · checked against `src/select` and the level-3 `choice.hh` files 2026-10-29

The cross-op dispatch rules that are not owned elsewhere. How ops choose: @ref design_rules_and_race and @ref api_selection; per-op
families: @ref op_kernels; the vendor gate and the verification scripts: @ref design_vendor_independence.

## The level-3 pin words {#the-level-3-pin-words}

`BATCHLAS_<OP>_ROUTE` is resolved by `select::detail::resolve_pin` (`src/select/select.hh`) for every op:

- `auto`: the rules or the race. `native`: the first runnable non-vendor kernel. `vendor`: the vendor's. If nothing of that class can
  run, both class words warn and fall back to Auto; a `ScopedPin` built with `StrictPin` throws instead.
- A spelling that does not parse, is not compiled for the dtype, or whose `can_run` refuses the call throws
  `batchlas::invalid_argument` before anything is written.
- The value comes from the settings snapshot; call `detail::reload_settings()` after a raw `setenv`.

| op | spellings | throws when pinned |
|---|---|---|
| `symm` | `mirror`, `expand`, `vendor` | `mirror`, `expand` on a heterogeneous batch; `expand` when one item's scratch does not fit |
| `syrk` | `gram`, `triangular`, `vendor` | `triangular` on complex<double> (not compiled); `gram` at \f$n > 128\f$ |
| `syr2k` | `triangular`, `vendor` | `triangular` on complex<double> (not compiled) |
| `trmm` | `triangular`, `expand`, `vendor` | `triangular` with `Side::Right` |

hemm, herk and her2k are pinned the same way.

## Buffer-size queries {#dispatch-buffer-size-queries-and-the-route-they-size}

Every `<op>_buffer_size` runs the same `select::pick` as its op and returns exactly the chosen family's need. A nested op adds its
children's sizes through their public sizing functions. Query and call agree because they run the same choice, not because the
query over-allocates.

1. **The vendor path sizes itself from the vendor query**, by its qualified name: an unqualified `potrf_buffer_size` resolves to the
   facade query and hands cuSOLVER the wrong size.
2. **Sizing is pure.** `band_reduction.cc` and `sytrd_sy2sb.cc` size `geqrf` against a dummy view through `geqrf_buffer_size_bound`. No
   `geqrf` sizer may dereference `A.data_ptr()` or `tau.data()`, which are `nullptr` there.

## Coverage instrument {#dispatch-the-coverage-instrument}

`src/select/coverage.hh` writes `linked` rows (is the kernel in the build), `reached` rows (did a call get there) and `miss` rows
(nothing could serve the call). Linked is not reached
([the coverage instrument](../design/vendor-independence.md#vendor-independence-the-coverage-instrument)).

### Instrument defects {#instrument-defects}

- The compile-time gate once let weak-symbol interposition replace the library's resolver with an uninstrumented copy: a file with a
  correct header and zero `reached` rows. It is a run-time bool now. Each process writes its own file.
- **Still open:** `route_diff.sh compare` applies no backend filter, so pure-layer test shapes show as churn.

## Correctness findings {#dispatch-correctness-findings}

- **A query and its call once disagreed by 108x**, because a pin bypassed `can_run`. Now a pin that fails `can_run` throws, and both run
  the same choice.
- **A vendor fallback never goes through the public entry**: a re-entry after a gate that had already returned true recursed without
  bound. Each `vendor` family calls `backend::<op>_vendor<B, T>` directly.
- **Signature divergence between vendor files.** `trsm`'s vendor form takes `alpha` last, the public form third, so each vendor call is
  spelled by hand.
- **An instantiation binds as hard as a definition.** `syev` instantiations in `cusolver.cc` vanished from builds without that library.
  `scripts/facade_symbol_check.sh` guards it.
- **A coverage row cannot confirm that a particular shape ran**: rows are keyed on a power-of-two `shape_class`. Prove a shape with a
  deliberate break that is red only for it.
