# Tuning constants {#perf_tuning}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2, /opt/dpcpp-cuda

`include/batchlas/tuning_params.hh` holds the kernel parameters that depend on problem order \f$n\f$. Every constant was measured on sm_89,
in `float` (2026-08-07): treat them as hypotheses on other GPUs and for other scalar types.

## tuning: what the constants are

Each tunable quantity has five constants, one per size bucket of \f$n\f$, and a constexpr table function
`<knob>_default_for_n(n)` that picks one:

| bucket | \f$n\f$ |
| --- | --- |
| `TINY` | \f$n \le 64\f$ |
| `SMALL` | \f$64 < n \le 128\f$ |
| `MEDIUM` | \f$128 < n \le 256\f$ |
| `LARGE` | \f$256 < n \le 512\f$ |
| `XLARGE` | \f$n > 512\f$ |

| family | consumer | meaning of 0 |
| --- | --- | --- |
| `ORMQR_BLOCK_SIZE_*` | `ormqr` WY block width | n/a |
| `GEBRD_BLOCK_SIZE_*` | `gebrd` panel width in `gesvd` | n/a |
| `SB2ST_BACK_TILE_*`, `SB2ST_BACK_SUBS_*` | sb2st wave back-transform geometry | keep the shape-adaptive heuristic in `sytrd_sb2st_hh.cc` (all ship 0) |
| `SY2SB_ORMQR_NB_*` | WY width of the sy2sb panel back-transform | keep the shape gate in `sytrd_sy2sb.cc` |
| `SYTRD_BLOCK_SIZE_*` | `sytrd` panel width | n/a |
| `LATRD_LOWER_PANEL_WG_HINT_*` | latrd lower-panel work-group size | no hint |
| `LATRD_LOWER_PANEL_SLM_FLOOR_*` (+ `_MIN_ROWS_*`, `_MIN_BATCH`) | local-memory floor in bytes per work-item: an occupancy cap for the latrd lower panel, applied to panels of at least `MIN_ROWS` rows at batch >= `MIN_BATCH` | no floor |
| `SYTRD_FUSE_PANEL_UPDATE_*` | fused panel update on/off | off |
| `STEDC_RECURSION_THRESHOLD_*` | stedc leaf size | n/a; 32 is the CTA invariant, not a tuning result |
| `STEDC_MERGE_VARIANT_*` | `StedcMergeVariant` (1 Fused, 2 FusedCta) | `Auto`, never returned (see below) |
| `STEDC_THREADS_PER_ROOT_*`, `STEDC_WG_MULTIPLIER_*` | stedc secular-solve geometry | n/a |
| `BLOCKED_L2_CHUNK_PERCENT`, `BLOCKED_L2_CHUNK_MIN_CU_MULTIPLE` | batch chunk of the getrf and potrf blocked drivers (`blocked_chunk_items`); one value, not bucketed by \f$n\f$ | n/a |

Production code calls the runtime accessors `<knob>_for_n(n)`. Each consults its `BATCHLAS_TUNE_*` override first and falls back to the
table.

## tuning: how the constants were measured

The harness (@ref tuning_harness) grid-searches benchmark executables per bucket and writes a JSON profile;
`evaluation/tuning/generate_tuning_header.py` turns per-case winners into constants.

- **Tune through the consumer.** stedc's constants are chosen through `syev`; its own benchmark disagrees with its consumer.
- **A constant that the heuristic already matches stays 0.**
- **A grid must contain the shipped value**, or a retune "wins" against a grid without the incumbent.

## tuning: the float-only caveat

The constants apply unchanged to the other types. When another type looks bad, sweep that type first. Per-type corrections live at
the consumer, where a retune cannot overwrite them: [the complex panel width](syev.md#syev-complex-panel-width-in-the-256-to-512-bucket)
and [the sb2st geometry](syev.md#syev-per-type-sb2st-back-transform-geometry-wp4).

## tuning: runtime overrides of the constants

Each accessor reads its variable, so one process can A/B a retune without a rebuild: `BATCHLAS_TUNE_{ORMQR_BLOCK_SIZE, GEBRD_BLOCK_SIZE,
SB2ST_BACK_TILE, SB2ST_BACK_SUBS, SY2SB_ORMQR_NB, SYTRD_BLOCK_SIZE, LATRD_WG_HINT, LATRD_SLM_FLOOR, STEDC_RECURSION_THRESHOLD,
STEDC_MERGE_VARIANT, STEDC_THREADS_PER_ROOT, STEDC_WG_MULTIPLIER, L2_CHUNK_PERCENT, L2_CHUNK_ITEMS}`. `L2_CHUNK_ITEMS` forces the blocked
drivers' chunk size as given.

- **Parser.** Strict `strtol`: unset, empty, trailing garbage, non-positive or above `INT32_MAX` all return the compiled constant.
- **Freshness.** Read from the captured settings on every call. `ScopedEnvVar` re-reads them; a raw `setenv` is not seen.
- **Hazard.** `*_buffer_size()` queries consult the accessors too: do not change a variable between a query and its call.
- **0 means no opinion**, and the environment cannot force it.

Four of these sit under an older, outer variable for the same quantity, which wins. See
[two variables for one quantity](../design/environment.md#environment-two-variables-for-one-quantity).

## tuning: regenerating the header

The constants are generated. The accessors and the comments are hand-maintained and mirrored in the template `_emit_header` in
`evaluation/tuning/generate_tuning_header.py`: a change to either must land in both. Check a template edit by regenerating with the
committed constants and diffing; only the `// Source profile:` line may differ.

> **Warning:** the template is a Python f-string. Write C++ character escapes with doubled
> backslashes: a single `'\0'` becomes a raw NUL, which makes git treat the header as binary.

**The committed header wins.** CMake does not generate `tuning_params.hh`; a retune takes effect only
when its constants are ported into the committed header by hand
([evidence](syev.md#syev-the-shadowed-tuning-header)).

## tuning: knobs that shadow each other

- `SY2SB_ORMQR_NB_*` shadows `ORMQR_BLOCK_SIZE_*` on `syev`'s hot path at \f$n \ge 1024\f$ and \f$\text{batch} \ge 32\f$.
- `GEBRD_BLOCK_SIZE_*` is separate from `ORMQR_BLOCK_SIZE_*`: gebrd is flat where ormqr varies 2.16x between 16 and 56.
- Only the instantiated sb2st back-transform pairs exist: (`tile`, `subs`) \f$\in \{1, 2, 4, 8\} \times \{4, 8, 16\}\f$. Any other pair silently
  falls through to the slower tiled kernel.

## tuning: where the per-op sweeps live

| constants | evidence |
| --- | --- |
| `ORMQR_BLOCK_SIZE_*`, `SYTRD_BLOCK_SIZE_*`, `SY2SB_ORMQR_NB_*`, `SB2ST_BACK_*` | [syev: the 2026-08-07 constant retune](syev.md#syev-the-2026-08-07-constant-retune) |
| `GEBRD_BLOCK_SIZE_*` | [gesvd: the gebrd panel-width split from ORMQR](gesvd.md#gesvd-the-gebrd-panel-width-split-from-ormqr) |
| `STEDC_MERGE_VARIANT_*`, `STEDC_THREADS_PER_ROOT_*`, `STEDC_WG_MULTIPLIER_*`, `STEDC_RECURSION_THRESHOLD_*` | [stedc: current tuning values](stedc.md#stedc-current-tuning-values) |
| `BLOCKED_L2_CHUNK_PERCENT`, `BLOCKED_L2_CHUNK_MIN_CU_MULTIPLE` | [LU: L2 batch chunking](lu.md#lu-l2-batch-chunking), [potrf: L2 batch chunking](potrf.md#potrf-l2-batch-chunking) |
| `LATRD_LOWER_PANEL_WG_HINT_*`, `SYTRD_FUSE_PANEL_UPDATE_*` | none recorded; see [tuning: open debts](#tuning-open-debts) |

## tuning: open debts

`LATRD_LOWER_PANEL_WG_HINT_LARGE = 128` and the all-zero `SYTRD_FUSE_PANEL_UPDATE_*` have no recorded sweep. Apart from the per-type
corrections, no double or complex sweep exists.
