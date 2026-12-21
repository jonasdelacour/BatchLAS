# Tuning constants {#perf_tuning}

> **Status:** current · RTX 4090 (sm_89), CUDA 13.2, /opt/dpcpp-cuda

`include/batchlas/tuning_params.hh` holds the kernel parameters that depend on problem order \f$n\f$.
The shipped values come from the 2026-08-07 retune (`924b3a59`). Every constant was measured on
sm_89, in `float`, through `evaluation/tuning/`: treat them as hypotheses on other GPUs and for
other scalar types. Per-op sweep numbers live on the op pages linked in
[where the per-op sweeps live](#tuning-where-the-per-op-sweeps-live).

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

Because of the last two, `tools/tune/getrf_spec.cc` and `potrf_spec.cc` list the whole `tuning_params.hh` as a
`blocked` kernel dependency: editing any constant in it marks the getrf and potrf `blocked` rows stale and moves the
potrf op hash pinned in `TuneHash.OpLevelHashUnchangedByFamilyPrefixes`.

Production code calls the runtime accessors `<knob>_for_n(n)`. Each consults its `BATCHLAS_TUNE_*`
override first and falls back to the table. `latrd_lower_panel_wg_hint()` pins \f$n\f$ to 256 (the only
latrd kernel). `sytrd_fuse_panel_update_for_n` has no caller since the device sytrd path was deleted; the fuse
control is `BATCHLAS_SYTRD_FUSE_PANEL_UPDATE`, which is tri-state (@ref design_environment).

## tuning: how the constants were measured

The harness (@ref tuning_harness) grid-searches benchmark executables per bucket and writes a JSON
profile; `evaluation/tuning/generate_tuning_header.py` turns per-case winners into bucket constants.
Every group is A/B'd end to end at its consumers before adoption
([the 2026-08-07 retune](syev.md#syev-the-2026-08-07-constant-retune)).

- **Tune through the consumer.** stedc's threads-per-root and work-group multiplier are chosen
  through `syev`. stedc's own benchmark measures the merge in isolation and disagrees with its
  consumer.
- **A constant that the heuristic already matches stays 0.** The sb2st back-transform geometry
  spans 3.6x across its grid at \f$n = 1024\f$, but the shape-adaptive heuristic picks the winner to
  within 0.6%.
- **A grid must contain the shipped value**, or a retune "wins" against a grid without the incumbent.

## tuning: the float-only caveat

Tuning was float-only. The constants apply unchanged to `double`, `complex<float>` and
`complex<double>`. When another type looks bad, sweep that type first. Per-type corrections live at
the consumer, where a retune cannot overwrite them:

- `sytrd_block_size_default<T>` returns 32 for complex at \f$256 < n \le 512\f$. The float value 8 costs
  complex 1.16x to 1.20x ([evidence](syev.md#syev-complex-panel-width-in-the-256-to-512-bucket)).
- The sb2st back-transform geometry is selected per type at \f$n = 512\f$
  ([evidence](syev.md#syev-per-type-sb2st-back-transform-geometry-wp4)).

## tuning: runtime overrides of the constants

Each runtime accessor passes its captured `settings().geometry.tune.<field>` and the table value to
`detail::tuning_env_override`. One process can therefore A/B a retune without a rebuild. The
fourteen variables are `BATCHLAS_TUNE_{ORMQR_BLOCK_SIZE, GEBRD_BLOCK_SIZE, SB2ST_BACK_TILE,
SB2ST_BACK_SUBS, SY2SB_ORMQR_NB, SYTRD_BLOCK_SIZE, LATRD_WG_HINT, LATRD_SLM_FLOOR, STEDC_RECURSION_THRESHOLD,
STEDC_MERGE_VARIANT, STEDC_THREADS_PER_ROOT, STEDC_WG_MULTIPLIER, L2_CHUNK_PERCENT, L2_CHUNK_ITEMS}`.
`L2_CHUNK_ITEMS` overrides no constant: it forces the blocked drivers' chunk size as given.

`BATCHLAS_SY2SB_ORMQR_NB` is not a `BATCHLAS_TUNE_*` variable. It is three-valued: `0` or `off`
means never hint, and values above 1024 are ignored (`sy2sb_ormqr_nb_env` in
`src/ops/syev/sytrd/sytrd_sy2sb.cc`). `BATCHLAS_SYEV_TWO_STAGE_KD` goes through `env_positive_int_or`
in `src/util/settings.cc`, which accepts `"16x"`.

- **Parser.** Strict `strtol`: unset, empty, unparseable, trailing garbage, non-positive or above
  `INT32_MAX` all return the compiled constant (unlike `env_int_or`, which reads `"16x"` as 16).
- **Freshness.** Read from the captured settings on every call. `ScopedEnvVar` re-reads the snapshot
  (`detail::reload_settings()`); a raw `setenv` is not seen.
- **Hazard.** `*_buffer_size()` queries consult the accessors too: do not change a variable between a
  buffer-size query and its call, or the workspace desynchronises from the block width.
- **0 means no opinion.** `SB2ST_BACK_TILE`, `SB2ST_BACK_SUBS` and `SY2SB_ORMQR_NB` return 0 to keep
  the call-site heuristic; a non-positive environment value counts as unset, so the variables force a
  geometry but cannot force auto. Likewise `STEDC_MERGE_VARIANT` 0 (`Auto`) is unreachable from the
  environment.

Four of these sit under an older, outer variable for the same quantity, which wins. See
[two variables for one quantity](../design/environment.md#environment-two-variables-for-one-quantity).

## tuning: regenerating the header

The constants are generated. The accessors are hand-maintained and mirrored in the template
`_emit_header` in `evaluation/tuning/generate_tuning_header.py`. Any change to an accessor, to
`tuning_env_override`, or to the `#include <batchlas/settings.hh>` that brings in `EnvValue` must
land in the template too. The Doxygen text and evidence pointers are carried verbatim by the
template, so header comment edits must be copied into it.

The template is the committed header with each constant replaced by its placeholder, plus one line,
`// Source profile: <path>`, after the "GENERATED" banner. Regenerating with the committed
constants reproduces the header exactly apart from that line. Check a template edit by regenerating
with the committed constants and diffing.

> **Warning:** the template is a Python f-string. Write C++ character escapes with doubled
> backslashes: a single `'\0'` becomes a raw NUL, which makes git treat the header as binary.

**The committed header wins.** CMake does not generate `tuning_params.hh`; a retune takes effect only
when its constants are ported into the committed header by hand
([evidence](syev.md#syev-the-shadowed-tuning-header)).

## tuning: knobs that shadow each other

- `SY2SB_ORMQR_NB_*` shadows `ORMQR_BLOCK_SIZE_*` on `syev`'s hot path. With the sy2sb shape gate
  active (\f$n \ge 1024\f$ and \f$\text{batch} \ge 32\f$ returns kd), changing the ormqr constant leaves the kernel trace
  identical. A positive `SY2SB_ORMQR_NB` is clamped to kd at the call site.
- `GEBRD_BLOCK_SIZE_*` is separate from `ORMQR_BLOCK_SIZE_*` because the gradients are opposite:
  flat for gebrd, 2.16x between 16 and 56 for ormqr.
- Only the instantiated sb2st back-transform pairs exist: (`tile`, `subs`) \f$\in \{1, 2, 4, 8\} \times \{4, 8, 16\}\f$.
  Any other pair silently falls through to the slower streaming kernel, so a grid must stay in that set.

## tuning: where the per-op sweeps live

| constants | evidence |
| --- | --- |
| `ORMQR_BLOCK_SIZE_*`, `SYTRD_BLOCK_SIZE_*`, `SY2SB_ORMQR_NB_*`, `SB2ST_BACK_*` | [syev: the 2026-08-07 constant retune](syev.md#syev-the-2026-08-07-constant-retune), [the 2026-08-03 block-size sweep](syev.md#syev-the-2026-08-03-block-size-sweep-in-the-syev-context) |
| `GEBRD_BLOCK_SIZE_*` | [gesvd: the gebrd panel-width split from ORMQR](gesvd.md#gesvd-the-gebrd-panel-width-split-from-ormqr) |
| `STEDC_MERGE_VARIANT_*`, `STEDC_THREADS_PER_ROOT_*`, `STEDC_WG_MULTIPLIER_*`, `STEDC_RECURSION_THRESHOLD_*` | [stedc: current tuning values](stedc.md#stedc-current-tuning-values) |
| `BLOCKED_L2_CHUNK_PERCENT`, `BLOCKED_L2_CHUNK_MIN_CU_MULTIPLE` | [LU: L2 batch chunking](lu.md#lu-l2-batch-chunking), [potrf: L2 batch chunking](potrf.md#potrf-l2-batch-chunking) |
| `LATRD_LOWER_PANEL_WG_HINT_*`, `SYTRD_FUSE_PANEL_UPDATE_*` | none recorded; see [tuning: open debts](#tuning-open-debts) |

## tuning: open debts

- `LATRD_LOWER_PANEL_WG_HINT_LARGE = 128` (the only non-zero hint) and the all-zero
  `SYTRD_FUSE_PANEL_UPDATE_*` have no recorded sweep. Re-measure through `syev` before relying on
  either.
- No double or complex sweep exists for any bucket, apart from the per-type corrections in
  [the float-only caveat](#tuning-the-float-only-caveat).
