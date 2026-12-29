# Flat kernel selection {#design_flat_selection}

> **Status:** current · checked 2026-12-28

Each op that reads `BATCHLAS_<OP>_ROUTE` (29 ops, one `src/ops/<op>/choice.hh` each) chooses its
kernel in one place: `select::choose()` in `src/select/`, called from the op's own file. A choice is
a value from a `std::variant` of kernel families; `can_run` decides correctness, and the op's rules
and race rank the candidates for speed (@ref design_rules_and_race). Every op's families are in its
`choice.hh` and its key is `key_of` in its `.cc`. Up to 2.0 per-device tuned tables ranked them.

## 2. Selection rules

| # | Rule |
|---|---|
| R1 | Three hops, one op file: public function → `choose()` → `std::visit` → launch, all in `src/ops/<op>/<op>.cc`. Only `choice.hh` (the vocabulary) and the shared `src/select/` live elsewhere. |
| R2 | A choice is a value: a `std::variant` of family structs with int fields. One spelling (`lpanel:panel=8`) is used in rules, pins, traces, coverage rows and test names. |
| R3 | `can_run` is correctness only. If it is false, the launch would throw or return a wrong answer. It never encodes "slower", and it agrees exactly with what the launch accepts (tested). |
| R4 | Speed lives only in the rules (`src/select/rules.cc`) and the race. The last-resort order is by generality, not speed. |
| R5 | Sizing and running call the same `choose()`. `<op>_buffer_size` returns the chosen family's need. |
| R6 | A bad pin throws `batchlas::invalid_argument`: an unknown spelling, a non-candidate, or a choice whose `can_run` is false for the shape. The class words `native` and `vendor` are the exception (§5.2). |
| R7 | Every candidate can be pinned, and a test runs each one on shapes that straddle its limits. |
| R8 | No rule names a device model. A new device needs no file: its GPU queues race. |

## 4. Op file layout

### 4.1 Files

`src/ops/<op>/choice.hh` holds the family structs, `candidates<T>()` and the `select::OpSpec` (op,
vendor library group, last-resort order). `src/ops/<op>/<op>.cc` holds `key_of`, `can_run`, `launch`,
`workspace` and the public entry points.

### 4.3 The op file `<op>.cc`

- The entry point validates its arguments, then calls `select::run`, which picks, opens the trace
  and coverage scope, and launches inside it. `<op>_buffer_size` calls `select::pick`.
- Field-less families derive from `select::NoFields<"name">`; `select::all_of<Choice>()` lists them
  in declaration order, which is also the fallback order (§5.5).
- The vendor arm calls the backend only under `if constexpr (select::has_library<B>(spec.vendor))`;
  otherwise `select::no_vendor` throws `NoRouteError` and records the `miss` row.
- Nested ops decide for themselves: a blocked driver calls the public `gemm`, `trsm`, `potrf`,
  `getrf` or `ormqr`. No parent override forces a child choice.
- A heterogeneous batch has no route: every vendor family refuses it too (known-defects #12). gemm
  splits it into homogeneous items before `select::run`; posv and gesv throw before `choose()`.

## 5. The shared helper `src/select/select.hh`

Everything in `src/select/` (`select.hh`, `select.cc`, `rules.cc`, `race.cc`, `vendor.hh`, `coverage.hh`) is generic over
an op's choice type: device facts, spelling and pins, rules and race, trace and coverage.

### 5.1 Device facts

`select::Device`, built by `select::describe` and memoized per (device, backend, `has_vendor`),
carries the device name (`sm_<cc>`, `rocm`, `intel`, `apple_<chip>`, `cpu`), family, arch number,
`is_gpu`, `has_sg32`, `has_vendor`, the local-memory budget, `max_wg`, `max_groups_yz` (65535 on
CUDA) and `scratch_budget`; the field comments in `select.hh` are the reference. Every AMD GPU is
`rocm` (no `gcnArchName` query yet).

### 5.2 Spelling and pins

- **Spelling:** `family[:field=value]...` (`tiny`, `lpanel:panel=8`, `reg:m=128:n=128:k=8:u=1`,
  `vendor`). The positional form `lpanel:8` is accepted; input is case-folded and trimmed.
- **Pin values:** `auto`, `native` (the best runnable non-vendor entry of the rules' order),
  `vendor`, or a spelling. `native` and `vendor` fall back to Auto with a one-time warning when
  nothing in their class can run; any other bad value throws. Retired spellings (`native:cta`,
  `vendor:auto`, `batchlas_cta`, gemm kernel names) throw, and the old `_VARIANT`/`_PROVIDER`
  variables are not read.
- **Tests** pin with `select::ScopedPin` (thread-local, nesting, wins over the environment).
  `ScopedPin(op, word, StrictPin{})` makes a class word that cannot serve the
  shape throw instead of falling back.
- The pin is read from the settings snapshot: a raw `setenv` mid-process is not seen until
  `detail::reload_settings()` ([route pins are raw strings](environment.md#environment-route-pins-are-raw-strings)).

### 5.5 How a call chooses: pin, rules or race, last resort

`select::choose()` tries, in order:

1. A pin (`ScopedPin` or `BATCHLAS_<OP>_ROUTE`). A bad pin throws.
2. The op's order for this key: its rules, or in a race the arm whose turn it is. The first entry whose
   `can_run` is true wins. On a CPU queue only spmm has rules.
3. The first runnable candidate in the op's last-resort order.
4. Otherwise `batchlas::unsupported`; `select::pick` turns that into `NoRouteError` plus a coverage
   `miss` row. A rule that names an unknown spelling throws `internal_error`.

**Last resort.** `OpSpec::rules.last_resort` lists families in generality order, the rest follow in
list order; default `blocked`, then `vendor` (`kBlockedThenVendor`).

**Trace and coverage.** `BATCHLAS_SELECT_TRACE=1` prints one line per call (key, choice, time,
source of the choice; nested calls indented). Each call writes a coverage `reached`
row (`chosen_algo`, `chosen_origin`) that `scripts/route_diff.sh` diffs. A derived leg (gemm's
aligned or predicated launch) shows only in `BATCHLAS_KERNEL_TRACE`.

## 8. Tests

Each op has an `<op>_candidates_tests` suite (20 files, `tests/*_candidates_tests.cc`); the writing
rules are in @ref dev_agent_guide §8.

### 8.1 Every candidate, pinned

Every `candidates<T>()` entry for every dtype, pinned with `ScopedPin`, on shapes straddling its
`can_run` limits both ways, checked with `batchlas::verify`, with non-natural `ld`/stride, complex
data, accepted poison and a \f$\ge 1024\f$-item bit-identical batch for local-memory tiers.

### 8.2 `can_run` equals launch

Where `can_run` is true the direct dispatch does not throw; where false it refuses (keeps R3 honest).
`spmm`, `syr2k` and `hermitian` suites have no `CanRunEqualsLaunch` test.

### 8.3 Sizing

Under each pin, a workspace of exactly `<op>_buffer_size(...)` bytes inside a poisoned arena; nothing
is written past the end.

### 8.4 Rules

`tests/race_tests.cc`, no GPU: every op's rules name only candidates of each dtype and end in a complete
order, and the race's arms, timing, cache file and workspace sizes hold.

### 8.5 Pins and fallbacks

`tests/select_tests.cc`, no GPU: unknown and `can_run`-false pins throw, every removed alias throws,
and with an order the test installs (`select::testing::set_order`) the first runnable entry and the
last resort of §5.5 hold.

## 10. Validation and gates

**Acceptance gate for a changed op:**

1. The op's `*_candidates_tests`, `race_tests` and `select_tests` pass in the vendor and vendor-free
   trees; failing names compared with `tests/known-failures.txt`.
2. `select_pilot_benchmark` on that op meets the race's goal ([the gate](rules-and-race.md#rules-and-race-the-gate)).
3. A reviewer finds the kernels a call can get by reading `<op>.cc` and the op's rules.

## 11. Open items

- **potrf.** The blocked leaf is hard-wired to `potrf_cta_dispatch`; `nb` and `W` come from
  `PotrfBlockedConst` (`BATCHLAS_POTRF_NB`, `BATCHLAS_POTRF_W`), not fields.
- **Grid-z ceiling.** gemm and the level-3 natives chunk a batch past 65535
  (`src/ops/level3/batched.hh`, gemm's `launch`). Other ops that put the batch in grid z were not
  audited; ormqr's report (known-defects #16) did not reproduce on sm_120.
- **`select::level3_tile_substitution_enabled`** is conservative (a native GPU backend, and float or
  CUDA with cuBLAS; `src/select/vendor.hh`). Widening it moves the vendor-free routes of ortho and
  ormqr, so it is a separate change.

## 12. Per-op families

The predicate in `<op>.cc` is the reference for `can_run`, and `src/select/rules.cc` for the order. This
section keeps what neither says.

### potrf

`lpanel` and `blocked` are Lower only.

### posv {#phase-3-posv}

`tiny` is the fused factor-and-solve kernel; `cta` is the public `potrf` plus one fused solve
(`ops::potrs::solve`), `blocked` the public `potrf` plus two public trsm. The children choose for
themselves, so a race's `cta` and `blocked` times include them. No vendor family: a `vendor` pin
warns and runs Auto. Empty problems and heterogeneous batches throw `invalid_argument` before
`choose()`. The names `cta` and `blocked` are misnomers kept so benchviz and the scripts keep working.

### trsm {#phase-3-trsm}

`cta` and `sg_left` (Left only) are register-resident solvers for order \f$\le 32\f$; `blocked` solves
32-wide diagonal blocks with `cta` and updates with the public gemm. `uplo` and `diag` are not rule keys:
an sm_120 A/B over 56 cells changed no first choice. `A.batch_size() != B.batch_size()` throws
`invalid_argument` in `trsm_validate_params`. Batch offsets in the complex vendor substitute are 64-bit.

### gemm {#phase-3-gemm}

Families, forms and windows: [GEMM: what ships](../perf/gemm.md#gemm-what-ships). `layout=packed`
means A, B and C contiguous with 16-byte-aligned bases. A heterogeneous batch is split into
homogeneous items before selection. Natives need `is_gpu || !has_vendor` (a CPU with a host BLAS
keeps the vendor) and a precision `native_serves_precision` accepts. The aligned or predicated leg,
the transpose instantiation, the `small` bucket and TR/TC/stages are derived in the launcher, never a
field or key. A pin on a form the configuration is not instantiated for is `can_run`-false and throws.

### gemv {#phase-5-gemv}

`cta` (bodies 3 and 5) needs a GPU, sub-group 32 and `trans != N`; `direct` (bodies 1, 2, 4) has no
GPU gate. The body and segment width are derived (`BATCHLAS_GEMV_SEGT` steers the width). `out` and
`red` are the lengths of y and x and swap with `trans`.

### geqrf {#phase-5-geqrf}

`can_run` lives in `src/ops/geqrf/can_run.hh` so a host test can call it with a synthetic device.
`form` is sq, tall or wide; `aspect` is max/min by integer division. Callers that size once for a
bounding panel use `geqrf_buffer_size_bound`, the maximum over every family the device can run.

### gesv {#phase-5-gesv}

`tiny` is the fused LU factor and solve; `blocked` is the public `getrf` then the public `getrs`
(workspace `getrf_buffer_size + getrs_buffer_size`). No vendor family.

### getrf {#phase-5-getrf}

Natives need a square A; the CUDA vendor does too (cuBLAS `getrfBatched` is square-only). The panel
leaf, laswp mode, blocking factor and tiny bucket are derived in the driver.

### getri {#phase-5-getri}

`blocked` writes P into C and makes two public trsm calls; last resort is `vendor`, then `blocked`.

### getrs {#phase-5-getrs}

Natives need a conforming pair (A square, `B.rows == n`, equal batch); a non-conforming pair goes to
the vendor. `transA` is not a key.

### orgqr {#phase-5-orgqr}

`blocked` is the identity fill plus the public `ormqr` and needs `n <= m`; the vendor is a per-item
loop and runs \f$n > m\f$ and CPU queues. No batch key. Sizing goes through `choose()`, which fixed
[the orgqr_buffer_size latent defect](../perf/qr.md#the-orgqr_buffer_size-latent-defect).

### ormqr {#phase-5-ormqr}

The WY width is a positive `block_size_hint` clamped to \f$[1, k]\f$, else
`tuning::ormqr_block_size_for_n`. T and C are separate keys. Complex `Transpose::Trans` throws before `choose()`. `blocked` has
no batch term (known-defects #16 did not reproduce on sm_120).

### spmm {#phase-5-spmm}

`direct` (CSR gather for NoTrans A, scatter otherwise) has no GPU gate: the NETLIB queue relies on
it. The vendor refuses complex `transB == ConjTrans` with nrhs 1 on CUDA (cuSPARSE leaves C unwritten)
and any non-N transpose on NETLIB. No nnz key (nnz is in device memory); the CPU has its own rules (`spmm_cpu`)
because its last resort would otherwise take the vendor for shapes it refuses. cuSPARSE is not bit-reproducible, so tests identify a pinned vendor by its trace.

### syev {#phase-5-syev}

`cta`, `cta_fused` and `jacobi` are the \f$n \le 32\f$ sub-group solvers (`cta` and `cta_fused` not on
ROCm); `blocked` and `two_stage` take Upper by mirroring into Lower, so `uplo` is not a key. A
non-square A throws `invalid_argument`. The rules were never timed on ROCm.

### gesvd

The jobs are canonicalised once (Thin to All where they coincide). cuSOLVER refuses
`max(m, n) > 32`, non-packed batches and thin factors, so Auto reaches the vendor for those only where
no native family runs. Known defects #14, #15 and #18.

### 12.9 Level-3 (symm, syrk, syr2k, trmm, hemm, herk, her2k) {#level-3-four-symm-syrk-syr2k-trmm}

`NoFields` families. The vendor family calls `backend::<op>_vendor` under
`has_library<B>(spec.vendor)`, not the public entry, so there is no recursion. Shared pieces are in
`src/ops/level3/batched.hh`:

- Every native launch chunks the batch into sub-views of at most `Device::max_groups_yz` items, so
  `can_run` has no batch term.
- The scratch families (`expand`, `fold`) also chunk to the scratch budget (`expansion_chunk`,
  `BATCHLAS_EXPAND_MAX_BYTES`) and refuse only a shape whose single item does not fit.
- rocBLAS wraps no hemm, herk or her2k, so their vendor family refuses ROCm.
- symm, syrk and syr2k take complex `T` as the complex-symmetric (unconjugated) update; complex<double>
  `triangular` is not built (its accumulators fill the register file).
- `src/ops/her2k/route.hh` holds her2k's `can_run` so `sytrd_blocked` asks the same selection
  (`picks_batched_route`).

## 13. Design decisions

| Topic | Chosen | Rejected |
|---|---|---|
| Source of speed | A short rule list per op plus a race on the caller's own calls | Measured tables per (op, device), which held only on the device they came from (shipped in 2.0); a fitted cost model |
| Choice type | `std::variant` of family structs with int fields | One type per config; a flat struct; an enum per kernel; virtual kernel objects |
| Nested ops | Each op decides through the public function | A parent that plans everything |
| Unseen shapes | The winners of nearby settled shapes, then the rules | Generated regions; power-of-two buckets |
| Storage | Rules compiled in, race winners in a per-user cache file | Embedded text tables |
| Ties | Within 3% the earlier arm wins | Keep the previous winner unless 5% better |
| Workspace | The most any arm of the shape needs, then the winner's | An explicit plan object |
| Candidate list | A `constexpr` list in `choice.hh`, also the compiled set | Per-family ranges |
| CPU backend | Fixed order, no race | Rules fitted on GPUs |
