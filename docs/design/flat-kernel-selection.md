# Flat kernel selection {#design_flat_selection}

> **Status:** current · checked 2026-12-28

Each op that reads `BATCHLAS_<OP>_ROUTE` (30 ops) chooses its kernel in one place: `select::choose()` in `src/select/`, called from the op's
own file. A choice is a value from a `std::variant` of kernel families; `can_run` decides correctness, and the op's rules and race rank the
candidates for speed (@ref design_rules_and_race).

## 2. Selection rules

| # | Rule |
|---|---|
| R1 | One op file: public function → `choose()` → `std::visit` → launch, all in `src/ops/<op>/<op>.cc`. Only `choice.hh` and `src/select/` live elsewhere. |
| R2 | A choice is a value. One spelling (`lpanel:panel=8`) is used in rules, pins, traces, coverage rows and test names. |
| R3 | `can_run` is correctness only: if it is false, the launch would throw or return a wrong answer. |
| R4 | Speed lives only in the rules (`src/select/rules.cc`) and the race. |
| R5 | Sizing and running call the same `choose()`. |
| R6 | A bad pin throws `batchlas::invalid_argument`. The class words `native` and `vendor` are the exception (§5.2). |
| R7 | Every candidate can be pinned, and a test runs each one on shapes that straddle its limits. |
| R8 | No rule names a device model. |

## 4. Op file layout

### 4.1 Files

`src/ops/<op>/choice.hh` holds the family structs, `candidates<T>()` and the `select::OpSpec` (op,
vendor library group, last-resort order). `src/ops/<op>/<op>.cc` holds `key_of`, `can_run`, `launch`,
`workspace` and the public entry points.

### 4.3 The op file `<op>.cc`

- The entry point validates its arguments, then calls `select::run`, which picks, opens the trace and coverage scope, and launches inside it.
  `<op>_buffer_size` calls `select::pick`.
- The vendor arm calls the backend only under `if constexpr (select::has_library<B>(spec.vendor))`; otherwise `select::no_vendor` throws.
- Nested ops decide for themselves: a blocked driver calls the public `gemm`, `trsm`, `potrf`, `getrf` or `ormqr`.
- A heterogeneous batch has no route. gemm splits it into homogeneous items before `select::run`; posv and gesv throw.

## 5. The shared helper `src/select/select.hh`

### 5.1 Device facts

`select::Device`, built by `select::describe`, carries the device name, family, arch number, `is_gpu`, `has_sg32`, `has_vendor`, the
local-memory budget, `max_wg`, `max_groups_yz` (65535 on CUDA) and `scratch_budget`; the field comments in `select.hh` are the reference.

### 5.2 Spelling and pins

- **Spelling:** `family[:field=value]...` (`tiny`, `lpanel:panel=8`, `reg:m=128:n=128:k=8:u=1`,
  `vendor`). The positional form `lpanel:8` is accepted; input is case-folded and trimmed.
- **Pin values:** `auto`, `native` (the best runnable non-vendor entry of the rules' order), `vendor`, or a spelling. `native` and `vendor` fall
  back to Auto with a one-time warning when nothing in their class can run; any other bad value throws.
- **Tests** pin with `select::ScopedPin` (thread-local, nesting, wins over the environment). `StrictPin{}` makes a class word that cannot serve
  the shape throw.
- The pin is read from the settings snapshot ([route pins are raw strings](environment.md#environment-route-pins-are-raw-strings)).

### 5.5 How a call chooses: pin, rules or race, last resort

`select::choose()` tries, in order:

1. A pin (`ScopedPin` or `BATCHLAS_<OP>_ROUTE`). A bad pin throws.
2. The op's order for this key: its rules, or in a race the arm whose turn it is. The first entry whose
   `can_run` is true wins.
3. The first runnable candidate in the op's last-resort order.
4. Otherwise `batchlas::unsupported`; `select::pick` turns that into `NoRouteError` plus a coverage
   `miss` row.

`OpSpec::rules.last_resort` lists families in generality order; default `blocked`, then `vendor`. `BATCHLAS_SELECT_TRACE=1` prints one line per
call (key, choice, time, source of the choice; nested calls indented).

## 8. Tests

Each op has an `<op>_candidates_tests` suite; `tests/race_tests.cc` and `tests/select_tests.cc` need no GPU.

- **§8.1** Every candidate for every dtype, pinned, on shapes straddling its `can_run` limits both ways.
- **§8.2** Where `can_run` is true the dispatch does not throw; where false it refuses.
- **§8.3** A workspace of exactly `<op>_buffer_size(...)` bytes is enough; nothing is written past it.
- **§8.4** Every op's rules name only candidates of each dtype and end in a complete order.
- **§8.5** Unknown and `can_run`-false pins throw; the fallback order holds.

## 10. Validation and gates

**To change an op's rules or families:** its `*_candidates_tests`, `race_tests` and `select_tests` pass in the vendor and vendor-free trees, and
`select_pilot_benchmark` on that op meets the race's goal ([the gate](rules-and-race.md#rules-and-race-the-gate)).

## 12. Per-op families

The predicate in `<op>.cc` is the reference for `can_run`, and `src/select/rules.cc` for the order. This
section keeps what neither says.

### posv {#phase-3-posv}

`tiny` is the fused factor-and-solve kernel; `cta` is the public `potrf` plus one fused solve
(`ops::potrs::solve`), `blocked` the public `potrf` plus two public trsm. The children choose for
themselves. No vendor family: a `vendor` pin warns and runs Auto. Empty problems and heterogeneous batches throw `invalid_argument`.

### trsm {#phase-3-trsm}

`cta` and `sg_left` (Left only) are register-resident solvers for order \f$\le 32\f$; `blocked` solves
32-wide diagonal blocks with `cta` and updates with the public gemm.

### gemm {#phase-3-gemm}

[GEMM: what ships](../perf/gemm.md#gemm-what-ships). `layout=packed` means A, B and C contiguous with 16-byte-aligned bases. Natives need
`is_gpu || !has_vendor` and a precision `native_serves_precision` accepts. The launcher derives the rest; it is never a field or key.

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
loop and runs \f$n > m\f$ and CPU queues ([sizing](../perf/qr.md#the-orgqr_buffer_size-latent-defect)).

### ormqr {#phase-5-ormqr}

The WY width is a positive `block_size_hint` clamped to \f$[1, k]\f$, else
`tuning::ormqr_block_size_for_n`. Complex `Transpose::Trans` throws before `choose()`.

### spmm {#phase-5-spmm}

`direct` (CSR gather for NoTrans A, scatter otherwise) has no GPU gate: the NETLIB queue relies on
it. The vendor refuses complex `transB == ConjTrans` with nrhs 1 on CUDA (cuSPARSE leaves C unwritten)
and any non-N transpose on NETLIB. cuSPARSE is not bit-reproducible, so tests identify a pinned vendor by its trace.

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
- symm, syrk and syr2k take complex `T` as the complex-symmetric (unconjugated) update; complex<double> `triangular` is not built.
