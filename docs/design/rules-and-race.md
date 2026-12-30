# Rules and race: how a kernel is chosen {#design_rules_and_race}

> **Status:** current · GPU queues race; CPU queues take the rules, except that gemv races. Every op is timed on an RTX 4090 and an M5 Max; on Blackwell (sm_120) there is only a replay of older timings.

A short rule list per op is compiled into the library. On a GPU the caller's own calls settle the close
cases while the program runs, so a new device needs no tuning run. Up to 2.0 per-device tuned tables did
this job. They held only on the device that produced them and were removed on 2026-12-28 with their tuner.

`BATCHLAS_SELECT` picks the mode: `rules` or `race`. Unset, a GPU queue takes `race` and a CPU queue
`rules`, except for gemv, which races there too. A pinned route and `can_run` behave the same in both.

## Rules and race: the rules {#rules-and-race-the-rules}

`src/select/rules.cc` holds the lists. A rule is a set of conditions on the op's key and a ranked
list of kernels; the first rule that matches leads, and later matches fill in behind it. The first
kernel that `can_run` accepts is the choice in `rules` mode. The
rules were fitted on GPUs. On a CPU queue only gemv and spmm have rules, and every other op takes its last-resort
order. The gemv ones were fitted to float and cfloat timings on an M5 Max and a Xeon, and pick the first kernel to run: the two machines want
opposite kernels for some shapes, so gemv also races on a CPU queue. A rule can stand alone: later rules and
neighbours then add nothing, and with one kernel there is no race. gemv on a CPU keeps to the BLAS that way
for one matrix and for up to 32 matrices of 20000 elements in all.

The gemm, trsm and syev lists were fitted to the timed rows of the old sm_120 and apple_m5_max tables,
each device with equal weight. The other ops add the sm_89 rows where those are timed. her2k and
sygvd have no timed row on any device, so their lists repeat the untimed ranking in the tables and are the
least certain. Two gemm kernels were added after the first RTX 4090 timings, where they won shapes the
lists did not reach. The lists are not a tuning product: no build step, hash or generator follows them.

The vendor arms of orgqr, sygvd and sytrf call cuSOLVER once per matrix, so their time grows with the batch.
They race only up to batch 4 (orgqr also where its first rule names the vendor), or near a shape one has won. They won none
of the 80 random shapes timed per op on an RTX 4090, all in batches of dozens to thousands, where two runs
of one took up to seconds.

## Rules and race: the race {#rules-and-race-the-race}

In `race` mode the first call of a shape fixes its arms, at most eight kernels for gemm
one for spmm, which takes its rules, and four for every other op: the winners of up to two settled shapes near it, then the rules' order.
Four covers every kernel of most ops, so there the rules only decide which one runs first. Successive calls run different arms on the
caller's own data. Every arm is a correct kernel, so nothing is copied and no result is thrown away;
the cost is that some early calls run a slower kernel.

- Each arm runs once untimed (JIT, module load), then twice timed, or five times where the fastest
  arm takes under 0.2 ms. An arm 1.5x behind the leader after two timed runs leaves, or 8x behind
  after one. The fastest wins; within 3% the earlier arm does.
- **On a CPU queue** (gemv), calls of 0.1 to 1 ms start faster or slower than they go on: on an M5 Max the first few
  put the wrong kernel first in 3% of the float races. So the first eight times of each arm there only drop clear losers.
  Kernels are loaded a few times per process and not per shape, so a first launch is not charged to the race.
- **A race pays its way.** Once a shape's race has lost 0.2 s, it may lose no more than its calls would have taken
  with the leader. Until then the leader runs and is not timed. The first runs of new arms share one such budget
  over all shapes: a build that compiles each kernel at its first launch (AdaptiveCpp) can lose seconds per arm, and
  one syev holds dozens of nested shapes. So a short program there compiles the first arms only, and a long
  run still ends on the fastest.
- **One timed run is not enough** to drop an arm at 1.5x: on the M5 Max a call after 50 ms of idle
  takes 4x as long as one right after another call, and an arm with races inside is first timed many
  calls after the others.
- **A timed call blocks** until its work is done, and first waits for the queue's earlier work. Once a
  shape is settled its calls are asynchronous again. A program that queues a call behind work it
  releases only afterwards (a host task waiting for a signal) would hang: use `rules` there.
- **Nested ops.** syev calls trsm and gemm, which race too. A parent's time is discarded while a
  child inside it is still racing, so children settle first.
- **Shape.** The batch size is part of the shape for every op, and so
  are the side and the transpose, since they change which nested calls an arm makes. The
  number of nonzeros is not: spmm calls that differ only in sparsity share one race.
- **Threads.** One thread times at a time. The others run the leader so far, untimed.
- **Workspace.** `<op>_buffer_size` returns the most any arm of the shape needs, and
  what the winner needs once the race is settled (`select::workspace_of`), so a buffer sized before, during or after a race serves every call. An
  arm that needs more than both the rules' pick and the device's scratch budget is not counted, and
  an arm that does not fit the caller's workspace does not run.

A shape called once runs the leading rule, or a settled neighbour's winner, at no extra cost.

## Rules and race: the cache file {#rules-and-race-the-cache-file}

Winners are appended to `batchlas/race-<version>.tsv` under `$XDG_CACHE_HOME`, else `~/.cache`.
`BATCHLAS_RACE_CACHE` names another file, or `off`. A line is device, op, dtype, key and winner. The
device includes its name and whether the vendor library is compiled in, so machines can share a file.

After changing a kernel without changing the version, delete the file.

## Rules and race: reproducibility {#rules-and-race-reproducibility}

Kernels round differently, so results can change in the last bits while a shape is racing, and
between two machines whose races ended differently. Within one call, equal matrices can differ
too while a shape is racing (seen in syev, geqrf, getrf, getri, potrf, potrs and sytrs): a large batch is
solved in parts, and the gemm and trsm calls of each part may still be racing. Once they have settled,
every part takes the winner of the first (`race::Parts`), also where its own batch size won another arm.

The test suite chooses by the rules unless `BATCHLAS_SELECT` is set, since 27 tests compare bits and
others name a kernel. The `<name>_race` ctest entries run seven suites with every op racing.

For bitwise-repeatable runs use `rules`, pin the route, or start every run from one
finished cache file. Nothing races inside a pinned call, but its input may
come from a call that did: pin getrf as well as getri.

## Rules and race: evidence so far {#rules-and-race-evidence}

`tables` below is the selection up to 2.0. Its files and the timings the rules were fitted to are in git at
commit `0402c61b` (`tuned/`, `benchmarks/results/tuning/`).

A replay of the recorded table timings, with rules fitted to one half of the M5 Max shapes and a
sample of the sm_120 shapes, and scored on others (average slowdown against the fastest kernel):

| Op | sm_120, first call | sm_120, settled | M5 Max, first call | M5 Max, settled |
| --- | --- | --- | --- | --- |
| gemm | 11.2% | 5.5% | 7.9% | 0.4% |
| trsm | 6.6% | 0.0% | 4.1% | 0.0% |
| syev | 7.3% | 0.2% | 4.2% | 0.0% |

The replay uses medians, so it has no timing noise. These rows are for four arms. With eight arms
gemm settles 1.6% off on sm_120 and 0.1% on the M5 Max, scored on shapes that include fitted ones.

On an RTX 4090, which no fit used (commit 46c131cc, 80 random shapes each in float and cfloat, seeds 3
and 4, not looked at before):

| Op | `tables` | `rules` | `race`, settled | `race` over 1.1x |
| --- | --- | --- | --- | --- |
| gemm | 36.3% | 20.0% | 3.7% | 19 of 160 |
| trsm | 21.9% | 15.3% | 0.8% | 1 of 160 |
| syev | 12.7% | 5.3% | 1.0% | 5 of 160 |

Over all three ops `race` is 1.8% behind and `tables` 23.3%, and no `race` shape is over 1.5x. Repeating
a seed moved the `race` averages by up to 1.2 points.

A race is not free. "Lost" is the time it wasted, in calls of the fastest kernel:

| Op | Calls per race, median / worst | Lost calls, median / worst |
| --- | --- | --- |
| gemm | 22 / 44 | 12 / 57 |
| trsm | 20 / 55 | 9 / 199 |
| syev | 42 / 96 | 26 / 87 |

The worst case on any seed was 305 lost calls (trsm, order 501). A new shape has to be called tens of times (syev: a few hundred) before `race` beats `tables`.

On an M5 Max with 32 GPU cores (Metal, commit 6af9f6a9, seeds 3 and 4), whose table the rules were partly
fitted to, so not an unseen device:

| Op | `tables` | `rules` | `race`, settled | `race` over 1.5x | Lost calls, median / worst |
| --- | --- | --- | --- | --- | --- |
| gemm | 23.1% | 37.6% | 1.6% | 0 of 160 | 18 / 114 |
| trsm | 7.1% | 14.3% | 3.5% | 2 of 160 | 11 / 1488 |
| syev | 6.4% | 6.1% | 2.7% | 2 of 160 | 61 / 474 |

Over all three ops `race` is 2.6% behind and `tables` 12.0%. The timings are noisy: trsm moved from 3.9%
to 2.4% when seed 3 was repeated. The large losses include Metal compiling each kernel on first use.

Known gaps: `rules` alone is worse than `tables` for gemm and trsm here, so shapes called once or twice
lose. The race misses `splitk:m=16:n=16:k=16:s=2` for some complex gemm shapes on Metal, by 10 to 27%.
Blackwell (sm_120) has only the replay above.

The other ops have a replay of the first call only (`rules`), against the fastest recorded kernel. Tables
with more than 5000 timed rows are scored on shapes the fit did not use, smaller ones on fitted shapes:

| Op | sm_120 | M5 Max | sm_89 |
| --- | --- | --- | --- |
| gemv | 5.0% | 0.4% |  |
| geqrf | 10.0% | 0.4% | 1.3% |
| gesv | 3.0% | 4.7% |  |
| gesvd | 6.9% | 9.6% |  |
| getrf | 7.7% | 3.1% |  |
| getri | 3.0% |  |  |
| getrs | 7.0% | 0.8% |  |
| hemm |  |  | 2.6% |
| herk |  | 1.6% |  |
| orgqr | 0.7% |  |  |
| ormqr | 0.0% |  |  |
| posv | 3.6% | 2.2% |  |
| potrf | 7.6% | 2.0% | 2.0% |
| potri |  | 2.7% | 0.0% |
| potrs |  | 2.8% | 2.8% |
| spmm | 3.0% |  |  |
| sygst |  | 3.4% | 3.8% |
| symm | 10.8% | 10.8% | 0.5% |
| syr2k | 6.0% |  |  |
| syrk | 3.8% | 0.6% |  |
| sysv |  | 0.1% | 4.2% |
| sytrf |  | 0.1% |  |
| sytrs |  | 4.9% | 9.8% |
| trmm | 7.4% | 6.2% |  |

The lists were picked among a few fits by these same scores, so expect a new device to do worse.

The other 26 ops on the same M5 Max (commit b6b08c8a, 20 random shapes per op, dtype and seed, seeds 3 and
4, 1920 shapes in all): `tables` is 10.6% behind the fastest kernel, `rules` 10.5% and `race` 1.8%.

- 8 shapes (0.4%) are over 1.5x with `race` and 73 over 1.1x. A rerun put none of the 8 over 1.5x again, but
  two others, both potrf.
- 2 ops average over 3%: getrs (4.0%) and potrf (3.9%).
- A race takes 19 calls in the median and 165 at worst. The loss is 27 settled calls in the median and
  11309 at worst, in a run that began with few compiled kernels, so much of it is Metal compiling.
- An op built from other ops races slowly, because its children settle first.

Two defects made an earlier run (commit 85d71491) worse, at 2.7% and 24 shapes over 1.5x:

- The plain and the transposed trmm inside potri shared one race. It could settle while a gemm race inside
  the losing arm was still open, for good.
- An arm was dropped after a single timed run. potrf's fastest kernel, timed once on a GPU still slow from
  idling, lost its place in 2 of 6 processes.

The same shapes on an RTX 4090 (float and cfloat; `race` at commit 1a254760): `tables` is 29.6% behind the
fastest kernel, `rules` 16.2% and `race` 0.7%.

- 13 of 1960 shapes are over 1.1x with `race` and none over 1.5x.
- `tables` is worst on symm: 263% on average, and up to 717x for small float matrices in batches of
  thousands.
- A race takes 32 calls in the median and 227 at worst. The composite ops lose most: one sytrf shape
  (n = 58, batch 3051) about 5 s in all.
- The run at b6b08c8a showed spmm up to 47x slow, since every size query asked cuSPARSE, which walks the CSR
  arrays from the host. Small sygvd lost 0.02 ms per call to sizing every arm of every nested op. A settled
  shape asks its winner only, and spmm takes its rules.

With `race` as the default (commit 30d9e628) the same 1960 shapes on the RTX 4090 give 0.7% for `race`,
16.0% for `rules` and 29.0% for `tables`, and none over 1.5x. gemm, trsm and syev, 80 shapes each: `race`
3.4%, 0.5% and 0.7%, `tables` 35.8%, 18.7% and 11.7%. gemm's 7 shapes over 1.1x (worst 1.37x) take under
0.4 ms a call.

On the M5 Max the 1920 shapes of the other 26 ops give 2.3% for `race`, 10.4% for `rules` and 9.8% for
`tables` at that commit. 14 shapes are over 1.5x with `race`; 13 of them fell below it when timed again. A
race takes 19 calls in the median and 165 at worst.

Blackwell (sm_120) could not be timed before the tables went. A replay of the race on its recorded timings,
19 ops, gives 0.24% once settled (gemm 1.6%, spmm 3.0%) and 6.1% for the first call; the tables, scored on
rows left out of them, 3.7%. The rules were fitted to the same timings, so expect a real run to do worse. hemm,
her2k, herk, potri, potrs, sygst, sygvd, sysv, sytrf and sytrs have no sm_120 timings at all.

The whole test suite with every op racing, on the RTX 4090: 145 cases fail in 68 of 277 programs, without a
hang, a crash or a failed accuracy check. 84 name a kernel and 59 compare the numbers of two calls.

## Rules and race: the gate {#rules-and-race-the-gate}

`select_pilot_benchmark` times every candidate and both modes on random shapes. A change to the rules or the race
passes on a machine when `race` averages within 3% of the fastest kernel, no more than 2% of shapes
are over 1.5x, and a second seed gives the same result.
