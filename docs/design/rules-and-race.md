# Rules and race: how a kernel is chosen {#design_rules_and_race}

> **Status:** current · GPU queues race; CPU queues take the rules, except that gemv, potri and sygst race.

A short rule list per op is compiled into the library. On a GPU the caller's own calls settle the close cases while the program runs,
so a new device needs no tuning run. `BATCHLAS_SELECT` picks the mode, `rules` or `race`. A pinned route and `can_run` behave the same in both.

## Rules and race: the rules {#rules-and-race-the-rules}

`src/select/rules.cc` holds the lists. A rule is a set of conditions on the op's key and a ranked list of kernels; the first rule that
matches leads, and later matches fill in behind it. The first kernel that `can_run` accepts is the choice in `rules` mode. A rule can stand
alone: with one kernel there is no race.

The rules were fitted on GPUs, to timings from an RTX 4090, a Blackwell and an M5 Max. On a CPU queue only gemv, potri, spmm and sygst have rules, and
every other op takes its last-resort order. her2k and sygvd were never timed, so their lists are the least certain. The vendor arms of
orgqr, sygvd and sytrf call cuSOLVER once per matrix, so they race only up to batch 4 or near a shape one has won.

## Rules and race: the race {#rules-and-race-the-race}

In `race` mode the first call of a shape fixes its arms: the winners of up to two settled shapes near it, then the rules' order, at most
eight kernels for gemm, one for spmm and four for every other op. Successive calls run different arms on the caller's own data. Every arm
is a correct kernel, so no result is thrown away; the cost is that some early calls run a slower kernel.

- Each arm runs once untimed (JIT, module load), then twice timed, or five times where the fastest arm takes under 0.2 ms. An arm 1.5x
  behind the leader after two timed runs leaves, or 8x behind after one. The fastest wins; within 3% the earlier arm does.
- **On a CPU queue** (gemv, potri, sygst) the first eight times of each arm only drop clear losers.
- **A race pays its way.** Once a shape's race has lost 0.2 s, it may lose no more than its calls would have taken with the leader. The first
  runs of new arms share one such budget over all shapes, because a build that compiles each kernel at its first launch can lose seconds
  per arm.
- **A timed call blocks** until its work is done. Once a shape is settled its calls are asynchronous again. A program that queues a call
  behind work it releases only afterwards (a host task waiting for a signal) would hang: use `rules` there.
- **Nested ops.** syev calls trsm and gemm, which race too. A parent's time is discarded while a child inside it is still racing.
- **Shape.** The batch size is part of the shape for every op, and so
  are the side and the transpose, since they change which nested calls an arm makes. The
  number of nonzeros is not: spmm calls that differ only in sparsity share one race.
- **Threads.** One thread times at a time. The others run the leader so far, untimed.
- **Workspace.** `<op>_buffer_size` returns the most any arm of the shape needs, and what the winner needs once the race is settled. An arm that
  does not fit the caller's workspace does not run.

A shape called once runs the leading rule, or a settled neighbour's winner, at no extra cost.

## Rules and race: the cache file {#rules-and-race-the-cache-file}

Winners are appended to `batchlas/race-<version>.tsv` under `$XDG_CACHE_HOME`, else `~/.cache`.
`BATCHLAS_RACE_CACHE` names another file, or `off`. A line is device, op, dtype, key and winner. The
device includes its name and whether the vendor library is compiled in, so machines can share a file.

After changing a kernel without changing the version, delete the file.

## Rules and race: reproducibility {#rules-and-race-reproducibility}

Kernels round differently, so results can change in the last bits while a shape is racing, and between two machines whose races ended
differently. Within one call, equal matrices can differ too: a large batch is solved in parts, whose nested calls may still be racing.

For bitwise-repeatable runs use `rules`, pin the route, or start every run from one finished cache file. Nothing races inside a pinned call,
but its input may come from a call that did: pin getrf as well as getri. The test suite uses the rules unless `BATCHLAS_SELECT` is set; the
`<name>_race` ctest entries run seven suites with every op racing.

## Rules and race: evidence so far {#rules-and-race-evidence}

Random shapes the fit did not choose, average time behind the fastest kernel. `tables` is the selection up to 2.0, in git at commit
`0402c61b`.

| Device and ops | shapes | `tables` | `rules` | `race`, settled |
| --- | --- | --- | --- | --- |
| RTX 4090: gemm | 160 | 36.3% | 20.0% | 3.7% |
| RTX 4090: trsm | 160 | 21.9% | 15.3% | 0.8% |
| RTX 4090: syev | 160 | 12.7% | 5.3% | 1.0% |
| RTX 4090: the other 26 | 1960 | 29.6% | 16.2% | 0.7% |
| M5 Max: gemm, trsm, syev | 480 | 12.0% | | 2.6% |
| M5 Max: the other 26 | 1920 | 9.8% | 10.4% | 2.3% |

- **A race is not free.** It takes about 20 to 40 calls in the median and wastes the time of 9 to 60 calls of the fastest kernel. A new shape
  has to be called tens of times (syev: a few hundred) before `race` beats `tables`.
- **No shape on the RTX 4090 ended over 1.5x behind.** On the M5 Max 14 of 1920 did, and 13 of them not when timed again.
- **Blackwell** has only a replay of older timings: 0.24% once settled, 6.1% for the first call.
- **With every op racing** the test suite has 145 failing cases on the RTX 4090: they name a kernel or compare the bits of two calls. None
  failed an accuracy check.

## Rules and race: the gate {#rules-and-race-the-gate}

`select_pilot_benchmark` times every candidate and both modes on random shapes. A change to the rules or the race
passes on a machine when `race` averages within 3% of the fastest kernel, no more than 2% of shapes
are over 1.5x, and a second seed gives the same result.
