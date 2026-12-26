# Rules and race: selection without tuned tables {#design_rules_and_race}

> **Status:** pilot · gemm, trsm and syev, off by default. Not yet timed on a GPU.

The tuned tables (@ref design_tuning_data) hold only on the device that produced them, and a new
device needs a tuning run. This pilot replaces them with a short rule list per op, compiled into the
library, and lets the caller's device settle the close calls while the program runs.

`BATCHLAS_SELECT` picks the mode: `tables` (default), `rules` or `race`. Every other op, a pinned
route and `can_run` behave the same in all three.

## Rules and race: the rules {#rules-and-race-the-rules}

`src/select/rules.cc` holds the lists. A rule is a set of conditions on the op's key and a ranked
list of kernels; the first rule that matches leads, and later matches fill in behind it. The first
kernel that `can_run` accepts is the choice in `rules` mode.

The lists were fitted to the timed rows of the sm_120 and apple_m5_max tables, each device with
equal weight. Two gemm kernels were added after the first RTX 4090 timings, where they won shapes the
lists did not reach. The lists are not a tuning product: no build step, hash or generator follows them.

## Rules and race: the race {#rules-and-race-the-race}

In `race` mode the first call of a shape fixes its arms, at most eight kernels for gemm
and four for trsm and syev: the winners of up to
two settled shapes near it, then the rules' order. Successive calls run different arms on the
caller's own data. Every arm is a correct kernel, so nothing is copied and no result is thrown away;
the cost is that some early calls run a slower kernel.

- Each arm runs once untimed (JIT, module load), then twice timed, or five times where the fastest
  arm takes under 0.2 ms. An arm 1.5x behind the leader
  after a timed run leaves. The fastest wins; within 3% the earlier arm does.
- **A timed call blocks** until its work is done. Once a shape is settled its calls are asynchronous
  again.
- **Nested ops.** syev calls trsm and gemm, which race too. A parent's time is discarded while a
  child inside it is still racing, so children settle first.
- **Threads.** One thread times at a time. The others run the leader so far, untimed.
- **Workspace.** `<op>_buffer_size` returns the most any arm of the shape needs
  (`select::workspace_of`), so a buffer sized before, during or after a race serves every call. An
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
between two machines whose races ended differently. Within one syev call, equal matrices can differ
too: a large batch is solved in chunks, and the gemm and trsm calls of each chunk may still be racing.

For bitwise-repeatable runs use `tables` or `rules`, pin the route, or start every run from one
finished cache file. Nothing races inside a pinned call.

## Rules and race: evidence so far {#rules-and-race-evidence}

A replay of the recorded table timings, with rules fitted to one half of the M5 Max shapes and a
sample of the sm_120 shapes, and scored on others (average slowdown against the fastest kernel):

| Op | sm_120, first call | sm_120, settled | M5 Max, first call | M5 Max, settled |
| --- | --- | --- | --- | --- |
| gemm | 11.2% | 5.5% | 7.9% | 0.4% |
| trsm | 6.6% | 0.0% | 4.1% | 0.0% |
| syev | 7.3% | 0.2% | 4.2% | 0.0% |

The replay uses medians, so it has no timing noise. These rows are for four arms. With eight arms
gemm settles 1.6% off on sm_120 and 0.1% on the M5 Max, scored on shapes that include fitted ones.

On an RTX 4090, which no fit used, the first version (four arms, commit 4d038c4e) averaged over 40
random shapes and two seeds, float then cfloat:

| Op | `tables` | `rules` | `race`, settled |
| --- | --- | --- | --- |
| gemm | 38-50%, 15-18% | 34-36%, 25-26% | 16-17%, 10-11% |
| trsm | 26-35%, 14-15% | 24-34%, 23-25% | 10-13%, 7-11% |
| syev | 10-13%, 16-17% | 13-14%, 13% | 4-5%, 3% |

Most of the loss in `race` was on calls under 0.1 ms, where choosing a kernel cost microseconds. A
microbenchmark on a CPU queue now puts a whole selection at 0.4 us in `race`, 0.6 us in `rules` and
1.3 us in `tables`; the GPU timings have not been repeated since.

## Rules and race: the gate {#rules-and-race-the-gate}

`select_pilot_benchmark` times every candidate and the three modes on random shapes. The pilot
passes on a machine when `race` averages within 3% of the fastest kernel, no more than 2% of shapes
are over 1.5x, and a second seed gives the same result.
