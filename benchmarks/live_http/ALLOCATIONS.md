# Allocation pressure in the SDK-free worker

**P2 — Live replay objects made full collections progressively slower.**
A second problem kept completed tasks alive until cyclic collection. The
two changes below reduce how much Python has to scan and reclaim. The
frequency of full collections stayed close to one every two to three
bursts. GC thresholds, collection scheduling, provider start pacing,
pool sizes and replay retention are unchanged.

## Why the pauses happen

I compared the [previous worker](WORKER_PAUSES.md), preserved at
`d88ea5bf`, with the updated worker at `84cd2609` on CPython 3.12.8, macOS arm64.
The scratch wheels use the same locked server dependencies and include
neither provider SDK. Each worker received bursts of 128 requests from
a separate process. The upstream fixture streamed both OpenAI Responses
and Anthropic Messages over TCP.

In a separate diagnostic run of 16 bursts, clients cancelled as soon as
they saw text. I sampled every eighth young collection and counted
tracked objects immediately before and after each natural full
collection. Sampling adds work to the worker, so these runs contribute
no latency measurements.

| During 2,048 requests with 300 s retention | Checkpoint | Updated |
| --- | ---: | ---: |
| Generation 0 / 1 / 2 collections | 877 / 79 / 7 | 866 / 78 / 7 |
| Objects collected by generation 2 | 54,480 | 1,705 |
| Net decline in tasks during full collections | 1,666 | 0 |
| Net decline in run contexts | 1,666 | 0 |
| Net decline in spans | 3,332 | 0 |
| Tracked objects just after the last full collection | 164,842 | 142,593 |
| Of those, Timbal event objects and their typed parts | 10,210 | 142 |

**P2 — Concurrent work keeps filling the young generation.** The top
types sampled in both builds were tuples, closure cells, coroutines,
lists and dictionaries. Across the 14 full collections the worker
reported `gc.get_count()` values from `(701, 0, 11)` to `(712, 0, 11)`
with thresholds of `(700, 10, 10)`. The Python frame active when a
collection started varied across job creation, ASGI routing, provider
requests and event-loop callbacks. That frame identifies where a pause
began. It cannot attribute all the earlier allocations to one line.
The normal-retention timing run showed the same pattern without
heap sampling. There were 1,947 young collections, 177 middle ones and
16 full ones at the checkpoint, then 1,945, 176 and 16 after the change.
That is about 11 young collections per middle collection and 11 middle
collections per full collection on this interpreter under this load.

**P2 — Finished tasks remained in cycles.** The task's context variables
held the run context. Its `_driver` field pointed back to the same task.
Dropping the HTTP job's task handle left that cycle intact. The
[run lifecycle](../../python/timbal/core/run_lifecycle.py) now saves a
weak reference for [abandoned stream ownership](../../python/timbal/state/context.py).
A retained run can still recognize its consumer while that task lives.
The regression test holds the context while allowing the task to die.

**P2 — Replay kept entire event graphs alive.** A live event used to be
serialized for the byte cap, serialized again for SSE and retained as an
object for later reads. The [HTTP server](../../python/timbal/server/http.py)
now snapshots its ASCII JSON once at each yield. The log counts the
payload bytes and sends that same string. Only a reconnect pays for
decoding it into a replay page. Reusing or mutating an event object
after a yield cannot change the prior frame. `/run` and standalone
[JobStore](../../python/timbal/server/jobs.py) callers keep the original
event types by default.

The last full collections in the two runs occurred at different moments
during a burst. The counts above include live requests and differ from
idle memory. The event counts stayed constant across the collections
themselves, consistent with the checkpoint keeping those objects for
replay. A tracked object count is neither allocated bytes nor RSS.

## Isolating the changes

Three exploratory runs used 36 bursts of 128 immediate cancellations
and a ten-second retention window. Each had 16 full collections.

| Build | Time in full GC | Health p95 | First text p95 |
| --- | ---: | ---: | ---: |
| Checkpoint | 613 ms | 34.5 ms | 341.8 ms |
| Weak driver reference only | 507 ms | 39.0 ms | 340.0 ms |
| Weak reference and JSON snapshots | 380 ms | 25.6 ms | 318.4 ms |

The weak reference helped reclaim tasks promptly. Its latency effect
alone was inconclusive. The largest reduction in pause time came when
the replay log stopped retaining the event graphs as well.

I also tested a scratch build that discarded HTTPX's stream on a
successful response once it had closed. The response and its bound
stream refer back to each other. In that run GC reported **zero**
objects reclaimed across all generations during active load. It still
spent 383 ms in 16 full collections, health p95 was 24.8 ms and first
text p95 was 326.6 ms. This immediate-cancellation test showed no clear full-GC
benefit. The synchronized workload below was more sensitive.

## Matched load tests

The driver and streaming fixture ran in separate processes from each
other and the worker. A fourth process scheduled independent health
checks every 20 ms while requests were active. The timing summary
excludes gaps between bursts, warmup, cooldown and final probes.
First text is the client time to the first nonempty text delta, pooled
across streams. Full GC time sums the intersections of generation 2
pauses with active load. Only the diagnostic worker has the observer.
No benchmark forces a collection.

### Immediate cancellation

Each run used 80 bursts of 128 immediate cancellations and a ten-second
replay window. The second pair reversed execution order. Each cell shows
checkpoint → updated in milliseconds, except the last column.

| Order | Health p95 | First text p95 | Cancel p95 | Median burst | Total full GC | Checks ≥60 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint first | 39.2 → 31.8 | 355.3 → 334.0 | 7.1 → 7.0 | 372.4 → 356.3 | 1499 → 925 | 32 → 7 |
| Updated first | 33.4 → 27.0 | 337.4 → 311.9 | 6.4 → 6.6 | 359.4 → 354.9 | 1457 → 858 | 21 → 0 |

Each build handled 20,480 cancellations across the two runs. Every
cancel returned 204 and the fixture counted exactly as many interrupted
streams. All four runs had 35 full collections. Combined full GC time
fell **39.7%**, from 2,956 to 1,783 ms. The longest single pause across
each pair fell from 64.7 to 37.5 ms. The first checkpoint run used the
prior pause recorder. I added per-generation reclaimed counts to the
recorder during the comparison. The reverse-order pair used identical
instrumentation.

**P2 — Some delays remain outside full GC.** Full collections overlapped
46 of 53 slow checks at the checkpoint and only 2 of 7 on the updated
worker. There were 3,024 and 2,913 active checks respectively. In the
updated runs, p95 before ASGI dispatch was 31.6 and 26.8 ms, while
the health handler through response start took at most 0.12 ms at p95.
That interval before dispatch includes local transport, scheduling and
queuing. These measurements do not separate the three. An overlap is
evidence of a shared interval. It cannot explain the entire wait by itself.

Peak RSS moved from 110.3 to 113.5 MiB in the first pair and 121.7
to 118.8 MiB in the repeat. All four workers had zero retained jobs,
events, cached provider clients, in-flight requests and upstream sockets
after the 16-second cooldown. Each then passed two final probes.

### Normal retention and memory

With the default 300-second replay window I ran 36 bursts of 128 requests
on each build. Both had 16 full collections. The longest pause fell
from 68.2 to 30.5 ms. All nine checkpoint health checks taking 60 ms
or longer overlapped full collections. The updated worker had none.

| Metric | Checkpoint | Updated |
| --- | ---: | ---: |
| Full GC time | 642 ms | 378 ms |
| Health p95 | 30.9 ms | 26.8 ms |
| First text p95 | 331.4 ms | 312.1 ms |
| Peak RSS | 120.5 MiB | 115.9 MiB |
| Idle RSS after 12 s | 115.7 MiB | 113.3 MiB |
| Python allocated blocks at idle | 674,545 | 487,209 |
| Idle jobs / events | 4,608 / 20,736 | 4,608 / 20,736 |
| Idle upstream sockets / cached clients | 0 / 0 | 0 / 0 |

Block counts include the interpreter and diagnostics. Both processes
started near 325,000 blocks. The difference in live Python allocations
did not translate into a comparable drop in resident memory. Peak RSS
varied across runs. This test ended before the retention window filled,
and the memory cost of stored JSON depends on payload size and escaping.

### First text, concurrency and replay

When clients cancel immediately the number of overlapping generations
depends on how quickly the first ones stop. To measure capacity, all
128 clients waited for every peer to see text before any client sent
a cancellation. The first-text timer stops before waiting. A second,
longer pair reversed execution order. The 40-burst pair ran the updated
worker first, with pause tracing on both builds. Times in ms, checkpoint → updated.

| Bursts | Health p95 | First text p95 | Median burst’s first text p95 | Cancel p95 | Peak generations |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 40.7 → 33.2 | 243.0 → 247.0 | 238.9 → 238.2 | 68.2 → 73.9 | 128 → 128 |
| 24 | 38.9 → 38.2 | 255.1 → 257.1 | 241.2 → 229.7 | 70.9 → 85.1 | 128 → 128 |
| 40 | 41.9 → 31.1 | 273.8 → 249.3 | 257.1 → 239.2 | 72.9 → 71.9 | 128 → 128 |

**P2 — The synchronized burst has a noisy tail.** In the 24-burst
comparison two updated bursts had first-text p95 of 751 and 431 ms.
All other updated bursts had p95 below 250 ms. Both outliers remain
in the totals. At cancellation the driver took 40.4 → 55.1 ms at p95
from request start until it began sending HTTP headers. Time from
headers to ASGI dispatch was 28.5 → 31.1 ms and time in ASGI through
response start was 0.088 → 0.089 ms. Phase percentiles are separate
distributions. They cannot be added or used to assign an exact share
of the regression. The 24-burst run had no pause trace, so the cause
of its two slowest bursts is unresolved.

With pause tracing enabled in the 40-burst repeat, full GC time fell
from 1,345 to 915 ms over 28 collections on each worker. Health checks
at or above 60 ms fell from 14 to 1. The driver's p95 before sending
cancel headers was 41.6 → 42.0 ms. The two shorter trials show small
increases in pooled first-text p95, and the longer trial improved.
Median first text improved in all three trials. There is no consistent
latency penalty or loss of concurrency in these samples. They do not
guarantee the latency of an individual request.

**P3 — Some closed response objects survive until full collection.**
In a separate 16-burst heap sample with all clients waiting for text,
1,576 HTTPX response objects disappeared across 12 full collections,
compared with 31 in the updated immediate cancellation sample. Task
and run context counts did not decline during these collections.
The fixture recorded every expected interruption and zero active streams.
These are retained Python objects. The socket and pool checks found
no persistent open requests.

The [experimental patch](closed-response.patch) cut time in full GC
from 915 to 742 ms under 40 synchronized bursts. First text p95 was
249.3 → 233.2 ms and health p95 31.1 → 30.4 ms. All 128 generations
overlapped and the worker still ran 28 full collections despite
reclaiming zero cyclic objects during active load. This single trial
compares the updated worker to the same worker with the patch. It
directly replaces a closed successful response’s stream, which may
affect instrumentation that inspects it later. The patch is saved for
reproduction and excluded from the runtime and live provider tests.
To try it, apply it to a scratch copy of `84cd2609` before building
the wheel and repeat the 40-burst test.

The mixed test had 320 ordinary runs, 480 streamed completions, 320
cancellations and 160 early disconnects per build. Each disconnected
reader rejoined through the cursor endpoint and verified the final
output. Health p95 fell from 30.2 to 21.4 ms, pooled first text p95
from 790.3 to 724.9 ms and cancel p95 from 38.1 to 36.1 ms. The fixture
saw 74 and 76 simultaneous generations respectively.

The selected offline suite passed 1,777 tests with 90 integration cases
deselected. It includes abandoned stream ownership and background tasks,
task release with a retained context, replay of mutable objects and the
byte cap on encoded frames.

### Live provider smoke test

I also ran 20 requests directly and 20 through the Timbal platform
proxies, split evenly between GPT-4.1 mini and Claude Haiku 4.5 on
the updated wheel. Each route included two warmup runs, 16 concurrent
mixed requests and two final probes. All 40 passed. Each route saw
four successful cancellations and two successful disconnects with
cursor replay. After 12 seconds idle both workers had zero upstream
sockets or cached clients. These are functional checks. Provider
inference and network variability are excluded from the timing tables.

To repeat these billable checks with [configured credentials](INTEGRATION.md#repeat-the-checks),
use the updated `stress_timbal` function from the setup below. The
platform run used the configured Timbal profile.

```bash
stress_timbal --route direct --waves 1 --concurrency 16 --interval 0.2 --cooldown 12 --output "$work/direct.json"
stress_timbal --route platform --waves 1 --concurrency 16 --interval 0.2 --cooldown 12 --output "$work/platform.json"
```

## Reproduction

Use the [stress setup](STRESS.md#reproduce) for each wheel. Substitute
the checkpoint or updated server target while keeping the diagnostic
scripts from this directory. Use a fresh output directory per build.
The cancellation tests reused 32 downstream client pools, with a
one-second client keepalive and a five-second server keepalive.

```bash
burst_test() {
  stress_timbal --diagnose --fixed-rate --interval 0.3 --concurrency 128 "$@"
}
cancel_test() {
  burst_test --cancel-only --reuse --pools 32 --client-ttl 1 --trace-sockets "$@"
}
cancel_test --waves 80 --trace-pauses --retention 10 --cooldown 16 --output "$work/immediate.json"
cancel_test --waves 36 --trace-pauses --retention 300 --cooldown 12 --output "$work/retained.json"
cancel_test --waves 24 --cancel-together --retention 10 --cooldown 6 --output "$work/together.json"
cancel_test --waves 40 --cancel-together --trace-pauses --retention 10 --cooldown 6 --output "$work/together-traced.json"
burst_test --waves 10 --retention 10 --cooldown 6 --output "$work/mixed.json"
cancel_test --waves 16 --trace-pauses --trace-allocations --retention 300 --cooldown 6 --output "$work/heap.json"
cancel_test --waves 16 --cancel-together --trace-pauses --trace-allocations --retention 300 --cooldown 6 --output "$work/heap-together.json"
```

[Measurement archive](results/allocations.json) contains the timing
summaries, memory samples, exploratory comparisons and heap counts.
`--trace-allocations` keeps counts and frame locations without collecting
request contents. Its young-generation histogram combines the 20 most
common types in each sample. It cannot count allocations that have
already been freed. Run it separately from timing comparisons.
