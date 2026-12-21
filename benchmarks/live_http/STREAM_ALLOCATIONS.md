# Temporary allocations in the streaming worker

**P2 — 13.8% fewer full collections for the same work.** Across
28,928 requests per build, the worker went from 116 full collections
to 100. Total time in full GC fell 20.4%, from 3.40 to 2.71 seconds.
The combined rate fell from 0.95 to 0.83 per active second. Both builds
sustained 128 simultaneous model streams. These totals describe the
tested mix of bursts. They are not a production traffic forecast.

**P2 — Fewer objects stay live between reads.** With 128 streams held
open, I counted 63,320 GC-tracked objects with an allocation traceback
in the [checkpoint](ALLOCATIONS.md) and 55,555 in the updated worker.
That is about 61 fewer per stream in this sample. The largest changes
were closure cells and tuples.

| Traced objects at the first cancellation | Checkpoint | Updated |
| --- | ---: | ---: |
| Closure cells | 6,208 | 3,136 |
| Tuples | 3,303 | 1,627 |
| Coroutines | 4,161 | 4,078 |
| Async generators | 3,328 | 3,328 |
| Total across all types | 63,320 | 55,555 |

The driver waited until all clients had received text before issuing any
cancellation. A diagnostic worker started tracing allocations on the
first stream, then sampled `gc.get_objects()` when it received the first
cancellation. The table counts only tracked objects with a traceback
from that interval. It includes networking and framework work and
excludes objects already released. It measures neither all allocations
nor bytes. The sample pauses the worker, so these runs were excluded from
every timing comparison.

## What changed

- [Runnable](../../python/timbal/core/runnable.py) publishes each item
  through a shared method. The former nested function held references to the
  runnable, context, span and queue for each suspended handler. Both the
  agent and its model use this path.
- [Model routing](../../python/timbal/core/llm/router.py) prepares each
  provider request in the router's own frame. This removes two closures.
  A provider that rejects an effort setting can still get one attempt
  without it, only before any output.
- [HTTP streaming](../../python/timbal/server/http.py) uses a shared SSE
  generator. On ASGI versions before 2.4 the request task sends frames
  and a single asyncio task watches for disconnects. The independent job
  continues for replay. On 2.4 and later the response keeps Starlette's
  existing handling.
- [Replay](../../python/timbal/server/jobs.py) keeps the encoded payloads
  and derives sequence numbers from the retained cursor when reading.
  Standalone jobs still keep their original entries. Inspecting
  `job.events` on a compact job now materializes a snapshot. The normal
  read path builds only the requested page. Readers create a future only
  if they may sleep, then recheck the cursor and completion to avoid
  missing a wakeup.

Provider pool limits, admission pacing, retry timing and global GC
settings are unchanged. The new code neither schedules nor forces a
collection. The separate HTTPX experiment in the previous report remains
unapplied.

## Which changes mattered

The pilots below show generation 0 collections at fixed request counts.
These more frequent collections make differences easier to measure
over short runs. Each row is a separate process.

| Workload | Variant | Young collections | Full collections |
| --- | --- | ---: | ---: |
| 12 bursts held for all streams | Checkpoint | 1,031 | 9 |
| Same | Remove handler and router closures | 974 | 8 |
| Same | Also use the asyncio disconnect watcher | 926 | 8 |
| Same | Also replace HTTPX SSE context managers | 914 | 8 |
| 8 bursts of complete streams | Checkpoint | 740 | 6 |
| Same | Closures, watcher and reader changes | 687 | 6 |
| Same | Also derive replay sequence numbers | 613 | 5 |

I left the HTTPX context managers in place. Replacing them saved only
12 more young collections in the synchronized pilot and did not avoid
another full collection. The compact storage pilot applied to every
job. The final change is scoped to encoded logs.

In the archive, `t1`, `t2` and `ts8` denote short synchronized,
immediate-cancel and complete-stream pilots. `clean7` is the checkpoint,
`tcore` removes closures, `ttask` adds the watcher, `ttransport` also
changes HTTPX context managers, `tselect` adds the reader changes to
`ttask` and `traw` also stores payloads without tuples.

## Matched benchmarks

Each build ran the same request counts on CPython 3.12.8 on one
arm64 Mac. The table shows checkpoint → candidate. Times are milliseconds.
Full GC time totals pauses intersecting the active bursts. First text
means the first nonempty text delta received over HTTP. The p95s pool
all successful streams or health checks in a run.

| Workload | Full collections | Full GC time | First text p95 | Health p95 | Peak streams |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediate cancellation | 35 → 30 | 849 → 729 | 313.2 → 319.3 | 25.6 → 33.3 | 20 → 25 |
| Repeat, reversed order | 35 → 30 | 997 → 808 | 343.5 → 342.9 | 28.0 → 25.4 | 26 → 26 |
| All streams held until first text | 28 → 25 | 1,032 → 799 | 295.8 → 252.4 | 42.9 → 30.5 | 128 → 128 |
| Complete streams | 12 → 10 | 365 → 264 | 1,709.0 → 1,615.0 | 44.6 → 39.6 | 122 → 128 |
| Mixed requests | 6 → 5 | 160 → 108 | 796.2 → 768.1 | 29.8 → 23.6 | 72 → 72 |

**P2 — Fewer full collections per request are reproducible under
cancellation.** Each immediate run sent 80 bursts of 128 requests.
Across two pairs that is 20,480 cancellations per build. Each worker
returned 204 for every cancellation and the provider counted exactly
that many interrupted streams. Generation 0 counts fell from 4,256 to
3,560 and from 4,260 to 3,547. Full collections fell from 70 to 60
combined, or 3.42 to 2.93 per thousand immediate cancellations.

**P2 — The first pair had slower tail latency.** I retained all outliers.
Burst 73 on the updated worker took 1,752 ms, of which
17 ms were spent in GC. The worker's maximum observed loop delay reached
1,285 ms and the separate health process was up to 1,001 ms late in this
run. The cause of the stall is unresolved. The repeat ran the updated
build first and avoided running other tests at the same time. Pooled
first text p95 was within 1 ms in that pair. The median of each burst's
first text p95 fell from 305 to 299 ms and from 335 to 320 ms across
the two pairs. Immediate cancellation acknowledgment p95 rose from
6.59 to 7.62 ms and from 7.83 to 7.97 ms.

All clients waited for the other streams before cancelling in the
40-burst synchronized test. Both workers reached 128 simultaneous
generations. First text excludes the wait for peers. Median burst
duration fell from 444 to 397 ms. The two workers spent 5.54% and
4.98% of active time in full collections. The candidate completed the
workload sooner, so collections per active second increased slightly
from 1.50 to 1.56 even though collections per 5,120 requests fell.
For immediate cancellation, the corresponding rates were 1.23 → 1.00
and 1.12 → 0.97 per active second.

### Complete streams and replay

The complete-stream workload used 16 bursts of 128 requests. Each
fixture stream starts with its run ID and emits 64 more text chunks.
The driver checked every SSE sequence number, the assembled text, the
final output and usage for 2,048 completions per worker. Full collections
fell from 12 to 10 or 0.37 to 0.31 per active second. The longest
pause fell from 43.6 to 30.2 ms. The candidate's pooled first text p95
improved by 94 ms, but its median burst's first text p95 increased from
1,560 to 1,591 ms. Total active time was 32.2 → 31.7 seconds. This is
a high-load local fixture, and most first-text time in this workload
remains outside full GC.

At the end of the storage pilot, all three workers retained 72,192
events for 1,024 jobs. The checkpoint had 631,064 Python allocation
blocks, the closure and reader variant 609,275, and the compact log
prototype 553,357. These counts include the interpreter and diagnostic
code. They do not measure bytes. Peak RSS in the final 16-burst
complete-stream comparison was 121.4 → 115.1 MiB.

The ten mixed bursts per build covered 320 ordinary runs, 480 streamed
completions, 320 cancellations and 160 early disconnects with successful
cursor replay. Median burst duration moved from 1,101 to 1,112 ms.
Both sets of ten bursts took about 11.18 active seconds.

**P2 — The idle window matters for socket checks.** In preliminary
complete-stream runs with only one second of idle time, all outputs
matched but the final cleanup assertion failed. The checkpoint still
had 124 upstream sockets, 61 in CLOSE_WAIT. Two prototypes showed the
same problem. The original cleanup assertions passed on all three
12-second pilots. The matched runs used 16 seconds and checked both
replay expiry and connection cleanup before the final two probes.
A one-second check cannot establish a lasting leak.

## Regression checks

The updated wheel matched the runtime in local commit `82818c95`.
The selected offline suite passed 2,127 tests with 97 cases deselected.
The [new reader tests](../../python/tests/server/test_stream_lifecycle.py)
cover blocked sends, both sides of the disconnect race, propagation
of send and receive errors, ASGI 2.4 delegation and paging through a
trimmed compact log. The [router test](../../python/tests/core/llm/test_reasoning_effort.py)
also checks that a 400 response after partial output cannot replay a
stream.

Both builds passed all 25,920 cancellations in the five matched trials,
with a matching interruption count at the fixture. The workers had zero
in-flight requests, upstream sockets, cached provider clients, retained
events and jobs after each 16-second cooldown.

I also ran 12 live requests directly and 12 through the Timbal platform
proxies on the candidate. Each route included two warmup runs, eight
concurrent requests and two final probes split across GPT-4.1 mini and
Claude Haiku 4.5. All 24 passed, including explicit cancellations and
a disconnect followed by cursor replay on each route. Both workers
released their upstream sockets and client pools after 12 idle seconds.
These were separate functional tests. To repeat them with configured
credentials use the [billable stress commands](STRESS.md#reproduce)
with one wave and concurrency eight per route.

## Reproduce

Use the [isolated wheel and stress setup](STRESS.md#reproduce) for the
checkpoint at `dc739a77` and the candidate at `82818c95`. Keep the driver from this
directory for both. Run one worker at a time with fresh output paths.
Each trial includes two warmup requests and two probes after cooldown.
The independent health process starts a request every 20 ms while the
driver is active. The times below exclude warmup, drains, idle periods and
probes. The driver alternates OpenAI Responses and Anthropic Messages
against a separate streaming fixture on localhost. No inference or
platform network time enters the matched comparisons.

```bash
burst_test() {
  stress_timbal --diagnose --fixed-rate --interval 0.3 --concurrency 128 --retention 10 --cooldown 16 "$@"
}
reuse_test() {
  burst_test --reuse --pools 32 --client-ttl 1 --trace-sockets "$@"
}
reuse_test --cancel-only --waves 80 --trace-pauses --output "$work/immediate.json"
reuse_test --cancel-only --cancel-together --waves 40 --trace-pauses --output "$work/held.json"
reuse_test --stream-only --chunks 64 --waves 16 --trace-pauses --output "$work/complete.json"
burst_test --waves 10 --trace-pauses --output "$work/mixed.json"
reuse_test --cancel-only --cancel-together --waves 1 --trace-stream-objects --output "$work/sites.json"
```

The allocation sample used one burst and a one-second cooldown. To reproduce the complete-stream storage pilot, use 8 waves,
300 seconds of retention and 12 seconds of cooldown. The [archive](results/stream-allocations.json)
includes the counts, timings, peak and idle memory, and sampled allocation
sites. The number of streams overlapping in the immediate test is
sensitive to how quickly clients get text and cancel. The held test
checks capacity explicitly.
