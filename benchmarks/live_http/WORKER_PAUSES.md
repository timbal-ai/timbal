# Worker pauses under 128 concurrent HTTP requests

**P2 — Health p95 fell from 78.1 ms to 35.5 ms** in a matched rerun of
the [82 ms cancellation workload](DIAGNOSTICS.md). First text arrived
sooner. Both builds served 128 simultaneous model streams when every
client waited for its peers before cancelling. The scheduled provider
starts, client pools and Python garbage collector settings were unchanged.

## What blocked the loop

Each build ran 80 bursts of 128 requests on the same host. A client
cancelled after its first text delta. The worker stored the replay log
for ten seconds. An independent process issued a health check every
20 ms even while other checks were outstanding. All 10,240 cancellations
on each build returned 204. The streaming fixture independently counted
exactly 10,240 interrupted generations per build.

| Immediate cancellation | Previous | Updated |
| --- | ---: | ---: |
| Health p95 / max, ms | 78.1 / 157.0 | 35.5 / 83.6 |
| Health checks ≥100 ms / all | 42 / 1,655 | 0 / 1,487 |
| First text p95, ms | 395.8 | 339.7 |
| Median burst's first text p95, ms | 343.2 | 318.0 |
| Cancellation acknowledgment p95, ms | 6.7 | 6.9 |
| Median burst duration, ms | 400.0 | 367.8 |
| Peak simultaneous generations | 26 | 30 |
| Peak / idle worker RSS, MiB | 124.9 / 99.6 | 114.2 / 91.5 |
| Time in full collections, ms | 2,307 | 1,514 |
| Time in job expiry checks, ms | 1,864 | 38 |

**P2 — Job expiry scanned the retained history for every new request.**
At about 2,000 retained jobs, the median cost across bursts 17–80 was
25.4 ms per burst. [JobStore](../../python/timbal/server/jobs.py) now
indexes finished IDs in completion order. All jobs use the same retention
window, so a sweep stops at the first unexpired entry. Reusing an ID
removes its old index entry. Lookup still checks the requested job's
expiration directly. A non-replayable run keeps only its ID and finish
time for duplicate detection. The updated median was 0.55 ms per burst.

**P2 — Retained task objects increased garbage collection work.**
The [HTTP worker](../../python/timbal/server/http.py) releases its reference
to each completed task, including its context and potential cancellation
traceback. The job still holds its events for replay. Standalone stores
keep completed task handles by default. Both workers ran 35 full
collections during active load. The longest pause fell from 83.2 ms
to 60.9 ms.

Full collections overlapped 113 of the 119 original checks taking at
least 60 ms. They accounted for 6.45 of the 11.08 combined seconds these
probes waited. After the change, **all 25 remaining checks ≥60 ms**
overlapped a full collection. This is the main remaining source of
long pauses observed here. Multiple probes can wait through one pause,
and garbage collection can occur during a sweep. Overlap times cannot
be summed as independent causes.

**P2 — Cancellation before startup could leave a reader waiting.** A
task cancelled before entering its coroutine skips that coroutine's
cleanup. A completion callback now closes the log and makes the ID eligible
for expiry in that case. The [job tests](../../python/tests/server/test_jobs.py)
also cover ID reuse, completion order, expiry without a scan and replay
after the task reference is released.

## First text and concurrency checks

The immediate-cancel peak depends on how quickly the first streams stop.
The second test held all cancellations until every client saw its first
nonempty text delta. This makes capacity directly observable. Eight waves
of 128 requests passed per worker. First text excludes the wait for peers.
A third test checked ten waves mixing ordinary runs, streamed responses,
cancellation and disconnects followed by cursor replay.

| Workload | Health p95 before → after | First text p95 before → after | Peak generations before → after |
| --- | ---: | ---: | ---: |
| Wait for every stream | 40.3 → 35.9 ms | 282.2 → 275.6 ms | 128 → 128 |
| Mixed requests | 33.1 → 22.2 ms | 770.7 → 716.3 ms | 72 → 74 |

When cancellations arrived together, acknowledgment p95 rose from
72.0 to 75.9 ms. The client's time before sending headers also rose,
from 47.1 to 51.4 ms at p95. Mixed cancellation p95 fell from 40.4
to 37.4 ms. This pair of short trials provides no evidence of a
universal improvement in cancellation time.

I also tested allowing more provider starts per event-loop turn.
In exploratory mixed runs with one, two and four starts per pool, pooled
first-text p95 was 873, 1,063 and 1,122 ms respectively. The final
worker retains the previous single start per turn. The limit applies
to starts and leaves all in-flight streams concurrent.

## Normal replay retention

With the default 300-second window, each build ran 36 bursts of 128
immediate cancellations. Health p95 fell from 85.4 to 40.8 ms and pooled
first-text p95 from 409.8 to 361.7 ms. Median burst duration fell from
400.8 to 371.8 ms. Acknowledgment p95 went from 7.0 to 7.6 ms. Peak
upstream overlap was 14 before and 15 after. After 12 seconds idle both
workers still held all 4,608 jobs and zero upstream sockets, at 143.0
and 100.2 MiB RSS respectively. This short run exercised the production
retention setting. It does not estimate memory after five minutes of
sustained traffic.

## Method and reproduction

These were sequential loopback tests on a single SDK-free Timbal 3.0.0b1
worker. The fixture emulated OpenAI Responses and Anthropic Messages over
TCP. The measurements isolate worker and client behavior. No provider
inference time or platform proxy latency is included. Each pair is a
sample on one host. The median of per-burst p95s matches the earlier
report. The pooled p95 weights every successful stream equally.

Use the [stress setup](STRESS.md#reproduce) to define `stress_timbal`.
Compare the scheduled-start SDK-free wheel from the previous diagnostics
with the same wheel plus the changes in `server/jobs.py` and the HTTP
lifespan's `JobStore(retain_tasks=False)`. Use the same updated driver in
both cases. Each run also includes two warmup and two final probes.
Choose distinct output paths for each build.

```bash
burst_test() {
  stress_timbal --diagnose --fixed-rate --interval 0.3 --concurrency 128 "$@"
}
cancel_test() {
  burst_test --cancel-only --reuse --pools 32 --client-ttl 1 --trace-sockets "$@"
}
cancel_test --waves 80 --trace-pauses --retention 10 --cooldown 16 --output "$work/immediate.json"
cancel_test --waves 8 --cancel-together --retention 10 --cooldown 6 --output "$work/together.json"
burst_test --waves 10 --retention 10 --cooldown 6 --output "$work/mixed.json"
cancel_test --waves 36 --trace-pauses --retention 300 --cooldown 12 --output "$work/retained.json"
```

[Measurement archive](results/worker-pauses.json) includes the p50, p95
and maximum where available. In the diagnostic worker `--trace-pauses`
records GC callbacks and times each sweep using the host monotonic clock.
The independent reader and worker share that clock. The per-burst arrays
include the intersection of each pause with the active load window.
Warmup, inter-wave drains, cooldown and final probes are excluded.
Both 80-wave trials ended with zero retained jobs, events, cached clients
or upstream sockets after a 16-second cooldown.

The selected offline suite passed all 1,481 cases, including 55 job
lifecycle tests. It excluded 90 cases. These performance checks used
local fixtures and did not repeat the earlier paid provider calls.
