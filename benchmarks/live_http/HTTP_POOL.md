# First text under 128 concurrent HTTP streams

**P2 — Requests queued behind other starts and competed for idle sockets.**
The earlier [first-text p95 of 1,615 ms](STREAM_ALLOCATIONS.md) came from
the local streaming fixture. It included the load generator, Timbal and
the provider HTTP round trip. There was no model inference in that number.

**P2 — First text arrived 78% sooner at p95.** Across 2,048 completed
requests with both installations precompiled, p95 fell from 1,383 to
299 ms. Both reached 128 simultaneous upstream streams. The updated
worker used 130 distinct upstream connections including probes, down
from 390. Peak resident memory rose by 16.6 MiB, and cancellation
acknowledgments slowed under immediate churn.

## Where the time went

The worker previously admitted one start per provider pool and scheduled
its release on the next event-loop turn. At 64 requests per provider this
creates a queue. A turn gets expensive while dozens of earlier responses
are delivering text. Within HTTPX, httpcore 1.0.9 can assign an idle
HTTP/1.1 socket to several requests before one of them claims it. The
others see `ConnectionNotAvailable`, clear the assignment and repeat the
search. These are internal attempts to get a connection. They do not
resubmit a model request.

Each scan examines the existing connections, checks idle sockets for
readability and iterates over the pool again for each idle connection
when enforcing the keep-alive limit. This synchronous work blocks
unrelated requests on the same worker. A separate profile of 388 upstream
requests counted 1.43 million outer `is_idle` calls and 34,620 socket
readability checks. The times below come from a separate run without
cProfile.

| Five traced bursts of 128, two providers | Checkpoint | Updated |
| --- | ---: | ---: |
| First text p95 at driver | 1,599.6 ms | 299.1 ms |
| Driver start to ASGI dispatch p95 | 544.9 ms | 103.1 ms |
| ASGI dispatch to provider borrow p95 | 145.0 ms | 60.2 ms |
| Waiting to start in Timbal p95 | 1,159.8 ms | 121.1 ms |
| Admitted to upstream header send p95 | 545.2 ms | 60.9 ms |
| Sending headers to receiving response headers p95 | 73.7 ms | 71.1 ms |
| Response headers to text at driver p95 | 41.8 ms | 12.5 ms |
| Pool assignment scans | 3,083 | 1,288 |
| Lost socket claims | 1,795 | 0 |
| Cumulative synchronous scan time | 3,324 ms | 201 ms |
| Reused sockets on requests after the first burst | 455 / 512 | 512 / 512 |

The driver joined timestamps by run ID using the same host monotonic
clock. Each row has its own distribution, so the p95s cannot be added.
The first stage includes the downstream client and server scheduling.
The admission-to-send stage includes request construction and any TCP
setup. Scan counts and time include two warmup and two final probes.
The updated worker made exactly two scans per request including probes,
one at entry and one at release. The diagnostic hooks run only in the
isolated local worker with `--trace-pool`.

## How the transport works

The [provider client](../../python/timbal/core/llm/http_transport.py)
starts with one HTTPX client per credential, URL, provider and proxy
mode. Borrowers choose the pool with the fewest active and waiting
requests. Once every pool has four users, the next request can create
another pool, up to eight. Each HTTPX client has its own start gate.
Two scheduled turns give httpcore a chance to claim the socket. These
turns are a pacing heuristic, with no dependency on the network and no
lock held until the response completes. HTTPX still owns connection
management. Only the diagnostic worker inspects httpcore internals.

The pools for a given credential and endpoint share a verified TLS
context and split the original 1,000-connection limit into 125 each.
Up to 16 idle connections per pool allow one credential to reuse a 128-stream burst. That raises
the former idle limit by 28 sockets per fully loaded credential. The
[reaper](../../python/timbal/core/llm/clients.py) detaches expired pools
before closing them even while other pools are in use. Queued borrowers
also prevent retirement. HTTPX keep-alive expiry and the worker sweep
interval remain five seconds. No GC settings changed.

## Alternatives

**P2 — Pacing alone removed the races but left a long queue.** Keeping
a single pool per provider and adding only the second scheduled turn
eliminated the lost claims. The five-burst control (`ponlygate`) still
spent 1,022 ms scanning connections, waited 697 ms at p95 for admission
and delivered first text in 886 ms at p95. Only 120 simultaneous streams
reached the fixture. The split pools addressed the remaining queue.

**P2 — Increasing the number of simultaneous starts on one pool made
contention worse.** In an initial five-burst test, the checkpoint measured
1,384 ms at p95. Allowing four starts together on that pool raised it to
2,605 ms. Two, four and eight separate pools per provider with the old
pacing gave 837, 530 and 380 ms. These pilots used one worker per variant.
The load generator used 32 clients throughout.

I isolated the extra loop turn with ten pools. Lost claims fell from
538 to zero and first text from 334 to 310 ms. Twenty pools with the
same delay got to 275 ms, but health p95 reached 47 ms and the worker
needed more HTTP clients. The eight-pool build also eliminated measured
collisions and allows equal shares of the 1,000 active and 128 idle
budgets. More clients incur setup, memory and cleanup costs.

| Five traced bursts with 128 idle slots in total per provider | First text p95 | Health p95 | Lost claims |
| --- | ---: | ---: | ---: |
| Eight pools sharing one start slot | 563 ms | 24 ms | 2 |
| Eight pools sharing two start slots | 413 ms | 28 ms | 4 |
| Four independently paced pools | 376 ms | 29 ms | 0 |
| Eight independently paced pools | 299 ms | 39 ms | 0 |

All four cases reached 128 simultaneous upstream streams and reused
512 of 512 repeat requests. The two shared schedules released their
slots on the next turn. They slowed first text but spread work more
evenly. With two shared slots, a separate 12-burst pilot acknowledged
immediate cancellations in 12.7 ms at p95.

The [measurement archive](results/http-pool.json) records the first
series under `s1` and `s2`, the traced ten- and twenty-pool experiments
under `s3` and the alternative schedules under `s4`. The unsharded
four-start pilot is `s1ppS4`. The other `pp` suffixes give the pool
count and `pdelay` adds the second scheduled turn. The pilot budgets
divided the original 1,000 and 100 limits evenly, rounding down.

## Sustained traffic

I used one SDK-free Uvicorn worker on CPython 3.12.8, macOS arm64,
HTTPX 0.28.1 and httpcore 1.0.9. The driver and the streaming provider
fixture each ran in their own process. An independent process issued a
health request every 20 ms. The two builds were `f4c3f3c4` and
`ce93d55f`. Each row shows checkpoint → updated. Times are milliseconds.
These runs had GC diagnostics enabled and the extra pool trace disabled.
The mixed workload used fresh driver clients. The other rows used 32
persistent driver clients with downstream socket tracing.

| Workload | First text p95 | Median burst | Health p95 | Full GCs | Peak upstream streams |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,048 completions | 1,383 → 311 | 1,979 → 937 | 33 → 91 | 10 → 13 | 126 → 128 |
| Same, updated worker first | 1,410 → 297 | 2,049 → 924 | 33 → 37 | 10 → 13 | 128 → 128 |
| Same, both installations precompiled | 1,383 → 299 | 1,997 → 919 | 32 → 34 | 10 → 13 | 128 → 128 |
| 3,072 immediate cancels | 299 → 282 | 344 → 335 | 18 → 38 | 9 → 14 | 14 → 64 |
| 2,048 synchronized cancels | 238 → 215 | 381 → 354 | 30 → 38 | 10 → 10 | 128 → 128 |
| 1,280 mixed requests | 690 → 316 | 1,052 → 665 | 19 → 32 | 5 → 7 | 74 → 110 |

Complete streams emitted their unique run ID and 64 more text chunks
with 8 ms sleeps. The driver verified SSE sequencing, all text, terminal
output and usage. Each complete-stream trial used 16 bursts of 128, two warmup requests
and two final probes. The worker saw 392 and 387 distinct upstream TCP
peers in the first two checkpoint runs versus 130 in each updated run.
The two final probes intentionally reconnect after cleanup.

**P2 — More work overlapped on each event-loop turn.** The updated
worker used 15.54 and 14.77 seconds of active burst time for the first
two complete runs, down from 28.43 and 29.25. It spent 421 and 361 ms in
full GC, up from 252 and 238 ms. More requests were live at once and
completed replay logs accumulated faster inside the ten-second test
retention window. The number of active upstream sockets and the amount
of retained replay history therefore differ at a given instant.

**P2 — One sustained run had a long stall.** In the first updated run,
burst nine lasted 1,509 ms. The event-loop timer was up to 492 ms late.
All 38 health checks over 100 ms overlapped loop stalls. That burst spent
114 ms in GC and less than 1 ms in job expiry. These observations leave
part of the stall unexplained. No probe crossed 100 ms on the reversed
updated run. Both results are included. The health handler itself took
0.21 ms at p95 in the affected run.

**P2 — The faster run retained more replay data and used more memory.**
The first pairs started with different sets of cached bytecode. To
compare RSS I precompiled both targets and reran the same 2,048 requests.
Initial worker RSS matched within 0.1 MiB. Peak RSS increased by 16.6 MiB.
These are sampled process measurements. They include the different
amounts of replay history and cannot be attributed entirely to HTTPX.

| Precompiled target, 16 bursts | Checkpoint | Updated |
| --- | ---: | ---: |
| Initial RSS | 71.61 MiB | 71.67 MiB |
| Peak RSS | 114.39 MiB | 130.95 MiB |
| RSS after cooldown | 109.22 MiB | 126.66 MiB |
| Peak retained jobs | 768 | 1,276 |
| Peak retained events | 54,144 | 89,677 |
| Upstream TCP peers including probes | 390 | 130 |
| First text p50 | 540.5 ms | 198.8 ms |
| First text p95 | 1,382.8 ms | 298.7 ms |
| Independent health p95 | 32.3 ms | 34.4 ms |
| Health checks over 100 ms | 0 | 0 |
| Full GC pause time | 247 ms | 349 ms |
| Active burst time | 28.98 s | 14.74 s |

### Cancellation and disconnects

**P2 — Acknowledging a cancellation took longer under immediate churn.**
Cancel-request p95 went from 6.4 to 31.0 ms. Time before dispatch to
ASGI rose from 5.4 to 26.7 ms at p95. The updated worker overlapped
64 upstream streams before clients cancelled versus 14 before. When
every client waited for all 128 to see text before cancelling, both
workers reached 128 and cancel p95 was 65.3 → 66.6 ms. First text
always excludes the wait at that barrier.

The mixed test included 320 ordinary runs, 480 streamed completions,
320 cancellations and 160 early disconnects with verified cursor replay.
Cancellation acknowledgment p95 rose from 35.1 to 57.2 ms. The faster
starts also used more sockets in this workload. Across ten bursts the
fixture saw 378 → 418 peers, including the two final probes. Each side
interrupted 320 streams and the final drain retained 56 → 96 idle
sockets. Cancelling an unfinished HTTP/1.1 response discards its
connection. Both builds returned HTTP 204 for all 5,440 cancellations
and the fixture recorded the same number of interruptions.

During cooldown some sockets entered `CLOSE_WAIT` between the fixture's
keep-alive expiry and the worker sweep. Each 16-second cooldown ended
with zero upstream sockets, cached clients, in-flight requests, jobs
and retained events. The 10-second retention is a benchmark setting.
Production retention is unchanged.

### All 128 requests using one credential

**P2 — The checkpoint lost responses on reused connections.** With
OpenAI Responses framing for all requests, the checkpoint missed seven
of 640 responses and peaked at 108 simultaneous streams. A repeat with
upstream exception counters showed six HTTPX `ReadError` failures on
reused sockets. On another run, only two of seven read errors had an
observed assignment marked for closure within the client pool. That
race alone cannot explain all the errors. Retries were disabled in
every local workload. Each failed baseline remains in the archive.

The updated worker completed all 640 requests, hit 128 overlapping
streams and reused all 512 connections on repeat bursts. First text
p95 was 376 ms versus 2,105 ms among successful checkpoint requests
on the initial run. The updated trace recorded zero lost claims and
zero assignments marked for closure.

Two additional controls passed all response checks but remained slow.
Increasing only the checkpoint's idle limit to 128 produced a first-text
p95 of 2,862 ms with 1,792 lost claims. Giving only the fixture a 30-second
keep-alive window instead of five seconds produced 2,184 ms with 2,468
lost claims. This is consistent with an expiry race while waiting to
send. The exact cause of each failed read remains unconfirmed. The
correlation and idle-limit controls overlapped some functional testing
and are included for diagnosis only. All main comparisons used
the original five-second fixture timeout.

### Live and regression checks

The updated wheel passed 16 real requests directly and 16 through the
Timbal platform proxies. Each route included two warmup requests, 12
concurrent requests and two final probes across GPT-4.1 mini and Claude
Haiku 4.5. The concurrent set included three ordinary runs, four full
streams, three explicit cancellations and two disconnects followed by
replay. Each worker reached four HTTPX pools and released all upstream
sockets and clients during the 12-second cooldown. These are functional
checks. The 128-way performance results use the local TCP provider.

The local HTTP, LLM, lifecycle, replay, agent and collector regression
suites passed 2,129 tests with 97 deselected. The
[transport tests](../../python/tests/core/llm/test_http_transport.py)
cover independent starts, cancellation while queued, reuse, retirement
during traffic and maintaining the provider headers across pools.

## Reproduce

Use the [isolated wheel setup](STRESS.md#reproduce) for each revision
with the same pinned dependencies. Use this directory's driver for both.
Run one workload at a time with a fresh worker and distinct output files.
The target is the directory containing the installed SDK-free wheel and
its dependencies. Precompile both installations with the worker's Python
before comparing resident memory.

```bash
.venv/bin/python -S -m compileall -q "$work/server"
burst_test() {
  stress_timbal --diagnose --fixed-rate --interval 0.3 --concurrency 128 --retention 10 --cooldown 16 --trace-pauses "$@"
}
reuse_test() {
  burst_test --reuse --pools 32 --client-ttl 1 --trace-sockets "$@"
}
reuse_test --stream-only --chunks 64 --waves 16 --output "$work/complete.json"
reuse_test --stream-only --chunks 64 --waves 5 --cooldown 12 --trace-pool --output "$work/trace.json"
reuse_test --stream-only --chunks 64 --waves 5 --cooldown 12 --trace-pool --provider openai --output "$work/single.json"
reuse_test --cancel-only --waves 24 --output "$work/cancel.json"
reuse_test --cancel-only --cancel-together --waves 16 --output "$work/held.json"
burst_test --waves 10 --output "$work/mixed.json"
```

`--pools` controls the downstream load generator only. `--trace-pool`
is restricted to diagnosed local complete streams. It uses private
httpcore instrumentation for the pinned versions and writes aggregate
counts and phase percentiles. The driver writes a JSON report before
asserting success, so a failed run can still be inspected. Low-level
errors are grouped by type without recording request bodies or secrets.
For the live smoke tests use the [billable commands](STRESS.md#reproduce)
with one wave, concurrency 12, 0.2-second samples and 12 seconds of idle
time on each route.
