# Allocation pressure and cancellation latency

The [HTTPX pool change](HTTP_POOL.md) improved first text but increased
the cost of cancelling streams. This experiment starts from that
checkpoint, `b4c52567`, and compares it with `9a1d4e4f`. Both versions
run without the provider SDKs.

**P2 — Immediate cancellation p95 fell from 34.3 to 17.0 ms.** Across
18,432 matched requests per version, full collections fell from 104 to 91
and total full GC pause time fell from 2.78 to 2.35 seconds. All 9,408
cancels per version returned HTTP 204 and interrupted the upstream stream.

**P2 — The complete-stream tests reached 128 simultaneous streams.**
Over three runs of 2,048 completions each, median peak RSS fell from
127.55 to 106.00 MiB. Full collections fell from 41 to 33 and cumulative
full GC time fell from 1,145 to 889 ms. Median run-level first-text p95
improved from 336 to 322 ms. Tail latency varied enough that these tests
cannot guarantee faster first text on every burst.

## Why these changes

**P2 — Most cancel time elapsed before the ASGI handler ran.** At the
checkpoint, the immediate-cancel request took 34.3 ms at p95. The portion
between the driver's connection setup and ASGI dispatch was 28.8 ms.
The handler itself took 0.11 ms. Each unfinished HTTP/1.1 response
generally loses its socket. During bursts, replacement connections and
new streaming work compete with cancellation requests on the same loop.
Each phase has its own distribution. Their p95s do not add up.

**P2 — Repeated backend detection added work to each dial.** In a separate
profile of 576 immediate cancellations and four probes, httpcore 1.0.9
called the import machinery from its backend detector 4,064 times. Without
`sniffio`, every lookup tries to import the missing module. Including it
in the server extra costs 23,097 bytes and lets Python cache the import.
This helps new connections. The package alone did little for cancellation.

**P2 — Sustained streams repeatedly allocated timers and replay strings.**
Heap samples during complete streams contained async generator sends,
coroutines, bound methods, contexts and timer handles. The samples count
objects still alive when sampled, so they cannot measure all allocation
traffic. The per-read timeout previously scheduled then cancelled a new
timer on every chunk, even for streams delivering text every few milliseconds.

- The [idle watchdog](../../python/timbal/core/llm/retry.py) schedules an
  early wakeup halfway through the configured timeout. Fast reads share
  that wakeup. When it fires, asyncio arms the current read's exact
  deadline if a read is in progress. A suspended consumer has no active
  timeout. A completed, failed or cancelled attempt cancels its pending
  wakeup. A regression test checks that 100 quick reads use one timer.
- The [transport](../../python/timbal/core/llm/http_transport.py) reuses the
  JSON decoder for each endpoint. The object hook and validation stay
  the same.
- The [HTTP replay log](../../python/timbal/server/jobs.py) shares a
  192-character prefix when consecutive long payloads start identically.
  This captures repeated run, path and call metadata without relying on a
  particular schema. The original size still controls eviction. Readers
  reconstruct each original string, and the prefix expires when the last
  suffix leaves the log. Standalone logs and logs without a byte cap keep
  their original storage.

No GC settings or collection scheduling changed. Each provider client
still has at most eight HTTPX pools, 1,000 active connections and 128
idle connections across those pools. The diagnostic driver runs health
checks every 20 ms from a separate process.

**P2 — Pacing every replacement penalized recovery.** An early version
paced a start for each cancellation, bounded by the idle capacity.
The next burst of completed streams then waited behind new connections.
In a short alternating trial, the three completed bursts had first-text
p95s of 539, 558 and 544 ms. This was the reason to add
`--recovery` to the [driver](stress_server.py). A second version limited
the number of paced starts but applied the rule on any cancellation.
Mixed first-text p95 rose from 326 to 389 ms in that trial.

The retained rule is local to each cached provider client. An interruption
can initiate pacing when demand has drained to eight or fewer borrowers,
including queued borrowers. A paced stream that also aborts renews this
short window. During it, starts share a gate released on the next loop
turn. Normal completion clears the counter. After eight admissions without
renewal the counter also reaches zero. Starts already queued on the gate
finish in order. Other providers have independent gates. The per-pool
spacing for claiming reusable HTTP/1.1 connections is unchanged. No gate
is held while waiting for a provider response.

## Reading the results

The checkpoint and updated wheel were installed separately and precompiled
on one arm64 Mac with CPython 3.12.8, HTTPX 0.28.1 and httpcore 1.0.9.
The Uvicorn worker, HTTP client, TCP provider fixture and health probe
ran in separate processes. The fixture emitted OpenAI Responses and
Anthropic Messages streams. First text measures driver launch through
the first nonempty text delta, including all queueing. Model inference
and external network latency are outside this measurement.

The complete tests use 16 bursts of 128, each with a unique run ID and
64 more text chunks at 8 ms intervals. Clients validate sequence numbers,
text, terminal output and usage. Immediate tests send 24 bursts and cancel
each request on first text. The 16 synchronized bursts wait until every
client has text before sending any cancel. That wait is excluded from
both timing measurements. Mixed tests cover 320 runs, 480 full streams,
320 cancellations and 160 disconnects with cursor replay. Recovery tests
alternate five immediate-cancel bursts and five complete bursts.

All p95s pool individual samples within one run. Full GC time sums pauses
overlapping active bursts. Collection counts are a measure of GC pressure,
not a count of individual allocations. RSS is sampled every 300 ms and at
drain points. The ten-second replay retention window keeps these tests
short. Real deployments with longer retention can accumulate more jobs.
## Matched benchmarks

Each cell shows checkpoint → updated. Latencies are milliseconds.
The repeats ran the updated version first. The third pairs returned to checkpoint first.

| Workload | Young GC | Full GC | Full GC ms | First text p95 | Cancel p95 | Health p95 | Peak streams |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Immediate cancel | 1700 → 1185 | 14 → 10 | 367.6 → 226.1 | 312.5 → 271.2 | 34.3 → 17.0 | 44.1 → 27.2 | 73 → 64 |
| Complete | 1553 → 1316 | 13 → 11 | 382.7 → 283.9 | 335.8 → 258.9 | — | 45.7 → 33.7 | 128 → 128 |
| Synchronized cancel | 1223 → 1206 | 10 → 10 | 247.8 → 259.7 | 212.2 → 208.1 | 69.8 → 66.9 | 34.4 → 25.3 | 128 → 128 |
| Mixed | 833 → 772 | 7 → 7 | 151.8 → 155.5 | 325.7 → 297.9 | 63.9 → 49.5 | 35.6 → 34.7 | 110 → 112 |
| Recovery | 894 → 785 | 8 → 7 | 211.9 → 179.0 | 287.3 → 287.3 | 50.1 → 47.8 | 40.4 → 38.3 | 128 → 128 |
| Complete repeat | 1544 → 1289 | 13 → 11 | 339.0 → 290.4 | 296.9 → 321.7 | — | 37.2 → 37.8 | 128 → 128 |
| Synchronized repeat | 1235 → 1207 | 10 → 10 | 262.9 → 251.5 | 218.0 → 199.9 | 84.6 → 68.1 | 36.1 → 28.8 | 128 → 128 |
| Recovery repeat | 857 → 773 | 7 → 7 | 176.8 → 205.3 | 299.3 → 517.1 | 52.5 → 57.5 | 41.4 → 68.5 | 128 → 128 |
| Complete third pair | 1765 → 1255 | 15 → 11 | 423.7 → 315.1 | 344.6 → 345.3 | — | 44.2 → 49.3 | 128 → 128 |
| Recovery third pair | 867 → 793 | 7 → 7 | 212.4 → 181.9 | 304.3 → 286.0 | 48.0 → 45.7 | 39.5 → 34.9 | 128 → 128 |

| Workload | Peak RSS, MiB | Median burst, ms | Active time, s |
| --- | ---: | ---: | ---: |
| Immediate cancel | 93.0 → 93.1 | 333.7 → 298.3 | 8.2 → 7.4 |
| Complete | 125.8 → 111.0 | 912.0 → 841.1 | 14.9 → 13.5 |
| Synchronized cancel | 96.7 → 97.3 | 349.1 → 333.6 | 5.6 → 5.3 |
| Mixed | 97.5 → 96.0 | 642.2 → 604.3 | 6.6 → 6.1 |
| Recovery | 112.8 → 102.1 | 611.3 → 608.3 | 6.0 → 6.0 |
| Complete repeat | 129.4 → 106.0 | 874.3 → 865.6 | 14.0 → 14.1 |
| Synchronized repeat | 98.4 → 97.0 | 354.0 → 327.4 | 5.7 → 5.2 |
| Recovery repeat | 109.7 → 95.5 | 624.0 → 779.8 | 6.2 → 7.0 |
| Complete third pair | 127.5 → 102.8 | 898.8 → 905.0 | 14.6 → 14.8 |
| Recovery third pair | 108.2 → 100.5 | 609.4 → 597.2 | 6.2 → 6.0 |

**P2 — Cancellation latency improved most under repeated interruptions.**
For 3,072 immediate cancels, acknowledgment p50 fell from 21.1 to 4.4 ms
and p95 fell from 34.3 to 17.0 ms. Pre-dispatch p95 fell from 28.8 to
13.6 ms. The worst acknowledgment still rose from 57.8 to 108.1 ms.
Peak upstream overlap in this workload fell from 73 to 64 because clients
cancel as soon as they receive text. The synchronized test separately
checks that the worker can sustain 128 in flight.

**P2 — Synchronized cancellations still contend in the driver.** In
the first pair, the driver's pool and connection phase took 39.0 → 42.8 ms
at p95, and pre-dispatch time took 27.7 → 19.8 ms. The handler itself
remained below 0.1 ms at p95. This benchmark uses the same clients for
streams and cancel requests, so those clients must acquire another
connection at the barrier.

**P2 — One complete-stream repeat had a slower tail.** The updated
worker's eleventh burst reached 513 ms at first-text p95. That burst
spent 83 ms in GC and 0.63 ms in job expiry. The independent probe's
maximum scheduling delay across the run was 50 ms. The measurements
cannot attribute the whole spike to GC or to the server. In all three
pairs the median of the 16 per-burst p95s improved. The table retains
the slower aggregate results.

**P2 — Recovery still has some variance.** In the first pair, first-text
p95 across all
1,280 alternating requests was 287.3 ms on both versions. Looking only at
the five completed bursts immediately after cancellations, the median
of their individual p95s rose from 288.7 to 310.6 ms. That is a residual
trade-off worth tracking for workloads that switch abruptly between
mass cancellation and full completions.

The driver then recorded first text separately for the 640 completed
streams following cancellations in each repeat. Their p95 rose from
309 to 447 ms in the reversed pair and fell from 336 to 309 ms in
the third pair. The slowest run also had a 76 ms delay in the independent
probe's schedule. Both runs are in the archive.

**P2 — Fewer timers and smaller retained logs.** In an isolated counter
test, I wrapped the event loop's `call_at` and ran 128 concurrent
`_retry_on_error` iterators at the default 300-second timeout. Each
yielded 65 items with `asyncio.sleep(0)` between them. The 66 reads per
stream include the end-of-stream read. The checkpoint scheduled 8,448
timers and the new implementation scheduled 128. This counts only the
idle watchdog on fast streams. A slower stream may need additional wakeups.

In the first complete run the peak retained event counts were 90,099
and 90,240. The worker's RSS plateaued as older logs expired. All jobs,
events, upstream sockets and cached clients were gone after cooldown.
RSS includes interpreter and allocator arenas that can remain resident.

| Worker RSS, MiB | Start | Burst 4 | Burst 8 | Burst 12 | Burst 16 | After cooldown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Checkpoint | 71.80 | 100.27 | 116.77 | 125.81 | 123.23 | 122.20 |
| Updated | 71.41 | 97.48 | 105.80 | 110.78 | 111.05 | 102.73 |

## Socket reuse and correctness

**P2 — The new worker kept the full warm pool.** In two separate traced
tests, one with both providers and one with OpenAI only, each first burst
used two existing sockets and 126 new ones. The next 512 requests in
each test reused sockets with zero lost claims and zero send errors.
The fixture counted 130 TCP peers in each case, including two new
connections for the post-cleanup probes. In mixed traffic both builds
used 418 distinct peers. Closing a partially read HTTP/1.1 response
requires a new socket for a later request.

The full load tests used a local TCP provider. Independent driver checks
confirmed that every cancel returned HTTP 204, every cancelled request
interrupted an upstream stream, and every disconnected reader could
replay its remaining events. No worker ended with an active job, a busy
connection or a socket in CLOSE_WAIT. Idle TCP connections can briefly
enter CLOSE_WAIT as the upstream keepalive window expires. The final
probes deliberately reopen connections after the idle sample.

**P3 — Live checks passed on both routes.** The final isolated wheel
made 16 requests directly and 16 via the platform proxies using OpenAI
GPT-4.1 mini and Claude Haiku 4.5. Each route included four probes, three
ordinary runs, four complete streams, three cancellations and two
disconnects followed by replay. Both workers released upstream sockets
and clients during cooldown. These small live checks establish functional
coverage only. The matched load tests above used local fixtures.

The selected local HTTP, LLM, lifecycle, replay, agent, collector and
email regression suites passed 2,141 tests with 97 deselected. Additional
isolated imports verified the missing-extra error in a server-only install
and successful email validation in an evals install. Neither environment
had the OpenAI or Anthropic SDK.

## Dependencies and disk size

**P3 — The base installation drops two distributions and the server drops
one overall.** `email-validator` and `dnspython` are now installed through
`timbal[evals]` or `timbal[all]`. The server gains `sniffio`. The eval
registry still imports without email validation. The `email!` validator
loads its Pydantic adapter on first use and explains how to install the
extra if missing. Applications using Pydantic's `EmailStr` in their own
schemas should explicitly depend on `pydantic[email]`.

| Installed files, MiB | Checkpoint | Updated |
| --- | ---: | ---: |
| Linux x86-64 base | 60.50 | 59.36 |
| Linux x86-64 server | 62.27 | 61.16 |
| macOS arm64 base | 44.26 | 43.12 |
| macOS arm64 server | 46.38 | 45.27 |

These measurements sum distribution files without bytecode for the locked
CPython 3.12 wheel installs. The base is the dependency closure from the
same target without the server extra. Both Timbal wheels round to 1.82 MiB.
The SDKs were already absent from both targets. The original beta's
[server footprint](README.md#framework-size) was 68.80 MiB on Linux.

**P3 — A broad upgrade showed no clear advantage.** In separate
12-burst immediate-cancel trials with 128 clients and no socket tracing,
I varied the packages available to the checkpoint worker. One trial
per configuration is useful for screening only.

| Trial | First text p95, ms | Cancel p95, ms | Young collections | Full collections |
| --- | ---: | ---: | ---: | ---: |
| Locked server | 275.1 | 33.2 | 874 | 7 |
| Add sniffio | 243.6 | 38.7 | 855 | 7 |
| Add httptools | 260.0 | 31.1 | 869 | 7 |
| Add uvloop | 265.1 | 69.6 | 798 | 7 |
| Resolve updated server dependencies | 289.7 | 32.3 | 906 | 8 |

The upgrade trial included HTTPX 0.29.0, FastAPI 0.168.3, Starlette 1.11.2
and Uvicorn 0.58.0. No broad upgrades or optional event loop changes
are in the lockfile. On Linux, zstandard 0.25.0 still accounts for
22.76 MiB. Its 0.26.0 wheel measured 22.85 MiB. Removing it would require
verifying compressed platform trace reads across deployments. MCP also
brings in packages used in other integrations. Removing those requires
separate compatibility work.
## Reproduce

Use the [isolated installation](STRESS.md#reproduce) for each revision
and the current driver for both. Compile both targets before recording RSS.
Each command starts a new worker. Run them serially with different output
paths for each revision.

```bash
.venv/bin/python -S -m compileall -q "$work/server"
pressure_test() {
  stress_timbal --diagnose --fixed-rate --interval 0.3 --concurrency 128 --retention 10 --cooldown 16 --trace-pauses "$@"
}
persistent_test() {
  pressure_test --reuse --pools 32 --client-ttl 1 --trace-sockets "$@"
}
persistent_test --cancel-only --waves 24 --cooldown 3 --output "$work/cancel.json"
persistent_test --cancel-only --cancel-together --waves 16 --cooldown 3 --output "$work/held.json"
persistent_test --stream-only --chunks 64 --waves 16 --output "$work/complete.json"
pressure_test --waves 10 --output "$work/mixed.json"
persistent_test --recovery --chunks 64 --waves 10 --cooldown 12 --output "$work/recovery.json"
persistent_test --stream-only --chunks 64 --waves 5 --cooldown 12 --trace-pool --output "$work/both.json"
persistent_test --stream-only --chunks 64 --waves 5 --cooldown 12 --trace-pool --provider openai --output "$work/single.json"
```

The three-second idle window checks that cancelled streams release their
sockets. Tests that leave reusable sockets open allow at least 12 seconds
for cleanup. Some exploratory trials used a one-second cooldown and
failed the final idle-socket assertion with 128 reusable sockets still
open. Those trials are excluded from the matched results. Their timing
only informed the follow-up experiments.

The [results archive](results/stream-pressure.json) includes the GC and
latency distributions, wave-level first-text and cancellation p95s,
sampled RSS, drain counts, connection traces and package footprints.
The live checks use the [billable commands](STRESS.md#reproduce) with
one wave of 12, 0.2-second samples and 12 seconds of idle time per route.
