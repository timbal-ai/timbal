# What delayed upstream cancellation?

**P2 — A busy worker sometimes receives cancellation late.** The
[original replay test](REPLAY_MEMORY.md) measured 120 → 191 ms p95.
Two fresh live comparisons showed a smaller pooled gap of 141 → 164 ms.
The packed build was slower in both runs, but only three of six matched
cancellation waves were slower. Each wave has 32 cancellations, so its
p95 is the second slowest. A single burst can move several samples at
once. The long waits recur, but the evidence does not establish a fixed
71 ms replay penalty.

[Measurements by trial and build](results/cancellation.json) include
individual wave p95s and separate timings for model disconnect, HTTP 204,
trace acknowledgement and client EOF.

The encoding change cut upstream p95 by about 15 ms in both the live
and controlled comparisons. It kept the replay savings and model socket
reuse. Median first text and live time to client EOF deserve follow-up.

## Live platform

Each trial used 128 concurrent conversations for eight turns. Each turn
made three streaming requests with two 12 KiB tool results. The model
servers were deterministic OpenAI Responses and Anthropic Messages
fixtures on loopback. The platform stored and served real traces. The
driver cancelled 32 conversations on the first answer text after both
tools on turns 2, 4 and 6. Each resumed on the next turn.

* A is the unpacked control at `c40660cc`.
* B is packed replay at `c431e70f`, the starting point for this change.
* F is packed replay with faster encoding of shared history at `a72bfa97`.

| Per trial unless pooled | A | B | F |
| --- | ---: | ---: | ---: |
| Upstream close p95, stages run (ms) | 144 | 212 | 142 |
| Upstream close p95, callbacks run (ms) | 141 | 159 | 151 |
| Pooled upstream close p50 / p95 (ms) | 47 / 141 | 43 / 164 | 47 / 148 |
| Cancel POST 204 p95 (ms) | 113 | 138 | 122 |
| Last save acknowledgement p95 (ms) | 3,826 | 3,511 | 3,825 |
| Cancel to SSE EOF p95 (ms) | 3,828 | 3,513 | 3,828 |
| First text p50 / mean / p95 (ms) | 461 / 471 / 751 | 447 / 486 / 784 | 480 / 484 / 759 |
| First answer after both tools p95 (ms) | 2,141 | 2,123 | 1,970 |
| Worker loop lag p95 (ms) | 22.8 | 26.3 | 24.6 |
| CPU / time through drain (s) | 23.59 / 40.70 | 24.26 / 39.63 | 23.60 / 39.45 |
| Peak / 12 s idle RSS (MiB) | 923 / 739 | 761 / 698 | 736 / 633 |
| Stored replay (MiB) | 348.78 | 29.59 | 29.59 |
| Peak jobs / model streams | 128 / 128 | 128 / 128 | 128 / 128 |
| Model TCP peers per 3,072 calls | 306.5 | 255.5 | 249 |

Order was B1, A1, A2, B2, F2, F1. Suffix 1 used stage timing and
suffix 2 added callback profiling. Latency percentiles are nearest rank
over pooled samples for each build (192 cancels and 2,048 first texts).
Memory, CPU, elapsed time and TCP counts are averages over two fresh
workers. Counts include replacement sockets after cancellation. Platform
load and network timing varied. The F trials ran last, so live comparisons
alone cannot separate the code change from run order.

**P2 — First text and end of stream need separate tracking.** The live
first-text median grew 33 ms from B to F despite a lower mean and p95.
The median was higher in both live comparisons. Live EOF p95 grew 315 ms
alongside a 314 ms increase in the last trace acknowledgement. Measured
per cancellation, the p95 time from acknowledgement to EOF was 13 ms on B
and 15 ms on F. The worker still waits for the durable trace. Model work
stopped much earlier.

## Where the time went

The driver, Uvicorn worker and provider fixture use a same-host monotonic
clock. For B2's slowest ten cancels, the **mean** was 172 ms.

| Interval for those same ten requests | Mean (ms) |
| --- | ---: |
| Driver starts cancel to HTTPX starting the header write | 1.7 |
| Header write starts to Uvicorn receiving data | 114.1 |
| Uvicorn receives data to JobStore.cancel_job | 17.6 |
| Job cancellation to entering the model socket close | 38.1 |
| Socket close starts to the provider observing disconnect | 0.2 |

The first read includes socket acceptance and worker scheduling. It
does not measure pure network transit. During the full interval, callbacks
longer than 0.25 ms in `JobStore._run` overlapped 74.5 ms on average, and
`PlatformTracingProvider._send` overlapped 47.6 ms. Full GC overlapped
4.3 ms. These measurements overlap the stages and each other.

Of the ten slowest in each of A2 and B2, 19 of 20 used a fresh TCP
connection **from driver to /cancel**. All 20 closed upstream before
any job in their wave finished. B2 had already packed every job in
the previous wave. A2 had packing disabled. This makes concurrent
packing an unlikely direct cause, though retained memory and scheduling
can still change between builds.

On A2, median cancellation took 128 ms on a fresh control socket and
37 ms on a reused one. On B2, it took 144 ms and 37 ms respectively.
These cohorts also differ in
arrival time within a burst. Reuse helps avoid accepting a new socket,
but the worker must still run the handler and cancel the model task.

## What changed

The HTTP transport already used a guarded Pydantic Core encoder for
plain JSON. The shared-history serializer now uses the same helper on
message list slices when `deduplicate_history=True`. Floats, large
integers, custom values, cycles and invalid Unicode keep their prior
fallback. Metadata, trace format, retention, GC configuration, connection
limits and cancellation semantics are unchanged.

A separate encoding check used 45 message arrays from completed model
spans in 16 synthetic streams across both providers. All 45 matched the
original UTF-8 bytes. Median time per array fell from 408 to 148 µs for
the 26 arrays of 90–300 kB. For 16–90 kB it fell from 144 to 54 µs.
Each timing repeated its size group 35 times, with four timings per
encoder in alternating order. This measures the encoding step only.

## Loopback control

The same worker still serialized and compressed the traces and sent
HTTP PATCHes. A loopback endpoint read each body, waited 200 ms and
acknowledged it. This isolates much of the platform timing variation.
The endpoint has no persistent storage and requires parent cache hits.

| Normal cancel client | A | B | F |
| --- | ---: | ---: | ---: |
| Trials | 2 | 4 | 4 |
| Upstream close p95 by trial number (ms) | 147, 136 | 156, 146, 167, 168 | 135, 141, 149, 138 |
| Pooled upstream p50 / p95 (ms) | 43.9 / 138.5 | 47.0 / 151.6 | 40.8 / 136.1 |
| POST 204 p95 (ms) | 109.7 | 122.0 | 107.5 |
| Client EOF p95 (ms) | 1,137 | 942 | 905 |
| First text p50 / mean / p95 (ms) | 482 / 480 / 735 | 463 / 477 / 728 | 468 / 473 / 715 |
| First answer after both tools p95 (ms) | 2,100 | 2,045 | 1,986 |
| CPU / time through drain (s) | 21.61 / 24.18 | 21.79 / 23.90 | 21.23 / 23.32 |
| Peak / 2 s idle RSS (MiB) | 948 / 936 | 713 / 679 | 706 / 697 |
| Model TCP peers per 3,072 calls | 224 | 224 | 224 |

F had lower upstream p95 in all four paired trials and 7 of 12 matched
cancellation waves. Order was B3, F3, Fw, Bw, F4, B4, B5, A3r, F5,
F6, A4, B6. All used stage timing. The two A trials bracketed F5 and
F6. Comparisons are descriptive given the small number of independent
workers.

The number of fresh control sockets fell from 74 to 64 per 384 cancels.
Within those groups, upstream p95 fell from 214 to 190 ms on fresh sockets
and from 126 to 96 ms on reused sockets. There was still substantial
variation between waves.

**P2 — Small changes in typical first-text latency remain uncertain.**
Compared with B, F's pooled first text was 5 ms slower at the median,
4 ms faster at the mean and 13 ms faster at p95. Matching by trial
number and turn, the median change in turn-level medians was +1.4 ms
over 32 waves, with 15 faster and 17 slower. Peak RSS fell by 7 MiB,
but RSS after 2 seconds idle rose by 18 MiB. Idle values at 2 seconds
include reusable connections. The live 12-second measurement showed
lower idle RSS. These experiments cannot establish a zero-cost change.

Fw and Bw were separate diagnostics excluded from the table. Sixteen
concurrent health requests primed the driver's cancellation pool before
each interruption wave, outside the timer. No cancel opened a fresh
socket. Upstream close p95 was 130 ms on Fw and 140 ms on Bw. A warm
control connection alone cannot eliminate the tail.

## Correctness

All 18 completed trials reached 128 jobs and 128 simultaneous model
streams. All 1,728 interrupted upstreams closed. Every wave drained
with zero busy or in-flight provider requests and no missing tool
history. All 81,728 events per trial matched live stream digests across
2,880 replay pages, including partial runs. All six live trials had
zero idle model connections after 12 s. The platform applied 18,412
PATCHes. Independent reads after worker shutdown checked status, the two
tool spans and all three model histories for 576 cancellations and 156
successes.

**P3 — Benchmark shutdown.** The interrupted A trial was excluded in full.
After turn six the worker had no active jobs or pending saves. The model
server had seen every expected disconnect. The driver was still polling.
On interruption it printed a client EOF p95 of 889 ms. A manual
read of the diagnostic endpoint during the stall had consumed the wave
counters, so its subsequent assertions could not be used. The monitor
now checks a stop flag as well as task cancellation. This also covers
HTTP cleanup consuming a cancellation. A3r and later trials used the
guard, which only takes effect after the timed drain.

A focused driver check simulated a health request consuming cancellation.
The earlier loop tried to poll again. The guarded version exited on all
ten attempts.

## Reproduce

Use the [isolated beta installation](STRESS.md#reproduce) for each build
with `timbal[server,zstd]`. Set `base`, `packed`, `fast` and `monitor` to
absolute paths for A, B, F and the psutil installation. Run the same
driver for every worker. Tests used macOS arm64, CPython 3.12.8,
HTTPX 0.28.1, httpcore 1.0.9, Uvicorn 0.41.0 and Zstandard 0.25.0.
The optional callback hooks depend on CPython asyncio and Uvicorn h11
internals. They run only in the isolated benchmark worker.

```bash
out=$(mktemp -d)
export PYTHON_DOTENV_DISABLED=1 PYTHONPATH="$base:$monitor"

cancellation_trial() {
  .venv/bin/python -SB benchmarks/live_http/stress_history.py \
    --width 128 --turns 8 --fixture-keepalive 30 --dedup --check-replay "$@"
}
for build in base packed fast; do
  cancellation_trial --target "${!build}" --trace-fixture --idle 2 \
    --cancel-profile stages --output "$out/$build.json"
done
cancellation_trial --target "$packed" --trace-fixture --idle 2 \
  --cancel-profile stages --warm-cancel --output "$out/warm.json"
```

For live verification, set `TIMBAL_APP_ID` explicitly to a test app in
the selected profile. **Each live command persists 1,024 synthetic runs.**
Model traffic stays on loopback. Replace `callbacks` with `stages` for the
lighter probes. Use a fresh output path and process for each trial.

```bash
cancellation_trial --target "$fast" --live --idle 12 \
  --cancel-profile callbacks --output "$out/fast-live.json"
```

Use `waves[].samples_ms.cancel_upstream` for the primary metric. The
cancellation-only arrays and `checkpoints` share request order within a
wave. Compute intervals per request before aggregating. Percentiles of
individual stages do not add up to the end-to-end percentile.
