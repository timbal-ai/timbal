# Production tracing with 128 concurrent HTTP streams

**P1 — Trace transport cost dominated the end of the stream.** With the real
platform, median warm throughput went from 35.1 to 76.3 completed streams/s.
The p95 delay between last text and completion dropped from 2,110 to 275 ms,
with the same final save requirement. Median worker RSS after 384 requests
fell by 100.5 MiB. The trace payloads and server acknowledgments stayed
comparable.

## Results

The baseline is `d09e9d11`. The updated build is `cc00e3d5`. Each row
covers three fresh workers, each taking one cold and two warm bursts.
First text is the first nonempty text delta at the driver. End is the
time until the stream closes and the driver checks the final output.
Tail starts at the last text and includes finalization, trace storage and
the remaining response. The p95s are medians of burst p95s in milliseconds.
Their individual percentiles do not add up.

| Build | Trace storage | Cold first p95 | Warm first p50 | Warm first p95 | Warm tail p95 | Warm end p95 | Warm streams/s | CPU ms/stream, warm | Final RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | Off | 261.5 | 180.1 | 267.5 | 23.1 | 1,391.7 | 89.5 | 10.6 | 97.7 |
| Baseline | In memory | 261.2 | 159.3 | 279.3 | 27.0 | 1,388.2 | 90.0 | 10.4 | 99.6 |
| Baseline | Platform | 261.8 | 164.9 | 253.1 | 2,110.4 | 3,624.6 | 35.1 | 26.4 | 218.9 |
| Updated | Off | 302.5 | 166.9 | 273.8 | 23.5 | 1,374.7 | 91.1 | 10.5 | 98.4 |
| Updated | In memory | 262.8 | 175.0 | 274.1 | 23.2 | 1,397.5 | 90.2 | 10.5 | 99.6 |
| Updated | Platform | 252.2 | 151.5 | 234.3 | 275.0 | 1,645.8 | 76.3 | 11.4 | 118.4 |

Throughput is the median of 128 divided by burst wall time. RSS is the
median of worker samples after the third burst, before replay expiry.
Workers started near 71 MiB. The driver also sampled RSS about every
25 ms. Each trial used one arm64 Mac, CPython 3.12.8, Uvicorn 0.41.0,
HTTPX 0.28.1 and httpcore 1.0.9. The baseline ran first. Within each
build the modes rotated so each ran once in each position.

**P2 — First text and completion tell different stories.** The platform
receives the terminal save after the model produces text in this workload.
With the updated build the platform still costs about 16% of throughput
and 20 MiB of RSS relative to off. Live PATCH p95 was about 214 ms warm,
measured inside HTTPX. This excludes waiting for the client and for socket
assignment in Timbal. Cold bursts still establish TLS connections. Their
throughput improved from 35.2 to 64.6 streams/s. Network, scheduling and
GC variation can affect the smaller differences in first text.

**P3 — Keep watching first text with tracing disabled.** The cold off result
in the main comparison increased by 41 ms. We followed up after the
idle cleanup change. Four alternating pairs with only the first burst
gave 250.6 vs 262.4 ms with tracing off and 249.8 vs 251.6 ms in memory.
Five further pairs using the earlier streaming driver without the trace
probe gave 284.7 vs 296.6 ms cold and 294.0 vs 302.4 ms warm with tracing
off. This driver disconnects and replays one reader in eight. Cold p95
increased in four of those five pairs. The range overlaps across builds,
and the size of the difference varies. We cannot rule out a modest cost
in the disabled path. No platform pool is created in that mode. The live
first-text measurements provide no evidence that pooling speeds up first
text, since the first trace write happens later.

**P2 — In-memory storage grows with run count.** The memory provider kept all
384 traces per worker. The platform provider kept the latest 256, about
0.76 MiB of serialized snapshots, independently of HTTP replay. In-memory
storage has no automatic eviction. The short comparison does not establish
long-term memory stability. All workers retained the same 384 replay logs,
51,648 events, with the original five-minute production window.

## What changed

[HTTP jobs](../../python/timbal/server/jobs.py) wrap each invocation in a
platform HTTP session. The [trace provider](../../python/timbal/state/tracing/providers/platform.py)
respects a caller-owned session, so it never reached its shared pool in
these server jobs. Each baseline burst created 128 clients and synchronously
loaded the CA bundle 128 times. The CA loads alone occupied a median of
1.69 s per warm burst. Each job then established TLS and closed its client.

The HTTP server now opts into a separate [trace session](../../python/timbal/platform/_http_session.py)
on the current event loop. It loads trust off-loop, grows to eight pools
with 16 connections apiece and spaces starts within each pool so httpcore
can claim a socket. The lock is released by the event loop independently
of the network response. Requests still supply their own authentication
and timeout, and response cookies are discarded. Explicit caller scopes,
ordinary platform calls and standalone job stores retain their original
ownership. Shutdown continues to flush saves before releasing the pools.
There are no changes to trace durability, compression, retry policy, GC
or admission of model streams.

**P2 — Connection reuse needs a bounded pool and controlled starts.**
Four exploratory runs each used a cold and two warm bursts against the real
platform. Their timings informed the design and are separate from the table.

| Experiment | Fresh TLS connections on warm bursts | Warm streams/s | Warm tail p95 ms |
| --- | ---: | ---: | ---: |
| Shared HTTPX defaults | 102 and 104 | 63.1 | 662.9 |
| One pool with 128 idle slots | 0 and 112 | 45.9 | 2,017.9 |
| One pool with spaced starts | 0 and 0 | 57.3 | 799.5 |
| Eight smaller pools with spaced starts | 0 and 0 | 70.8 | 282.4 |

The default keeps 20 idle connections. One large pool had a slow second
burst, consistent with the earlier [HTTPX socket contention investigation](HTTP_POOL.md).
We did not instrument every pool scan in the live test. The final version
performed 384 TLS handshakes across the three platform workers, all in
their first bursts. The baseline performed 1,152.

### Cleanup and validation

The updated workers had zero active model or trace connections after 11 s
idle. RSS stayed around 118 MiB with replay and recent snapshots retained.
A follow-up at `c0b6ddd9` also expires idle pools individually. We sent
128 requests and then eight single requests spaced by 350 ms after each
completion. The retained trace connection count went from 128 to 113,
then one while requests continued, and zero after 11 seconds idle. The
worker keeps a pool in use until its last borrower leaves. The main table
predates this cleanup refinement.

The [driver](compare_tracing.py) uses a real SDK-free Timbal server.
A separate loopback fixture provides 64 OpenAI Responses and 64 Anthropic
Messages streams per burst. Each emits a unique text fragment and 128 more
deltas at 8 ms intervals. No paid model calls were made. All 18 comparison
workers reached 128 overlapping model streams and used exactly 128 model
TCP connections over all three bursts. Every reader checked sequence numbers,
run ID, usage, text and final output.

The live arm uses the production platform with its default buffered
durability. All 2,304 platform requests across the two main builds stored
one trace each. Every save received HTTP 204 with a matching snapshot and
none were rejected. There were no queued saves or retries after each burst.
A separate process read back one run per model per burst, 36 full reads in
the main comparison. Each had a completed successful root, multiple spans
and the generated identifier. The first burst sent whole JSON and the next
two used gzip. Neither build sent deltas. Total body bytes were 1,681,572
and 1,682,230. The [worker probe](trace_probe.py) records aggregate counts
and timings only. The results contain no credentials, app IDs, run IDs
or trace bodies.

The full exercise, including the two-run preflight, design trials and
cleanup check, created 3,978 synthetic runs in the selected app. Synthetic
runs remain in the platform's history. The tests cover short single-turn
runs without tools. Profiling a tool loop with large histories would test
intermediate snapshots, repeated serialization, gzip and save barriers.

The regression suite passed 1,796 tests with two skips and seven deselected
integration tests. The new tests cover per-request auth and cookies,
128 overlapping trace requests, cancellation while waiting for a socket,
shutdown while a request is still in flight and expiry of quiet pools
while another is active.

## Reproduce

Use the [isolated server install](STRESS.md#reproduce) for each revision
and the current driver. Set `base`, `candidate` and `hardened` to the install directories for
`d09e9d11`, `cc00e3d5` and `c0b6ddd9` respectively.
Precompile all targets and use the same Python and driver dependencies. The default runs only the off and memory modes.

```bash
py="$PWD/.venv/bin/python"
"$py" -S -m compileall -q -f "$base" "$candidate" "$hardened"
compare_tracing() {
  PYTHONPATH="$work/monitor" "$py" -B benchmarks/live_http/compare_tracing.py "$@"
}
compare_tracing --target "$candidate" --output "$work/local.jsonl"
n=0
for target in "$base" "$hardened" "$hardened" "$base" "$base" "$hardened" "$hardened" "$base"; do
  n=$((n+1))
  compare_tracing --target "$target" --rounds 1 --waves 1 --output "$work/cold-$n.jsonl"
done
PYTHONPATH="$work/monitor" "$py" -B benchmarks/live_http/compare_streams.py \
  "$base" "$hardened" --keys 1 --rounds 5 --waves 2 --chunks 128 --output "$work/offcheck.jsonl"
```

**Live commands write persistent synthetic traces to the selected app.**
Use a configured test profile with the appropriate host and organization.
Set `TIMBAL_APP_ID` explicitly. Each default live comparison writes 1,152
runs. The optional preflight writes two. The cleanup check writes 136 and
requires the individual-pool cleanup change.

```bash
compare_tracing --target "$candidate" --live --canary --output "$work/canary.jsonl"
compare_tracing --target "$base" --live --output "$work/baseline.jsonl"
compare_tracing --target "$candidate" --live --check-idle --output "$work/candidate.jsonl"
compare_tracing --target "$hardened" --live --platform-only --trickle --rounds 1 --waves 1 --output "$work/trickle.jsonl"
```

[Measurements](results/production-tracing.json) include baseline and candidate
bursts, the four design trials in table order (`pooled1`, `tuned1`, `gated1`,
`split1`), local controls and the cleanup test. The first entry in each
worker's batch list is cold. Probe counts for CA parsing cover synchronous
HTTPX transport construction, excluding the off-loop trust load.
