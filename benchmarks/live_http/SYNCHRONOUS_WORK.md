# Synchronous work during streaming

First-text p95 fell by 18% and peak RSS by 9% across four local pairs.
Upstream cancellation p95 barely changed locally and rose in one live pair.

The optimized path targets multi-turn conversations using
[`deduplicate_history=True`](HISTORY_DEDUP.md). The server still streams
every event, keeps the same replay limits and awaits the same trace
checkpoints. Pool sizes, timeouts, admission gates, logging and process
GC settings are unchanged. See [measurements by trial](results/synchronous-work.json)
and the [cancellation timing definitions](CANCELLATION.md).

## Live platform

This is **one pair** of fresh worker processes. The previous performance
branch at `a463fbf9` ran first. Both uploaded real platform traces and
verified them after shutdown. The model streams were deterministic
OpenAI Responses and Anthropic Messages fixtures using loopback TCP.
The test exercises the actual Timbal HTTP server and both provider
transports, with no external model inference.

| 128 conversations × 8 turns | Previous | Revised |
| --- | ---: | ---: |
| First text p50 / p95 | 455 / 756 ms | 402 / 618 ms |
| First text after both tools p95 | 2,045 ms | 1,798 ms |
| Cancel to model disconnect p50 / p95 | 54 / 136 ms | 43 / 182 ms |
| Cancel POST 204 p95 | 103 ms | 133 ms |
| Cancel to last acknowledged save p95 | 3,476 ms | 3,506 ms |
| Cancel to client EOF p95 | 3,476 ms | 3,512 ms |
| Loop lag / health request p95 | 25.9 / 50.1 ms | 25.6 / 46.6 ms |
| CPU / time through drain | 23.76 / 37.79 s | 22.97 / 37.30 s |
| Peak / 12 s idle worker RSS | 696 / 591 MiB | 639 / 596 MiB |
| Retained replay | 29.59 MiB | 29.59 MiB |
| Peak jobs / model streams | 128 / 128 | 128 / 128 |
| Model TCP peers per 3,072 calls | 233 | 236 |
| Trace connection attempts per 3,080 applied PATCHes | 160 | 160 |

**P2 — Live cancellation p95 increased.** There were 96 cancellations
per trial. Five slow requests set the revised tail. Three used a new
connection from the driver to `/cancel`. The two on reused connections
both overlapped the same 43 ms full GC pause. The p95 from the start
of the driver's header write to the job cancellation handler went from
102 to 132 ms. The p95 from handler to starting the model socket close went from
40 to 37 ms. Each is a separate percentile. They cannot be added.

Splitting by the driver's connection to `/cancel` puts the larger
delays on new sockets. In the live pair the p95 on reused sockets fell
from 118 to 96 ms (72 and 81 samples). On fresh sockets it rose from
170 to 199 ms (24 and 15 samples). The latter percentiles are sensitive
to individual requests. These sockets are separate from the model and
trace connection pools.

**P2 — Peak memory fell, with small differences in idle memory and reuse.**
The revised live trial used three more model TCP peers (0.10% of calls)
and ended 5 MiB higher after 12 s idle. Both workers had zero remaining
model or trace connections by then. Each trial independently verified
all 96 cancelled traces and 26 successful ones, including both tool
spans and all model input history lengths.

## Controlled comparison

The local trace endpoint read each body, waited 200 ms, then acknowledged
it. This ran the same snapshot, compression and HTTP code as the live pair.
There was no persistent store. All parent reads had to hit the cache.

| Four trials per build | Previous | Revised |
| --- | ---: | ---: |
| First text p50 / p95 | 488 / 731 ms | 409 / 599 ms |
| First text after both tools p95 | 1,981 ms | 1,828 ms |
| Cancel to model disconnect p50 / p95 | 42 / 146 ms | 47 / 148 ms |
| Cancel POST 204 p95 | 115 ms | 108 ms |
| Cancel to client EOF p95 | 965 ms | 1,017 ms |
| Worker loop lag p95 | 43.6 ms | 41.6 ms |
| CPU / time through drain | 21.52 / 23.61 s | 20.72 / 22.91 s |
| Peak / 2 s idle RSS | 684 / 673 MiB | 622 / 569 MiB |
| Model TCP peers per 3,072 calls | 224 | 224 |
| Trace connects / applied PATCHes per trial | 124.5 / 3,076.5 | 127.25 / 3,072.25 |

**P2 — Cancellation p95 remains variable.** First-text p95 improved in all four trials and in 24 of 32 matched
waves. Upstream cancellation p95 improved in eight of the twelve matched
waves, yet the pooled p95 increased by 2 ms. There were 81 full collections
on the previous build and 80 on the revised one. Their timing overlapped
16 and 36 cancellations respectively. Several cancellations can overlap
the same pause. These observations cannot establish causation.

The controlled p95 on reused cancel sockets was 123 and 121 ms
(317 and 322 samples). On fresh cancel sockets it was 165 and 189 ms
(67 and 62 samples).

A is the previous build and T is the revised build at `bb3603ea`.
Order was T1, A1, A2, T2, two alternate runs, the live pair, then A3,
T3, T4, A4. The alternate runs O1 and O2 expanded before compression
and released the copy before the PATCH. They averaged 659 MiB peak RSS,
with pooled upstream p95 of 160 ms. Neither was included in the main
comparison. T1 and T2 predated restoring a gzip helper for compatibility
with the single-conversation benchmark. All timed trials used only
uncompressed and Zstandard bodies. After benchmarking, the plain-byte
gzip path was restored to pass `gzip.compress` directly to the executor.
This path was covered by tests. No timed trial used it.

Each trial started a new worker. Each conversation ran eight turns with
three streaming requests and two 12 KiB tool results per turn. The same
32 clients cancelled on turns 2, 4 and 6 after the first post-tool text,
then resumed. Percentiles use nearest rank over pooled observations per
build. The controlled comparison includes 4,096 first texts and 384
cancellations per build. CPU, elapsed, RSS and connection figures are
means per trial. The two idle intervals are separate measurements.
Model TCP peers are unique connections seen by the model fixture.
Trace connects count HTTPX transport connect starts.

All measured waves reached 128 jobs. All trials reached 128 model
streams, drained to zero in-flight model requests and verified the tool
history in every follow-up call. Every trial compared all 81,728 replay
events across 2,880 pages with the original SSE digests and cursors.

### Trace pacing experiments

Two separate exploratory trials spread the start of synchronous snapshot
preparation across loop turns once a shared server trace pool existed.
They released an asyncio semaphore on the next loop turn, independently
of network completion. Neither change is in the optimized build.

| Starts per loop turn | Upstream p50 / p95 | Client EOF p95 | First text p95 | Trace connects / PATCHes |
| --- | ---: | ---: | ---: | ---: |
| 8 (pace8) | 60 / 122 ms | 1,092 ms | 627 ms | 145 / 3,089 |
| 2 (pace2) | 32 / 115 ms | 1,504 ms | 574 ms | 173 / 3,006 |

These trials showed a possible upstream improvement, with longer waits
for durable completion and more trace connections. Both kept 224 model
TCP peers and 128 concurrent streams. One trial each is insufficient
evidence for changing server scheduling.

## What ran synchronously

`JobStore._run` drives the entire runnable. Its cumulative time includes
the agent, model transport, reading the previous trace, emitting logs and
serializing events. In the turn-eight profile, `_run` itself took just
13.6 ms across 128 jobs before the changes and 13.1 ms afterwards.
The worker read the parent 256 times per 128-conversation continuation
wave, once for session state and again for agent history. Those reads
can be independent and are allowed to see different state.

* [History snapshots](../../python/timbal/state/tracing/providers/_history.py)
  keep the encoded root history and the exact message counts and byte
  offsets of repeated prefixes. A cache hit can parse the history once
  and reconstruct each model input with independent lists and dictionaries.
  Immutable strings can be shared within one read. Detached inputs keep
  their own bytes. Strict reads still return the full trace.
* For short histories, parsing the complete JSON beat copying containers.
  The original path handles fewer than 8 KiB of repeated data or fewer
  than 512 repeated bytes per message on average. In a separate check
  with 42 messages, three prefixes of 42, 41 and 40 messages and 4 KiB
  of text each, full expansion and parsing took 698 µs per read. The
  revised decode took 254 µs. With 128-byte texts, both took about 86 µs.
* The [platform provider](../../python/timbal/state/tracing/providers/platform.py)
  freezes the complete snapshot before yielding. Large compressed uploads
  wait in the existing executor queue in compact form. The compressor
  expands the bytes when it starts, and releases the expanded copy before
  waiting for HTTP. The 256 KiB threshold and 413 reporting use expanded
  size. Cache eviction uses retained size. Plain, gzip and Zstandard
  uploads all preserve the complete trace.
* The [compact JSON eligibility check](../../python/timbal/utils/serialization.py)
  uses loops instead of allocating recursive generators and keeps the
  same fallback for custom or ambiguous values. It runs in both model
  request and trace preparation.

## Profiles

The diagnostics used cProfile on the worker loop thread, on waves 2, 6
and 8. This run is separate because profiling changes both latency and
scheduling. One profile per build is useful for locating work. The
cumulative times include nested calls and profiler overhead. They
exclude work running on compression threads and cannot be summed.

| Turn 8, cumulative across 128 jobs | Previous | Revised |
| --- | ---: | ---: |
| `jobs.py:_run` | 3,545 ms | 3,277 ms |
| `platform.py:_recall` | 440 ms | 239 ms |
| `runnable.py:_log_event` | 448 ms | 394 ms |
| `http.py:_stream_payload` | 329 ms | 329 ms |
| `platform.py:_send` | 1,319 ms | 1,129 ms |
| `_history.py:snapshot` | 245 ms | 182 ms |
| `serialization.py:_plain_json` | 228 ms | 127 ms |
| `http_transport.py:_request_body` | 148 ms | 102 ms |

Inspect `waves[].profile` in the diagnostic output. In coroutine
profiles the call count includes resumptions. The earlier baseline
probe wrote cProfile data to a scratch file. The reusable driver
returns function totals for the top 100 Timbal calls by cumulative time.

## Reproduce

Use the [isolated beta installation](STRESS.md#reproduce) for both builds
with `timbal[server,zstd]`. Set `base`, `candidate` and `monitor` to absolute
paths for the two installations and psutil. The driver and worker run as
separate processes. The fixture runs in a third process. Tests used
macOS arm64, CPython 3.12.8, HTTPX 0.28.1, httpcore 1.0.9, Uvicorn 0.41.0
and Zstandard 0.25.0.

```bash
out=$(mktemp -d)
export PYTHON_DOTENV_DISABLED=1 PYTHONPATH="$base:$monitor"

history_trial() {
  .venv/bin/python -SB benchmarks/live_http/stress_history.py \
    --turns 8 --width 128 --fixture-keepalive 30 --dedup --check-replay \
    --cancel-profile stages "$@"
}
for build in base candidate; do
  history_trial --target "${!build}" --trace-fixture --idle 2 \
    --output "$out/$build.json"
  history_trial --target "${!build}" --trace-fixture --idle 2 \
    --profile-turn 2 --profile-turn 6 --profile-turn 8 \
    --output "$out/$build-profile.json"
done
```

For the optional live comparison, explicitly select a test app in
`TIMBAL_APP_ID` and replace `--trace-fixture --idle 2` with
`--live --idle 12`. **Each live invocation stores 1,024 synthetic runs.**
Use a fresh output file and process for every trial. Model traffic stays
on loopback.
