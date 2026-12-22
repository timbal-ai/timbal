# 128 concurrent conversations with live platform tracing

The [opt-in provider](HISTORY_DEDUP.md) sustained 128 active HTTP jobs on every
turn. In the repeated five-turn test it used 32% less worker CPU and sent 70%
fewer trace bytes. First text arrived at about the same time. It took 24% less
time for cancelled streams to close at p95. Worker RSS stayed high.

These measurements cover the Timbal HTTP server and **real production trace
writes and reads**. OpenAI Responses and Anthropic Messages streams came from
a separate deterministic HTTP server on loopback. This keeps inference time
and tool content controlled. The numbers exclude external model latency, model
rate limits and proxy behaviour. See [measurements](results/history-stress.json).

## Five turns

Control A is `2cfe3415` with the default provider. B is `f2f9e34f` with
`deduplicate_history=True` and negotiated Zstandard. Both installations
include the codec. The earlier [single-conversation comparison](HISTORY_DEDUP.md)
isolates the codec and prefix-sharing effects. This stress test measures them together.

Four fresh workers ran in A, B, B, A order, one at a time. Each configuration
handled 1,280 HTTP turns, including 128 cancellations. Times are nearest-rank
percentiles pooled across both runs of each configuration. Memory, counts,
CPU and elapsed time below are means per 640-turn run. Throughput divides
all turns, including cancellations, by total measured time through drain.

| Measure | Default | Sharing + Zstandard |
| --- | ---: | ---: |
| Client first text p50 / p95 | 394 / 635 ms | 403 / 631 ms |
| First text after both tools p95 | 2,294 ms | 1,967 ms |
| POST to stream EOF p95, all turns | 7.07 s | 5.32 s |
| Worker loop lag p95 / p99 | 38.8 / 104.7 ms | 32.6 / 75.0 ms |
| Worst worker lag | 253 ms | 265 ms |
| Callbacks over 50 ms late | 42 | 26 |
| Health check p95 | 60.7 ms | 56.7 ms |
| Driver lag p95 | 1.59 ms | 1.89 ms |
| Worker CPU | 20.03 s | 13.64 s |
| Elapsed time across turns | 23.69 s | 19.60 s |
| Turns/s | 27.0 | 32.7 |
| PATCH bodies | 122.24 MiB | 36.29 MiB |
| Last trace cache | 63.75 MiB, 131 entries | 36.00 MiB, 256 entries |
| Replay payload retained | 147.33 MiB | 147.33 MiB |
| Worker RSS before first turn | 98.3 MiB | 98.5 MiB |
| Peak sampled worker RSS | 571.9 MiB | 597.1 MiB |
| RSS after last turn | 544.0 MiB | 540.2 MiB |
| RSS after 12 s idle | 491.9 MiB | 501.5 MiB |

**P2 — Keep memory claims specific to the cache.** Peak RSS changed by
−4.9 MiB in the first pair and +55.2 MiB in the reversed pair. Both servers
retained 640 jobs under the normal 300-second replay policy. The 12-second
check covers idle socket cleanup while replay is still retained. It cannot
establish a long-term memory trend. Replay byte counts only measure serialized
event payloads. RSS also includes Python objects, transient allocations and
allocator retention.

| Run order | Peak MiB | Idle MiB | First text p95 ms | Lag p95 ms | Cancel to EOF p95 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 583 | 506 | 625 | 38.3 | 3.48 |
| B1 | 579 | 521 | 605 | 32.1 | 2.80 |
| B2 | 616 | 482 | 637 | 34.2 | 2.50 |
| A2 | 560 | 477 | 635 | 38.9 | 3.74 |

## Cancellation

**P2 — The final trace save still delays EOF.** Each selected caller sent
`POST /cancel/{id}` on the first token of the answer after both tools.
The provider held its next token for 30 seconds to make a disconnect
distinguishable from normal completion. Each row measures from the start
of the cancellation request, using the same machine's monotonic clock.

| Milestone, p95 | Default | Sharing + Zstandard |
| --- | ---: | ---: |
| Client received HTTP 204 | 131 ms | 112 ms |
| Upstream generator closed | 181 ms | 153 ms |
| Last applied trace PATCH acknowledged | 3,590 ms | 2,714 ms |
| Worker marked job finished | 3,591 ms | 2,715 ms |
| Client reached SSE EOF | 3,591 ms | 2,716 ms |

For each cancellation we also subtracted its own last PATCH acknowledgement
time from its EOF time. The median difference was about 2 ms in both builds.
The [root finish path](../../python/timbal/core/run_lifecycle.py) awaits a
[write-through save](../../python/timbal/state/tracing/uploads.py) behind any
in-flight checkpoint. This includes queueing and encoding as well as network
and platform time. It protects immediate resumption. A useful next experiment
would measure how long the final save waits behind the preceding upload while
keeping that durability guarantee intact.

## Eight turns and cache eviction

One additional pair ran with the fixture's HTTP keep-alive set to 30 seconds.
Timbal kept its normal five-second HTTPX expiry. Both builds completed 1,024
turns, including 96 cancellations. Compare within this pair. There is only
one observation per build at this length.

| Turn | A end RSS MiB | B end RSS MiB | A first text p95 ms | B first text p95 ms | A parent GETs | B parent GETs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 172 | 186 | 308 | 311 | 0 | 0 |
| 2 | 263 | 289 | 372 | 366 | 0 | 0 |
| 3 | 396 | 403 | 518 | 507 | 0 | 0 |
| 4 | 482 | 520 | 551 | 583 | 0 | 0 |
| 5 | 615 | 640 | 544 | 818 | 0 | 0 |
| 6 | 679 | 721 | 609 | 683 | 0 | 0 |
| 7 | 795 | 809 | 1,809 | 808 | 40 | 0 |
| 8 | 932 | 961 | 2,124 | 1,138 | 70 | 0 |

**P2 — First-text tails diverged after the control began evicting parents.**
At the end of turn six A could hold 108 entries, then 93 on turn seven.
B held 256 throughout those turns. A's 40 and 70 GETs match two reads per
missing parent, consistent with the earlier [session and history loading
test](MULTI_TURN.md). The counts exclude post-test verification. Across all
eight turns first text p95 fell by 33%, while p50 rose from 507 to 539 ms.
On turn eight alone the median rose from 661 to 821 ms.

| Measure | Default | Sharing + Zstandard |
| --- | ---: | ---: |
| Client first text p95 | 1,252 ms | 838 ms |
| First text after both tools p95 | 2,438 ms | 2,294 ms |
| Worker loop lag p95 / p99 | 26.3 / 72.6 ms | 29.6 / 82.0 ms |
| Worst worker lag | 310 ms | 353 ms |
| Cancel to HTTP 204 p95 | 138 ms | 148 ms |
| Cancel to upstream close p95 | 162 ms | 196 ms |
| Cancel to EOF p95 | 5.46 s | 3.94 s |
| Peak RSS / after idle | 942 / 864 MiB | 971 / 864 MiB |
| Worker CPU | 41.47 s | 25.50 s |
| Turn time summed across waves | 55.42 s | 41.53 s |
| Turns/s | 18.5 | 24.7 |
| PATCH bodies | 294.69 MiB | 85.27 MiB |
| Last trace cache | 63.81 MiB | 55.14 MiB |
| Replay payload retained | 349.34 MiB | 349.34 MiB |

**P2 — Lag and upstream cancellation speed were mixed.** The longer pair
reversed the direction of the five-turn p95 changes for both. Normalized
loop samples also reflect how long the worker waits on network I/O. A
collected 3,741 ticks over 55.42 s and B collected 2,534 over 41.53 s.
The slower control spent more time waiting with low lag. A shorter wait
for EOF was consistent across all three pairs.

## Integrity and connection cleanup

Across the six completed comparisons, all 14,042 PATCHes for 4,608 turns
received HTTP 204 with matching, applied snapshot acknowledgements.
The local providers received 13,824 model requests with no missing or
misrouted tool markers. The independent reader verified all 448 cancelled
roots and 116 successful roots. Both modes reached 128 simultaneous model
streams. Each five-turn run used 196 distinct upstream peers on A and 192
on B for 1,920 requests. The eight-turn run used 580 and 241 respectively
for 3,072 requests. The different wave times affect how many connections
expire between waves.

There were no active jobs, borrowed sockets, queued saves, pending retries
or unsaved snapshots after each measured wave. After 12 seconds idle every
worker reported zero cached model clients and zero trace pool connections.

## Failed attempts and the idle boundary

**P1 — Provider connections can fail around a five-second idle boundary.**
Two additional attempts at the eight-turn control used the fixture's default
five-second idle timeout. In the first attempt at least one stream returned
no text on turn five. The driver indexed the empty text list and obscured
the reason. The updated driver collects errors across the wave and records
exception classes and source locations. On the second attempt, 17 of 128
turn-six streams hit a provider transport error before output, 13 Anthropic
and four OpenAI. The fixture received 2,253 of 2,304 expected model requests
through that turn. All 339 PATCHes in that wave were applied.

The [local probe](check_history_keepalive.py) reproduced a failure without
platform traffic. It primes 128 connections with concurrent 120 KiB OpenAI
Responses requests, waits after the last response, then repeats the burst.
Each gap uses a fresh process for the provider fixture and a new client.
The client and the fixture both expire idle connections at five seconds by
default. The same HTTP transport is present in both Timbal builds.

| Idle gap after burst | Read errors with 5 s server / 5 s client | 30 s server / 5 s client | 5 s server / 4 s client |
| --- | ---: | ---: | ---: |
| 4.90 s | 43 / 128 | 0 / 128 | 0 / 128 |
| 4.95 s | 9 / 128 | 0 / 128 | 0 / 128 |
| 4.98 s | 0 / 128 | 0 / 128 | 0 / 128 |
| 5.05 s | 0 / 128 | 0 / 128 | 0 / 128 |

The failing requests raised `APIConnectionError` caused by `httpx.ReadError`.
The pattern is consistent with reusing a socket as the server closes it.
The probe cannot establish the exact cause of every failed extended stream
or predict the error rate of hosted providers. Connection ages differ
within one burst. At the two longest gaps even the stock pool opened new
connections for the entire second burst.

The shorter client expiry also lost all 128 reuses at a 4.50 s gap where
the stock client reused every connection. It was tested only in the probe.
No runtime defaults changed. The completed eight-turn pair used the longer
fixture timeout on both sides of the comparison. The four five-turn runs
used the fixture default. Failed attempts, the four-run live setup check
with a driver counter error, and the 12-run preflight are excluded from
the reported timings. Synthetic traces, including partial trials, remain
in the selected test app.

## Method and checks

- One Uvicorn worker, a separate asynchronous load generator with 16 client
  pools and a separate streaming fixture process ran on the same Apple silicon
  machine. CPython 3.12.8, psutil 7.2.2 and zstandard 0.25.0. No GC tuning,
  custom retention, artificial evictions or forced collections.
- Each turn launched 128 simultaneous `/stream` requests, alternating 64
  OpenAI and 64 Anthropic conversations. All clients waited for the wave to
  finish and the trace queue to drain before continuing with their own
  preceding run ID. This is a synchronized load test with fresh workers per
  arm. It favours cache locality and captures bursts of simultaneous uploads.
- Three model requests drove two sequential asynchronous tools per turn.
  The fixture waited 80 ms before sending each response, provided early
  text before the first tool, and streamed the answer in 65 pieces, spaced
  by 15 ms. Each tool returned a deterministic 12 KiB ASCII report and an
  identifying marker. The fixture counted and checked the expected user
  and step markers in every request. Complete streams had to match the
  expected text, run ID and SSE sequence. Provider retries were disabled.
- Every even turn with another turn following it cancelled 32 streams, 16 per
  provider. The same 32 conversations resumed from cancelled parents. The
  driver checked upstream closure, job completion and final save timing.
  After worker shutdown, a separate reader fetched every cancelled trace
  and a sample of successes, checking terminal status, two tool spans, three
  model spans and the number of historical tool results in each model input.
  These marker checks supplement the earlier [exact request tests](HISTORY_DEDUP.md).
- Worker lag measures how late a callback runs, rescheduled 10 ms after each
  tick. A long pause contributes one late callback. Driver lag uses 25 ms.
  The driver sampled worker RSS about every 25 ms and probed health with
  a 30 ms delay between checks. Peak RSS can miss shorter spikes. Each
  request's first text timer starts just before that client's HTTP call.
  Measurements include trace drain and exclude setup, idle and readback
  from throughput. The raw driver output includes samples for each wave.
  The [published results](results/history-stress.json) retain summary
  statistics and counters for each arm, run and turn.

## Reproduce

Use the [isolated installation procedure](STRESS.md#reproduce) for the two
revisions, with `timbal[server,zstd]` in both targets, and the current driver.
Set `base` and `candidate` to those absolute installation directories and
`monitor` to the directory containing psutil. Use a configured profile and
set `TIMBAL_APP_ID` explicitly to a test app. Each live invocation leaves
640 or 1,024 synthetic runs in that app's history. The first call below is
an offline smoke test. Omit the live calls for local-only testing.

```bash
py="$PWD/.venv/bin/python"
out=$(mktemp -d)
history_stress() {
  PYTHON_DOTENV_DISABLED=1 PYTHONPATH="$candidate:$monitor" \
    "$py" -SB benchmarks/live_http/stress_history.py "$@"
}
history_stress --target "$base" --width 4 --turns 3 --idle 1 --output "$out/check.json"
history_stress --target "$base" --live --output "$out/base1.json"
history_stress --target "$candidate" --live --dedup --output "$out/opt1.json"
history_stress --target "$candidate" --live --dedup --output "$out/opt2.json"
history_stress --target "$base" --live --output "$out/base2.json"
history_stress --target "$base" --live --turns 8 --fixture-keepalive 30 --output "$out/base8.json"
history_stress --target "$candidate" --live --turns 8 --fixture-keepalive 30 --dedup --output "$out/opt8.json"
```

The separate idle probe runs entirely on loopback with the same driver
environment. The optional second command varies the client expiry in the
probe process.

```bash
PYTHONPATH="$candidate:$monitor" "$py" -SB benchmarks/live_http/check_history_keepalive.py
PYTHONPATH="$candidate:$monitor" "$py" -SB benchmarks/live_http/check_history_keepalive.py --short-expiry
```
