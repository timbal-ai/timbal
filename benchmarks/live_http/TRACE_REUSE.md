# Trace connection reuse with 128 concurrent conversations

**P2 — Keep the five-second default.** A 15-second idle window for
the HTTP server's trace sockets cut TLS handshakes by 22% with buffered
trace pacing and 11% with normal scheduling. All three live workers
using 15 seconds reached 128 trace connections without replacing any.
With pacing, first-text p95 stayed at 588 ms and model disconnect p95
moved from 148 to 150 ms. One slow trace write wave tripled the pooled
p95 for closing cancelled streams. Normal scheduling also had a 28 ms
increase in first-text p95 in a single pair.

For a workload that repeatedly pays for TLS after brief dips in traffic,
set `TIMBAL_TRACE_SOCKET_IDLE_SECS=15` before starting the server.
This sets HTTPX's keep-alive expiry only for the shared trace session.
The eight pools of 16 connections, quiet pool cleanup, model clients,
ordinary platform requests, GC and scheduling are unchanged. Pacing
remains [separately opt-in](CANCEL_DISPATCH.md). Check both model
disconnect and client EOF before adopting a longer window.

## Real platform

The two paced comparisons ran in opposite orders. Normal scheduling
had one worker per setting. The two paced columns pool 2,048 streamed jobs
and 192 cancellations each. All runs used the real HTTP server, live
trace writes and deterministic model streams. All 16,797 PATCHes
were applied across 6,144 synthetic runs stored in the test app.
We independently checked 732 traces after worker shutdown.

| Metric | Normal 5 s | Normal 15 s | Paced 5 s | Paced 15 s |
| --- | ---: | ---: | ---: | ---: |
| Applied PATCHes | 3,062 | 3,058 | 2,698.5 | 2,640 |
| Trace connections | 144 | 128 | 163.5 | 128 |
| Opens after turn one | 16 | 0 | 51 | 7.5 |
| Expired sockets | 16 | 0 | 35.5 | 0 |
| Trace reuse | 95.3% | 95.81% | 93.94% | 95.15% |
| Dispatch p95 (ms) | 152 | 137 | 124 | 123 |
| HTTP 204 p95 (ms) | 161 | 142 | 126 | 124 |
| Model disconnect p50 / p95 / p99 (ms) | 65 / 183 / 288 | 63 / 173 / 240 | 72 / 148 / 166 | 71 / 150 / 183 |
| Client EOF p95 (ms) | 3,609 | 3,961 | 3,165 | 9,778 |
| First text p50 / p95 (ms) | 386 / 577 | 395 / 605 | 420 / 588 | 393 / 588 |
| First post-tool text p95 (ms) | 1,759 | 1,756 | 1,743 | 1,771 |
| Elapsed through drain (s) | 37.91 | 40.61 | 37.66 | 44.01 |
| Peak RSS (MiB) | 679 | 652 | 622 | 613 |
| 12 s idle RSS (MiB) | 589 | 581 | 621 | 595 |
| Model TCP peers | 237 | 337 | 237.5 | 293.5 |

**P2 — One wave dominated the time to close cancelled streams.**
On turn four of the first 15-second paced trial, disconnect p95 was
154 ms. All 32 cancelled clients waited over five seconds for EOF.
Time from cancellation to final trace acknowledgement was 10,384 ms at p95. The additional
wait from acknowledgement to EOF was 18 ms at p95. Of 256 PATCHes,
only six used sockets idle for five seconds or longer, yet median
PATCH time was 4,673 ms. No trace connections opened or closed in that
wave. The slowdown affected a broad set of uploads. These measurements
cannot distinguish platform load, network conditions or changes in how
the client issued requests.

The second pair had nearly identical first-text p95 and a faster
client EOF with 15 seconds. The table shows both pairs, in execution
order, with times in milliseconds at p95. The pooled result above
includes the slow wave.

| Trial | Connects | PATCHes | Disconnect | EOF | First text | Peak / idle MiB | Model peers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 s, first | 170 | 2,696 | 145 | 2,443 | 601 | 597 / 596 | 230 |
| 15 s, first | 128 | 2,585 | 152 | 9,948 | 616 | 602 / 569 | 334 |
| 15 s, second | 128 | 2,695 | 150 | 3,070 | 576 | 624 / 621 | 253 |
| 5 s, second | 157 | 2,701 | 156 | 3,596 | 576 | 646 / 646 | 245 |

**P2 — Model connection reuse also depends on the interval between
turns.** The driver waits for pending saves to drain before starting
the next turn. After the slow turn four, all 128 model connections
were replaced on turn five. Normal scheduling also had a late wave
with 109 new model connections in the 15-second trial. This limits
the conclusion to trace reuse. The server retained zero model and
trace sockets after 12 idle seconds in every live trial. Peak and
idle RSS were lower on average, with substantial variation between
workers. This short test cannot establish long-term memory behavior.

## Why fewer uploads opened more connections

**P2 — Quiet sockets expired inside busy pools.** In the first live comparison
at the original five-second timeout, pacing reduced writes by 366 and
increased TLS connections by 26. The probe accounted for every connection.

| Five-second setting | Applied PATCHes | First turn | Later opens | Expired | Held after turn eight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal scheduling | 3,062 | 128 | 16 | 16 | 128 |
| Paced scheduling | 2,696 | 111 | 59 | 42 | 128 |

Both workers eventually needed all 128 connections. Of the 59 later
opens in the paced run, 17 increased capacity and 42 replaced expired
sockets. The difference in expirations, 42 versus 16, accounts for all
26 extra connections. The sockets were past their HTTPX deadline and
none were readable on close. No entire pools retired during traffic.
The [earlier run](CANCEL_DISPATCH.md#real-platform-tracing) had no
per-socket probe, so we cannot assign its exact counts retrospectively.

Pacing lets one upload cover more intermediate snapshots. The quiet
part of a turn can use far fewer connections than the next burst.
Within each pool httpcore 1.0.9 takes the first available connection for
that origin. Some sockets see frequent traffic while others wait. HTTPX
checks the idle deadline of **each socket** when it scans the pool.
Timbal independently checks for **entire quiet pools** every five
seconds and closes those with no active borrowers for at least five seconds.

### Controlled reproduction

[The burst test](trace_burst.py) holds responses until every request
arrives, sends 128, then eight, then 128 PATCHes, three seconds apart.
The middle burst keeps one socket in each pool busy. The other 120 sit
idle for about 6.1 seconds. All cases ended with 128 sockets closed
on explicit cleanup.

| HTTPX idle limit | Server idle limit | Final burst reused | Final burst opened | Reason for replacement |
| ---: | ---: | ---: | ---: | --- |
| 5 s | 30 s | 8 | 120 | Client deadline |
| 10 s | 30 s | 128 | 0 | — |
| 15 s | 30 s | 128 | 0 | — |
| 15 s | 5 s | 8 | 120 | Peer had closed the sockets |

The last case checks connections already closed by the peer. An HTTP/1.1
peer can still close between selection and the first write. The
[model transport](HTTP_REUSE.md) and its separate expiry policy are unchanged.

## Controlled HTTP trials

The main paced comparison uses six workers per setting. Four sampled
RSS after two idle seconds and two after 12 seconds. The 10-second
pilot used two workers. Normal scheduling used two workers per
setting. Where a single idle figure appears it is at two seconds.
Paired idle figures are two seconds / 12 seconds. All workers reached
128 active jobs and 128 simultaneous model streams.

| Metric | Normal 5 s | Normal 15 s | Paced 5 s | Paced 10 s | Paced 15 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Applied PATCHes | 3,070 | 3,074 | 2,703.83 | 2,707.5 | 2,709.67 |
| Trace connections | 133.5 | 112 | 115.17 | 109 | 98.67 |
| Opens after turn one | 30.5 | 4 | 26 | 21.5 | 6.67 |
| Expired sockets | 45 | 0.5 | 27.83 | 19 | 9.33 |
| Trace reuse | 95.65% | 96.36% | 95.74% | 95.97% | 96.36% |
| Dispatch p95 (ms) | 139 | 138 | 102 | 116 | 108 |
| HTTP 204 p95 (ms) | 143 | 143 | 108 | 118 | 112 |
| Model disconnect p50 / p95 / p99 (ms) | 62 / 177 / 228 | 69 / 168 / 216 | 71 / 126 / 206 | 78 / 138 / 163 | 70 / 140 / 165 |
| Client EOF p95 (ms) | 935 | 963 | 506 | 542 | 528 |
| First text p50 / p95 (ms) | 390 / 576 | 383 / 596 | 378 / 566 | 393 / 552 | 383 / 565 |
| First post-tool text p95 (ms) | 1,778 | 1,779 | 1,687 | 1,703 | 1,697 |
| Elapsed through drain (s) | 22.51 | 22.56 | 21.75 | 21.74 | 21.96 |
| Peak RSS (MiB) | 591 | 603 | 567 | 574 | 575 |
| Idle RSS (MiB) | 584 | 583 | 565 / 565 | 573 | 568 / 578 |
| Model TCP peers | 224 | 224 | 224 | 224 | 224 |

**P2 — The local paced trials show a cancellation and RSS cost.**
Using 15 seconds reduced connections by 14%. First-text p95 moved less
than 1 ms. However, disconnect p95 increased by 14 ms, EOF p95 by 23 ms
and peak RSS by 8 MiB. The two longer cooldowns per build also showed
higher RSS at 15 seconds after all sockets closed. The 10-second pilot
continued to expire sockets and had a similar disconnect p95.

Omitting any one worker per setting gave disconnect p95 ranges of
125–126 ms at five seconds and 136–142 ms at 15 seconds. These
sensitivity checks use six workers per group, each with three correlated
cancellation bursts. They do not establish the size of the effect in
production. The median was similar and p99 fell. Full GC overlapped
49 of 576 cancellations at five seconds and 62 of 576 at 15 seconds.
Excluding these observations narrowed the p95 gap to 114 versus 119 ms.
Slower requests have more time to overlap GC, so this cannot establish
causation.

All workers used the same dependency tree. The baseline was
`60ba8424`. For the isolated trials the transport changes only set
`keepalive_expiry` on HTTPX limits for the server trace pools.
The timed builds used fixed values. The final implementation reads the
same limit once when it creates a server trace session. Separate tests
checked the setting, its scope and pool cleanup. The final environment
variable path was not part of the timed runs.

In the results file, A and U use normal scheduling with five and 15
seconds. P, T and F use paced scheduling with five, ten and 15 seconds.
The live prefix denotes platform persistence. Each numbered worker ran
in a fresh process. Execution order is in the trials array.

## Method

The [results](results/trace-reuse.json) list workers in execution order.
Each ran 128 conversations for eight turns with production retention
(300 seconds), history deduplication, two 12 KiB tool results per turn
and 3,072 model requests. Anthropic Messages and OpenAI Responses used
deterministic SSE fixtures on loopback. Live runs persisted traces to
the platform. Local runs used a separate HTTP endpoint acknowledging
each upload 200 ms after reading its body.

The driver opened a new connection for each cancellation. It cancelled
32 streams after the first post-tool answer text on turns two, four
and six and resumed the conversations. First text measures the first
streamed text from request start. Disconnect measures from starting
the cancel POST to the model fixture seeing closure. Client EOF includes
waiting for the final trace save. RSS includes replay and recent trace
caches. Local idle measurements at two seconds include warm sockets.
The 12-second live samples are after cleanup.

Percentiles use nearest rank over individual observations. Counts per
worker, wall time summed across turns through drain and sampled peak
and idle RSS are means within each group. Reuse is successful requests
on existing sockets divided by all successful PATCHes. Each worker
checks its own replay across 1,024 jobs, 81,728 events and 2,880 pages.
Live trials independently read all 96 cancelled traces and 26 completed
traces per worker after shutdown, checking terminal status, two tool
spans and history markers in all three model requests.

The [optional probe](trace_socket_probe.py) inspects httpcore 1.0.9 inside
the disposable worker. It records HTTP/1.1 connections used by PATCHes,
idle age at selection and socket state at close. Readability and expiry
are sampled at close, so a connection can show both. Its summary checks
the balance against HTTPX connect events, successful saves and outstanding
connections at every turn and after cooldown. The runtime uses public
HTTPX limits only.

## Reproduce

Follow the [isolated install instructions](STRESS.md#reproduce) for
`timbal[server,zstd]`. Set `target` and `monitor` to absolute paths for
the candidate and psutil. The trials used
CPython 3.12.8, HTTPX 0.28.1, httpcore 1.0.9, Uvicorn 0.41.0 with h11
and asyncio, and Zstandard 0.25.0.

```bash
out=$(mktemp -d)
export PYTHON_DOTENV_DISABLED=1
export PYTHONPATH="$target:$monitor"
for ttl in 5 15; do
  TIMBAL_TRACE_SOCKET_IDLE_SECS=$ttl .venv/bin/python -SB \
    benchmarks/live_http/trace_burst.py --peer-timeout 30
  for mode in normal paced; do
    extra=()
    if [[ $mode == paced ]]; then extra+=(--pace-buffered-saves); fi
    .venv/bin/python -SB benchmarks/live_http/stress_history.py \
      --target "$target" --width 128 --turns 8 --fixture-keepalive 30 \
      --dedup --check-replay --cancel-profile dispatch --fresh-cancel \
      --trace-socket-idle "$ttl" --trace-socket-profile --trace-fixture \
      --idle 2 "${extra[@]}" --output "$out/$ttl-$mode.json"
  done
done
.venv/bin/python benchmarks/live_http/trace_socket_probe.py "$out"/*.json
```

For the short peer case set `--peer-timeout 5`. For a live trial, select
the test app via `TIMBAL_APP_ID` and replace `--trace-fixture --idle 2`
with `--live --idle 12`. **Every live invocation stores 1,024 synthetic
runs.** Run each worker separately with a new output path.
