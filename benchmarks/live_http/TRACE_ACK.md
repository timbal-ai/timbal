# Why cancelled streams waited for the last trace save

**P2 — Keep waiting for the terminal snapshot.** In the [original live
trials](TRACE_REUSE.md#real-platform), the cancellation POST and the model
disconnect were fast. The stream stayed open while the server stored the
cancelled state. Closing it before that acknowledgement would change what
the client can infer about persistence.

See the [first-token retest](#first-token-retest) for the later live worker
and six matched pairs with simulated storage.

## The 9.78-second result

The two paced workers with 15-second trace reuse had 192 cancellations.
Turn four of the first worker contributed all 32 slowest observations.
Pooled p95 was 9,778 ms for EOF and 9,773 ms for the last acknowledged save.
Excluding that wave as a sensitivity check gives 3,064 ms for EOF.

| Within that wave, from cancel POST start | p95 |
| --- | ---: |
| HTTP 204 received | 127 ms |
| Model stream disconnected | 154 ms |
| Last save acknowledged | 10,384 ms |
| Client stream closed | 10,394 ms |

Measured per request, the interval from acknowledgement to EOF was
4.4 ms at the median, 17.6 ms at p95 and under 18 ms at worst.
The platform applied all 256 PATCHes (6.42 MiB compressed), with
128 in flight at peak. Median request time was 4,673 ms. The longest
individual PATCH took 6,361 ms. Subtracting that maximum from each
cancel-to-ack interval puts a conservative lower bound on time spent
**before the final HTTP request** of 1.10 seconds at minimum, 2.91 at
the median and 4.02 at p95. The timers wrap the HTTPX request and the
immediately following acknowledgement callback.

[Buffered uploads](../../python/timbal/state/tracing/uploads.py) hold
the per-run write lock while the checkpoint is outstanding. The final
save takes that same lock before snapshot preparation. It can therefore
pay the remainder of an earlier request plus a second request. The
platform provider's separate ten-second stall threshold does not explain
a ten-second wait here. No individual request approached that threshold.
The original counters cannot distinguish a slow uplink from proxy or
storage delays, or recover the exact start of each earlier upload.

## Controlled comparison

**P2 — Keep scheduling changes in the benchmark.** The client can
improve cancellation under an upload bottleneck. A fixed limit can
also make healthy traffic worse. The experimental scheduler runs
only inside a disposable benchmark process. The production request
path, timeouts, retry policy and terminal save barrier are unchanged.

Each trial uses 128 conversations. All timing columns are p95 in
milliseconds except elapsed seconds through the last stream. The slow
comparison pools three fresh control workers and two adaptive workers.
The other slow policies have one worker each. Counts and memory use
per-worker means. First save measures from the start of the wave.
First text and successful EOF measure from each stream request.
Cancel to EOF measures from the start of the cancellation POST.

| Policy | Cancel to EOF | First save | First text | Successful EOF | Peak MiB | Elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 9,476 | 3,455 | 521 | 10,211 | 687.6 | 41.81 |
| FIFO 24 | 9,440 | 3,417 | 499 | 10,225 | 660.2 | 42.34 |
| Priority 24 | 2,887 | 4,904 | 538 | 10,355 | 720.2 | 42.14 |
| First protected | 5,962 | 3,504 | 500 | 10,582 | 703.1 | 42.11 |
| Final only | 7,054 | 3,463 | 511 | 10,441 | 718.0 | 41.59 |
| Adaptive | 6,177 | 3,448 | 564 | 10,510 | 642.0 | 42.03 |

The adaptive policy reduced pooled cancelled EOF p95 by 35% (9,476 to
6,177 ms). It did not meet the latency target. First text rose from
521 to 564 ms and model disconnect from 29 to 62 ms. Peak RSS fell
from 688 to 642 MiB in this scenario. Successful streams took about
299 ms longer at p95. These runs are small samples with correlated
requests. The comparisons demonstrate a tradeoff and do not establish
whether the first-text difference is causal.

The FIFO control admits up to 128 writes. Every experimental policy
uses a threshold of 24. A request exempt from queuing still counts as
active. Priority is evaluated on release using the current root status,
so the earlier upload blocking a cancelled run can also move ahead.

- **FIFO 24** preserves arrival order. Much of the wait moved from
  inside the request to before dispatch.
- **Priority 24** prefers interrupted runs throughout. On turn four,
  the initial save p95 rose from about 5.5 seconds to 6.83 seconds.
  That increases the exposure to losing unsaved progress in a crash.
- **First protected** immediately admits each run's first request.
- **Final only** also exempts requests arriving with a running root.
- **Adaptive** exempts first requests and follow-ups whose preceding
  HTTP request took at most 500 ms, the normal buffered flush interval.
  Waiting to get a slot is excluded from that measurement.

### Where the time went

Consider the single cancellation at the 95th percentile of the
fourth turn in each of two trials. These intervals are additive
within each request.

| Time in ms | First control | First adaptive |
| --- | ---: | ---: |
| Cancel to final save barrier | 2 | 1 |
| Waiting for previous acknowledgement | 4,449 | 4,399 |
| Remaining preparation | 2 | 3 |
| Waiting to dispatch | 0 | 789 |
| Final request to acknowledgement | 5,498 | 1,058 |
| Acknowledgement to EOF | 2 | 2 |
| Observed total | 9,953 | 6,252 |

The second adaptive worker measured 6,366 ms on the same slow turn.
Earlier saves still had to finish. The main gain came from shortening
the line ahead of the terminal request. All peak model counts were
128. In each trial every cancellation waited for a confirmed terminal
write. Requests were ordered per run and the benchmark never cancelled
an upload to advance another one.

### Healthy endpoint

Two control workers, two adaptive workers and a single worker using
the fixed limit with the first write exempt.

| Policy | Cancel to EOF | First save | First text | Successful EOF | Peak MiB | Elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 330 | 1,559 | 561 | 2,858 | 690.0 | 19.31 |
| First protected | 530 | 1,507 | 513 | 3,326 | 688.6 | 25.34 |
| Adaptive | 332 | 1,478 | 541 | 2,812 | 699.9 | 19.23 |

**P2 — There is no general win from capping concurrent uploads.**
At a fixed delay, multiple groups of requests have to wait in sequence
even when storage can handle all 128. A larger pending queue also holds
serialized request bodies longer. The adaptive policy avoided most of
that queue under this workload. A continuous flow of new or cancelled
runs could starve other queued writes. A production scheduler would
need bounded waiting and coverage for retries, sustained load and
shutdown under contention.

## First-token retest

**P2 — Keep the adaptive scheduler experimental.** Six matched pairs
did not reproduce a consistent 43 ms first-token regression. The average
difference was +2 ms. The new live worker had a slower first-token tail
and faster closure of cancelled streams than the historical controls.
All first tokens arrived before the queue could delay an upload in the
same turn. Earlier turns could still affect the next one through memory
retention, connection reuse or garbage collection.

### Real platform

The new worker ran 128 conversations for eight turns with live platform
trace writes and deterministic OpenAI and Anthropic streams on loopback.
It used a separate Uvicorn process, production retention of 300 seconds,
12 KiB tool outputs, history deduplication, buffered upload pacing, a
15-second trace socket timeout and fresh cancellation connections.

The two control workers are the earlier 15-second paced trials from
[trace connection reuse](TRACE_REUSE.md#real-platform). They used the
same workload and trace settings, without the new acknowledgement probe.
Automatic approval timed out before the fresh control launched. The
historical comparison cannot separate scheduler effects from worker,
network or instrumentation differences. Only the adaptive worker wrote
new platform traces.

Each column covers 1,024 jobs, 3,072 model requests and 96 cancellations.
First text is the first nonempty text delta observed by the HTTP client.
The first answer arrives after the two tools. Times are in milliseconds
unless marked otherwise.

| Metric | Earlier control 1 | Earlier control 2 | Adaptive |
| --- | ---: | ---: | ---: |
| First text p50 | 390 | 396 | 432 |
| First text p95 | 616 | 576 | 752 |
| First text p99 | 667 | 610 | 786 |
| First text p95, turns 1–7 only | 580 | 542 | 559 |
| First text p95, turn 8 | 648 | 617 | 790 |
| First answer p95 | 1,779 | 1,755 | 2,019 |
| Cancel to model disconnect p95 | 152 | 150 | 163 |
| Cancel to final acknowledgement p95 | 9,940 | 3,069 | 1,985 |
| Cancel to EOF p95 | 9,948 | 3,070 | 1,987 |
| Worker peak RSS (MiB) | 602 | 624 | 616 |
| RSS after 12 idle seconds (MiB) | 569 | 621 | 590 |
| Trace connections opened | 128 | 128 | 110 |
| Trace socket reuse | 95.05% | 95.25% | 95.84% |
| Model TCP peers | 334 | 253 | 229 |
| Total through drain (s) | 48.67 | 39.34 | 36.24 |

All 52 adaptive observations at or above the overall first-text p95 were
on turn eight. The first seven turns are shown only as a sensitivity check.
The primary comparison retains all eight. During the eighth turn, the
largest worker timer delay was 309 ms, against 181 and 162 ms in the two
controls. The driver peaked at 31 ms in the adaptive run. The worker's
longest full collection on that turn took 73 ms. The timer series places
the 309 ms delay early in the turn, roughly 195–505 ms after the wave
timer started. Its cause is unresolved. The estimate sums the worker's
10 ms timer intervals and recorded delays.

For each wave the probe compares the last first-text timestamp to the
earliest time **any** request could be held back by adaptive admission.
A follow-up only qualifies when its preceding PATCH took more than
500 ms from dispatch to acknowledgement. Ignoring current occupancy
gives a lower bound on when queuing can begin. All 1,024 first texts arrived
before that point. The smallest margin was 844 ms across eight waves,
and it was 1,423 ms in turn eight. Each wave drains before the next
starts. This rules out direct blocking by the admission queue for
these requests. It does not cover continuously overlapping arrivals.

The platform applied all 2,644 PATCHes. All 96 cancellations waited for
their final acknowledgement. Replay matched 81,728 events across 2,880
pages for all 1,024 jobs. Independent readback after shutdown checked all
96 cancelled traces and 26 successful ones for terminal state, both tool
spans, three model calls and history markers. No trace or model sockets
remained after the idle window.

### Matched slow-storage repeats

To retest the earlier 43 ms difference, six pairs of fresh processes
ran the original slow fixture one worker at a time. Three pairs ran
control first and three ran adaptive first. Each worker ran all eight
turns. A partial control interrupted on its first turn was replaced
before the first pair. The table shows first-text times in milliseconds.
Each change subtracts the control p95 from the adaptive p95.

| Pair | Order | Control p95 | Adaptive p95 | Change |
| --- | --- | ---: | ---: | ---: |
| 1 | Control first | 598.2 | 593.8 | -4.5 |
| 2 | Adaptive first | 539.3 | 511.2 | -28.1 |
| 3 | Adaptive first | 481.6 | 493.9 | +12.2 |
| 4 | Control first | 514.2 | 511.2 | -2.9 |
| 5 | Control first | 523.0 | 503.7 | -19.4 |
| 6 | Adaptive first | 499.1 | 554.0 | +54.9 |

The average paired difference was +2.0 ms. An approximate 95% paired
t interval for the mean difference was -28.8 to +32.9 ms. The six pairs are
the units of comparison. Requests in a turn share one event loop, and
a single slow wave can move the pooled p95. The interval assumes
independent, roughly normal paired differences. Six pairs give limited
precision and cannot establish equivalent performance.

| Pooled requests | Control | Adaptive |
| --- | ---: | ---: |
| First text p50 (ms) | 336.0 | 328.4 |
| First text p95 (ms) | 522.7 | 528.6 |
| First text p99 (ms) | 598.6 | 594.9 |
| Model disconnect p95 (ms) | 32.3 | 31.8 |
| Cancel to EOF p95 (s) | 9.40 | 6.15 |
| Successful EOF p95 (s) | 10.25 | 10.50 |
| Mean worker peak RSS (MiB) | 703.2 | 692.4 |

Omitting each pair in turn moved the pooled first-text p95 difference
between -3.7 and +15.8 ms. Every worker reached 128 simultaneous model
streams. All 12,288 final snapshots passed the content and ordering
checks, including 1,152 cancellations. Across all six adaptive trials,
all 6,144 streams delivered their first text before any upload could
queue in that wave. The simulation includes the driver and model
fixtures in the same process, so its absolute timings and RSS are
specific to that harness.

The [retest results](results/trace-first-text.json) include per-turn
platform data and per-pair results. To reproduce the matched repeats,
run only the first slow fixture command below in the listed order,
with one fresh output path per process.

## How the experiment works

[The worker probe](ack_probe.py) records the terminal save barrier,
earlier acknowledgement, queue entry and exit, header write, end of
the request body, arrival of response headers and job completion.
The driver also records cancellation, model disconnect and client EOF.
For every interrupted job the intervals must add up to its time to job
completion. The HTTP probe requires a clean HTTP/1.1 trial with
acknowledged, ordered saves. Retries or missing timings invalidate it.

[The offline experiment](trace_ack.py) runs the actual ASGI streaming
and cancellation handlers, JobStore, agent, history deduplication,
buffered uploads, compression and terminal barriers in one process. It
substitutes in-process transports for TCP. Anthropic Messages and OpenAI
Responses use the deterministic streaming fixtures. Each conversation
has eight turns and two 12 KiB tool outputs per turn. The same 32
clients cancel on turns two, four and six and resume on the next turn.

The slow fixture models a shared upload link at 2.8 MiB/s plus 120 ms
for each response. On turn four the rate drops to 0.6 MiB/s, chosen
to reproduce a delay of the observed magnitude. This models one
plausible cause. The real platform's capacity and internal timings
were not measured. The healthy fixture has a fixed 200 ms delay and
no shared bandwidth constraint.

Every simulated PATCH writes the actual body to a temporary file before
replying. Checks require increasing snapshot numbers, no overlapping
writes for a run, the final acknowledgement before job completion
and EOF, and empty upload queues and flights after flush. After
shutdown of the upload path, the probe decodes all 1,024 final bodies
and checks terminal status, tool spans and model history markers.
The model fixture also checks the input histories on all 3,072 calls.
These checks cover ordering and content. They do not simulate database
crash recovery.

RSS is the highest 25 ms sample of the whole in-process harness.
It includes the synthetic provider and the driver. Compare only
within that harness. Percentiles use nearest rank on individual
observations. The per-turn tables and conditions are in the
[aggregate results](results/trace-ack.json).

## Reproduce

Use the [isolated server and Zstandard installation](STRESS.md#reproduce).
Set `target` and `monitor` to the absolute install directories for Timbal
and psutil. Run each trial in a fresh process. The in-process probes
replace HTTP transports for the lifetime of that process.

```bash
export PYTHON_DOTENV_DISABLED=1 PYTHONPATH="$target:$monitor"
out=$(mktemp -d)
.venv/bin/python -SB benchmarks/live_http/check_ack_window.py
for mode in fifo adaptive; do
  limit=128
  if [[ $mode == adaptive ]]; then limit=24; fi
  .venv/bin/python -SB benchmarks/live_http/trace_ack.py \
    --mode "$mode" --limit "$limit" --output "$out/slow-$mode.json"
  .venv/bin/python -SB benchmarks/live_http/trace_ack.py \
    --mode "$mode" --limit "$limit" --delay .20 --rate 0 --slow-turn 0 \
    --output "$out/healthy-$mode.json"
  .venv/bin/python -SB benchmarks/live_http/stress_history.py \
    --target "$target" --width 128 --turns 8 --fixture-keepalive 30 \
    --dedup --pace-buffered-saves --check-replay --fresh-cancel \
    --cancel-profile dispatch --trace-socket-idle 15 --trace-socket-profile \
    --ack-mode "$mode" --ack-limit "$limit" --trace-fixture --idle 2 \
    --output "$out/tcp-$mode.json"
done
```

The third command in the loop exercises the Uvicorn worker on loopback.
To test real acknowledgements, explicitly select a test app in
`TIMBAL_APP_ID` and substitute `--live --idle 12` for
`--trace-fixture --idle 2`. Each live invocation stores 1,024 synthetic
runs. Only use fresh output paths.
