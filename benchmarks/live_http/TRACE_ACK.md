# Why cancelled streams waited for the last trace save

**P2 — Keep waiting for the terminal snapshot.** In the [original live
trials](TRACE_REUSE.md#real-platform), the cancellation POST and the model
disconnect were fast. The stream stayed open while the server stored the
cancelled state. Closing it before that acknowledgement would change what
the client can infer about persistence.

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

## Limits of this comparison

The original 9.78-second observation came from the live platform.
The new scheduling comparisons used simulated storage. A separate
16-conversation loopback smoke test checked the HTTP timing hooks and
replay. Approval timed out before the new live pair could start.
No additional platform runs were written by these experiments.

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
