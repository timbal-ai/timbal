# HTTP cancellation dispatch under 128 concurrent conversations

The largest fresh-connection delay occurred before Uvicorn read the
request. Spreading buffered history preparation across loop turns before
taking the per-run write lock reduced local dispatch p95 by 24% and
the wait for client EOF by 54%. The largest gain was in slow requests.
Median fresh dispatch was roughly unchanged.

**P2 — Keep pacing off by default.** The live platform comparison
showed higher idle memory and more trace connections. For isolated
testing, use the following configuration.

```python
from timbal.state.tracing.providers.platform import PlatformTracingProvider

provider = PlatformTracingProvider.configured(
    deduplicate_history=True,
    pace_buffered_saves=True,
)
```

## Controlled results

### New cancel connections

Four fresh workers per build, 384 cancellations and 4,096 first texts
per build. A is the previous performance branch at `e21bc30d`. B paced
nonterminal uploads inside the per-run write lock, before taking a
snapshot. D (`06b58855`) moved the wait ahead of that lock for background saves only.
All three used the same deterministic Anthropic Messages and OpenAI
Responses streams and the full Timbal server. A separate local endpoint
read each trace body and acknowledged it after 200 ms.

| Metric | Baseline | Inside lock | Before lock |
| --- | ---: | ---: | ---: |
| Dispatch p50 / p95 (ms) | 52 / 139 | 50 / 114 | 53 / 106 |
| Upstream disconnect p50 / p95 (ms) | 72 / 177 | 71 / 151 | 76 / 141 |
| HTTP 204 p95 (ms) | 144 | 121 | 111 |
| Client EOF p95 (ms) | 1125 | 1109 | 523 |
| First text p50 / p95 (ms) | 426 / 600 | 411 / 613 | 409 / 609 |
| First text after tools p95 (ms) | 1874 | 1819 | 1769 |
| Loop lag p95 (ms) | 45.5 | 41.1 | 41.2 |
| Through drain (s) | 23.35 | 22.49 | 22.46 |
| Peak / 2 s idle RSS (MiB) | 592 / 589 | 568 / 545 | 588 / 584 |
| Model TCP peers | 224 | 224 | 224 |
| Trace connects / applied PATCHes | 134 / 3089 | 118 / 3044.75 | 124.75 / 2695.25 |
| Estimated trace reuse | 95.66% | 96.12% | 95.37% |

Most of the change was before Uvicorn read the cancellation request.
The p95 of that interval fell from 127 to 95 ms. The time from starting
the POST to starting the header write, including the client-side TCP
setup, was 5.2 ms at p95 in both builds. From Uvicorn's read to
`JobStore.cancel_job` the p95 moved from 18.4 to 15.0 ms.

**P2 — The improvement is concentrated in slow requests.** Median
dispatch and disconnect both rose slightly. Omitting each trial in turn
gave dispatch p95 ranges of 126–147 ms for A and 101–114 ms for D.
Disconnect p95 ranged from 157–184 and 129–144 ms respectively. Client
EOF improved in every trial. These are sensitivity checks, not confidence
intervals. Each trial contains just three correlated cancellation bursts.

A and D recorded 82 and 80 full collections. The number of cancels
overlapping at least one collection changed from 31 to 24. Excluding
those requests reduced the dispatch p95 difference to 102 versus 99 ms.
Collection timing can explain some of the variation, but the overlap
depends on the request duration. The measurements cannot establish causation.

**P2 — First text and reuse need separate checks.** First-text p95 rose
9 ms (1.5%). Excluding one trial at a time gave overlapping ranges of
592–620 ms and 601–621 ms. First-text p50 and post-tool p95 both fell.
Model TCP peers were identical. The candidate needed fewer trace
connections per conversation but also sent about 13% fewer PATCHes.
Its estimated reuse per PATCH fell 0.29 percentage points.

### Default cancel client

Two local trials per build in D, A, A, D order. Each used its own
unprimed HTTPX cancel client with default keep-alive settings.

| Metric | Baseline | Before lock |
| --- | ---: | ---: |
| Dispatch p50 / p95 (ms) | 23 / 108 | 22 / 76 |
| Upstream disconnect p50 / p95 (ms) | 43 / 144 | 41 / 105 |
| HTTP 204 p95 (ms) | 109 | 78 |
| Client EOF p95 (ms) | 1198 | 475 |
| First text p50 / p95 (ms) | 420 / 610 | 387 / 601 |
| First text after tools p95 (ms) | 1925 | 1730 |
| Loop lag p95 (ms) | 43.6 | 38.8 |
| Through drain (s) | 23.36 | 21.96 |
| Peak / 2 s idle RSS (MiB) | 574 / 536 | 568 / 567 |
| Model TCP peers | 224 | 224 |
| Trace connects / applied PATCHes | 138.5 / 3079.5 | 109 / 2659 |
| Estimated trace reuse | 95.50% | 95.90% |

The baseline opened a new connection on 33 of 192 cancellations, the
candidate on 21. For these new connections dispatch p95 went from
122 to 87 ms. For reused connections it went from 75 to 46 ms.
Disconnect p95 went from 151 to 111 ms on new and 113 to 75 ms on reused
connections. Socket selection here depends on which jobs arrive while
the cancel client is busy. The forced-fresh test removes that variation.

**P2 — Mixed traffic used more resident memory after two seconds idle.**
Peak RSS fell 6 MiB, but idle RSS rose 31 MiB. The two samples per build
include warm connections. This short comparison cannot establish steady
state or rule out a memory regression.

## Real platform tracing

One forced-fresh trial per build with real platform trace persistence.
The candidate ran first. Model traffic stayed on loopback. The platform
applied all 5,757 PATCHes. Independent reads after worker shutdown checked
all 192 cancelled runs and 52 completed runs, including their two tool
spans and all three model histories.

| Metric | Baseline | Before lock |
| --- | ---: | ---: |
| Dispatch p50 / p95 (ms) | 55 / 150 | 49 / 121 |
| Upstream disconnect p50 / p95 (ms) | 76 / 179 | 72 / 149 |
| HTTP 204 p95 (ms) | 153 | 122 |
| Client EOF p95 (ms) | 3224 | 3229 |
| First text p50 / p95 (ms) | 401 / 700 | 409 / 606 |
| First text after tools p95 (ms) | 1916 | 1821 |
| Loop lag p95 (ms) | 25.7 | 21.9 |
| Through drain (s) | 37.49 | 35.91 |
| Peak / 12 s idle RSS (MiB) | 635 / 523 | 621 / 617 |
| Model TCP peers | 241 | 240 |
| Trace connects / applied PATCHes | 151 / 3115 | 193 / 2642 |
| Estimated trace reuse | 95.15% | 92.69% |

**P2 — Live memory and trace connection reuse missed the target.**
After 12 seconds idle the candidate was 94 MiB higher. Both had zero
model and trace sockets left, five tasks, 55.14 MiB of cached traces and
29.59 MiB of stored replay. Both retained the same 1,024 jobs. The RSS difference
could reflect allocator retention or other live objects. This one pair
cannot establish a leak.

Trace connection attempts increased by 42 even with 473 fewer PATCHes.
After the opening wave, A made 31 further connection attempts and D
made 81. Of those, D made 48 on turn three and 26 on turn five. Model
connection counts differed by one. The candidate's final acknowledgement
p95 was 3,223 ms compared with 3,206 ms on the baseline. Faster model
shutdown made little difference to live stream EOF.

## Where the delay occurs

The driver, server worker and model fixture use a same-host monotonic
clock in separate processes. The [driver](stress_history.py) starts a
cancel POST after the first answer text following both tool calls. The
[worker probe](cancel_probe.py) records Uvicorn callbacks only inside
the disposable benchmark. Dispatch runs do not wrap all asyncio callbacks.

* `write` starts with the cancel POST and ends when HTTPX starts sending
  its request headers. It includes TCP setup on a new socket.
* `dispatch` starts with that header write and ends on entry to
  `JobStore.cancel_job`. On fresh connections, `made_ms` is the signed
  offset from the same header write to Uvicorn's `connection_made`.
  The callback may precede the write. It records when the protocol
  receives its transport. The OS may have finished the handshake earlier.
* `read_ms` is the offset to Uvicorn reading the synthetic cancel request.
  Subtracting it from dispatch per request gives the delay between the
  protocol callback and the job store. The route itself performs a
  dictionary lookup and calls `Task.cancel()`.
* `unwind` ends at entry to the model socket close. `disconnect` covers
  the remaining time until the model fixture observes the disconnect.
  The HTTP 204 and client SSE EOF are separate observations. EOF requires
  a final trace acknowledgement. See [cancellation details](CANCELLATION.md).

A separate baseline run with callback profiling found average overlaps
of 67.6 ms in `JobStore._run` and 44.5 ms in `PlatformTracingProvider._send`
for the ten highest dispatch times. These requests averaged 163 ms to
model disconnect. Full collections overlapped 26.5 ms on average, some
inside the same callbacks. The callback probe covers the whole cancel
interval and counts callbacks lasting at least 0.25 ms. These durations
overlap and cannot be added.

## Scheduling buffered saves

The [server trace session](../../python/timbal/platform/_http_session.py)
allows four background preparations to start before yielding capacity
back to the loop. Each returns its permit on the next loop turn.
Compression and HTTP continue independently. This gives socket callbacks
a chance to run between groups of synchronous history encodes.

The [buffered uploader](../../python/timbal/state/tracing/uploads.py)
waits before it acquires a run's write lock. While waiting, dirty state
stays pending and a barrier can write the latest state and retire the
queued drain. Retries keep their normal backoff. The
[platform provider](../../python/timbal/state/tracing/providers/platform.py)
requires both `deduplicate_history=True` and `pace_buffered_saves=True`
and an active server trace pool on the same loop. Other providers, explicit
synchronous writes and final saves do not acquire a preparation permit.

**P2 — Buffered checkpoints may be visible later under load.** More
intermediate changes can be covered by one snapshot. A process crash
before a pending snapshot lands can lose those intermediate changes.
The final save and explicit pre-tool barriers still wait for storage.
The workload used read-only tools. The tests exercise a blocked queue,
barrier takeover, shutdown and retry bypass.

## Workload and checks

Each worker handled eight turns for 128 conversations with two 12 KiB
tool results per turn. The same 32 clients cancelled on turns 2, 4 and
6 before resuming. Each trial made 3,072 model requests. The main
comparisons used production retention and identical pool limits. Driver,
Timbal and provider fixture ran in separate processes.

All trials reached 128 jobs and 128 simultaneous model streams. All
interrupted model requests disconnected. Each wave drained with zero
busy model requests and no pending uploads. Follow-up requests had the
expected tool history. Each trial checked 1,024 jobs, 81,728 events
and 2,880 replay pages against the SSE digests and cursors.

Percentiles use nearest rank over individual requests within each
condition. Time through drain, peak and idle RSS, and connection counts
are means across trials. Peak RSS is the high-water sample per worker.
Local idle figures after 2 seconds include open connections. Model peers
are the unique TCP clients seen at the model fixture. Estimated trace
reuse is one minus HTTPX connection attempts divided by acknowledged
PATCHes. Changes in how many saves are combined affect this percentage.

The [trial data](results/cancel-dispatch.json) are in execution order.
Trial numbers identify repetitions. The first five trials
used an explicit h11 probe. Subsequent runs selected the same protocol
through Uvicorn's auto selection, except H0. D0 and D1 used a prototype
without the explicit history opt-in and writer checks. D2, D3 and the
mixed and live D trials used the guarded implementation at `06b58855`.
After measuring the live tradeoffs we added an explicit, default-off
switch for this path. Separate local smoke tests cover the switch.
Neither smoke test is part of the performance numbers.

### Other experiments

Each row here represents one separate trial. All used new cancellation
connections except Aw, which primed the pool. The interventions are
excluded from the pooled comparisons.

| Trial | Change | Dispatch p95 (ms) | Disconnect p95 (ms) | First text p95 (ms) | Peak MiB | Trace connects |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Aw | Prime the cancel client | 82 | 119 | 636 | 578 | 155 |
| U0 | uvloop 0.24.0 | 97 | 137 | 611 | 649 | 170 |
| H0 | httptools 0.9.0 | 137 | 167 | 657 | 613 | 162 |
| S0 | 16 trace pools, 8 connections each | 233 | 382 | 635 | 590 | 139 |
| P0 | S0 plus 8 snapshot starts per turn | 170 | 203 | 617 | 554 | 147 |
| G0 | Two extra loop turns between starts in each trace pool | 125 | 159 | 596 | 653 | 174 |
| F0 | B only after caching the first save | 136 | 161 | 703 | 578 | 132 |
| C0 | B with two permits | 102 | 132 | 675 | 570 | 222 |

Aw still saw three new sockets. Aprobe separately timed callbacks.
The optional loop and parser were only installed in disposable worker
targets. No changes were made to dependencies or global GC settings.

## Reproduce

Use the [isolated beta installation](STRESS.md#reproduce) for both builds
with `timbal[server,zstd]`. Set `base`, `candidate` and `monitor` to absolute
paths for the baseline, the final branch and psutil. Run each trial in a new
process. These tests used macOS arm64, CPython 3.12.8, HTTPX 0.28.1,
httpcore 1.0.9, Uvicorn 0.41.0 with h11 and asyncio, and Zstandard 0.25.0.

```bash
out=$(mktemp -d)
export PYTHON_DOTENV_DISABLED=1 PYTHONPATH="$base:$monitor"

dispatch_trial() {
  .venv/bin/python -SB benchmarks/live_http/stress_history.py \
    --turns 8 --width 128 --fixture-keepalive 30 --dedup --check-replay \
    --cancel-profile dispatch "$@"
}
for build in base candidate; do
  extra=()
  if [[ $build == candidate ]]; then extra+=(--pace-buffered-saves); fi
  dispatch_trial "${extra[@]}" --target "${!build}" --trace-fixture --idle 2 \
    --fresh-cancel --output "$out/$build-fresh.json"
  dispatch_trial "${extra[@]}" --target "${!build}" --trace-fixture --idle 2 \
    --output "$out/$build-mixed.json"
  .venv/bin/python benchmarks/live_http/cancel_dispatch.py "$out/$build-mixed.json"
done
```

Pass several output files for the same condition to `cancel_dispatch.py`
to pool observations. The `--fresh-cancel` option disables idle retention
only in the driver's dedicated cancellation client. Omit it for normal
HTTPX reuse. The separate `--warm-cancel` option primes 16 sockets with
health checks before each cancellation wave. Check the actual counts.
Priming does not guarantee every socket will be reused.

To repeat the live comparison, explicitly select a test app in
`TIMBAL_APP_ID` and replace `--trace-fixture --idle 2` with
`--live --idle 12`. **Every live invocation stores 1,024 synthetic
runs.** Check one condition at a time. Use fresh output filenames.
