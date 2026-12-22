# Multi-turn agent tracing

**P1 — Repeating history in model spans dominates the payload.** On turn eight the agent's
408 KiB of memory produced a 3.07 MiB trace. The seven model inputs held 2.61 MiB of
message lists, 85% of the trace. The agent still had to upload that final snapshot
when it sent no earlier updates.

**P1 — The cost of extra saves depends on the tools.** With two acting tools per turn,
waiting up to 100 ms before starting a background upload cut the eight-turn conversation
from 7.01 to 5.22 seconds. The same setting barely changed elapsed time on the ordinary
agent. It remains opt-in.

**P2 — A cache miss fetched each parent twice.** The session and history loaders made
14 GETs for seven continuations. A single-read experiment reduced median time to the
first model call from 225 to 139 ms on this path.

## Eight-turn conversations

Each row is the median of three fresh processes. Wall and process CPU are sums over
eight timed calls to the root agent. First model is the median across turns 2–8 in
each process, then across processes. RSS is sampled after turn eight, before readback.
PATCH counts and body sizes cover all timed updates. The smaller model input view
is an experiment with a fidelity tradeoff.

| Trace setting | Wall s | Turns/s | CPU ms | First model ms | RSS MiB | PATCHes | JSON MiB | Sent MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 0.593 | 13.50 | 72 | 0.25 | 77.3 | 0 | 0 | 0 |
| In memory | 0.593 | 13.50 | 74 | 0.29 | 75.1 | 0 | 0 | 0 |
| Platform, buffered | 2.918 | 2.74 | 525 | 6.33 | 105.3 | 16 | 16.22 | 4.39 |
| Platform, plain JSON | 3.020 | 2.65 | 234 | 5.66 | 111.6 | 16 | 16.22 | 16.22 |
| Platform, gzip level 1 | 2.514 | 3.18 | 299 | 5.82 | 107.0 | 16 | 16.22 | 4.98 |
| Platform, 100 ms delay | 2.953 | 2.71 | 487 | 8.26 | 104.0 | 8 | 13.41 | 3.63 |
| Platform, checkpoint before acting | 7.014 | 1.14 | 1,308 | 8.07 | 115.8 | 40 | 41.59 | 11.25 |
| Same checkpoints, 100 ms delay | 5.222 | 1.53 | 1,009 | 7.91 | 114.4 | 24 | 30.97 | 8.37 |
| Platform, omit model input messages | 1.717 | 4.66 | 270 | 3.11 | 76.3 | 16 | 3.67 | 0.99 |

The platform numbers include internet latency. Buffered conversations ranged from
2.71 to 3.07 s. Checkpoint runs took 6.65, 7.01 and 14.10 s, versus 4.96–5.38 s
with the delay. Treat small differences as noise. Some runs overlapped local test
activity. Bytes, counts and readback are the most reproducible evidence.

## Where the time goes

| Eight-turn totals, ms | Agent dumps | Span assembly | JSON encoding | Gzip CPU | HTTP PATCH | Awaited saves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Buffered | 4.8 | 2.0 | 74 | 277 | 2,563 | 2,276 |
| Before acting | 6.3 | 5.6 | 222 | 820 | 5,552 | 6,295 |
| Before acting with delay | 7.4 | 4.0 | 163 | 589 | 3,743 | 4,518 |
| Omit model input messages | 5.8 | 1.8 | 20 | 87 | 1,526 | 1,043 |

The columns overlap. Agent dumps time selected calls to `dump_trace` for runnable
inputs and memory. Span assembly times `Trace.model_dump`. JSON encoding times
`_encode` on the event loop. Gzip uses thread CPU time, including work off the loop.
HTTP measures the client request through the response. Awaited saves include any wait
behind a pending upload. A background PATCH can overlap local tools.

Turn eight alone spent 16 ms encoding and 59 ms compressing in buffered mode,
versus 51 ms and 172 ms with acting checkpoints. The latter encoded 9.73 MiB for
one 3.07 MiB final trace. Whole-snapshot PATCHes were negotiated on the live endpoint.
No span deltas were observed. A separate 256-byte tool-result control needed 1.35 MiB
of JSON and 0.09 MiB on the wire over all eight turns.

### Tuning the existing full trace

The [runtime change](../../python/timbal/state/tracing/uploads.py) leaves the first
background save immediate by default. Set an initial delay to let an approaching
checkpoint cover a burst. The timer starts at the first unsaved change and is capped
by the flush interval and max lag. Barriers and shutdown bypass the timer. Until an
upload lands, a crash can lose mid-run progress. A new burst after a drained checkpoint
can use the delay again.

```python
from timbal.state.tracing.providers.platform import PlatformTracingProvider

provider = PlatformTracingProvider.configured(
    store_before_acting=True,
    initial_flush_delay_s=0.1,
    gzip_level=1,
)
```

This example keeps both acting checkpoints plus the final save per turn. The two
settings can be used independently. A final live check using both took 4.81 s, 449 ms
CPU and 9.50 MiB, with 24 acknowledged uploads. This single check establishes
compatibility. Use the separate comparisons above for effect sizes.

- With 10 ms tools the delay eliminated two background saves per checkpointed turn,
  keeping all 16 pre-action saves and eight final saves. Ordinary buffered runs lost
  one early upload per turn, saving 17% of wire bytes with no clear wall-time benefit.
- With 130 ms tools, both ordinary buffered runs uploaded 24 snapshots. The delay
  caught more progress, increasing bytes from 6.72 to 6.99 MiB. A multi-second
  network stall makes this pair unsuitable for a wall-time comparison.
- End-only durability took 2.68 s and eight uploads in a single control. It gives up
  intermediate recovery, including the buffered pre-action policy in this benchmark.
- Level 5 remains the gzip default. It cut wire bytes by 73% against plain JSON.
  Level 1 saved 63% of live compression CPU at a 13.4% byte premium relative to level 5.
  In an offline [identical-body replay](compare_gzip.py), five measured passes after
  warmup took median CPU times of 81, 112, 153, 192, 243 and 1,002 ms at levels
  1, 3, 4, 5, 6 and 9. Every compressed body round-tripped exactly. The level
  setting leaves endpoint negotiation and plain JSON fallback intact.

## Experiments that change trace semantics

**P1 — Preserve model inputs when shrinking the trace.** The benchmark's `--compact`
storage view leaves every model request intact during execution. It omits the
`messages` field from stored model inputs and marks the omission. All agent memory,
tool results, model outputs and span IDs still round-tripped. The eight-turn hot
cache fell from 13.41 to 2.26 MiB and transmitted bytes fell 77%. Turn eight's final
trace fell from 3,220,271 to 478,448 bytes.

This sacrifices exact inspection of each request. Attachments, compaction, steering
and guardrails can make a model input differ from the final memory. Keep this in
the benchmark. A lossless design would need storage and readers to agree on a
reference to an immutable prefix, verify equality, and store changed inputs in full.
Existing span deltas would reduce repeat uploads of unchanged spans within one run.
They would still carry duplicated prefixes across different model spans.

**P2 — Reuse one parent read only when the snapshot is stable.** With the local
cache cleared before every turn, two full conversations per arm produced the following
medians. Session loading and history assembly fetch the same parent. The first GET
loads the full trace and teaches this client that the platform offers a resume
projection. Later GETs request that projection.

| Parent strategy | GETs | Decoded MiB | First model ms, turns 2–8 | Wall s |
| --- | ---: | ---: | ---: | ---: |
| Standard | 14 | 3.04 | 225 | 4.27 |
| Reuse within the fixture turn | 7 | 1.63 | 139 | 3.76 |

The warm baseline also parsed cached JSON twice, 14 hits and 42 ms of aggregate
decode time. The `--reuse` prototype is limited to this fixture's successful,
immutable, session-free parents. A general implementation needs to handle late
background saves, updated credentials and paths, session mutation, and the distinction
between a resume projection and a strict read. The runtime keeps independent reads.

## Workload and verification

- The [driver](multi_turn.py) runs real Timbal agents and local async tools. A scripted
  TestModel makes seven decisions per turn. Each group of three tools contains two
  lookups and one simulated write to a local list. Tool results contain 8,192 bytes
  each of deterministic records with varied identifiers. Six 10 ms sleeps per turn
  expose buffered uploads. Each conversation runs serially in a fresh Python process.
- Timers cover agent execution and the shared HTTP session scope. Only trace traffic
  uses the real platform. First model measures entry to the scripted model after parent
  restoration. Hosted model inference, network streaming and server queueing are
  outside this measurement. See the [128-stream HTTP test](PRODUCTION_TRACING.md)
  for end-to-end first text and concurrency.
- Traced modes continue by parent ID. With storage disabled the caller passes the
  previous messages explicitly. Every arm verifies the number of messages at each
  model call, the full sequence of tool executions and every result in history. RSS
  includes the interpreter, allocator retention, and any effects of validating previous
  turns between samples. These short runs do not establish long-term memory behavior.
- One untimed warmup per worker initializes the transport and negotiates capabilities.
  The client keeps the pool warm and clears saved trace entries before measurement.
  All 664 timed PATCHes had matching applied-snapshot acknowledgements. All 272
  timed platform runs were reloaded with strict GETs after clearing local entries.
  For each, 14 completed spans matched on IDs, parent-call links, paths, inputs,
  outputs and memory, using the selected storage view. No uploads, retries or unsaved
  runs remained. The 34 warmups and six setup runs bring the total to 312 persistent
  synthetic runs. The first setup reader missed memory on reloaded spans because it
  checked only the live dump. Reading the stored memory field fixed the verifier
  before the timed trials.
- [Per-turn measurements](results/multi-turn.json) contain 40 conversations.
  The base is `49166db2`. Subsequent workers included the opt-in timer.
  The three level-1 comparisons used a probe override before the public setting was
  added. The last two trials separately verify the runtime at `52bbf15b` using the
  public setting with ordinary buffering and with delayed checkpoints. The ordinary
  verification took 2.67 s, 286 ms CPU and 4.98 MiB sent.
- **P2 — Investigate intermittent process-exit flushing.** One worker subprocess
  reported an incomplete flush in the broad test run. The same test passed in the
  final regression suite, five focused reruns and 30 fresh subprocesses. No cause
  was established. This was a simulated interpreter-exit test. The live benchmark
  explicitly drained the provider and verified the stored data.

## Reproduction

Use an SDK-free `timbal[server]` environment with psutil. The recorded workers used
CPython 3.12.8 on Apple silicon and psutil 7.2.2. Leave trace environment overrides
unset. Each invocation writes a new output file. Use three fresh workers per main
comparison, retaining the median of each worker statistic. A live invocation creates
nine persistent synthetic runs by default. Choose a test app in the configured
organization and explicitly export `TIMBAL_APP_ID` before using `--live`.

```bash
bench=benchmarks/live_http
out=$(mktemp -d)
python "$bench/multi_turn.py" off --output "$out/off.json"
python "$bench/multi_turn.py" memory --output "$out/memory.json"
python "$bench/compare_gzip.py" --output "$out/gzip.json"

for mode in platform plain checkpoint batch batch-checkpoint end
do
  python "$bench/multi_turn.py" "$mode" --live --output "$out/$mode.json"
done
python "$bench/multi_turn.py" platform --level 1 --live --output "$out/fast.json"
python "$bench/multi_turn.py" platform --compact --live --output "$out/compact.json"
python "$bench/multi_turn.py" platform --evict --live --output "$out/cold.json"
python "$bench/multi_turn.py" platform --evict --reuse --live --output "$out/reuse.json"
```

For the additional controls, use `--size 256` or `--delay 130`. The `args` field of
each trial records its mode and switches. The live worker checks the configured app
before writing. The output excludes credentials, IDs and trace content.
