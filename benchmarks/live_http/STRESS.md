# HTTP worker stress tests

See the [follow-up investigation](DIAGNOSTICS.md) for fixed-rate health
probes, socket expiry traces and the provider scheduling change. The
measurements below predate that change.

**P1 — Fixed a connection leak across rotating provider pools.** Each new
credential or endpoint created a cached HTTPX client. HTTPX checked idle
connections when that pool saw more traffic. For keys that never returned,
the worker retained the pool and its sockets for its remaining lifetime.
After 12 rounds of synthetic key rotation, 72 sockets remained in
`CLOSE_WAIT` even after both current clients made fresh requests.

The server now checks every five seconds for pools unused for at least
five seconds. It removes each eligible client before awaiting its close.
Both model streams and warmup requests hold a lease through completion or
cancellation. A request prepared before eviction can still execute using a
temporary pool. The same loop reaps expired jobs while the server is idle.
The five-minute replay window is unchanged. This runs under Timbal's HTTP
server lifespan. Standalone library users don't get a background task.

## What stayed open

These are observations just before the two final probe requests. Each run
used a fresh worker. The values count TCP sockets owned by the worker other
than its listening and inbound sockets. RSS is resident process memory in
MiB. macOS can reclaim pages independently of Python object lifetimes.

| Workload | Idle duration | Sockets before / after fix | Jobs before / after fix | Fixed peak / idle RSS |
| --- | ---: | ---: | ---: | ---: |
| 96 local runs, rotating keys | 12 s | 74 / 0 | 52 / 0 | 124.6 / 103.5 |
| 1,536 local runs, production replay window | 308 s | 48 / 0 | 1,152 / 0 | 118.8 / 75.8 |
| 52 real calls, direct | 12 s | 12 / 0 | 36 / 36 | 106.6 / 98.6 |
| 52 real calls, platform | 12 s | 12 / 0 | 36 / 36 | 110.2 / 108.6 |

The fixed worker held 31,296 events for 1,152 completed streams after the
64-way load. All expired during idle time without another job triggering a
sweep. The original worker still held 31,297 events at the same point.
The live checks ended inside the replay window, so the 36 finished jobs in
each case were expected. Both new probe requests succeeded after idle
cleanup, leaving one reusable socket for each provider.

## Workloads

**Live traffic.** Each build made 52 real calls through the direct APIs
and 52 through the platform proxies. Each route ran three 16-way bursts
split between GPT-4.1 mini Responses and Claude Haiku 4.5 Messages, plus
two warmup and two final probes. The bursts included 12 explicit cancels
and six disconnected readers per route. All assertions passed. The slowest
HTTP cancellation acknowledgment on the fixed worker took 2.4 ms direct
and 1.8 ms through the platform. This measures local acknowledgment.
Provider-side billing and the exact instant remote generation stops are
outside the test.

**Mixed load.** At 128 concurrent HTTP clients, 48 waves completed 6,144
runs with a local streaming provider over TCP. They included 1,536
`/run` calls, 2,304 complete streams, 1,536 explicit cancellations and
768 disconnects followed by cursor replay. The upstream observed up to 109
simultaneous generations and 1,536 interrupted streams. Each wave drained
to zero active jobs and provider requests. RSS peaked at 123.1 MiB and
finished the cooldown at 93.1 MiB. This run accelerated replay expiry to
10 seconds. It cannot predict peak memory for five minutes of sustained
production traffic.

**P2 — Responsiveness under load.** During the 128-way mixed waves,
the sampled health check took 143 ms at p95 and 286 ms at worst.
The slowest cancellation acknowledgment took 488 ms. Driver, local
provider and worker shared the machine, and some runs overlapped with
other tests. These measurements include contention. They do not establish
a production concurrency limit.

**Stream lifetime.** The extra long-stream check delivered 800 additional
text chunks per completed reply at 16-way concurrency across multiple
cleanup cycles. The fixture generated a unique answer per run. It checked
SSE sequence numbers, exact visible text, terminal output and model usage.
A disconnected reader followed the original job via the events endpoint.
Explicit cancellation had to return HTTP 204 and prevent a successful
terminal answer. The local provider independently counted interrupted
streams.

**P2 — Cancellation reliability depended on the client workload.**
Three 80-wave trials each scheduled 10,240 cancellations on the fixed
worker at concurrency 128. All used a five-second replay window. With
eight persistent downstream clients, every cancellation succeeded. The
upstream independently observed 10,240 interruptions. It peaked at 91
parallel generations. Worker RSS peaked at 119.7 MiB and reached 90.1 MiB
after 15 seconds of idle time. No sockets, cached clients or jobs remained.
The shorter 20-wave test also reached 128 simultaneous upstream generations
and completed all 2,560 cancellations.

Two adverse runs are included in the archive. With fresh TCP connections
for every downstream stream and cancellation, four waves had 441 failed
checks. There were 325 stream connection errors, 57 failures connecting
to the cancel endpoint and 59 missing cancellation confirmations. The
worker continued serving and drained. Churn on the same host's 16,384
ephemeral ports is a plausible contributor. The original run did not
capture the OS error number, so the cause is unconfirmed. With one large
persistent downstream pool there were 6 read errors. Pool size
also changed request pacing. These runs do not establish which side
caused the read errors. The eight-client result should not be generalized
to all connection patterns.

## Reproduce

Use the [isolated beta wheel setup](INTEGRATION.md#repeat-the-checks)
through the import check. The driver needs psutil in addition to the
checkout's development environment with the server extra. Only the server
dependencies go in the worker's target directory.

```bash
uv pip install --python .venv/bin/python --target "$work/monitor" psutil==7.2.2
uv pip install --python .venv/bin/python --target "$work/server" -c "$work/constraints.txt" "$wheel[server]"
stress_timbal() {
  PYTHONPATH="$work/monitor" .venv/bin/python benchmarks/live_http/stress_server.py --target "$work/server" "$@"
}
stress_timbal --rotate --waves 12 --concurrency 8 --retention 5 --interval 0.3 --cooldown 12 --output "$work/rotate.json"
stress_timbal --waves 24 --concurrency 64 --interval 1 --cooldown 308 --output "$work/retention.json"
stress_timbal --waves 48 --concurrency 128 --retention 10 --interval 0.3 --cooldown 18 --output "$work/mixed.json"
stress_timbal --waves 2 --concurrency 16 --chunks 800 --retention 10 --interval 0.4 --cooldown 16 --output "$work/long.json"
stress_timbal --waves 80 --concurrency 128 --cancel-only --reuse --pools 8 --interval 0.25 --retention 5 --cooldown 15 --output "$work/cancel.json"
```

These additional commands **spend credits**. Set the direct provider keys
or add `--env-file` for direct runs. Configure a Timbal profile or platform
environment variables for proxy runs. Each worker receives only the
credentials for its route. Tracing is disabled and the worker binds to
loopback. No instrumentation routes are added to the production app.

```bash
stress_timbal --route direct --waves 3 --concurrency 16 --interval 0.2 --cooldown 12 --output "$work/direct.json"
stress_timbal --route platform --waves 3 --concurrency 16 --interval 0.2 --cooldown 12 --output "$work/platform.json"
```

The [driver](stress_server.py) uses a separate [Uvicorn process](stress_worker.py)
running the Timbal FastAPI app with its normal startup and shutdown hooks.
The test used Python 3.12.8 on macOS arm64, Timbal 3.0.0b1, Uvicorn 0.41.0,
HTTPX 0.28.1 and httpcore 1.0.9. The worker did not have either provider SDK
installed. The diagnostic endpoint inspects HTTPX internals for these
versions. Process memory, descriptors and sockets were sampled externally
using psutil. No forced garbage collection was used.

[Measurement archive](results/stress.json) uses the top-level column list
for each sample array. Time is in seconds from readiness. Counts exclude
the four probe calls unless indicated. Wave timings are milliseconds.
The archive includes failed experiments. Local upstream counts include
probes. Health percentiles in the mixed workload use samples taken while
the numbered waves were issuing requests.
