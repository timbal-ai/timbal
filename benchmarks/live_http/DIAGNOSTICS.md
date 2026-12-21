# Health latency and cancellation under load

See [worker pause measurements](WORKER_PAUSES.md) for the follow-up on
job expiry, full garbage collections and 128 simultaneous model streams.

This follows up on the [143 ms health p95 and the cancellation errors](STRESS.md).
The tests run a single SDK-free Timbal 3.0.0b1 worker over loopback TCP.
The OpenAI Responses and Anthropic Messages fixtures stream SSE on real
sockets. They supply deterministic text and count upstream interruptions.
The final live smoke tests are separate from all loopback timings.

**P2 — Main result.** Under 128-way mixed bursts the independent fixed-rate
health p95 fell from 122–136 ms to 36–40 ms after scheduling provider
starts. Bursts finished sooner. Immediate-cancel workloads traded slower
first text for faster acknowledgments. The generator also contributed
latency, and some client requests raced Uvicorn's idle socket timeout.

## P2 — Sampling and worker stalls both matter

The original sampler shared an event loop with the load generator and
the provider fixture. It waited 300 ms between *completed* samples, which
also included a separate stats request and a process inspection. The table
compares that sampler with a second Python process making a health request
on a persistent socket every 20 ms, waiting if the previous one is unfinished.
Each row used 10 bursts of 128 requests. The two readers in a row observed
the same worker at the same time. Times are milliseconds.

| Provider and driver interval | Driver samples | Driver p95 | Independent samples | Independent p95 | Independent max | ASGI p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared loop, 300 ms | 36 | 147.9 | 520 | 28.5 | 268.1 | 0.104 |
| Separate process, 300 ms | 38 | 180.4 | 537 | 33.6 | 734.3 | 0.111 |
| Separate process, 50 ms | 149 | 30.8 | 519 | 24.1 | 212.7 | 0.103 |

Two more 300 ms runs with the provider isolated gave 69 and 131 ms
driver p95, versus 38 and 28 ms independently. A small sample at a
regular interval can overrepresent particular points in a burst.
The serial probe can also underrepresent long stalls because it waits
for the previous response.

In the shared-loop run the 148 ms driver p95 included a 147.5 ms p95
before ASGI dispatch. Only 1.8 ms at p95 elapsed between the worker
starting the response and the driver's return. All eight independent
checks taking at least 100 ms overlapped a late worker timer. Across
the three isolated 300 ms runs, all 29 did too. This implicates worker
scheduling during bursts. The pre-dispatch interval also includes the
client, OS and Uvicorn, so it cannot be assigned entirely to Timbal.

### Fixed-rate health checks

For burst measurements, use `--diagnose --fixed-rate`. The independent
process schedules a request every 20 ms, even if a previous request
has yet to return. It uses up to 64 threads with persistent connections.
This avoids missing arrivals during stalls, sometimes called coordinated
omission. It also adds real load. Scheduling lateness is recorded
separately and was about 5 ms at p95. Latencies below start when the
probe thread runs. The shared-loop fixture gave a **129.4 ms** p95 over
670 independent requests. Moving the fixture to its own process gave
the three baseline runs below. In those three, all 147 checks at or
above 100 ms overlapped worker timer delays of at least 10 ms.

**P2 — Reduced stalls during concurrent provider starts.** Each
[provider client](../../python/timbal/core/llm/http_transport.py) now
admits one start per event-loop turn. It releases the next start
independently of the network. Long responses still overlap and keep
their pool alive. There is no sleep duration or new cap on active streams.
The [regression test](../../python/tests/core/llm/test_http_transport.py)
cancels a queued caller and checks that the remaining streams overlap
and release the client.

Each row used a separate worker, an isolated provider and 1,280 requests
with no launch staggering. The requests included 320 ordinary runs, 480
full streams, 320 cancels and 160 disconnects with replay. All assertions
passed. Time is in ms. First text is the median of ten per-wave p95s,
wave is median elapsed time, and peak counts simultaneous generations.
The health and cancellation p95s pool individual samples within each run.

| Worker | Health samples | Health p95 | Health max | Checks ≥100 ms | Cancel p95 | First text | Wave | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 1 | 672 | 122.2 | 236 | 44 | 56.4 | 961 | 1,283 | 96 |
| Baseline 2 | 687 | 135.5 | 301 | 51 | 67.9 | 1,006 | 1,344 | 97 |
| Baseline 3 | 726 | 126.7 | 310 | 52 | 85.1 | 1,059 | 1,409 | 90 |
| Scheduled starts 1 | 549 | 39.6 | 145 | 8 | 37.5 | 760 | 1,094 | 74 |
| Scheduled starts 2 | 536 | 36.2 | 109 | 1 | 37.7 | 717 | 1,065 | 73 |

The worker completed each burst faster while reaching a lower peak
of simultaneous upstream generations. A busy loop can delay an individual
queued start. These are local short streams. Workloads dominated by slow
remote responses may see different tradeoffs.

The CPU profile led to this change. HTTPX uses httpcore 1.0.9 here. Several
tasks can be assigned the same idle HTTP/1.1 socket before one of them
claims it. The others have to return to the pool and scan again. In a
separate three-wave profile of 388 requests including probes, httpcore
cleared 1,623 failed connection assignments. It ran the pool assignment
routine 2,399 times, taking 1.64 s cumulatively. These are internal
reassignments before sending, with no extra model calls.
With scheduled starts, the same workload cleared 713 assignments and
ran the routine 1,489 times in 0.74 s. Profiles include instrumentation
overhead and are excluded from the latency comparison.

I also tried smaller upstream pools. A 16-connection idle limit raised
the number of unique upstream peer addresses from 376–385 to 994. Four
separate pools per provider left 76–79 sockets in CLOSE_WAIT after
cooldown and probes. Both worsened serial health p95. Neither was kept.
Spreading client arrivals over 500 ms helped the original worker
(24–42 ms fixed-rate p95), but changes the burst being tested.

## P2 — Some cancellation attempts never reached the app

The driver opens a stream and sends a second HTTP request to cancel
after the first text. An error in either operation fails that scenario.
The worker counts ASGI entries and response starts for each path. The
provider counts the streams interrupted before normal completion.

With one persistent HTTPX pool, 2,560 attempted scenarios yielded
2,556 stream entries and 2,554 cancellation entries. The driver logged
four failed stream header reads and two failed cancel header reads,
all on reused connections. Every received cancellation returned HTTP 204
and the provider saw exactly 2,554 interruptions. Two started generations
continued after cancellation failed to reach the worker. There is a real
cost to losing that second request.

On the same run, the independent health p95 was 1.7 ms while the driver
reported 168 ms. Successful cancel requests took 1,452 ms at p95. The
interval from the HTTPX request hook to starting the header write took
1,430 ms at p95, including pool wait, connection setup and driver scheduling.
The worker's cancel path took 0.14 ms at p95. Quantiles of individual
phases do not add up to the total quantile.

The original fresh-connection storm had 441 failed checks, including
382 connection failures and 59 missing confirmations. They clustered
in waves 46–50. The new run passed all 6,656 attempts over 52 waves
with 6,656 provider interruptions. The older data has no socket errno.
Port pressure remains possible and unproven. The driver now records
available OS error numbers and the HTTP operation that failed.

### P2 — Racing the server keepalive

A trace of a separate 160-client run matched a failed stream read to
a Uvicorn keepalive closure on the same socket. The client began sending
headers 4,991.9 ms after the previous response finished. Uvicorn closed
the connection 8.2 ms later at its five-second idle deadline. The client
reported the read error 25.0 ms after it started sending. With an
experimental one-second server timeout at 128 clients, the same race
appeared at 999.0 ms followed by a close 2.4 ms later.

The 128-client run with the standard five-second settings stopped at
wave eight on a reused cancel socket. That read failed before dispatch,
with no matched close timestamp. At 160 clients with the generator's
idle expiry reduced to one second, 960 out of 960 succeeded. Another
128-client repeat with the default settings also passed 2,560 out of
2,560, so a single green trial is weak evidence here.

This confirms one failure mechanism. The earlier failed runs lacked
these socket-level timestamps. This investigation cannot assign a
specific cause to every earlier error. Closing the generator's idle
connections earlier than Uvicorn reduces the race window. A client
may still be descheduled between selecting a socket and writing to it.
No automatic retries were added. Replaying a stream request after
an ambiguous disconnect can create a second generation.

### P2 — The generator can queue its own cancellation requests

The following baseline runs each issued 2,560 cancellation scenarios
at concurrency 128. They used the serial independent reader with
different **downstream** HTTPX pool settings. The smaller pools each
had fewer connections to check for availability on every request.
Changing the provider process and the pool arrangement changes arrival
patterns, so compare timings within the same topology.

| Client pools | Client idle expiry | Provider | Read errors | Cancel p95 | Before header write p95 | Peak generations |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 5 s | Shared | 6 | 1,452 | 1,430 | 89 |
| 8 | 5 s | Shared | 2 | 252 | 226 | 99 |
| 8 | 5 s | Separate | 0 | 282 | 251 | 76 |
| 1 | 1 s | Shared | 0 | 993 | 970 | 101 |
| 8 | 1 s | Shared | 0 | 203 | 169 | 115 |
| 32 | 1 s | Separate | 0 | 59 | 16 | 128 |

For the cancellation-only comparison below I held the generator at
32 persistent clients, one-second client expiry, 128 requests per wave,
a separate provider and fixed-rate health checks. Each build completed
1,536 cancellations, including the matching upstream interruptions.

| Worker | Health p95 | Cancel p95 | First text | Wave | Peak generations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 77.8 | 85.7 | 274 | 367 | 127 |
| Scheduled starts | 39.7 | 8.8 | 345 | 391 | 22 |

**Tradeoff.** Cancelling immediately after first text leaves very few
reusable upstream sockets. Spacing starts delayed first text and made
the median wave 6.5% longer. Many earlier generations stopped before
later ones started. This test still issued 128 simultaneous downstream
requests. It cannot be used to claim 128 simultaneous model generations.

**P2 — Long-run tail latency persists.** I repeated both builds for 80
waves with the same generator. Each returned 10,240 HTTP 204s with exactly
10,240 upstream interruptions and no I/O errors. The generator settings
alone produced a clean run on the baseline. The scheduling change improved
latency. First text and wave time use the same definitions as above.

| Worker | Health p95 | Health max | Checks ≥100 ms / total | Cancel p95 | First text | Wave | Peak generations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 126.4 | 206 | 164 / 1,621 | 60.5 | 305 | 406 | 128 |
| Scheduled starts | 82.0 | 187 | 51 / 1,670 | 7.0 | 351 | 396 | 22 |

All checks at or above 100 ms overlapped a worker timer delay. The
12-wave health results understate the longer runs' tail latency.
The short-run wave time penalty did not repeat over 80 waves. First
text still came later at the high end of each cancellation burst.

Worker RSS peaked at 122.5 MiB before and 125.5 MiB after the change.
At the end of 16 seconds idle it was 90.0 and 100.7 MiB respectively.
Both workers had zero jobs, events, provider clients, in-flight requests
and upstream sockets. Both passed their post-idle probes. Replay retention
was accelerated to ten seconds on loopback. This cleanup check cannot
estimate five-minute production memory use.

## Live regression checks

The updated wheel also passed 20 direct requests and 20 through the
Timbal platform profile. Each route included a single mixed wave of 16
and four probes. There were four cancels and two disconnects with replay
per route. The slowest cancellation acknowledgments were 2.0 ms direct
and 3.2 ms proxied. These measure local acknowledgments. They do not
measure when the remote provider stopped generating or billing. Both
routes drained to zero upstream sockets after 12 seconds idle.

**P3 — Check platform configuration when comparing runs.** A separate
platform attempt failed all 20 output checks, including the two warmup
requests, with the shell's `TIMBAL_API_KEY` taking precedence. Excluding
that variable from the child process let the same wheel use the configured
Timbal profile and all 20 passed. The driver did not retain provider error
bodies, so the exact reason for the failures is unknown. The shell
configuration is unchanged. The archive includes the failed attempt.

The selected offline suite passed 1,477 cases. It excluded 90 cases.
The live smoke checks were run independently.


## Repeat the measurements

Follow the [isolated wheel setup and stress driver instructions](STRESS.md#reproduce)
to define `stress_timbal`. Build the baseline without the scheduling change
in [ProviderClient.borrow](../../python/timbal/core/llm/http_transport.py).
Keep the SDK removal, idle cleanup, provider versions and diagnostic driver
identical across both builds. A build from the untouched release includes
the SDKs and is a different comparison. Use one worker and run the trials
sequentially on the same idle host.

```bash
diagnose_timbal() {
  stress_timbal --diagnose --concurrency 128 --interval 0.3 --retention 10 --cooldown 6 "$@"
}
diagnose_timbal --waves 10 --inline-provider --output "$work/shared.json"
diagnose_timbal --waves 10 --fixed-rate --output "$work/bursts.json"
diagnose_timbal --waves 10 --fixed-rate --spread-ms 500 --output "$work/paced.json"
diagnose_timbal --waves 3 --profile "$work/worker.prof" --output "$work/profile.json"
diagnose_timbal --waves 12 --fixed-rate --cancel-only --reuse --pools 32 --client-ttl 1 --trace-sockets --output "$work/cancel-short.json"
diagnose_timbal --waves 80 --fixed-rate --cancel-only --reuse --pools 32 --client-ttl 1 --trace-sockets --cooldown 16 --output "$work/cancel-long.json"
```

These adverse cases can fail the driver's assertions. The driver writes
the report before checking the final assertions. Keepalive races depend on timing and can be intermittent.

```bash
diagnose_timbal --waves 20 --inline-provider --cancel-only --reuse --trace-sockets --stop-on-error --output "$work/one-pool.json"
diagnose_timbal --waves 10 --concurrency 160 --inline-provider --cancel-only --reuse --trace-sockets --stop-on-error --output "$work/expiry.json"
diagnose_timbal --waves 6 --server-ttl 1 --inline-provider --cancel-only --reuse --trace-sockets --output "$work/early-expiry.json"
```

To repeat the live smoke tests, use the [live commands](STRESS.md#reproduce)
with `--waves 1` instead of three. They spend provider credits. Select
either a matching platform environment or a configured profile.

[Measurement archive](results/diagnostics.json) contains run-level
aggregates including failed experiments. `timing` uses requests started
during numbered waves, excluding warmup, drains, idle and final probes.
The path counters and upstream totals include four ordinary probe runs.
`connections` counts distinct peer addresses, which can undercount
connections when a port is reused. `closed_by` counts observed closures
through the stats snapshot. `cancel_ms` runs from the client request hook
to the response hook. `asgi` ends at response start. `loop_lag_ms` measures
lateness of a worker timer scheduled 10 ms after the preceding callback.
The local diagnostics use the same host's monotonic clock throughout.
`--trace-sockets` uses version-specific HTTP/1.1 instrumentation within
the benchmark processes only. No instrumentation routes ship in Timbal.
