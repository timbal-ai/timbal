# Warm MCP calls on 128 HTTP sessions

## Was the 3.6% regression real?

**P3 — The 3.6% slowdown did not reproduce consistently.** In the [original experiment](MCP.md), all six
paired runs were slower after moving certificate loading off the event
loop. The median time for 12 successive waves rose from 2,361 to 2,446 ms.
That measurement stands. Certificate loading runs at connection setup
and the two versions have identical warm request code.

We compared three isolated 3.0.0b1 server wheels with identical dependencies
including MCP 1.26.0 and HTTPX 0.28.1. All timings used CPython 3.12.8 on
macOS arm64 with a FastMCP server in a separate process on loopback. The
first comparison reused one fixture. The second started a fresh server
for each client. The server always used the same baseline installation.

| Build | Change |
| --- | --- |
| A · baseline (`e81946eb`) | Original synchronous certificate setup |
| B · shared (`1217e06c`) | Share concurrent certificate loads, the previous checkpoint |
| C · revised (`61d65afe`) | Keep B and finish HTTP/1.1 response bodies for reuse |

Each process launched 128 clients together. Each client discovered and
called the tool, then participated in 16 synchronized waves of one call
per session. We checked all outputs, 128 distinct sessions, session
identity through every wave and cleanup. Time for one wave runs through
its last result. The primary metric sums those times for a whole process
(2,048 warm calls). The table shows medians across processes.

| Fixture | A total ms | B total ms | C total ms |
| --- | ---: | ---: | ---: |
| Persistent | 3,172 | 3,159 | — |
| Fresh | 2,968 | 2,989 | 2,813 |

Each comparison discarded one warm-up block and randomized 12 measured
blocks, with every possible order equally represented. The percentage is
the geometric mean of within-block time ratios minus one. Negative means
faster. Intervals are approximate 95% percentile bootstrap intervals
from 10,000 resamples of complete blocks. Waves on the same connections
are dependent. The two tables use different summaries, so the percentage
need not equal the ratio of the two medians. No outliers were discarded.

| Comparison | Paired change | 95% interval | Faster blocks |
| --- | ---: | ---: | ---: |
| B vs A, persistent fixture | −1.7% | −7.0% to +3.4% | 8/12 |
| B vs A, fresh fixtures | +1.2% | −3.9% to +7.5% | 3/12 |
| C vs B, fresh fixtures | −8.2% | −12.7% to −4.5% | 11/12 |
| C vs A, fresh fixtures | −7.1% | −11.0% to −3.6% | 11/12 |

With the original fixture B was faster than A in 8 of 12 pairs. With
fresh fixtures B was faster in only 3 of 12. Both intervals include zero.
This leaves room for a small difference in either direction. The evidence
does not support attributing a persistent 3.6% slowdown to certificate
sharing.

C was faster than B in 11 of 12 blocks. Both orderings favored C. The largest slow B run (3,972 ms) affects the estimate. Removing one
block at a time leaves the paired improvement between 6.2% and 9.2%.
These are repeated observations on one machine. Public network speeds and
different servers may give different results.

## TCP reuse

**P2 — A warm MCP session was opening a new TCP connection for every
tool call.** The original check tracked the MCP session object. A separate
instrumented run counted HTTPcore connect attempts and recorded local
socket ports per session. A and B both opened 768 connections for 768 warm
calls in a six-wave probe.

MCP 1.x delivers the terminal JSON-RPC response and immediately closes
the SSE response. HTTPX can return an HTTP/1.1 socket to the pool only
after it has observed the end of the body. The previous builds discarded
the socket before observing that boundary. The HTTPcore trace reported
an unfinished response read even when the tool itself succeeded.

The [revised transport](../../python/timbal/core/mcp_requests.py)
lets HTTPX read once more from the existing raw iterator after a matching
answer has been forwarded. It allows up to 50 ms for a split terminator.
A 10 ms prototype occasionally missed it during busy waves. A stalled
stream, extra data or a late protocol error costs that connection without
retrying the completed tool. External cancellation still closes the
underlying stream. The change also consumes explicitly empty HTTP/1.1
202 acknowledgements to reuse the socket after initialization. It leaves
SDK parsing, timeouts for the answer, connection limits and GC settings
unchanged.

### Separate socket diagnostics

| 128 sessions | B | C |
| --- | ---: | ---: |
| Warm calls over 32 waves | 4,096 | 4,096 |
| New TCP connections for those calls | 4,096 | 0 |
| Calls on the preceding tool call's socket | 0 | 4,095 |
| Open descriptors between warm waves | 135 | 263–266 |
| Descriptors before setup and after close | 7 → 7 | 7 → 7 |
| Highest sampled warm client RSS | 93.4 MiB | 90.0 MiB |

One request switched to another already-open connection. Keeping the
POST sockets available costs about one more open descriptor per session
while active, in addition to the SDK's GET stream. The descriptor count
returned to its starting level on close. This was a bounded test.

A second server held each tool until all 128 calls reached an async
barrier. All 12 warm waves completed. B made 1,536 new TCP connections
and C made zero. Socket tracing, GC observation and memory sampling ran
separately from timed comparisons.

## Cold and single-request checks

| Fresh process, 128 sessions | A | B | C |
| --- | ---: | ---: | ---: |
| First result, ms | 1,877.5 | 144.7 | 137.6 |
| Last result, ms | 2,460.8 | 723.8 | 714.5 |
| Worst loop lag, ms | 1,783.5 | 38.5 | 38.1 |
| Peak client RSS, MiB | 191.8 | 92.5 | 89.4 |
| First warm wave, ms | 184.9 | 180.6 | 147.3 |

The 128-session test measures connection setup from an already imported
client through the first batch of tools. Separately, the actual Timbal
CLI served a scripted TestModel agent calling a real loopback MCP tool.
Each sample started a new worker. The driver checked tool output, usage,
the final answer and health probes during the first stream.

The first 12 pairs showed a higher median worst health probe on C
(6.4 to 8.9 ms), including one 39.6 ms probe. We ran 16 more pairs
starting in reverse order. Both sets are included below. B and C show
separate medians. The last columns use median within-pair differences
(C minus B) and 10,000 paired bootstrap resamples. These are exploratory
intervals. Each health observation is one worker's slowest probe.

| 28 CLI workers per build | B | C | Paired difference | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Ready, ms | 543.74 | 546.65 | +0.42 | -12.06 to +18.07 |
| Ready RSS, MiB | 83.47 | 83.53 | +0.15 | -0.05 to +0.26 |
| First stream, ms | 60.12 | 58.79 | -2.82 | -4.30 to +0.52 |
| Worst health probe, ms | 6.62 | 6.45 | -0.78 | -2.16 to +1.53 |
| RSS after stream, MiB | 88.55 | 88.61 | +0.03 | -0.09 to +0.16 |
| Warm stream, ms | 7.96 | 7.07 | -0.89 | -1.59 to -0.26 |

The paired intervals for worker readiness, memory and the first stream
include zero. No consistent cold-start penalty showed up. Across ten
individual client processes per build, the median warm call was 2.46 ms
on B and 2.02 ms on C. Each client also checked eight concurrent calls
within one session.
The measurements cover the client and HTTP transport. They exclude LLM
provider latency and the high-concurrency tests never contacted a public
endpoint.

## Correctness

The locked MCP 1.26.0 runs passed 859 distinct local checks across MCP,
SAP, Snowflake and telephony. A focused subset of 244 passed on MCP
1.30.0. All four live platform tests passed on each SDK with the revised
wheel. No dependency, version pin or global garbage-collection setting
changed. The wheel grew by 730 bytes.

The [HTTP regression tests](../../python/tests/core/test_mcp_http_resilience.py)
cover an empty 202, four sequential SSE calls over a single TCP connection,
a stalled end, malformed framing, an extra event and cancellation. The
[live tests](../../python/tests/core/test_mcp.py) check tool schemas,
`whoami`, two simultaneous HTTPS sessions and a scripted agent calling
`whoami` on the Timbal platform.

In an additional HTTPS check, each build opened one MCP session to
the official endpoint and made three sequential read-only `whoami`
calls. All six responses were SSE. The previous build used three local
TCP ports. The revised build used one. No platform payloads, port numbers,
session IDs or credentials are in the results.

## Reproduce

Use the [isolated wheel instructions](TRACE_COMPRESSION.md) with the server
extra for all three builds. Keep the same dependency constraints, precompile
the installs and name their target directories `baseline`, `shared` and
`revised`. Run from the repository root with each timed experiment isolated.

```bash
py=.venv/bin/python
bench=benchmarks/live_http
"$py" "$bench/bench_mcp_warm.py" baseline shared --seed 9421 --rounds 12 --waves 16 --output persistent.json
"$py" "$bench/bench_mcp_warm.py" baseline shared revised --seed 8117 --rounds 12 --waves 16 --fresh --output fresh.json
"$py" "$bench/bench_mcp_sockets.py" shared revised --waves 32
"$py" "$bench/bench_mcp_sockets.py" shared revised --waves 12 --barrier
"$py" "$bench/bench_mcp.py" shared revised --rounds 10 --stdio-rounds 0 --server-rounds 12
"$py" "$bench/bench_mcp.py" revised shared --rounds 0 --stdio-rounds 0 --server-rounds 16
```

[Raw measurements](results/mcp-warm.json) include per-process times,
wave order, dependency versions, the paired comparisons, socket
diagnostics and the CLI runs.
