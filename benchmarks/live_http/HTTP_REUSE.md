# HTTPX connection reuse near five seconds idle

At 128 concurrent streams, the updated provider completed all 2,816
follow-up requests in the controlled idle sweeps. The control failed 120.
Successful socket reuses rose from 1,524 to 1,562 overall and fell for
small prompts near expiry. The full HTTP server reused all 6,656 warm
connections per build. The larger HTTPS repeat measured 352.7 versus
352.6 ms pooled warm first-text p95.

## What raced

**P1 — An idle connection could expire between selection and the first write.**
With a five-second Uvicorn idle timeout, the [original local probe](check_history_keepalive.py)
reproduced 38 read errors at 4.90 s and eight at 4.95 s in two bursts of
128 large requests. With the fixture timeout raised to 30 s, the same sweep
had zero errors. The transport sent each request at most once.

The peer starts the idle timer when it finishes sending the preceding response.
HTTPX starts its own five-second clock when the client releases that response.
Between selecting a connection and writing the next request, HTTP/1.1 state
changes and asynchronous socket writes can give other borrowers time to run.
With 128 simultaneous starts, even JSON encoding in another coroutine adds
delay. The pool's initial socket readability check cannot detect a future close.

A diagnostic run matched client sockets to the fixture's response completion
timestamps on the same host. After a requested 4.90 s gap, seven successful
reuses finished writing headers at a median socket age of 4,999.6 ms. For 40
failed reuses the median was 5,004.5 ms. On those failures the client released
the previous response a median 0.9 ms after the fixture finished sending it.
Writing headers took a further 4.5 ms at the median. The remainder of the
burst used new connections. The [diagnostic hooks](measure_reuse.py) inspect
httpcore internals only when explicitly enabled.

## Changes

- The [provider transport](../../python/timbal/core/llm/http_transport.py)
  sets the HTTPX keep-alive expiry to 4.97 s. Only the provider clients change.
  HTTPX still manages idle sockets, including the final expiry and readability
  checks. In a mixed diagnostic burst, writing headers alone took up to
  24.1 ms. The eight pools keep their original connection budgets, admission
  gates and cancellation behavior.
- For ordinary JSON made of strings, booleans, null, bounded integers, lists
  and string-keyed dictionaries, the client uses the existing Pydantic Core
  encoder to spend less time blocking other requests. Floats, custom objects,
  unsupported values and encoding errors take the original HTTPX path. Tests
  compare request bytes and content headers, including overrides and Unicode.
  Another 5,000 generated JSON payloads matched HTTPX byte for byte.
  There are no additional dependencies, hidden POST retries or global patches
  in the runtime.
- The [clock test](../../python/tests/core/llm/test_http_transport.py) uses a
  mock backend and advances the HTTP/1.1 clock. It verifies reuse at 4.50 s
  and a fresh socket at 4.99 s.

**P2 — A small margin still has a cost.** A socket that HTTPX would otherwise
choose during the last 30 ms of its five-second window is retired even if
the peer allows longer idle times. This reduces exposure to a measured race.
An unexpectedly early peer close, a long event-loop stall or network delay
can still interrupt a request. The transport cannot safely infer from a
read error that replaying a model POST is harmless.

## 128 simultaneous model requests

The control is `e289b852`. Each trial primed 128 provider sockets, waited
after the last stream and a fixture stats query, then started another
128 requests together. Every gap used fresh clients. The server recorded
source ports, peak simultaneous streams and each completed response. Reuse
counts a successful follow-up on a port from the preceding burst. The idle
gap is a lower bound on socket age because the responses finish at different
times and borrowers start writing at different times.

Four uninstrumented sweeps used a 120 KiB OpenAI input in control,
candidate, candidate, control order. One candidate sweep was interrupted
before completion and restarted from the beginning. Each row has 256
follow-up requests per build. Times use the nearest rank across successful
requests, from before starting the provider call through the first text
delta. The comparison includes connection setup, request encoding and the
fixture's 80 ms initial delay. Failed attempts are counted separately.

| Idle gap | Control failures | Updated failures | Control reuses | Updated reuses | Control first text p95 ms | Updated first text p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 s | 0 | 0 | 256 | 256 | 209 | 157 |
| 4.50 s | 0 | 0 | 256 | 256 | 202 | 180 |
| 4.80 s | 0 | 0 | 256 | 256 | 213 | 165 |
| 4.85 s | 14 | 0 | 232 | 256 | 198 | 164 |
| 4.90 s | 38 | 0 | 0 | 51 | 244 | 187 |
| 4.95 s | 21 | 0 | 1 | 0 | 202 | 182 |
| 5.05 s | 0 | 0 | 0 | 0 | 209 | 184 |

**P2 — Successful reuse improved in aggregate.** The updated client reused
1,075 sockets across 1,792 follow-ups versus 1,001 for the control. Every
updated burst reached 128 simultaneous streams. Follow-up first text p95
fell from 218.5 to 182.4 ms. Among the 1,792 cold requests per arm, p95
fell from 191.6 to 156.4 ms. These gap counts deliberately oversample the
idle boundary and cannot predict an error rate for a hosted provider.

The diagnostic sweeps provide a useful check on the two changes. At 4.85 s
the 30 ms margin alone reused 58 sockets, a 50 ms margin with faster encoding
reused 100, and the 30 ms margin with faster encoding reused 128. These
are single bursts. The [earlier four-second expiry](HISTORY_STRESS.md)
lost all reuse at 4.50 s.

### Small prompts split across providers

**P2 — Successful reuse near the cutoff varied by workload.** Two pairs
in opposite order used 256-byte inputs with 64 OpenAI Responses and 64
Anthropic Messages streams. The two fixture formats finish at different
times, so one group can have older sockets when the next burst starts.
All 1,024 candidate follow-ups succeeded. They reused 487 sockets against
523 for the control. Both reached full reuse at the 4.50 s gap. First-text
p95 across successful follow-ups fell from 176.8 to 170.5 ms. Cold p95
fell from 171.7 to 150.6 ms. At 4.90 s alone, the candidate used 33
fewer warm sockets and first-text p95 rose from 160.8 to 169.7 ms.

| Gap | Control errors | Updated errors | Control reuses | Updated reuses |
| --- | ---: | ---: | ---: | ---: |
| 4.50 s | 0 | 0 | 256 | 256 |
| 4.85 s | 10 | 0 | 128 | 136 |
| 4.90 s | 0 | 0 | 128 | 95 |
| 4.95 s | 37 | 0 | 11 | 0 |

## End-to-end Timbal HTTP streams

The [HTTP comparison](compare_streams.py) drove 128 concurrent `/stream`
calls through a separate Timbal worker to verified HTTPS fixtures on loopback.
Each burst mixed the two providers equally. One eighth of readers dropped
after first text and reconnected using event replay. The driver checked
SSE order, content, status and usage. Each pair alternated build order.
The test exercised hot pools and new TLS connections. It used the fixture's
short prompts, 64 chunks and no external LLM inference or retries.

In four pairs of five bursts, the median cold-burst first-text p95 moved
from 375.5 to 358.0 ms. The median of 16 warm-burst p95s rose from 353.7
to 368.0 ms. Both builds reused all 2,048 warm connections. A longer
comparison retained individual first-text timings to check that difference.

**P2 — The warm latency difference depended on aggregation.** Six more
pairs of seven bursts produced nearly identical first-text p95s when
pooling the 4,608 warm requests per build. The median of 36 warm-burst
p95s remained 2.0% higher. Within each pair, the difference between
workers' median warm p95s ranged from −22.4 to +35.9 ms, with a median
difference of +3.5 ms. The candidate was slower by that metric in four
of six pairs. These runs cannot rule out a small burst-level regression.

| Six-pair repeat | Control | Updated |
| --- | ---: | ---: |
| Cold pooled first text p95, 768 requests | 354.1 ms | 348.6 ms |
| Warm pooled first text p50 | 203.5 ms | 203.9 ms |
| Warm pooled first text p95 | 352.7 ms | 352.6 ms |
| Median warm-burst first text p95 | 342.1 ms | 349.0 ms |
| Median warm-burst completion p95 | 874.7 ms | 868.6 ms |
| Median CPU per warm burst | 840 ms | 838 ms |
| Reused warm sockets | 4,608 / 4,608 | 4,608 / 4,608 |
| Peak simultaneous upstream streams in every run | 128 | 128 |

Across both HTTPS comparisons each build completed 7,936 streams, with
6,656 warm reuses and 1,280 initial connections. The fixture reported zero
interrupted streams, and the worker had zero inflight or busy connections
after each burst.

## Original live tracing scenario

The original [eight-turn workload](HISTORY_STRESS.md) had failed twice
with the five-second model fixture. The second failure lost 17 model calls
on turn six. The updated client completed one run at that original setting,
using the default tracing provider and the approved production test app.
Inference remained on loopback. The app retained 1,024 synthetic runs.

- All eight waves reached 128 active jobs. The fixture observed 3,072 model
  requests on 581 TCP peers, with zero missing or misrouted history markers.
  Both tools ran on every turn.
- The platform acknowledged all 3,145 trace PATCHes. A fresh reader verified
  all 96 cancelled traces and 26 successful samples. All cancelled conversations
  resumed. There were no borrowed connections after each wave or pooled model
  clients or trace sockets left after 12 idle seconds.
- The final three waves each opened 128 fresh connections. This trial checks
  the combined behavior under load. It cannot establish how often sockets
  landed in the narrow race window. The independent loopback sweeps control
  that timing directly.

## Reproduce

Use the [isolated server install](STRESS.md#reproduce) for `e289b852` and
the updated branch. Put the two SDK-free installation directories in
`base` and `fix`, and the directory containing psutil in `driver`. Use
absolute paths. The runs used CPython 3.12.8 on Apple silicon, HTTPX
0.28.1, httpcore 1.0.9 and Pydantic Core 2.41.5. Run the current drivers
in separate processes and avoid concurrent load generators. These tests
run on loopback. The TLS comparison requires OpenSSL.

```bash
py="$PWD/.venv/bin/python"
bench=benchmarks/live_http
out=$(mktemp -d)
measure_provider() {
  install_dir=$1
  shift
  PYTHONPATH="$install_dir:$driver" "$py" -SB "$bench/measure_reuse.py" "$@"
}
history_sweep() {
  measure_provider "$1" --gaps 0 4.5 4.8 4.85 4.9 4.95 5.05 --output "$out/$2.json"
}
history_sweep "$base" a1
history_sweep "$fix" b1
history_sweep "$fix" b2
history_sweep "$base" a2
measure_provider "$base" --diagnose --gaps 4.9 4.85 4.95 4.8 4.5 --output "$out/stamps.json"
small_sweep() {
  measure_provider "$1" --provider mixed --size 256 --gaps 4.5 4.85 4.90 4.95 --output "$out/$2.json"
}
small_sweep "$base" sa
small_sweep "$fix" sb
small_sweep "$fix" sb2
small_sweep "$base" sa2

compare_server() {
  PYTHONPATH="$fix:$driver" "$py" -SB "$bench/compare_streams.py" "$base" "$fix" \
    --tls --keys 1 --chunks 64 "$@"
}
compare_server --rounds 4 --waves 5 --output "$out/tls.jsonl"
compare_server --rounds 6 --waves 7 --samples --output "$out/repeat.jsonl"
```

The [results](results/http-reuse.json) store aggregate timings, counts,
per-burst summaries and diagnostic sweeps. Each local driver writes
measurements to a new file. Timing probes add overhead, so the main
comparisons leave diagnostics disabled.

To repeat the live tracing check, select a production test profile and set
`TIMBAL_APP_ID` explicitly. This writes 1,024 persistent runs. Use the same
driver environment as above.

```bash
PYTHONPATH="$fix:$driver" "$py" -SB "$bench/stress_history.py" --target "$fix" \
  --live --turns 8 --fixture-keepalive 5 --output "$out/history.json"
```
