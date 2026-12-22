# HTTP replay memory at 128 concurrent conversations

Compressing completed stream logs saved **319 MiB of retained payload** across
1,024 jobs. With live platform tracing, peak worker RSS fell by **170 MiB**
and idle RSS by **200 MiB**. All 81,728 events replayed in order, including
the partial logs of 96 cancelled runs. See the [measurements](results/replay-memory.json)
and [driver](stress_history.py).

**Use `timbal[server,zstd]` for these savings.** The final version
(`9ae315c8`) packs completed logs when Zstandard is installed.
Installations without it keep their prior replay storage. No new
dependencies or server settings are required.

## Live platform tracing

A is `c40660cc`, B is `ad7371ef`. Both ran the same opt-in history sharing
and Zstandard trace uploads. The real platform handled trace writes and
independent reads. A separate local HTTP server produced deterministic
OpenAI Responses and Anthropic Messages streams. This isolates server work
from model inference and provider rate limits.

| Per eight-turn run | A · Control | B · Packed replay |
| --- | ---: | ---: |
| Logical replay size for eviction | 349.34 MiB | 349.34 MiB |
| Stored payload including shared prefixes | 348.78 MiB | 29.59 MiB |
| Estimated replay buffers and containers | 353.47 MiB | 30.70 MiB |
| Worker RSS before first turn | 98.78 MiB | 97.36 MiB |
| Peak sampled worker RSS | 972.17 MiB | 802.34 MiB |
| RSS after last turn | 972.17 MiB | 713.05 MiB |
| RSS after 12 s idle | 871.58 MiB | 671.62 MiB |
| First text p50 / p95 | 479 / 815 ms | 457 / 746 ms |
| First answer text after both tools p95 | 2,166 ms | 1,975 ms |
| Worker lag p95 | 24.8 ms | 25.0 ms |
| Health check p95 | 43.9 ms | 47.6 ms |
| Cancel to upstream close p50 / p95 | 50 / 120 ms | 48 / 191 ms |
| Cancel to client EOF p95 | 4.01 s | 3.69 s |
| Worker CPU / elapsed through drain | 24.91 / 43.63 s | 24.39 / 40.62 s |
| Turns/s including cancellations | 23.47 | 25.21 |
| Peak concurrent jobs / model streams | 128 / 128 | 128 / 128 |
| Unique upstream TCP peers for 3,072 calls | 342 | 333 |
| Applied trace PATCHes | 3,052 | 3,060 |
| Time to verify all replay pages | 3.42 s | 3.63 s |

**P2 — Cancellation tails need more samples.** This is one live pair.
Upstream close p95 increased by 71 ms and the p95 for HTTP 204 rose
from 103 to 140 ms. The median upstream close was stable. Both milestones
precede packing of that job. Earlier jobs can still be packing. Network
timing, trace scheduling and other concurrent work also varied. The live
first-text decrease is similarly a single observation. A separate local
test suite started during B’s post-run idle interval. Treat the live
readback timings as a functional check. Use the isolated local runs
below for a read-time comparison.

| End of turn | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A RSS, MiB | 193 | 287 | 401 | 501 | 642 | 716 | 811 | 972 |
| B RSS, MiB | 185 | 258 | 379 | 449 | 543 | 595 | 729 | 713 |
| B packed logs | 128 | 256 | 384 | 512 | 640 | 768 | 896 | 1,024 |

Every trace write received a matching applied acknowledgement. After
each worker stopped, an independent reader verified all 96 cancelled
traces and 26 successful ones, including both tool spans, all three
model spans and historical tool-result counts. After 12 s idle both
workers reported zero provider clients, provider connections, trace
connections, in-flight requests and active jobs.

## Repeat runs with in-memory tracing

Six fresh workers ran one at a time in A, B, F, F, B, A order.
F ran B without the optional Zstandard wheel. Latencies below pool
individual requests with nearest-rank percentiles across two runs per
build. RSS, CPU and verification times are means per 1,024 jobs.

| Measure | A · Control | B · Zstandard | F · Initial zlib |
| --- | ---: | ---: | ---: |
| Stored payload | 348.78 MiB | 29.59 MiB | 106.41 MiB |
| Peak worker RSS | 632.10 MiB | 334.35 MiB | 409.40 MiB |
| RSS after 2 s idle | 552.99 MiB | 333.18 MiB | 409.87 MiB |
| First text p50 / p95 | 281 / 371 ms | 283 / 358 ms | 289 / 496 ms |
| First text p95 by run | 368, 377 ms | 358, 359 ms | 541, 374 ms |
| Worker lag p95 | 26.9 ms | 31.3 ms | 27.3 ms |
| Cancel to upstream close p95 | 89 ms | 95 ms | 78 ms |
| Cancel to client EOF p95 | 116 ms | 126 ms | 106 ms |
| Worker CPU through drain | 14.71 s | 15.43 s | 17.00 s |
| Turns/s | 56.93 | 55.80 | 56.63 |
| Unique upstream TCP peers | 224 | 224 | 224 |
| Time to verify all replay pages | 4.18 s | 4.30 s | 4.27 s |

**P2 — Budget for background CPU and replay reads.** With Zstandard,
worker CPU rose 4.9%, throughput dropped 2.0% and lag p95 rose 4.4 ms.
Median first text rose 2.7 ms and p95 was lower in both orders. These
are small samples. No equivalence margin or statistical confidence is
implied. One control's RSS fell from 629 MiB peak to 471 MiB idle while
the other stayed at 635 MiB. RSS is sensitive to the allocator and host
pressure even when the retained byte counts agree.

A separate TLS test ran three waves of 128 streams per build with 256
chunks per response. Sixteen readers per wave disconnected at first text,
then used the events endpoint to recover the rest. All 48 reattachments per
build recovered the expected answer and usage. Both builds served all 384
calls on the original 128 connections with zero interrupted providers.
Cold first-text p95 was 359 / 360 ms and the median warm-wave p95 was
367 / 347 ms (control / Zstandard).

### Why plain installs keep the original log

**P2 — DEFLATE slowed first text.** To check whether simply finding a
missing package explained F's variation, a follow-up cached the failed
lookup and ran two pairs in A, B, B, A order with Zstandard absent
everywhere. Control first-text p95 was 343 and 354 ms. With zlib it
was 425 and 469 ms. Pooled p95 rose from 348 to 450 ms, mean CPU from
14.57 to 17.69 seconds and loop lag p95 from 27.4 to 34.7 ms. Peak RSS
fell from 631 to 384 MiB. The final implementation leaves this path
out to protect first-text latency.

The platform and TLS comparisons above used the first implementation
(`ad7371ef`) with Zstandard present. The final version removed the zlib
fallback and the per-job decoder reference. The Zstandard block format,
level, copy and queue behavior are unchanged. The final checks below
ran that version on both installations.

## Two groups on one worker, final version

Each fresh worker ran two successive groups of 128 eight-turn conversations
with in-memory tracing. The first group's replay logs remained available
throughout the second group. Both configurations completed 2,048 jobs
including 192 cancellations, then verified 163,456 events over 5,760 pages.
Each handled 6,144 model requests on 320 upstream peers and reached 128
concurrent jobs on all 16 waves. This single comparison checks the final
build's two installation modes.

| Measure | Without Zstandard | With Zstandard |
| --- | ---: | ---: |
| Stored payload | 697.57 MiB | 59.18 MiB |
| Peak worker RSS | 737.19 MiB | 439.56 MiB |
| RSS after 2 s idle | 716.83 MiB | 438.56 MiB |
| First text p50 | 306 ms | 276 ms |
| First text p95 | 449 ms | 422 ms |
| Worker lag p95 | 32 ms | 28 ms |
| Cancel to upstream close p95 | 81 ms | 79 ms |
| CPU through drain | 30.26 s | 30.07 s |
| Elapsed through drain | 37.77 s | 35.82 s |
| Time to verify both groups | 7.48 s | 7.49 s |

## What is retained

The old 349.34 MiB counter measures the original JSON lengths used for
eviction. Prefix sharing had already reduced the retained strings to
348.78 MiB. In a small preliminary eight-turn sample, about 86% of bytes
were model output events carrying their request histories. Repeated inputs
within each job compress well. No job references a parent log or another
user's data to decode a page.

The [job store](../../python/timbal/server/jobs.py) keeps the live log in
its original form. Completed logs from 32 KiB through 32 MiB can enter a
bounded queue of weak references. A single consumer snapshots batches and
runs the [codec](../../python/timbal/server/_replay.py) in a thread. Once the
result is ready, the event loop swaps it in only if the sequence still
matches. Overload, unsupported payloads, errors and savings below 10% leave
the original entries readable. The job still uses the original sizes for
eviction. No changes were made to provider pools, timeouts, GC settings,
the 300-second window or the 50,000-event and 32 MiB ring limits.

Each block holds at most 2,000 entries and normally at most 1 MiB
with Zstandard. A larger single event has its own block.
Reattachment decompresses only intersecting blocks on the event loop.
Large single events or very frequent reads can cost more CPU. Replay
restores any shared prefix and returns the original ASCII JSON without
re-encoding model data.

**P3 — Compressed length can understate retained allocations.** In an
isolated macOS probe, 256 Zstandard results totalling 12.7 MiB occupied
about 160 MiB of allocator space. The native encoder could shrink a
worst-case buffer in place. Copying each result into a fresh buffer brought
the same probe to about 16 MiB. In an exploratory two-cohort test with
a prototype batch limit, keeping the native results left 818 MiB idle RSS.
With the copy it was 443 MiB, versus 817 MiB in the control. This diagnosis
motivated the copy. The comparison tables use the bounded implementation.

## Measurement and integrity checks

- Python 3.12.8 on macOS arm64, Timbal 3.0.0b1, Uvicorn 0.41.0,
  HTTPX 0.28.1, psutil 7.2.2, optional zstandard 0.25.0. Driver,
  Uvicorn worker and provider fixture ran in separate processes.
- The [eight-turn workload](HISTORY_STRESS.md#method-and-checks) used
  128 parallel conversations, three model calls and two 12 KiB tool
  results per turn. On turns 2, 4 and 6, 32 clients cancelled at first
  text after both tools. Subsequent requests resumed those conversations.
  Every upstream request checked its expected tool markers. The fixture
  allowed 30 seconds idle. The worker used its normal HTTPX expiry.
  Provider retries were disabled. Wave timing includes trace drain and
  excludes startup, idle and post-run reads. CPU through drain can exclude
  background work finishing between waves or after the last turn.
- Worker peak RSS is sampled about every 25 ms and may miss brief spikes.
  Idle RSS is sampled before any replay verification. Payload counts the
  actual strings, shared prefixes and compressed bytes. Object estimates
  sum shallow Python sizes of those buffers, arrays and containers.
  Neither estimate includes the rest of the worker.
- With `--check-replay`, the driver hashes every SSE payload and verifies
  its sequence number. After the idle sample the worker waits for queued
  compression. Sixteen clients fetch all 2,880 pages of up to 31 events.
  The driver checks IDs, exact sequences, cursors, expiry and terminal
  flags, then compares each job's digest after serializing the returned
  JSON with the original encoder settings. Unit tests separately compare
  the raw SSE strings across a storage swap. The bulk read time includes
  HTTP, JSON, client scheduling and verification.

## Reproduce

Use the [isolated beta installation](STRESS.md#reproduce) for control
`c40660cc` and final `9ae315c8`. Set `base` and `candidate` to absolute
installation directories with `timbal[server,zstd]`, `plain` to the same
final build with only `timbal[server]` and no Zstandard, and `monitor` to
the psutil directory. Use the current driver for both revisions. The
local commands use synthetic credentials and loopback providers.

```bash
out=$(mktemp -d)
py="$PWD/.venv/bin/python"
export PYTHON_DOTENV_DISABLED=1 PYTHONPATH="$base:$monitor"

replay_experiment() {
  "$py" -SB benchmarks/live_http/stress_history.py --width 128 --turns 8 \
    --fixture-keepalive 30 --check-replay "$@"
}
replay_experiment --target "$base" --idle 2 --output "$out/base.json"
replay_experiment --target "$candidate" --idle 2 --output "$out/candidate.json"
replay_experiment --target "$plain" --cycles 2 --idle 2 --output "$out/plain2.json"
replay_experiment --target "$candidate" --cycles 2 --idle 2 --output "$out/packed2.json"
"$py" -SB benchmarks/live_http/compare_streams.py "$base" "$candidate" \
  --tls --samples --waves 3 --rounds 1 --keys 1 --chunks 256 --output "$out/tls.jsonl"
```

The optional commands below use the selected platform profile. Set
`TIMBAL_APP_ID` explicitly to a test app. **Each call creates 1,024
persistent synthetic runs in that app.** Model traffic stays on loopback.

```bash
replay_experiment --target "$base" --live --dedup --output "$out/live-base.json"
replay_experiment --target "$candidate" --live --dedup --output "$out/live-candidate.json"
```
