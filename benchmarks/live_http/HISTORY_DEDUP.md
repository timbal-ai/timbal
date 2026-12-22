# Lossless history sharing for platform traces

**P1 — The full model inputs can stay inspectable.** On an eight-turn tool conversation,
sharing exact message prefixes and using Zstandard reduced the local trace cache by
83%, uploaded bytes by 81% and process CPU by 58%. Buffered wall time fell from
2.86 to 2.11 seconds. The production API received the complete JSON and every model
span still contained its own messages. An unmodified SDK recovered a session after
the optimized writer exited inside a tool.

## Using it

Install `timbal[server,zstd]` for both effects, or keep the existing server installation
for local sharing with the existing gzip fallback. The provider setting is opt-in.

```python
from timbal.state.tracing.providers.platform import PlatformTracingProvider

provider = PlatformTracingProvider.configured(deduplicate_history=True)
# Pass provider as the agent's tracing_provider.
```

[History sharing](../../python/timbal/state/tracing/providers/_history.py) runs on the
serialized storage view of a single whole snapshot. A child message list qualifies
when every entry is the same dumped object as the corresponding root memory entry.
The encoder splits history at those boundaries and encodes each segment once. It
keeps immutable bytes and prefix offsets in the local cache. Different inputs remain
independent, including edits from redaction, steering, attachment processing
and compaction. If a local placeholder conflicts with a value or key, the ordinary
encoder takes over. The code finishes the snapshot before yielding to the event loop.

The [platform provider](../../python/timbal/state/tracing/providers/platform.py)
reconstructs the original JSON for upload. Large compressed uploads expand
inside the compression thread. For large shared histories, cache reads parse
the history once and copy the nested lists and dictionaries for each model
input. Short histories still use the full JSON decoder. See the
[synchronous work measurements](SYNCHRONOUS_WORK.md).
The server sees no placeholder or cross-run reference. With the optional codec
installed, endpoints advertising `Accept-Encoding: gzip, zstd` can receive a
Zstandard frame. Explicit `compress=True` selects gzip and `compress=False`
disables both. A rejected Zstandard upload retries through the existing gzip/plain
path. The setting preserves the existing flush, approval and tool-checkpoint policies.

**P2 — Server-side storage and decompressed limits are unchanged.** This reduces
encoding work, local retention and network traffic. It still constructs the expanded
body and the platform still parses it. The existing oversized-trace truncation path
remains in force after a 413. These runs stayed below that limit. The earlier
[compact experiment](MULTI_TURN.md) omitted input messages and is a separate
benchmark-only mode.

## Production measurements

Baseline `2cfe3415`, candidate `f2f9e34f`. Each main row shows medians of three
fresh processes, eight turns each. Two checkpoint rows use the agent setting
`store_before_acting=True`. This introduces two additional awaited saves per
turn. Neither build delayed the first background save.

| Configuration | Wall s | CPU ms | End RSS MiB | Cache MiB | Uploaded MiB | PATCHes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline, gzip 5 | 2.856 | 518 | 110.2 | 13.41 | 4.39 | 16 |
| Shared prefixes, gzip 5 | 2.723 | 500 | 95.3 | 2.26 | 4.39 | 16 |
| Zstandard only | 2.045 | 227 | 110.9 | 13.41 | 0.83 | 16 |
| Shared prefixes and Zstandard | 2.114 | 220 | 94.7 | 2.26 | 0.83 | 16 |
| Baseline with acting checkpoints | 6.726 | 1,225 | 117.3 | 13.41 | 11.25 | 40 |
| Both with acting checkpoints | 5.176 | 419 | 102.3 | 2.26 | 2.08 | 40 |

**P2 — The codec accounts for the wire savings.** Prefix sharing alone reduced
encoding time and retained bytes. With gzip, the full JSON still took about
4.39 MiB on the wire. Zstandard saw the repeated bytes across long message lists
and reduced the eighth turn's final upload from 872,942 to 109,698 bytes.
Compression ratios depend on the data and the distance between repeated blocks.
The measured timing ranges overlap between the codec-only and combined arms.
There is no clear wall-time gain from adding sharing to Zstandard alone.

| Total per conversation | JSON encoding ms | Expansion ms | Compression ms | PATCH ms | First model ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 66.1 | 0 | 273 | 2,447 | 8.52 |
| Shared prefixes, gzip | 19.3 | 2.1 | 303 | 2,315 | 7.07 |
| Zstandard only | 57.0 | 0 | 17 | 1,849 | 8.43 |
| Both | 18.4 | 1.8 | 19 | 1,997 | 7.70 |
| Baseline with acting checkpoints | 206.0 | 0 | 797 | 5,365 | 6.66 |
| Both with acting checkpoints | 63.3 | 4.3 | 56 | 4,715 | 8.44 |

First model is the median time from starting a continuation to the first model
invocation over turns 2–8, then across workers. The checkpoint row rose 1.78 ms.
On turn eight alone the corresponding medians were 11.18 and 10.95 ms. These
short serial runs cannot establish first-token performance under concurrency.
Expansion includes cache reads. Compression is elapsed time, including thread
scheduling. The phases overlap and should not be added together. Warm reads still
parse the expanded JSON twice. Buffered median recall time was 46.5 versus 47.9 ms.

The default buffered wall times ranged from 2.84–3.05 s versus 1.95–2.44 s with both
optimizations. Checkpoint runs ranged from 6.50–6.91 s versus 5.02–5.34 s. The
plain JSON sizes stayed at 16.22 MiB for buffered runs and 41.59 MiB for checkpoint
runs. The cache measurement counts unique payload bytes, excluding Python object
overhead. RSS is sampled at turn end, before remote verification. No inference
latency is included in these timings.

## Fidelity and recovery checks

- The [multi-turn harness](multi_turn.py) used real agents and local tools with
  deterministic model decisions, six 8 KiB results per turn, 10 ms tool delays,
  and 408 KiB of final memory. The production endpoint negotiated whole uploads.
  All 464 timed PATCHes had matching applied-snapshot acknowledgements. After
  clearing the cache, strict GETs for 160 turns matched all 1,120 model inputs,
  outputs, span IDs, parent-call links, paths and agent memory against the live
  traces. The separate cold continuation pair evicted each parent before use
  and made 14 GETs per conversation during execution. Both rebuilt full history.
- The [restart check](check_history_recovery.py) ran the baseline, the candidate,
  and an optimized writer with a baseline reader. A disposable process completed
  a lookup, entered an acting tool, recorded its only effect locally, then exited
  without flushing. A new process opened the durable SQLite session after its
  lease expired and loaded the trace from the platform. For each combination
  the recovery notice distinguished completed from unconfirmed work, the recovery
  turn was read-only, and the interrupted action ran once. A later tool waited
  for approval and ran once after resumption. All seven captured model message
  lists matched the five reloaded runs in order, including reused tool IDs.
- The [live proxy check](check_history_proxies.py) used GPT-4.1 mini and Claude
  Haiku 4.5. Each made three successful streaming requests over two turns.
  The input of each model span captured at HTTP dispatch matched a fresh strict
  read. Each model called a local tool once and recalled its result after cache
  eviction. This checks Timbal's recorded model inputs. The provider-specific
  HTTP adapter also builds fields outside those inputs.
- [Local tests](../../python/tests/state/tracing/providers/test_history_deduplication.py)
  include 1,000 deterministic combinations compared byte-for-byte with ordinary
  encoding, mutation isolation, incompatible shapes, JSON edge cases, absent
  codecs and format rejection.
- **P2 — Two attempts were excluded.** One gzip-only trial matched all eight
  trace fingerprints but the GET count differed from eight. The rerun verified
  successful full GETs by run ID, allowing HTTP retries. An initial live proxy
  check failed a combined success and exact response wording assertion. The
  cause is unknown. The rerun recorded HTTP statuses separately and required
  the answer to contain the expected code. The exact model input checks stayed
  in place. The [measurement file](results/history-dedup.json) contains the
  completed comparisons and checks, excluding setup and diagnostic runs.

## Reproduction

Use a fresh Python process per command. The runs used CPython 3.12.8 on Apple
silicon, SDK-free `timbal[server]` installations, psutil 7.2.2 and zstandard 0.25.0
except for the prefix-only arm. Leave trace overrides unset. The baseline uses
the updated driver with the old runtime. Each live timing invocation writes nine
synthetic runs including one warmup. The recovery test writes five, including
an intentionally interrupted run. The proxy test makes billable model calls.
Set `TIMBAL_APP_ID` explicitly in a configured test profile.

```bash
bench=benchmarks/live_http
out=$(mktemp -d)
python "$bench/multi_turn.py" platform --live --output "$out/base.json"
python "$bench/multi_turn.py" platform --dedup both --live --output "$out/shared.json"
python "$bench/multi_turn.py" platform --dedup codec --live --output "$out/codec.json"
python "$bench/multi_turn.py" checkpoint --dedup both --live --output "$out/checkpoint.json"
python "$bench/check_history_recovery.py" --live --output "$out/recovery.json"
env -u OPENAI_API_KEY -u ANTHROPIC_API_KEY python "$bench/check_history_proxies.py" --live --output "$out/live.json"
```

Use the baseline interpreter for the control arms, omitting `--dedup`. For
prefix sharing alone run `--dedup both` in a worker without zstandard. Use
`--evict` for cold continuations. For recovery on the baseline use `--baseline`.
To test an old reader, run the recovery driver with that interpreter and pass
`--writer-target` pointing to an installed candidate package directory. The
worker runs in a separate process with that directory first on its import path.
