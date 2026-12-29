# HTTP server benchmarks

Run these commands from the repository root. Both scripts default to loopback
and start a new single-worker server with a temporary home directory.

```sh
uv run --no-dev --extra server python benchmarks/live_http/bench_server.py

target=$(mktemp -d)
uv pip install --target "$target" '.[server,zstd]'
uv run --no-dev --extra server --with psutil python benchmarks/live_http/stress_server.py \
  --target "$target" --concurrency 128 --waves 8 --pools 16 --reuse \
  --output /tmp/timbal-stress.json
```

The first command measures readiness, resident memory and stream latency for
a local agent. To make billable requests, set the matching provider API key and
pass `--live openai/MODEL` or `--live anthropic/MODEL`. Add `--tool` to exercise a
tool round trip.

The stress test mixes completed runs, streaming responses, cancellations and
dropped clients. It uses an isolated install so the development SDKs cannot
affect the worker. Compare `.[server]` with `.[server,zstd]` in separate empty
targets. The optional codec lets the server compress completed replay logs.
The `direct` and `platform` routes can incur charges.

## Multi-turn comparison

The [archived history driver](https://github.com/timbal-ai/timbal/tree/2e80404a5d99f67cfc8cc19fa0a38adb49bbaebd/benchmarks/live_http)
ran 128 conversations for eight turns against a real Uvicorn worker. Local
OpenAI and Anthropic fixtures called two tools per turn with 12 KiB results.
The trace fixture acknowledged writes after 200 ms and served the latest
acknowledged body on cache misses. Each run cancelled 96 streams over fresh
connections and verified all 81,728 events through paginated replay.

Two runs per build on macOS arm64 with Python 3.12.8 and Zstandard installed.
Latency is pooled p95, memory is mean peak worker RSS, and throughput includes
cancellations and the time to finish trace uploads.

| Build | First text | Turn 8 first text | Upstream cancellation | Peak RSS | Turns/s |
|---|---:|---:|---:|---:|---:|
| 2e80404a defaults | 1,026 ms | 1,890 ms | 233 ms | 575 MiB | 36.91 |
| 2e80404a with history deduplication | 687 ms | 765 ms | 190 ms | 556 MiB | 40.18 |
| Compressed snapshot cache | 879 ms | 924 ms | 235 ms | 491 MiB | 38.70 |

Caching acknowledged snapshots eliminated 110 parent reads per run. The old
opt-in implementation was faster at first text. The longest loop stall was
615 ms with the compressed cache, 333 ms with the old defaults and 3.44 s
in one opt-in run.

Without Zstandard, the cache reused gzip uploads and first-text p95 fell
from 1,092 to 944 ms. Both builds retained 349 MiB of replay data. Mean
peak RSS rose from 719 to 823 MiB, with control peaks spanning 595–843 MiB.
Other local tests overlapped part of the base comparison. These figures
measure local work under load. Provider latency and remote storage can
change the results.
