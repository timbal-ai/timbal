# Timbal HTTP server with live providers

See [final trace acknowledgement](TRACE_ACK.md) for the 9.78-second
cancellation tail, per-request timings and controlled upload scheduling tests.
The [first-token retest](TRACE_ACK.md#first-token-retest) compares live
trace timings and checks whether adaptive queuing can delay the first text.

See [trace connection reuse](TRACE_REUSE.md) for individual socket expiry,
quiet pool cleanup and cancellation timing with 128 concurrent conversations.

See [cancellation dispatch](CANCEL_DISPATCH.md) for timings on new
and reused sockets and the effect of scheduling buffered trace writes.

See [synchronous work during streaming](SYNCHRONOUS_WORK.md) for parent
trace decoding, upload preparation and latency with 128 concurrent conversations.

See [upstream cancellation timing](CANCELLATION.md) for what delays a
model disconnect, live trace measurements and a repeatable loopback test.

See [stream replay memory](REPLAY_MEMORY.md) for retained payload, worker RSS,
first text and full replay checks across 128 concurrent conversations.

See [HTTPX connection reuse near expiry](HTTP_REUSE.md) for the five-second
idle race, first text and 128-way connection reuse with retries disabled.

See [128 concurrent multi-turn conversations](HISTORY_STRESS.md) for worker
memory, first text, event-loop lag and cancellation timing with live trace writes.

See [lossless history sharing](HISTORY_DEDUP.md) for smaller cached traces,
optional Zstandard uploads and interrupted tool recovery across SDK versions.

See [multi-turn agent tracing](MULTI_TURN.md) for large histories, repeated
tool calls, platform checkpoints, gzip costs and uncached parent reads.

See [production tracing](PRODUCTION_TRACING.md) for first text, completion,
throughput and worker RSS at 128 concurrent streams with tracing off,
in memory and writing to the real platform.

See [provider initialization and streaming replay](PROVIDER_INIT.md) for
the four-build comparison, verified HTTPS, 128 concurrent streams,
first-text latency and worker memory.

See [provider stream compatibility](PROVIDER_SHAPES.md) for paired SDK
checks, parallel tool dispatch, truncation and the latest live HTTP runs.

See [warm MCP calls](MCP_WARM.md) for the randomized regression check,
HTTP/1.1 socket reuse, 128-way overlap and memory after close.

See [required MCP dependencies and HTTP startup](MCP.md) for wheel sizes,
live platform checks and concurrent MCP session timings.

See [optional Zstandard decoding](TRACE_COMPRESSION.md) for verified platform
trace reads, wheel footprints, cold start and worker memory.

See [cancellations and allocation pressure](STREAM_PRESSURE.md) for
immediate and synchronized cancellation, recovery, idle timers, replay
memory and installation size after the SDK removal.

See [HTTPX connection pooling](HTTP_POOL.md) for first-text latency,
connection reuse and health checks under 128 concurrent streams.

See [streaming allocations](STREAM_ALLOCATIONS.md) for the comparison of
full GC frequency, first text and 128 simultaneous model streams.

See [allocation pressure](ALLOCATIONS.md) for the full GC investigation,
replay memory and repeated 128-stream checks.

See [worker pause measurements](WORKER_PAUSES.md) for the follow-up on
job expiry, full garbage collections and 128 simultaneous model streams.

See [health latency and cancellation diagnostics](DIAGNOSTICS.md) for the
worker and load generator breakdown under concurrent requests.

See [HTTP stress tests](STRESS.md) for concurrent streams, disconnects,
cancellations, resident memory and socket cleanup over time.

See [extended live checks](EXTENDED.md) for native web search, hosted tool
discovery, reasoning replay, prompt caching, long streams and reconnection
with and without the SDKs.

See [provider integration results](INTEGRATION.md) for the follow-up proxy,
structured output, multimodal, tool, retry and cancellation tests.

See [both SDKs removed](PROVIDERS.md) for the latest live measurements,
mixed-provider memory use and reproducible commands. The earlier
[OpenAI-only comparison](OPENAI.md) kept the Anthropic SDK installed.
The release measurements below predate both changes. The SDK decoder
preload option and SDK replay benchmark require the development dependencies.

Run a fresh single-worker `python -m timbal.server` on loopback. The driver checks
`/healthcheck`, POSTs to `/stream` and `/run`, then times concurrent streams. The
child gets a temporary home, in-memory tracing, and only the selected provider key.
It ignores project dotenv files, Timbal profiles and provider URL overrides.

## Run it

From the repository root, the default control uses `TestModel` and needs no API keys.

```bash
uv sync --frozen --extra server
.venv/bin/python benchmarks/live_http/bench_server.py --warm 250 --burst 32
```

The following commands **make billable calls**. Export `OPENAI_API_KEY` and
`ANTHROPIC_API_KEY` or pass `--env-file /path/to/.env` to either benchmark.
The explicit file takes precedence over the shell. Select one model or both.

```bash
# One cold stream, five warm streams, five warm runs and four simultaneous streams per model
.venv/bin/python benchmarks/live_http/bench_server.py --warm 5 --burst 4 \
  --live openai/gpt-4.1-mini anthropic/claude-haiku-4-5

# One cold turn with a local tool and a second model call per provider
.venv/bin/python benchmarks/live_http/bench_server.py --tool --warm 0 --burst 0 \
  --live openai/gpt-4.1-mini anthropic/claude-haiku-4-5

# One fresh process per model. Compare with the same command without --preload client
.venv/bin/python benchmarks/live_http/bench_server.py --preload client --warm 0 --burst 0 \
  --live openai/gpt-4.1-mini anthropic/claude-haiku-4-5
.venv/bin/python benchmarks/live_http/bench_server.py --preload decoder --warm 0 --burst 0 \
  --live openai/gpt-4.1-mini

# One direct live capture per model. Repeat with --count 2 for the shorter reply
.venv/bin/python benchmarks/live_http/bench_sdk.py --count 50 \
  --live openai/gpt-4.1-mini anthropic/claude-haiku-4-5

# Four integration tests. Pytest reads keys from the environment or the checkout's .env
.venv/bin/python -m pytest -m integration python/tests/server/test_http_live.py
```

The server driver emits one JSON line per process. A text pass asks for `TIMBAL OK`
with a 96-token cap. A tool pass asks the model to look up a test ticket and return
a code absent from the prompt. Each run checks the root OUTPUT, status, run ID and
answer. Live checks also require output usage, matching streamed text and, in tool
mode, exactly one successful lookup. HTTP 200 alone can carry an agent error.
A model that adds prose can fail the exact-answer check. The driver sets
Timbal's `max_retries` to zero. Provider SDK retries can still apply.

## Measurements on 3.0.0b1

macOS arm64, Python 3.12.8, Timbal tag `v3.0.0b1` at `47b3f92f`, Uvicorn 0.41.0,
HTTPX 0.28.1, OpenAI 2.24.0 (Responses API) and Anthropic 0.84.0 (Messages API).
All times below are client-observed milliseconds. The small live samples describe
this machine and network. They do not establish tail latency or sustained capacity.

### Warm requests

[Release measurements](results/v3.0.0b1.json) include five sequential requests per
endpoint per provider after the first stream. Columns show medians except for the
last column, which times the entire batch of four concurrent requests.

| Model | First SSE event | First nonempty text | Stream complete | Run complete | Four streams complete |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpt-4.1-mini | 2.85 | 338 | 540 | 497 | 571 |
| claude-haiku-4-5 | 2.88 | 400 | 417 | 418 | 562 |

Both tool turns passed. The cold OpenAI turn took 2,728 ms and the cold
Anthropic turn took 1,753 ms, one sample each. The release control with a
fixed in-process reply took 2.37 ms for a stream and 2.04 ms for a run
(40 warm samples each). It exercises HTTP, the agent and tracing with no text
deltas, so it only estimates the lower bound for a live request.

### First request and concurrent traffic

**P2** — Cold SDK and model catalog initialization delay unrelated requests on
the same worker. A health probe runs every 10 ms after the previous one completes
during the cold stream and burst. The health column is the median of each cold
stream's slowest probe. Each row summarizes three fresh processes. Readiness
starts at process launch. Request timings start after readiness. The last column
takes the median of the per-process sums.

| Provider and experiment | Ready | First event | First text | Slowest health check | Launch to text |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenAI, release | 470 | 516 | 1,029 | 511 | 1,584 |
| OpenAI, release + client preload | 804 | 107 | 721 | 208 | 1,557 |
| OpenAI, faster catalog | 506 | 338 | 846 | 332 | 1,326 |
| OpenAI, faster catalog + client preload | 781 | 20 | 556 | 219 | 1,339 |
| OpenAI, faster catalog + client and decoder preload | 1,017 | 57 | 317 | 48 | 1,336 |
| Anthropic, release | 472 | 335 | 843 | 329 | 1,315 |
| Anthropic, release + client preload | 636 | 124 | 581 | 118 | 1,217 |
| Anthropic, faster catalog | 451 | 201 | 660 | 194 | 1,109 |
| Anthropic, faster catalog + client preload | 613 | 43 | 477 | 34 | 1,104 |

The [catalog experiment](results/catalog.json) changes only the runtime YAML
loader. The first call consults the model context window even for a prompt with
no attachments. In ten local loads, PyYAML's SafeLoader took a median 92 ms and
CSafeLoader took 9.8 ms. Both produced identical entries for all 151 model IDs.
The code falls back to SafeLoader when LibYAML is unavailable. The larger local
control here measured 2.11 ms median / 2.75 ms p95 on streams and 2.01 ms median /
2.77 ms p95 on runs (250 each). A burst of 32 streams finished in 50.7 ms.

Preloading is confined to the benchmark agent. The client option prepares the
selected SDK, cached client and API resource without opening a network connection.
Profiling a local OpenAI stream also showed lazy Pydantic schema construction on
first decode. The decoder option feeds three synthetic events to an isolated SDK
client using MockTransport before readiness. Live traffic still uses the normal
async SDK and provider endpoint. Preloading moves work before readiness. It makes
the first request less disruptive on a long-lived worker but adds startup time.

### What would removing the SDKs save?

[Replay measurements](results/sdk.json) use the same live response bytes in
memory for both paths. Each path builds a request, reads a single buffered SSE
body over HTTPX MockTransport, checks for completion and extracts the same text.
One untimed pass warms each path, then 50 timed pairs alternate order. The
minimal reader only covers text. It omits typed events, tool calls, usage
accounting, retries and error mapping. The difference is an optimistic estimate
for this workload. These timings exclude network, Timbal and provider execution.

| Provider | Numbers printed | SDK median | HTTPX + SSE median | Difference |
| --- | ---: | ---: | ---: | ---: |
| OpenAI | 2 | 1.91 | 0.20 | 1.71 |
| OpenAI | 50 | 7.78 | 0.56 | 7.22 |
| Anthropic | 2 | 0.38 | 0.13 | 0.25 |
| Anthropic | 50 | 0.74 | 0.20 | 0.54 |

The [full server comparison](PROVIDERS.md) now measures both replacements.
For long-lived workers that need responsive health checks
from the first request, test an opt-in warmup for the configured provider. For
short-lived deployments, track launch-to-text and avoid unconditional preloads.
A replacement transport would need parity tests for streaming tools, usage,
structured outputs, retries, cancellation and provider errors before rollout.

## Framework size

**P3** — The release requires both provider SDKs even in a single-provider deployment.
The wheel built from the tag was 1.82 MiB. Timbal itself occupied 7.37 MiB unpacked.
The rest depends on the platform and selected extras.

| Runtime files (MiB) | Linux x86-64 | Linux tar.gz | macOS arm64 | macOS tar.gz |
| --- | ---: | ---: | ---: | ---: |
| `timbal` | 67.02 | 17.54 | 50.68 | 14.57 |
| `timbal[server]` | 68.80 | 17.99 | 52.81 | 15.16 |
| Server with only the OpenAI SDK | 67.21 | 17.75 | 51.22 | 14.92 |
| Server with only the Anthropic SDK | 64.74 | 17.41 | 48.75 | 14.58 |
| Server without either SDK | 62.26 | 16.80 | 46.37 | 14.02 |

The last three rows model dependency changes, keeping Timbal's code intact.
The release requires the corresponding SDK. Omitting both on Linux
saves 6.54 MiB unpacked, 1.19 MiB compressed and 1,704 of 3,448 files.
Making providers optional could help single-provider deployments. It would
leave memory use of the active SDK largely unchanged because imports are lazy.

Worker memory also matters. On macOS arm64, one fresh worker per case ran the
release wheel with bytecode writes disabled. RSS sampled with `ps` 200 ms after
readiness and 200 ms after the first validated stream was 96.9 → 98.2 MiB for
TestModel, 96.3 → 141.9 MiB for OpenAI and 96.0 → 113.0 MiB for Anthropic.
These single samples include all first-request work and shared pages. They
cannot establish the memory savings of replacing an SDK.

The biggest Linux package was `zstandard` at 22.76 MiB (5.29 MiB compressed).
The [trace compression follow-up](TRACE_COMPRESSION.md) verifies gzip fallback
and moves Zstandard into an extra. The MCP dependency tree also
brings in `cryptography`, which is used by telephony and Snowflake. The
`without_mcp` rows in the raw data only describe dependency reachability.

[Linux results](results/size-linux.json) and [macOS results](results/size-macos.json)
sum files in the installed distributions' RECORDs, excluding bytecode, the Python
runtime and the OS. Compression uses sorted tar entries and gzip level 6.
The script follows dependency markers and extras so packages needed elsewhere
stay in the total. Independent offline uv resolutions agreed for all 24 cases.
For a repeat run, use Python 3.12 with `packaging` and a clean release wheel.
Run the export from the matching locked checkout.

```bash
target=$(mktemp -d)
uv export --frozen --extra server --no-dev --no-emit-project --no-hashes > "$target/constraints.txt"
uv pip install --target "$target/linux" --python-platform x86_64-manylinux_2_28 \
  --only-binary=:all: -c "$target/constraints.txt" 'dist/timbal-3.0.0b1-py3-none-any.whl[server]'
.venv/bin/python benchmarks/live_http/bench_size.py "$target/linux" --linux
uv pip install --target "$target/native" -c "$target/constraints.txt" 'dist/timbal-3.0.0b1-py3-none-any.whl[server]'
.venv/bin/python benchmarks/live_http/bench_size.py "$target/native"
```
