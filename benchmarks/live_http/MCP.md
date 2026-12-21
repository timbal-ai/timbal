# Required MCP dependencies and HTTP startup

**P3 — Keep MCP required.** The locked 1.26.0 client and the tested 1.30.0
client resolve the same package names on CPython 3.12. Upgrading MCP alone
saves 17.4 KiB. No tested upgrade reduced the Linux size of its largest
dependency. The published dependency range and development lock are unchanged.

**P2 — Avoid blocking the event loop during connection setup.** The
[transport change](../../python/timbal/core/mcp_transport.py) moves HTTPX's
default certificate loading to a worker. Openers on one event loop with
the same CA file and directory settings can join the same pending load.
A later connection loads its trust roots afresh. Each opener still gets
its own HTTPX client, authentication, cookies, connection pool and MCP
session. Cancellation releases an opener before the handshake without
cancelling another caller's load. Handshake and DELETE handling after
the transport starts stay in place.

## What occupies disk

Installed MiB from wheel records excluding bytecode. The last two columns
attribute files to packages reachable only through Timbal's direct MCP
requirement. This counts MCP itself. The archive compresses those files
together with gzip level 6. Every tested runtime includes the full SDK.

| Target | Packages | Total MiB | Attributed to MCP, MiB | MCP files compressed, MiB |
| --- | ---: | ---: | ---: | ---: |
| Linux x86_64 base | 33 | 36.60 | 15.69 | 4.93 |
| Linux x86_64 server | 38 | 38.39 | 14.81 | 4.73 |
| macOS arm64 base | 33 | 41.38 | 23.38 | 7.48 |
| macOS arm64 server | 38 | 43.53 | 22.51 | 7.28 |

The 14.81 MiB on Linux server breaks down as follows.

| Packages | MiB |
| --- | ---: |
| MCP itself | 0.82 |
| PyJWT with its crypto extra, cryptography, CFFI and pycparser | 13.66 |
| pydantic-settings, python-multipart and sse-starlette | 0.33 |

Uvicorn, Starlette and Click add 0.87 MiB to base attribution. They are
already part of the server install. HTTPX, httpx-sse, Pydantic and
jsonschema also have independent paths into Timbal. The metadata
attribution overstates possible savings because [Snowflake](../../python/timbal/tools/snowflake.py)
uses PyJWT and cryptography for key-pair authentication and
[telephony](../../python/timbal/server/telephony.py) uses cryptography
to verify signatures. Neither jwt nor cryptography appeared in the fresh
client's modules during the ordinary HTTP or stdio tool probes.

| cryptography wheel | macOS arm64 MiB | manylinux 2.28 x86_64 MiB |
| --- | ---: | ---: |
| 46.0.5 locked | 20.49 | 12.67 |
| 46.0.7 | 20.51 | 12.68 |
| 47.0.0 | 22.62 | 13.56 |
| 48.0.1 | 23.00 | 13.73 |
| 49.0.0 | 11.40 | 13.74 |
| 50.0.2 | 10.50 | 14.31 |
| 51.0.1 | 10.70 | 14.74 |

The Mac wheels switch from universal2 to arm64 in this sample at 49.
These are package size comparisons only. Evaluate release compatibility
and security updates separately. The transport change adds 486 bytes to
the Timbal wheel and 1,247 bytes installed. See the [package inventory](results/mcp-dependencies.json)
for exact bytes, requirements, architecture tags and versions.

## Startup and first use

All timings below are medians on macOS arm64, CPython 3.12.8 with
precompiled, isolated Timbal 3.0.0b1 server wheels. Linux was measured for
size only. The driver rotates target order and discards a warm-up round.
The baseline is `e81946eb`, and the shared load is `1217e06c`. Both use
MCP 1.26.0. The upgrade changes only the baseline SDK to 1.30.0.
The [deferred import experiment](mcp-defer.patch) applies to the baseline
and keeps MCP installed. It was excluded from the runtime change.

The direct client timer starts immediately before importing Agent. Setup
includes declaring an MCP server and creating the agent. Resolve includes
handshake and tool discovery. The total ends at the first successful tool
response. Each client also checked ten sequential and eight concurrent
calls, session reuse and close. The HTTP fixture is a separate FastMCP
process. Each stdio client starts its own subprocess.

| Variant | HTTP setup ms | Setup peak MiB | HTTP resolve ms | Through first HTTP result ms | Warm call ms | Through first stdio result ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 313.1 | 68.8 | 39.3 | 355.7 | 2.95 | 603.9 |
| SDK 1.30.0 | 295.6 | 68.9 | 39.5 | 342.8 | 2.71 | 601.1 |
| Deferred import | 157.1 | 53.8 | 191.0 | 349.4 | 2.44 | 599.2 |
| Shared load | 319.9 | 68.9 | 38.8 | 368.0 | 2.76 | 578.3 |

Eight HTTP and four stdio runs per variant. Importing Agent alone did
not load MCP. Declaring MCPServer pulled in FastMCP, JSON Schema and
Uvicorn. Deferring the import moved that cost onto tool discovery. Client
peak RSS after first HTTP use was roughly 73 MiB across all variants.

The real Timbal CLI served `/stream` and `/run` with TestModel requesting
one actual loopback MCP tool per request. The driver verifies the tool
output, usage and final answer and probes `/healthcheck` during the
first stream. First stream measures completion and includes tool
discovery. These timings exclude remote LLM and public network latency.

| Eight workers per variant | Ready ms | Ready RSS MiB | First stream ms | Warm stream ms | Worst health check ms | After stream RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 552.3 | 83.5 | 56.1 | 6.19 | 30.4 | 88.5 |
| SDK 1.30.0 | 535.7 | 83.5 | 54.2 | 6.78 | 27.8 | 88.4 |
| Deferred import | 419.8 | 71.9 | 174.7 | 6.60 | 40.8 | 88.4 |
| Shared load | 530.9 | 83.4 | 58.5 | 6.18 | 7.1 | 88.4 |

Each health figure is the median of the single slowest probe per worker.
Small startup differences varied across runs. The four-way comparison
overlapped some regression tests. A second paired run with 16 fresh
workers per variant ran after the tests finished.

| Paired run | Ready ms | Ready RSS MiB | First stream ms | Warm stream ms | Worst health check ms | After stream RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 540.4 | 83.5 | 59.0 | 7.85 | 32.0 | 88.5 |
| Shared load | 543.3 | 83.4 | 58.0 | 7.32 | 4.9 | 88.4 |

One baseline run had a 472 ms health probe and a 601 ms first stream.
It is included. The health improvement was consistent across the paired
runs. These samples do not establish a single-request startup improvement.

## Simultaneous HTTP sessions

Each fresh client process opened independent connections to one
loopback server. Each connection resolved a tool, called it twice
across two waves, reused its own session and closed. The second wave
starts after the entire first wave finishes. Peak RSS covers the client
process. Loop lag is the largest overshoot of a 2 ms sleep during the
cold wave. Each cell is the median of six processes.

| Sessions | Variant | First result ms | Last result ms | Worst loop lag ms | Peak MiB | Reuse wave ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Baseline | 266.9 | 328.4 | 235.5 | 83.7 | 21.8 |
| 16 | Shared load | 59.8 | 112.6 | 13.1 | 71.8 | 21.8 |
| 64 | Baseline | 944.2 | 1245.1 | 896.9 | 127.4 | 94.3 |
| 64 | Shared load | 78.8 | 371.2 | 18.7 | 78.1 | 83.8 |
| 128 | Baseline | 1892.3 | 2548.8 | 1774.2 | 186.0 | 192.9 |
| 128 | Shared load | 133.1 | 762.5 | 39.3 | 86.5 | 223.6 |

**P2 — Warm throughput at 128 sessions prompted a [follow-up](MCP_WARM.md).** The first reuse
wave was 30.7 ms slower. A second six-process comparison ran 12 consecutive
reuse waves on the same 128 sessions, checking the response and session
identity on every call. The median sum of all 12 warm waves increased
from 2,361 to 2,446 ms (+3.6%). Including the cold wave, the median sum
fell from 4,958 to 3,212 ms. The trust-store loader runs only on session
creation. We have no established cause for the warm difference. This
test checks MCP session reuse and owner cleanup. It does not count TCP
sockets or measure long-term leaks.

A separate experiment used one worker job per opener. At 16 sessions
the last result regressed from 318 ms to 1,100 ms. Serializing the loads
reduced contention but still parsed the bundle 16 times. Sharing a single
pending load avoided that repeated work. These experiments used HTTP
loopback and the normal HTTPX trust setup. HTTPS correctness was checked
on the real platform.

## Verification

- 853 local tests passed with 1.26.0 across MCP, SAP, Snowflake and
  telephony. The HTTP tests include an interrupted CA load, a second
  opener surviving cancellation, fresh trust settings, reconnects,
  authentication, request retries and teardown.
- 275 focused HTTP, project, schema and telephony tests passed with
  MCP 1.30.0 over the same dependency versions.
- All four [read-only platform tests](../../python/tests/core/test_mcp.py)
  passed on each SDK with the packaged change. They check tool discovery
  and schema wrapping, `whoami`, two simultaneous HTTPS clients with one
  closed before the other's call, and a TestModel agent calling `whoami`
  at `https://api.timbal.ai/mcp`. No provider call or model timing was
  involved. The results contain no platform payloads.

## Reproduction

Build wheels for the two commits with the same version. Use the
[isolated target instructions](TRACE_COMPRESSION.md) with the server extra.
Name the directories `baseline` and `shared`. For `upgrade`, install the
baseline with the MCP line removed from the constraints file and supply
`mcp==1.30.0` alongside the wheel. For `deferred`, apply
`benchmarks/live_http/mcp-defer.patch` to an isolated copy of the
baseline and build that wheel. Keep the four directories precompiled.
The first target provides the persistent loopback HTTP fixture.

```bash
py=.venv/bin/python
bench=benchmarks/live_http/bench_mcp.py
"$py" "$bench" baseline upgrade deferred shared --rounds 8 --stdio-rounds 4 --server-rounds 8
"$py" "$bench" baseline shared --rounds 0 --stdio-rounds 0 --server-rounds 16
for n in 16 64 128; do
  "$py" "$bench" baseline shared --rounds 0 --stdio-rounds 0 --server-rounds 0 --burst-rounds 6 --connections "$n"
done
"$py" "$bench" baseline shared --rounds 0 --stdio-rounds 0 --server-rounds 0 --burst-rounds 6 --connections 128 --reuse-waves 12
"$py" benchmarks/live_http/bench_size.py shared
"$py" -m pytest -q python/tests/core/*mcp*.py python/tests/tools/*sap*.py python/tests/tools/*snowflake*.py python/tests/server/*telephony*.py
```

The local telephony suite uses PyAV and NumPy from the voice extra.
For the live tests set `TIMBAL_API_KEY` for the official endpoint and run
`python -m pytest -m integration python/tests/core/test_mcp.py::TestTimbalPlatformMCP`.

The [raw results](results/mcp.json) include process samples,
imported modules, warm calls and the alternative approaches. Individual
samples are retained, including the slowest baseline run.
