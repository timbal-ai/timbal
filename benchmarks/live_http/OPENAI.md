# OpenAI SDK versus direct HTTPX

**P2 — First-request latency and worker memory.** The HTTPX worker delivered the
first text sooner in all six live pairs. It used 38.3 MiB less resident memory
after the first stream. Most of the improvement happened on the first request,
after the server was already ready.

**P3 — Warm calls.** The live measurements went in both directions. Replaying a
fixed upstream response isolates a roughly 1.8 ms saving per short warm request.
There is no clear warm end-to-end speedup in this sample.

[Individual measurements](results/openai-comparison.json) include every timing.
Warm arrays are in request order. All requests in a row had the same token usage.

## Live OpenAI Responses

Single-worker Timbal 3.0.0b1 on macOS arm64, Python 3.12.8, Uvicorn 0.41.0,
HTTPX 0.28.1 and GPT-4.1 Mini. Both builds use the same faster YAML loader to
isolate the transport change. The reference uses OpenAI 2.24.0. The prototype
has no OpenAI SDK installed. The two installations share all other locked
package versions, except that only the SDK build requires tqdm.

Six pairs of fresh processes alternated which build ran first. Each worker
received one cold `/stream`, two warm `/stream` and two warm `/run` requests.
All 60 calls returned `TIMBAL OK` with 20 input tokens and 4 output tokens.
The driver checked status, run IDs, usage, final text and streamed text.
Both clients reused their connection pools within each worker.

| Median per build | SDK | HTTPX |
| --- | ---: | ---: |
| Process launch to health check | 507 ms | 468 ms |
| Cold request to first SSE event | 382 ms | 52 ms |
| Cold request to first nonempty text | 905 ms | 309 ms |
| Cold stream complete | 1,006 ms | 534 ms |
| Ready time plus cold time to first text | 1,386 ms | 800 ms |
| Slowest health check during cold request | 375 ms | 42 ms |
| Warm request to first text | 280 ms | 254 ms |
| Warm stream complete | 498 ms | 552 ms |
| Warm run complete | 571 ms | 502 ms |
| Worker RSS at readiness | 71.4 MiB | 71.5 MiB |
| Worker RSS after first stream | 117.8 MiB | 79.5 MiB |
| Worker RSS after warm requests | 118.1 MiB | 79.6 MiB |
| Installed runtime files before bytecode | 52.81 MiB | 48.76 MiB |

Readiness varied, with the first process of each build exceeding 1.3 seconds.
Neither build loaded a provider SDK before readiness. Cold first-text times
ranged from 786 to 1,676 ms with the SDK and 273 to 355 ms with HTTPX.
The median paired reduction was 595 ms. Each build has 12 warm observations
per endpoint. Warm runs occasionally exceeded two seconds on both builds.

The driver sampled RSS with `ps` after 200 ms at each checkpoint. The combined
launch and text row is the median of each worker's sum, excluding the deliberate
memory sampling pause. RSS includes shared pages and other first-request costs.
The comparison uses precompiled bytecode in both targets. The earlier footprint
experiment used different bytecode conditions, so compare RSS within this table.

## Additional live checks

One pair per case. Both sides passed. These single observations demonstrate
functionality and cannot establish a latency ranking.

| Case | SDK | HTTPX |
| --- | ---: | ---: |
| Four simultaneous warm streams, batch complete | 713 ms | 583 ms |
| Cold lookup tool, then final answer | 2,029 ms | 2,824 ms |
| Cold Chat Completions stream complete | 2,535 ms | 806 ms |

Both tool runs called the local lookup exactly once and returned its code.
Both reported 107 input and 17 output tokens. Chat Completions also passed a
warm stream and a warm run. The separate live pytest suite passed all four
OpenAI and Anthropic cases.

## Same bytes through both HTTP servers

One additional live capture produced a 6,301-byte response. Four alternating
pairs replayed this body at HTTPX's outbound transport boundary in a single
buffer. Each process used a dummy key. The incoming TCP request, agent,
provider request construction, SSE parsing, collectors, tracing and server
response were real. The replay removes upstream network and generation time.
Each build handled four cold requests and 120 warm requests per endpoint.

| Median | SDK | HTTPX |
| --- | ---: | ---: |
| Process launch to health check | 422 ms | 412 ms |
| Cold stream complete | 553.3 ms | 55.6 ms |
| Warm stream complete | 4.22 ms | 2.38 ms |
| Warm run complete | 3.66 ms | 1.88 ms |

## Scope of the prototype

The runtime uses pooled HTTPX and httpx-sse for both OpenAI request shapes.
Timbal retains its request builders, event collectors and retry loop. The
SDK remains a development dependency for reference tests. The new path uses
Timbal's retry settings without the SDK's additional retries, and exposes
different exception types. The earlier SDK preload experiments in the
[original report](README.md) describe the reference implementation.

The sample supports further testing of the HTTPX path, especially for workers
that start frequently. Before rollout, verify platform proxy authentication,
other compatible providers, structured outputs, multimodal requests, hosted
tools, long streams and cancellation in deployment. The live comparison used
direct OpenAI credentials and short prompts. Offline tests also covered
rate limits, sparse chat chunks, timeout handling and interrupted streams.

## Repeating the comparison

This was the intermediate prototype with the Anthropic SDK still installed.
The worktree has since removed both SDKs. Use the [current reproduction
steps](PROVIDERS.md#reproduce) to run the same OpenAI workload against the
new build. For the additional Chat Completions check, run the following
billable command in that shell.

```bash
compare_provider_builds --live "$gpt" --api chat_completions --warm 1
```
