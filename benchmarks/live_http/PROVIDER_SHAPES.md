# Provider stream compatibility and tool dispatch

The SDK-free worker passed **38 live HTTP checks** on the hardened build.
The most useful failures came from replaying synthetic edge cases through
a real agent. A successful response alone would have missed a tool running
with the wrong arguments.

## Findings

- **P1 — Fixed interleaved calls in Chat Completions.** The collector
  read only the first entry in each tool array and tracked one current
  call. A chunk containing two lookups followed by out-of-order argument
  fragments produced invalid JSON. It also dropped text arriving alongside
  tool calls. This behavior was present in the beta with the SDK.
  The collector now routes by index, handles repeated IDs and delayed names,
  preserves call order for replay, and rejects ambiguous anonymous updates
  when several indices are active.
- **P1 — Fixed tool dispatch after truncation.** With only a tool header
  and a token-limit stop, Chat Completions, Responses and Messages all
  invoked a local test tool using its default parameter. The collectors
  now fail the incomplete batch before dispatch. Complete arguments at the
  limit still work. An explicitly incomplete Responses item also fails,
  and a final argument payload can supply input if there were no deltas.
  At a token limit a tool with no parameters should send an explicit
  `{}`. An empty argument stream at that boundary is ambiguous.
- **P2 — Fixed sparse Chat endings.** A finish reason without a delta and
  usage without a repeated model name could turn a complete answer into an
  exception. The agent uses its resolved billing model and retains the
  stop reason and token counts.

## Offline evidence

The [shape tests](../../python/tests/core/llm/test_provider_shapes.py)
feed identical HTTP bytes to the new clients and the installed development
SDKs (OpenAI 2.24.0 and Anthropic 0.84.0). Both paths use the same Timbal
collectors. Tests assert expected behavior independently, since both paths
can share a bug. For Chat this includes reconstructing arguments from
public deltas, recording exactly which tools ran, and matching each
result to its call ID in the next request.

With 1,000 seeds per API and decoder, **6,000 agent runs** passed. Chat
varied JSON fragment boundaries, repeated IDs, delayed names, groups of
two to four calls and the order in which their arguments arrived. Responses
and Messages varied byte boundaries and text, with checks for cached
input, output tokens and stop reasons. The first seed delivered one byte
at a time, including through UTF-8 characters and CRLF delimiters. These
are variations of three workflows. They do not represent 6,000 different
provider schemas or simultaneous requests. Separate negative cases covered
unidentified fragments, malformed arguments and token limits.

The wider local selection passed **1,171 tests** covering collectors,
LLM routing, retries, fallback, loop controls, interruption, jobs and HTTP
capacity. A clean server wheel without either SDK passed **59** transport
and shape tests with SDK controls deselected. These counts overlap.

## Live checks

Python 3.12.8 on macOS arm64 ran the installed server wheel without
either SDK. The [live suite](../../python/tests/server/test_provider_http_live.py)
sent requests through Uvicorn. Each of the six routes passed nested
structured output, a single local tool, two local calls in one turn,
retry after injected transient errors, an interrupted upstream stream
and cancellation. The last three use controlled faults or pauses.

| Model and API | Direct | Platform |
| --- | ---: | ---: |
| GPT-4.1 mini, Chat Completions | 6/6 | 6/6 |
| GPT-4.1 mini, Responses | 6/6 | 6/6 |
| Claude Haiku 4.5, Messages | 6/6 | 6/6 |

Two additional platform checks passed on Timbal auto routing and Gemini
2.5 Flash Lite. The parallel probe requires exactly two tool executions
and two model requests. The live model chooses the wire layout. Only the
offline tests force multiple updates per chunk.

**P2 — Environment credentials affected the initial proxy run.** An
inherited `TIMBAL_API_KEY` took precedence over the configured profile
and returned HTTP 401. The final run used the same isolated profile setup
as the previous benchmarks. The environment and profile on disk were
left unchanged.

The [earlier integration](INTEGRATION.md) and [extended checks](EXTENDED.md)
cover additional features such as images, web search, hosted tool discovery,
thinking replay and long streams. Their pass counts belong to earlier builds.

## HTTP recovery

One local Uvicorn worker handled **6,144 requests** in 48 alternating
bursts of 128 cancellations and 128 completions. All 3,072 cancellations
returned HTTP 204 and interrupted the upstream stream. Peak upstream
concurrency reached 128. No load or I/O errors were recorded. The local
fixtures served Messages and Responses, with 64 text chunks per completion.

| Active load metric | p95 |
| --- | ---: |
| First text on completions following a cancellation burst | 312.0 ms |
| Cancellation acknowledgement | 52.6 ms |
| Independent health check | 31.4 ms |

**P2 — Memory stayed above the warm baseline.** RSS rose from 78.86 MiB
after warmup to a sampled peak of 108.44 MiB. At bursts 16, 32 and 48 it
was 107.78, 107.12 and 106.52 MiB. After the 16-second idle window it was
105.27 MiB, with zero jobs, replay events, provider clients, upstream
sockets or CLOSE_WAIT sockets. Both post-idle probes succeeded and left
two reusable sockets. This minute-long run used a 10-second job retention
window. It cannot rule out slow growth over hours or establish behavior
under production retention and traffic.

The [recorded results](results/provider-shapes.json) include live test
names, timing distributions and post-burst samples. Sample time is in
seconds from readiness and RSS is in MiB.

## Reproduce

Run the offline suite in the development environment. The default uses
three seeds per API and decoder.

```bash
TIMBAL_SHAPE_CASES=1000 .venv/bin/python -m pytest -q python/tests/core/llm/test_provider_shapes.py
```

For the live run, follow the [isolated wheel setup](INTEGRATION.md#repeat-the-checks).
These commands incur provider and platform charges. Use direct keys and
the intended platform profile. An environment key takes precedence.

```bash
export TIMBAL_TEST_PLATFORM=1 TIMBAL_TEST_EXTENDED=1
tests=python/tests/server/test_provider_http_live.py
cases='(parallel_tool_calls or streamed_tool_call or nested_structured_output or retry_then_live or interrupted_stream_never_replayed or cancel_releases_live_stream)'
TIMBAL_OPENAI_API=responses "$py" -m pytest -m integration "$tests" -k "$cases" --show-capture=no
TIMBAL_OPENAI_API=chat_completions "$py" -m pytest -m integration "$tests" \
  -k "test_platform_chat_routing or (openai and $cases)" --show-capture=no
```

For the recovery run, use [the local driver setup](STREAM_PRESSURE.md#reproduce)
and a precompiled wheel. This uses synthetic upstream streams on loopback.

```bash
persistent_test --recovery --chunks 64 --waves 48 --output "$work/recovery.json"
```
