# Hosted tools, reasoning, prompt caching and long streams

The SDK-free server passed **30 of 30** additional live checks. Both the
direct provider APIs and the Timbal platform proxies served real traffic.
These checks complement the [50 original live cases](INTEGRATION.md).
[Per-case measurements](results/extended-integration.json) contain numeric
observations and test outcomes only. The [test suite](../../python/tests/server/test_provider_http_live.py)
keeps the higher-cost cases behind a separate opt-in.

The SDK control also passed **30 of 30**. The two installations used the
same beta source and model catalog loader on macOS arm64 with Python 3.12.8.
The control used the original provider integration with openai 2.24.0 and
anthropic 0.84.0. The HTTPX wheel had neither SDK in its import path.
All counts below describe the HTTPX build unless the SDK column is shown.

## What the tests established

| Feature | Anthropic Messages | OpenAI Responses | OpenAI Chat Completions |
| --- | --- | --- | --- |
| Native web search | 1 search, 2 citations per route | 1 search, 1 citation per route | Outside this check |
| Hosted tool discovery | 1 discovery and 1 local call per route | 1 discovery and 1 local call per route | Outside this check |
| Reasoning replay | 1 signed block per route | 1 encrypted item per route | Outside this check |
| Read from prompt cache | Direct and platform | Direct and platform | Direct and platform |
| Long answer and reconnect | Direct and platform | Direct and platform | Direct and platform |

The HTTP client connected to Uvicorn over loopback. The fixture started
Timbal's FastAPI app with a fresh job store and disabled unrelated startup
hooks. It verified the outgoing provider, destination URL, run and call
headers, model and streaming flag. Platform cases cleared direct keys.
The tests observed decoded provider events at the collector boundary and
compared them with the client-visible events and final usage. No faults
were injected in these checks.

**Web search.** Native `WebSearch()` had to emit a server tool event,
record search usage and return provider citation events. The answer had
to cite docs.python.org and identify Python 3.11 for asyncio.TaskGroup.
A web search completed in one model request on each route.

**Hosted discovery.** Each model discovered a deferred warehouse tool.
The test checked the hosted search result and its replay in the second
model request, exactly one local execution with the correct argument,
and a final answer containing the value returned by the tool.

**Reasoning.** A synthetic product lookup forced a second request.
The test compared the signature or encrypted payload from the first
stream with the replayed value in memory. It checked the tool argument,
the final calculation and the thinking event. Claude Haiku 4.5 used an
explicit 1,024-token thinking budget. GPT-5.4 mini with medium effort and
`store=false` reported 61 reasoning tokens direct and 84 through Timbal,
summed over the two requests. No reasoning content is included here.

## Prompt cache

Each test generated a unique synthetic catalog, changed the dynamic suffix
and user request, and used a fresh run ID. All six routes started at zero
cached tokens and read the prefix on the second request. The test matched
Timbal's usage to the provider's raw read and write counts for Anthropic
and reconciled cached plus uncached input with total input for OpenAI.

| Model and endpoint | Direct tokens read | Platform tokens read |
| --- | ---: | ---: |
| Claude Haiku 4.5 Messages | 7,228 | 7,231 |
| GPT-5.4 mini Responses | 5,504 | 5,504 |
| GPT-5.4 mini Chat Completions | 5,504 | 5,504 |

**P3 — Cache availability varied by model.** During exploratory GPT-4.1
mini Responses runs, HTTPX saw zero cache reads in four requests on each
route. The SDK saw a 5,504-token read on its fourth direct request and
zero reads through the proxy. The zeroes came from provider usage.
These samples cannot isolate a transport effect. The suite uses GPT-5.4
mini for the OpenAI cache test and fails if the provider reports no
substantial read within four requests. A miss can still occur.

**P3 — Model selection affected reasoning tests.** GPT-5-mini returned
HTTP 404 with both transports on both routes in this environment.
GPT-5.4 mini worked for reasoning and hosted discovery. In an early
Haiku run the model gave the correct result with extra explanation.
The test checks the final numeric result independently of that prose.
The exploratory attempts are outside the 30-case count.

## Streaming and recovery

The long-stream prompt requested the numbers 1 through 700. For each
route, the provider text deltas, HTTP text deltas and final answer agreed,
and all 700 numbers arrived in order. Durations start at the HTTP request
on a running server. They include network and generation time. These are
single observations with some runs overlapping, so the timings cannot
establish proxy overhead or a transport speedup.

| Model | Route | First text SDK / HTTPX (ms) | Complete SDK / HTTPX (s) | HTTPX text events | HTTPX output tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| Haiku 4.5 Messages | Direct | 481 / 490 | 9.21 / 9.23 | 350 | 1,403 |
| Haiku 4.5 Messages | Platform | 648 / 627 | 9.41 / 9.32 | 350 | 1,403 |
| GPT-4.1 mini Responses | Direct | 828 / 350 | 24.38 / 24.86 | 1,399 | 1,400 |
| GPT-4.1 mini Responses | Platform | 396 / 584 | 28.40 / 22.84 | 1,399 | 1,400 |
| GPT-4.1 mini Chat Completions | Direct | 1,129 / 1,963 | 19.54 / 20.78 | 1,399 | 1,399 |
| GPT-4.1 mini Chat Completions | Platform | 1,187 / 1,559 | 20.50 / 21.89 | 1,399 | 1,399 |

The recovery test closed the client after SSE event 12, verified a healthy
server, then paged through `GET /runs/{run_id}/events?after=…`. It forced
a 256-token generation limit. Each route made one upstream request and
returned a continuous sequence and the expected stop reason. The HTTPX
client recovered 58 more events on Messages, 249 on Responses and 248 on
Chat Completions on both routes. Recovery used a single server process.
This does not test multi-worker routing or process restarts.

## Repeat the checks

These requests incur model and hosted tool charges. Follow the
[isolated wheel and credentials setup](INTEGRATION.md#repeat-the-checks)
through the SDK import check. Run from the repository root with the
desired direct keys and a configured Timbal profile. Leave
`TIMBAL_TEST_PLATFORM` unset for direct calls only.

```bash
export TIMBAL_TEST_EXTENDED=1 TIMBAL_TEST_PLATFORM=1
tests=python/tests/server/test_provider_http_live.py
TIMBAL_OPENAI_API=responses "$py" -m pytest -m integration "$tests" -k TestExtended --show-capture=no
TIMBAL_OPENAI_API=chat_completions "$py" -m pytest -m integration "$tests" --show-capture=no \
  -k 'TestExtended and openai and (long_stream or prompt_cache or resume_at_token_limit)'
```

Use `-o junit_family=legacy --junitxml=PATH` with a different temporary
file for each run to capture the numeric test properties. Keep raw logs
and XML private. To compare the SDKs, run the same tests with the
[SDK control wheel](PROVIDERS.md#reproduce) in a second environment.
