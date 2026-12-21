# Provider integration checks without the SDKs

The [HTTP tests](../../python/tests/server/test_provider_http_live.py) passed
**50 of 50 cases** on the corrected build. See the [per-case results](results/provider-integration.json).
The checks used the installed Timbal 3.0.0b1 experiment wheel on macOS arm64
with Python 3.12.8. The 40-package server installation contained neither
provider SDK. The test runner was installed separately, and both
`find_spec("openai")` and `find_spec("anthropic")` returned `None`.
Development tests still exercise SDK fixtures.

See [30 more live cases](EXTENDED.md) for hosted tools, reasoning, prompt
caching, long streams and HTTP reconnection. These run separately.

## Findings

**P1 — Fixed successful proxy responses failing to stream.** Both the OpenAI
Responses and Anthropic Messages proxies returned HTTP 200 and valid SSE data
without a Content-Type header. The original SDKs accepted the responses.
The first HTTPX implementation rejected them, then classified the SSE header
error as a transient connection failure. This could have repeated a paid
generation. The transport now supplies the missing type only when Timbal
selected a platform proxy. An explicit wrong type or a missing type from a
direct provider fails without automatic retries. Subsequent requests to
both proxies returned the expected answer and usage.

**P2 — Restored retry decisions and prevented replays.** The previous SDKs
handled 408, 409 and 5xx statuses such as 529. The original Timbal loop
covered fewer statuses. The shared policy now also honors `x-should-retry`,
`retry-after-ms`, numeric Retry-After and HTTP dates. Timbal's retry budget
and maximum delay still apply. Once the first provider event has been
forwarded, the loop propagates a later failure. Cancellation releases the
upstream connection. The [offline tests](../../python/tests/core/llm/test_http_transport.py)
cover these cases without spending credits.

**P3 — Numeric OCR is unreliable on the small table fixture.** On the same
[PNG](../../python/tests/fixtures/test.png) and prompt, Claude Haiku 4.5 read
the score as 87.42 with the SDK and 87.27 with HTTPX. This happened both
directly and via the proxy. The [source CSV](../../python/tests/fixtures/test.csv)
says 87.2. A one-decimal prompt produced 87.3 and a separate age check also
returned wrong digits with HTTPX. GPT-4.1 mini read the score correctly.
These exploratory failures remain outside the final pass count. The repeatable
test verifies byte-for-byte PNG transmission and requires both the full name
and status from the last row, neither supplied in the prompt. It does not
establish numeric OCR accuracy.

## Live coverage

| Route | Direct | Platform |
| --- | ---: | ---: |
| Anthropic Messages, Claude Haiku 4.5 | 8/8 | 8/8 |
| OpenAI Responses, GPT-4.1 mini | 8/8 | 8/8 |
| OpenAI Chat Completions, GPT-4.1 mini | 8/8 | 8/8 |
| Gemini 2.5 Flash Lite via Chat Completions | — | 1/1 |
| Timbal auto routing with usage attributed to the served model | — | 1/1 |

The client used a real TCP connection to Uvicorn on loopback. Each test
set the agent on the Timbal FastAPI app with a fresh job store. Voice and
chat startup hooks were disabled. Direct and platform tests verified the
outbound destination, model, run and call headers. Platform cases removed
direct provider keys before routing. Tracing was disabled. The two routing
smoke tests verified a streamed answer and input/output usage.

| Check on each of the six main routes | Evidence |
| --- | --- |
| Nested typed output | Live `/run`, schema sent upstream, exact ordered records and boolean validated with Pydantic |
| Image and text | Live `/run`, decoded upstream bytes match the local PNG, two exact fields in the typed answer |
| Tool round trip | Two live model requests, integer argument, one local execution, exact streamed answer and one billed tool request |
| Retry and recovery | Inject HTTP 429 followed by 529 for Messages or 503 for OpenAI, check two Retry-After floors and identical payloads, then send the live request |
| Provider failover | Inject 429 on the first provider and verify immediate routing to a real secondary provider with its own usage |
| Invalid request | Real upstream 400 for an out-of-range temperature, one attempt, parameter detail preserved |
| Interrupted stream | Cut a real upstream stream at the first data event, check closure and terminal failure after one attempt |
| Cancellation | Pause a real upstream stream at the first data event, call `/cancel`, check HTTP 204, upstream closure and server health |

The retry tests create transient responses inside the test process. No
rate limits or outages were induced at the providers. The stream controls
operate on real incoming response bytes. Tests verify local cancellation
and connection release. They cannot establish whether a provider stops
generation or billing immediately. The suite does not cover every compatible
model, deployment configuration or hosted tool. Callers relying on SDK-specific
exception types or extra SDK retries should check their handling.

## Repeat the checks

These commands make billable requests. Supply direct keys through
`OPENAI_API_KEY` and `ANTHROPIC_API_KEY`. For platform routes configure a
Timbal profile with host, organization and credentials, or set
`TIMBAL_API_HOST`, `TIMBAL_ORG_ID` and `TIMBAL_API_KEY`. Environment values
take precedence over profile values. The test suite also loads the checkout's
dotenv file unless `PYTHON_DOTENV_DISABLED=1` is set. Without
`TIMBAL_TEST_PLATFORM=1`, platform cases skip.

From the worktree root on Python 3.12, use a temporary virtual environment
to isolate the installed wheel. The temporary wheel uses the beta version
for comparison with the tag. Build in a scratch directory to keep the
checkout's generated version file intact.

```bash
work=$(mktemp -d)
uv venv --python 3.12 "$work/venv"
py="$work/venv/bin/python"
uv export --frozen --extra server --no-emit-project --no-hashes > "$work/constraints.txt"
mkdir -p "$work/src/python"
cp pyproject.toml README.md LICENSE "$work/src/"
cp -R python/timbal "$work/src/python/"
SETUPTOOLS_SCM_PRETEND_VERSION=3.0.0b1 uv build --wheel --out-dir "$work/dist" "$work/src"
wheel=$(find "$work/dist" -name 'timbal-*.whl' -print -quit)
uv pip install --python "$py" -c "$work/constraints.txt" "$wheel[server]" pytest pytest-asyncio
"$py" -c 'from importlib.util import find_spec; assert not find_spec("openai") and not find_spec("anthropic")'
export TIMBAL_TEST_PLATFORM=1
tests=python/tests/server/test_provider_http_live.py
TIMBAL_OPENAI_API=responses "$py" -m pytest -m integration "$tests"
TIMBAL_OPENAI_API=chat_completions "$py" -m pytest -m integration "$tests" -k openai
```

Check the totals and any skips. The OpenAI API mode is read at import time,
so the Chat Completions cases run in a separate process.
