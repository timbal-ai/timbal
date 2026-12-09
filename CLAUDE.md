# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Development and Testing
- **Install dependencies**: `uv sync --dev` (from repo root — `pyproject.toml` is at root)
- **Run all tests**: `uv run pytest -n auto` (from repo root; `-n auto` = one pytest-xdist worker per core, serial without it). Coverage is opt-in: add `--cov=timbal --cov-report=term-missing`
- **Run single test**: `uv run pytest python/tests/core/test_agent.py::TestClass::test_method`
- **Linting**: `uv run ruff check`
- **Format**: `uv run ruff format`
- **Fix lint**: `uv run ruff check --fix`
- **Line length**: 120 chars (configured in `pyproject.toml`)

### Releases
- **Release branches**: `main` is developed on and heads to 3.0 (tagged `v3.0.0.dev0`: it builds as `3.0.0.devN`; nothing is published from it until 3.0). The 2.x line is released from `release/<major>.<minor>` (today `release/2.8`): fixes, model updates, new tools and docs land on `main` first and reach it only as backports: `scripts/backport.sh <pr> [<line>]` cherry-picks a merged PR and opens a PR into `release/<line>`. Never commit to a release branch directly. A new 2.x minor is cut from the previous release branch, not from `main`. Tag on the release branch, then `scripts/release.sh <version>` (GitHub release + CLI binaries, then PyPI via `scripts/publish-pypi.sh`; it asks first). Versions come from tags (`release-branch-semver`; a release branch builds as its next patch). Full flow: `RELEASING.md`.

### Benchmarks
- **LangGraph benchmarks**: `uv pip install -r benchmarks/langchain/requirements.txt`, then `uv run --no-sync python benchmarks/langchain/bench_agent.py` (or the other standalone `bench_*.py` scripts). JavaScript dependencies: `npm ci --prefix benchmarks/langgraph_js`.
- **Quick mode**: pass `--quick`; full mode is the default. `bench_revision.py` emits repeated-comparison samples as JSON.
- **Current agent API**: `bench_agent.py --agent-api current` benchmarks `langchain.agents.create_agent`; the default retains legacy `create_react_agent` for historical comparisons. Keep the same environment/harness and switch only `PYTHONPATH` when comparing Timbal revisions.

---

## Repository Layout

```
timbal/
├── python/
│   ├── timbal/               # Main package
│   │   ├── __init__.py       # Top-level exports: Agent, Workflow
│   │   ├── core/
│   │   │   ├── runnable.py   # Base class for all executable components
│   │   │   ├── agent.py      # Agent execution engine
│   │   │   ├── workflow.py   # DAG workflow engine
│   │   │   ├── tool.py       # Tool wrapper
│   │   │   ├── tool_set.py   # ToolSet ABC for runtime tool resolution
│   │   │   ├── mcp.py        # MCPServer — MCP servers as tool sources
│   │   │   ├── llm/          # Multi-provider LLM dispatch (router, registry, clients, retry + one module per API)
│   │   │   ├── models.py     # Model strings + context window lookup
│   │   │   └── test_model.py # Offline TestModel for testing
│   │   ├── state/
│   │   │   ├── __init__.py   # get_run_context, get_call_id, etc.
│   │   │   ├── context.py    # RunContext definition
│   │   │   ├── background.py # Session-scoped background-task store
│   │   │   └── tracing/
│   │   │       ├── providers/
│   │   │       │   ├── base.py       # TracingProvider ABC + Exporter ABC
│   │   │       │   ├── in_memory.py  # Default in-memory provider
│   │   │       │   ├── jsonl.py      # JSONL file provider
│   │   │       │   └── platform.py   # Timbal platform provider
│   │   │       └── exporters/
│   │   │           └── otel.py       # OTelExporter (fire-and-forget OTLP/HTTP)
│   │   ├── types/
│   │   │   ├── message.py    # Message with role + content list
│   │   │   ├── file.py       # File type with auto content detection
│   │   │   ├── content/      # TextContent, ToolUseContent, FileContent, etc.
│   │   │   └── events/       # StartEvent, DeltaEvent, OutputEvent
│   │   ├── collectors/       # Output processing; TimbalCollector is default
│   │   └── tools/            # Built-in tool library (Bash, Slack, Gmail, etc.)
│   └── tests/
│       └── core/             # Test files mirroring package structure
├── benchmarks/
│   ├── README.md             # General benchmark guide
│   └── langchain/            # Timbal vs LangChain/LangGraph benchmarks
├── planning/                 # In-progress feature plans (gitignored)
└── pyproject.toml            # Root package config + dev deps
```

---

## Core Primitives

### Agent

Autonomous execution unit. An LLM with tools that runs until it decides to stop.

```python
from timbal import Agent

agent = Agent(
    name="my_agent",            # required — used as path in traces
    model="anthropic/claude-sonnet-4-6",  # see Models section
    tools=[my_fn, AnotherTool()],         # functions or Runnable instances
    system_prompt="You are...",           # str or sync/async callable -> str
    max_iter=10,                          # max LLM↔tool iterations (default: 10)
    timeout=120,                          # wall-clock seconds per turn (default: None = no limit)
    max_tokens=1024,                      # required for Anthropic models
    output_model=MyPydanticModel,         # structured output via Pydantic
    temperature=0.7,
    model_params={"thinking": {"type": "enabled", "budget_tokens": 2000}},
    tracing_provider=MyProvider,          # see Tracing section
    memory_compaction=compact_tool_results(),
)
```

**Key constructor params:**
- `model` — provider-prefixed string or `TestModel` instance
- `tools` — list of functions, dicts `{"name", "description", "handler"}`, or `Runnable`
- `system_prompt` — str, or a callable (sync/async) that returns str at runtime
- `output_model` — Pydantic model for structured output
- `max_iter` — max LLM→tool→LLM loops before forced stop
- `timeout` — wall-clock seconds for one foreground call (any `Runnable`; for an Agent, the whole turn). On expiry the handler is cancelled and closed; the call ends `status.code="timeout"` with a `RunTimeout` error (`timbal.errors.RunTimeout`, a `TimeoutError`) and keeps partial output. A parent agent sees a child's timeout as an error tool result; a workflow step fails. Pre-hook, handler, and post-hook share one deadline starting after validation + the approval gate; detached children use `background_timeout`. A handler's own `TimeoutError` stays `error`
- `max_tokens` — required for Anthropic; sets max completion tokens
- `memory_compaction` — strategy or list of strategies; triggers at `memory_compaction_ratio` (default 0.75) of context window
- `tracing_provider` — `TracingProvider` subclass, `None` to disable, or `TRACING_UNSET` (default, auto-detects)
- `default_params` — fixed or callable defaults applied before user kwargs
- `pre_hook` / `post_hook` — parameterless callables; can call `get_run_context()`

---

### Workflow

Explicit DAG execution. Steps run concurrently; dependencies are auto-inferred or explicit.

```python
from timbal import Workflow
from timbal.state import get_run_context

workflow = (
    Workflow(name="my_workflow")
    .step(fetch_data)                           # auto-named "fetch_data"
    .step(                                       # explicit wiring
        process_data,
        data=lambda: get_run_context().step_span("fetch_data").output,
    )
    .step(
        save_result,
        when=lambda: get_run_context().step_span("process_data").output["ok"],
    )
)

result = await workflow(url="https://...").collect()
```

**`.step(runnable, depends_on=None, when=None, while_=None, **kwargs)`**
- `runnable` — function, dict, or `Runnable`
- `depends_on` — explicit list of step names to wait for
- `when` — parameterless callable returning bool; step is skipped if False
- `while_` — int (>= 1, run exactly N times) or parameterless callable evaluated after each iteration (do-while: always runs at least once). Each iteration gets its own span; `step_span()` returns the latest. Params resolve ONCE before iteration 1 — the step owns its cursor state. No built-in cap for callable conditions. Pausing mid-loop (approval/suspend) restarts the loop from iteration 1 on resume, and one approval resolution covers every iteration (approval id derives from the fixed input).
- `**kwargs` — param overrides; can be plain values or callables for runtime resolution
- Returns `self` for chaining

**Dependency resolution (automatic):**
The framework inspects `when`/`while_` and `**kwargs` callables for `step_span()` calls and automatically adds those steps as dependencies (a `while_` self-reference is ignored — not a cycle). No need to specify `depends_on` when using `get_run_context().step_span()`.

**Concurrent execution:** Independent steps run in parallel via asyncio. DAG cycle detection runs after each `.step()`.

---

### Tool

Wraps any callable as a Timbal Runnable. Usually you don't instantiate directly — pass functions to `Agent.tools` and they're wrapped automatically.

```python
from timbal.core.tool import Tool

tool = Tool(
    name="add_numbers",
    handler=lambda x, y: x + y,
    description="Add two integers",
    default_params={"y": 0},
)
```

Schema is auto-generated from type hints and docstrings for LLM consumption.

---

### MCPServer

Connects any MCP server as a tool source. Tools are resolved at runtime (it's a `ToolSet`) and exposed to the LLM with the server-declared JSON schemas.

```python
from timbal.core import MCPServer

agent = Agent(
    name="my_agent",
    model="...",
    tools=[
        MCPServer(transport="stdio", command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "."]),
        MCPServer(
            name="timbal", transport="http", url="https://api.timbal.ai/mcp", headers={"Authorization": "Bearer ..."},
            approval="destructive",                   # gate tools the server annotates as destructive
            sampling_model="anthropic/claude-haiku-4-5",  # answer sampling/createMessage with this model
        ),
    ],
)
```

- `transport` — `"stdio"` (spawns `command` + `args` with optional `env`) or `"http"` (streamable HTTP at `url` with optional `headers`)
- `name` — optional identifier; when set, tools are exposed as `{name}__{tool}` (bare name still used for `call_tool`). Required for codegen (`remove-tool --name`) and whenever multiple servers might share tool names
- Connections are lazy and each lives in its own owner task (`close()` works from any task, any order). Failure handling: a transport that dies mid-call fails the call immediately (`connection lost`) and reconnects on the next call; a stale HTTP session (`Session terminated` 404 after a server restart) is reset and the request retried once; connect failures surface as `ConnectionError("MCP server 'x' failed to connect: <real cause>")`. `timeout=` (seconds, default 600; `None` = forever) bounds `tools/list`/`tools/call` on a live session, `tool_timeouts={bare_name: seconds | None}` overrides it per tool; `connect_timeout=` bounds the handshake separately (stdio cold starts are slow; HTTP TCP connect is capped at 30s regardless). The HTTP transport's read timeout is unbounded — a bare `httpx.AsyncClient()` 5s default used to hang any tool slower than 5s because the SDK swallows the `ReadTimeout`. `tools/call` is never retried after a mid-flight loss; `tools/list` is. The tool list is cached until `await server.close()`. Tools are sorted by name (stable LLM tools prefix → prompt-cache friendly)
- Pinned `mcp>=1.26,<2`: SDK 2.x (2026-07-28 protocol) renames `FastMCP`→`MCPServer`, replaces the `ClientSession` layering with `Client`, and changes `streamable_http_client`'s yield — migration is a separate effort
- Results: text → str, images/audio/blobs → `File`s in a `Message`, `structuredContent` fallback, `isError` → raised so the LLM sees an error tool result
- `MCPTool` carries `input_schema`, `title`, `tool_annotations` (server `ToolAnnotations` as a dict)
- **`approval=`** — client-side policy routed through the normal approval gate (`ApprovalEvent`, `kind="mcp_tool"`, `ui={server, tool, title, annotations}`, `input_schema` = server schema). `"destructive"` gates tools whose annotations say destructive (`destructiveHint` not false and `readOnlyHint` not true; unannotated tools are *not* gated), `"all"` gates everything, a one-arg callable receives the `mcp.types.Tool` at resolve time, a two-arg callable `(tool, arguments)` is decided per call with the LLM's arguments (may be async; returns bool/dict/`ApprovalPolicyDecision`) — for one tool multiplexing subcommands. The gate runs client-side before the wire call, so it is unaffected by parallel tool calls and by rebuilding the `MCPServer` between pause and resume. Default `None`
- **"Don't ask again"** (any gated runnable, not MCP-specific) — resume with `{approval_id: {"approved": true, "scope": "session"}}`: approves the call and stores an `ApprovalGrant` in the run's session data (`RunContext.get_session()`, root-span `session`, so it persists with the trace on every provider) under the decision's `grant_key` (default: runnable path = "this tool"; `ApprovalPolicyDecision.grant_key` / `Runnable.approval_grant_key` narrow it, e.g. `codegen:delete-workforce`). Later gates in the same `parent_id` chain with that key are approved without an `ApprovalEvent` (`span.metadata.approval.granted`, resolution `scope="session"`, `metadata.granted_by`; usage `approvals:granted` / `approvals:remembered`). `ApprovalEvent.grant_key` / `.grantable` tell the client what the button remembers and whether to show it; `grantable=False` (`Runnable.approval_grantable` or the decision) approves such a resolution for the call only (`grant_refused`). Explicit resume values beat grants; declines are never remembered; `expires_at` bounds the grant
- **Elicitation** (`elicitation=True`, default) — the client advertises the capability and a server `elicit()` mid tool call becomes a `suspend()`: the run ends `input_required` with an `InteractionEvent` of `kind="mcp_elicitation"`, `payload={server, tool, mode, message, requested_schema | url + elicitation_id}`, `response_schema=requested_schema`. Resume with `{interaction_id: value}` where `value` is a content dict (→ accept), `True` (accept, empty content), `False`/`None` (decline), `{"action": "accept"|"decline"|"cancel", "content": {...}}`, or `Cancel(...)`. Content is checked against `requested_schema` (required keys, primitive types, enums) before it is sent. Constraints: the tool is re-invoked on resume, so the server's tool must be idempotent up to the `elicit()` point and its message deterministic for identical input (the suspension id hashes `(path, payload, tool_call_id)`). Two or more calls in flight on one session cannot be attributed when one elicits (the protocol carries no correlation), so the question is answered `cancel`: a call the server then fails gets an error telling the LLM to call the tool on its own; one the server answers normally succeeds with an auto-cancelled note appended to its text result (every in-flight call carries it). Prefer `approval=` for confirmations on tools likely to run in parallel. URL mode is best-effort: resume `True` once the out-of-band flow is done. `elicitation=False` hides the capability — servers should then fail closed on tools that need confirmation. **Stateless HTTP servers** (no `Mcp-Session-Id`) cannot receive our answers: detected at connect (warning), and a server-initiated request fails the tool call fast (`...server is stateless...`) instead of hanging; requests a server sends without `related_request_id` never leave it — only `timeout=` covers those
- **`tools/list_changed`** — marks the cached list stale; it is refetched at the next run boundary (different run id), never mid-run
- **Logging** — server `notifications/message` are emitted through structlog (`"MCP server log"`, with `server`, `level`, `logger`, `data`)
- **`sampling_model=`** — model string (or `TestModel`) used to serve `sampling/createMessage`; runs as an `mcp_sampling` LLM span under the in-flight tool call. The SDK answers server requests inline on the receive loop, so other traffic on that session waits while the LLM call runs
- Codegen: `python -m timbal.codegen add-mcp --name x --url ... --headers '{"Authorization": "Bearer $API_KEY"}'` ($VAR placeholders become `os.environ` lookups; also supports `--command/--args/--env` and `--from-json` with standard `mcpServers` configs)

---

## Calling Runnables

All `Agent`, `Workflow`, and `Tool` instances share the same calling convention.

### `__call__(**kwargs)` → async generator of Events

```python
async for event in agent(prompt="Hello"):
    if isinstance(event, DeltaEvent):
        print(event.item.text_delta, end="")   # streaming token
    elif isinstance(event, OutputEvent):
        print(event.output)                     # final result
```

### `.collect(**kwargs)` → `OutputEvent`

Consumes all events and returns the final `OutputEvent`. Subsequent calls return the cached result.

```python
result = await agent.collect(prompt="Hello")
print(result.output)          # final output (str, dict, Pydantic model, etc.)
print(result.status.code)     # "success" | "error" | "cancelled"
print(result.usage)           # {"anthropic/claude-sonnet-4-6:input_tokens": 42, ...}
print(result.t0, result.t1)   # Unix ms timestamps
```

**Input params for Agent:**
- `prompt` — str or `Message`; converted to a user message
- `messages` — full `list[Message]`; bypasses memory resolution when provided

**Input params for Workflow:** whatever the first steps' unbound params are — they become the workflow's inputs.

---

## Event System

All events inherit `BaseEvent`:
```python
class BaseEvent(BaseModel):
    type: str           # "START" | "DELTA" | "OUTPUT"
    run_id: str
    parent_run_id: str | None
    path: str           # "agent_name" or "workflow.step_name"
    call_id: str
    parent_call_id: str | None
```

### `StartEvent` — fires when a runnable begins
No additional fields.

### `DeltaEvent` — streaming content
```python
event.item  # one of:
    TextDelta(id, text_delta)          # incremental LLM text
    Text(id, text)                      # complete text block
    ToolUse(id, name, input)            # tool call (input accumulates)
    ToolUseDelta(id, input_delta)       # incremental tool input
    Thinking(id, thinking)              # reasoning (Anthropic extended thinking)
    ThinkingDelta(id, thinking_delta)
    ContentBlockStop(id)                # block finished
    Custom(id, data)                    # custom content
```

### `OutputEvent` — final result
```python
class OutputEvent(BaseEvent):
    input: Any
    status: RunStatus        # .code: "success" | "error" | "cancelled"
    output: Any              # final return value
    error: dict | None       # {type, message, traceback} on failure
    t0: int                  # start time, Unix ms
    t1: int                  # end time, Unix ms
    usage: dict[str, int]    # token counts keyed by "{model}:{token_type}"
    metadata: dict[str, Any]
```

---

## Models

### Model strings

Provider-prefixed strings. Examples:
```
anthropic/claude-fable-5-2
anthropic/claude-fable-5
anthropic/claude-opus-5
anthropic/claude-sonnet-5
anthropic/claude-opus-4-8
anthropic/claude-opus-4-7
anthropic/claude-opus-4-6
anthropic/claude-sonnet-4-6
anthropic/claude-haiku-4-5
openai/gpt-6.2-astra
openai/gpt-6.2-sol
openai/gpt-6-astra
openai/gpt-5.5
openai/gpt-5.5-2026-04-23
openai/gpt-4o
openai/gpt-4o-mini
openai/o3
openai/gpt-5.4-nano
google/gemini-2.5-flash
google/gemini-2.5-pro-preview
groq/openai/gpt-oss-120b
xai/grok-4
cerebras/gpt-oss-120b
sambanova/Meta-Llama-3.3-70B-Instruct
```

Full list: `python/timbal/core/models.py`. Context window lookup:
```python
from timbal.core.models import get_context_window
tokens = get_context_window("anthropic/claude-sonnet-4-6")  # int | None
```

### TestModel — offline testing

```python
from timbal.core.test_model import TestModel

# Cycle through fixed responses
model = TestModel(responses=["Hello!", "Goodbye."])

# Dynamic handler
model = TestModel(handler=lambda messages: f"Echo: {messages[-1].collect_text()}")

agent = Agent(name="test", model=model, tools=[])
result = await agent.collect(prompt="Hi")
assert result.output.collect_text() == "Hello!"
print(model.call_count)  # 1
```

Responses can be strings or `Message` objects (for tool-calling flows). Cycles to the last response when exhausted. No network calls.

---

## Tracing

### Providers

Providers persist and retrieve traces. Passed as a **class** (not instance) to `Agent`.

```python
from timbal.state.tracing.providers import (
    TracingProvider,      # ABC
    InMemoryTracingProvider,   # default
    JsonlTracingProvider,      # append to .jsonl file
    PlatformTracingProvider,   # Timbal platform
)
```

**`configured(**kwargs)`** — creates an isolated subclass with class-level attributes set. Original class is never mutated.

```python
provider = JsonlTracingProvider.configured(_path=Path("traces.jsonl"))
agent = Agent(model="...", tracing_provider=provider)
```

**Session chaining** — pass `parent_id` via `RunContext` to retrieve the parent run's trace in `get()`. Used for multi-turn memory across process restarts. `get()` should return `Trace(spans, parent_id=<the run that one continued>)`: a turn cut before its agent assembled memory stores none, and the next turn rebuilds it from the turn before plus the cut prompt (`Agent._previous_memory`, up to 8 such turns back). When a new turn loads history, `_synthesize_missing_tool_results` and `_answer_every_call` pair each client tool call with a result immediately after the assistant message that issued it. Recorded results keep their completion order within each batch, including when parallel calls share an ID. A result stored behind a prompt (2.8.5) moves back to its call. Bundled results become individual tool messages before any accompanying user text, as Chat Completions requires. A cut batch gets `INTERRUPTED_TOOL_RESULT` for each missing occurrence so the next turn does not repeat those calls. Results in excess of the calls that asked for them are dropped. Providers refuse every later request otherwise (`tool_use ids were found without tool_result blocks immediately after`); a valid history is left message for message. Live spans (in-memory) and serialized ones must agree, so `span.memory` stays unset until resolution completes.

### Exporters

Write-only sinks attached to any provider. Fire after `_store()` completes.

```python
from timbal.state.tracing.exporters import OTelExporter

provider = JsonlTracingProvider.configured(
    _path=Path("traces.jsonl"),
    _exporters=[
        OTelExporter(
            endpoint="http://localhost:4318",
            service_name="my-agent",
            headers={"x-honeycomb-team": "YOUR_KEY"},
            retry_delays=(1.0, 2.0, 4.0),
        ),
    ],
)
```

**`OTelExporter`** — fire-and-forget OTLP HTTP/JSON. `export()` returns immediately after scheduling a background task. `close()` drains all in-flight tasks. Works as async context manager.

**Custom exporter:**
```python
from timbal.state.tracing.providers.base import Exporter

class MyExporter(Exporter):
    async def export(self, run_context) -> None:
        # run_context._trace contains all spans
        # run_context.id is the run ID
        ...
```

### Implementing a custom provider

```python
class MyProvider(TracingProvider):
    endpoint: str = ""

    @classmethod
    async def get(cls, run_context) -> Trace | None:
        # return parent run's Trace, or None
        ...

    @classmethod
    async def _store(cls, run_context) -> None:
        # persist run_context._trace keyed by run_context.id
        ...
```

---

## Background Tasks

`background_mode="auto"|"always"` detaches a child (`python/timbal/state/background.py`). The spawn returns `{"task_id", "status": "running"}` immediately; the child's events go to an append-only log, not the parent's stream.

```python
from timbal.state import (
 cancel_background_task,
 get_background_task, # peek a bounded summary — does NOT drain
 list_background_tasks,
 read_background_transcript, # raw events from a cursor: (task_id, after=)
)

Tool(name="build", handler=..., background_mode="always",
 on_background_cancel=lambda record: remote.stop(record.metadata["run_id"]))

# A foreground async-generator tool with background_mode="auto" can be parked
# cooperatively while its collector keeps being consumed:
run = agent(prompt="start the build")
handoff = run.background()  # or run.background(call_id=...) if several auto children
async for event in run:
 ...
task = await handoff  # {"task_id": "...", "status": "running"}
```

- `collector.background()` parks one in-flight streaming runnable with `background_mode="auto"` at its next event. Foreground events are not copied into the ring. With one eligible child, omit the argument; with several, pass `call_id=` (from that child's `START`/`DELTA`) or it fails fast as ambiguous. Continue consuming the collector while the returned future is pending.
- Tasks live on a `BackgroundTaskStore` bound to the `RunContext`, inherited across sequential turns via `parent_id`. Concurrent runs of the same Agent get isolated stores (no shared `parent_id`), so a foreign `task_id` is `not_found`. Process-local — does not survive a restart.
- Once *this session* has a task, the agent auto-gains `get_background_task` / `list_background_tasks` / `cancel_background_task`. Opt in to `read_background_transcript` with `background_transcript_tool=True`.
- The log is peekable, not consume-once: the parent agent and a frontend can both watch one child. `record.log.subscribe(after=)` replays then streams live.
- `get_background_task` returns `{status, task_id, name, title, input, started_at, summary: {text, phase, pct, last_tool, tools_in_flight, event_count}, transcript_cursor}` (+ `result`/`error` when done). `summary.text` is capped — for briefing, not for dumping a build into context.
- `background_timeout` → store enforces wall-clock deadline; status `timed_out`. `background_stall_timeout` → no log events within window; status `stalled` (timer resets on every event).
- Cancel stops in-flight work: the Task is cancelled *and* the handler generator is closed (an async gen suspended at a yield would otherwise never run its `finally`), then `on_background_cancel` fires for work the loop can't reach.
- `wait_for_background(task_id, timeout=..., after=...)` blocks until terminal (no `after`) or until the log advances past `after` — app/frontends; does not ack completion notices.
- **Session events** (`BackgroundTaskStore.post_event` / `timbal.state.post_session_event(run_id, text, key=, source="app"|"client", announce=, create=False)`): nonblocking and thread-safe (a post from another thread hops onto the store's loop), returns a `SessionEvent` receipt (`state`: `pending` → `delivered` with `run_id` | `superseded`; `await event.settled()`). Any run id of a session with a store reaches it (also a run an owned session continued from before it had one); no store → `LookupError` unless `create=True` (registers one under `run_id`; only the turn chained on it finds it, so pass the latest run). Same `key` supersedes a pending event only. ≤ 4,000 chars. Every root turn drains pending events with completion notices into one runtime message before its prompt (`format_session_notice`; byte-identical to the old notice without events), records `metadata.session_events` + usage `session_events:delivered` (+ a client event's screening records in `metadata.guardrails`); resumes of a paused run don't drain. `<session_event id source key task_id?>` blocks; client-source text is labelled information-not-instructions and its closing tag is neutralized.
- **Announce policy** (`when_idle` | `silent` | `interrupt`, per producer): `Tool(..., background_announce=)` for a child's completion, `announce=` on `post_event` / `post_session_event` / `notify` / `report_progress`; `None` = the channel's default. Decides whether an item *starts* a turn; every turn still receives everything pending. Text driver: defaults `when_idle`; `interrupt` acts as `when_idle` (no mid-run cut). Voice: events `when_idle`, completions `silent` unless `announce_background_results`; `interrupt` skips the quiet-line wait, cuts the reply in flight via `interrupt()` (heard-prefix kept), still blocked by closed/unstarted/parked run/other channel's turn, records `trigger.announce="interrupt"`. Client events can't interrupt (`PermissionError` / `not_allowed`). Only-silent work pending/running → the driver stops `idle`.
- **Progress** (`timbal.state.report_progress(text, *, announce=None)`): from inside a background child only (`RuntimeError` elsewhere; spawn paths set `current_background_task_id()`). Event keyed `progress:{task_id}` with `task_id` → newer report replaces an unread one; the task's completion supersedes pending reports, and a report arriving after it is superseded on arrival. Rendered with `task_id=` and a "still running, never present as finished" note. LiveKit async tools' `ctx.update()` model.
- **`SessionScheduler`** (`python/timbal/core/session_scheduler.py`): one per owning channel (text driver, voice call); owns the session's `BackgroundTaskStore` by weakref (`bind` raises if another channel owns it). Policy resolution (`pending_turn` → `interrupt`/`when_idle`/None, `may_need_turn`), event-driven `wait_ready(admit)`, atomic `take()` → `Followup`, `turn_started`/`turn_finished`. Owner's runs carry `RunContext._continuation_owner` (copied by `ensure_background_store`; no store allocated for agents that never spawn). Every other root turn → `admit_foreign` in `Runnable._stream` (async, before param resolution / `pre_hook`): owner idle → preempts (driver `stop_reason="preempted"`, pending notices ride the turn); owner busy or another admitted turn running → `on_busy="reject"` (`SessionBusyError`) or `"enqueue"` (waits; re-asks the store only if another channel took the session over). `release()` is deferred while turns admitted or queued on the scheduler remain (`releasing(store)`; then forgets the store if idle), so they still go one at a time and a new owner waits behind them; another channel's own run admitted there takes the session at once; a call calls `take_over(store)`, which from a releasing owner makes it the successor (store + head pass to it, then `work_arrived()`; a new driver is refused while one is in line). `RunContext._foreign_turn_of` holds the admitting scheduler strongly until the turn's `finally`, so a dropped channel still completes its release. `continuation_for_run` skips a stopped driver still holding it. Session data loads after admission, so a queued turn reads what the turn it waited for saved. Admitted turns leave via `RunContext._foreign_turn_of` in `_stream`'s `finally`. A store records the parent it was created/adopted under when that run had no store (`_joined_from`, via `_register_run`); a root turn with no store whose parent is such a run of an *owned* store (`store_joined_from`, scans the `_OWNED_STORES` WeakSet) is admitted too and adopts the store on admission (unowned stores: nothing changes); `post_session_event`, `continuation_for_run`, a new driver's first run and a call's `_session_store` look there too. A new driver gives way only to another driver (or a call that ended and is releasing): on a live call's session its first run fails before admission. While one runs the owner starts nothing; a voice caller turn is busy from its commit (a cut is `holding()` until then) and waits only for *running* other turns (queued ones wait for it). `scheduler.head` = the session's latest root run (owner runs via `note_run`, admitted turns): an admitted turn with an older `parent_id` (queued, or a stale client) is re-chained onto it before it reads history/session data (`RunContext._continue_from`, root `metadata.requested_parent_id`; its START still shows the requested parent), and the call's next turn chains onto a newer head (turn one too: the seeded context is re-chained). Voice scheduler: `can_interrupt=True` — an `interrupt` item goes ahead of *queued* (never running) other turns, and `holding()` keeps them out from the cut until its turn is busy; `on_work` — the store calls `work_arrived()` on every new completion/event, so work posted between turns (`report_progress`, `post_session_event`) starts the call's watcher. `forget_idle_background_store(store)` drops its run-id map entries when the driver/call ends with nothing left.
- **Automatic follow-up turns** (opt-in, `python/timbal/core/continuation.py`): `agent.stream_until_idle(prompt=..., max_idle_secs=300, max_continuations=10)` / `AgentContinuation(agent, admit=..., on_busy="reject"|"enqueue", **agent_kwargs)` streams a turn, then starts a fresh run (own `run_id`, `parent_run_id` = previous) when the scheduler says a turn is due. `take_followup(store)` takes notices + events; the follow-up's `prompt` is the notice (runtime user message opening with an own-turn line, so it is in the stored `input`), root span `metadata.trigger = {kind: "background_completion"|"session_event", continuation_index, task_ids, event_ids?, announce?}`. Receipts settle at the run's START; `Followup.release()` hands work back if the run never starts. `admit` (sync/async, parameterless) gates each follow-up. `stop()`, `continuation_for_run(run_id)`, `stop_reason`, `last_status`. Never cancels children; process-local. Design: `rfcs/session-events.md`
- **Voice event turns** (`VoiceSession`, not the text driver — voice turns must run through `_run_turn`): `await session.notify(text, key=, source=, announce=)` → `SessionEvent`. A watcher (`scheduler.wait_ready`) starts an event turn (`_run_turn(followup=...)`: notice as prompt, no fillers, `TurnMetrics.event=True`, root `trigger`, client gets `EventTurnStarted{task_ids, event_ids, keys, urgent}` → `event_turn_started`) once the line is quiet (`_event_turn_blocker`: no other channel's turn, no turn, playback done, no greeting/idle prompt/held fragment, 0.6 s caller quiet, VAD silent, the run the next turn chains onto not parked — the call's in-flight run once it asked the caller (an `interrupt` re-checks after its cut), its last run, or a newer head from another channel via `scheduler.head_parked`, set from the admitted turn's root status in `foreign_finished`; a turn that asks its caller makes the call's store, so the HTTP resume is admitted and becomes the head). A call continuing a conversation owns and watches its existing store from `run()` on, with `scheduler.head` starting at the run it continues (a stale chat admitted before turn one re-chains onto it). A caller who speaks first gets pending events with their turn. `source="client"` needs `client_events=True` + passes the agent's input guardrails (block → `PermissionError`, log `voice_client_event_blocked`). Server: `VoiceConfig.events = {announce_background_results, client_notify, on_busy}` is server-config only (not in `CLIENT_SETTABLE_VOICE_FIELDS`); WebRTC/LiveKit `notify` frames (`announce`; legacy `policy: "when_idle"`) → `notify_ack` receipt or `rejected` with reason (`not_enabled`/`blocked`/`invalid`/`closed`/`not_allowed`); LiveKit frames with no participant (server `SendData`) are app events. `current_voice_session()` for tools and their tasks.

---

## Tool Result Offloading & Memory Compaction

Two layers keep the context window bounded (`python/timbal/core/tool_result_offload.py` and `python/timbal/core/memory_compaction.py`):

### Production-time offload (size-triggered, per result)

```python
from timbal.core import LocalOffloadStore, Spill, ToolResultLimit, Truncate

agent = Agent(
 model="...",
 tool_result_limit=ToolResultLimit( # or an int shorthand for the threshold
 threshold=20_000, # chars of text content
 action=Spill(preview_chars=1_000), # or Truncate(strategy="head"|"tail"|"head_tail")
 store=LocalOffloadStore(), # default root $TIMBAL_OFFLOAD_DIR or ~/.timbal/offload; keep-forever, opt-in cleanup_after=timedelta
 ),
 tools=[
 Tool(name="logs", handler=..., result_limit=ToolResultLimit(threshold=8_000, action=Truncate(strategy="tail"))),
 Tool(name="docs", handler=..., result_limit=None), # exempt
 ],
)
```

- Oversized results are reduced **once, when produced** — before entering memory/dumps — so history stays append-only (prompt-cache friendly) and the reduction persists into traces.
- `Spill` is lossless: payload goes to the store, a preview + handle stays inline, and a bounded `read_offloaded(handle, offset, limit, pattern)` tool is auto-registered for paged read-back. Falls back to `Truncate` when the store fails.
- Always exempt: error results, pinned tools (`pin_result=True`), `read_offloaded` itself. Precedence: `Tool.result_limit` > agent `tool_result_limit`.
- Offload events are recorded in `span.metadata["offload"]`; the handle lives on `ToolResultContent.offload_handle`.
- `attachment_limit=` (same `ToolResultLimit`/int config, default `None`) bounds file attachments that providers receive as pasted text (anything but images, PDFs, audio, `.eml`). Applied **per request**, not to memory (`python/timbal/core/attachment_limit.py`): memory and traces keep the `FileContent`, the model gets a deterministic stand-in (`Spill` saves the text once under a content hash in the shared store, readable via `read_offloaded`), and conversations that already hold an oversized file are fixed on their next call. Always on, even without it: the LLM router cuts a text attachment estimated to exceed the model's context window (> 4 chars per window token) to a 20,000-char preview.
- `read_offloaded` (earlier `read_tool_result`; calls to the old name still dispatch to it, unadvertised) reads every handle: tool results, attachments, compacted transcripts. It splits lines over 10,000 chars into numbered segments, so minified content is pageable.

### History compaction (utilization-triggered, whole memory)

`memory_compaction=` strategies fire at `memory_compaction_ratio` (default 0.75) of the context window: `compact_tool_results(keep_last_n, replacement, keep_offloaded=True)`, `keep_last_n_messages(n)`, `keep_last_n_turns(n)`, `summarize(...)`.

`summarize()` builds a sectioned summary message where everything except the LLM summary is mechanical: user messages carried **verbatim** (`preserve_user_messages=True`), a **canonical record** of each summarized region written to the offload store and readable via `read_offloaded` (`canonical_record=True`; store shared automatically from `tool_result_limit`), a conservative continuation note, and an optional `rehydrate=` callable re-run every pass. `compact_tool_results` keeps offloaded placeholders intact by default so their handles stay dereferenceable.

---

## Guardrails

Content policy at the edges of a run (`python/timbal/guardrails/`): `input` (before the first LLM call — a block spends zero tokens), `model_output` (final assistant message, stream-safe), `model_step` (opt-in: every assistant message, incl. intermediate tool-calling steps; per-stage override `on_step=`), `tool_args` (after Pydantic validation, before the approval gate), `tool_result` (before offload, so rails see full text).

```python
Agent(..., guardrails="default")  # DetectPII(redact) + RedactSecrets + PromptInjection(block)
Agent(..., guardrails=["pii:redact", "injection:block", "moderation:warn"])

from timbal.guardrails import DetectPII, LLMJudge, Verdict, guardrail
Agent(
 ...,
 guardrails=[
 DetectPII(on_input="redact", on_output="block", types=["email", "ssn"]),
 LLMJudge("Must not give medical advice", model="openai/gpt-5.4-nano", action="retry"),
 guardrail(lambda text: Verdict.block("competitor") if "acme" in text else True, stages=["model_output"]),
 ],
 guardrail_mode="shadow", # record verdicts, enforce nothing (rollout); default "enforce"
 max_guardrail_retries=2, # budget for retry (reask) verdicts per turn
)
Tool(handler=..., guardrails=[...]) # tool-local rails, work with or without an agent
```

- **Verdicts**: `allow | block | replace | retry | escalate | warn` (`Verdict.block/redact/retry/escalate/warn` helpers). Callable coercion: `True`/`None`→allow, `False`→block, `str`→replace.
- **Block** → `OutputEvent` with `status.code="blocked"`, `status.reason="guardrail:{rail}:{stage}"`, output = user-safe `blocked_message` as an assistant Message (also appended to memory). Blocked tool args feed `[Blocked by guardrail]` back to the LLM.
- **`escalate`** (tool_args) forces the existing HITL approval gate (`ApprovalEvent`, `kind="guardrail_escalation"`, resume flow unchanged).
- **Streaming**: redact-only deterministic rails scrub text AND thinking deltas in flight (per-content-block holdback window); block/retry-capable rails buffer-until-verdict — no chunk escapes. Thinking blocks on stored messages are scrubbed too.
- **Trace redaction**: `provider.configured(_trace_redactor=timbal.guardrails.trace_redactor(...))` scrubs every span's serialized surfaces (incl. the inner LLM span) on copies at store/export time — live run untouched; resumed sessions load the redacted history. Deterministic rails only.
- **Built-ins** (lazy exports from `timbal.guardrails`): `DetectPII`, `RedactSecrets`, `PromptInjection` (patterns + optional `model=` classifier), `KeywordGuard`, `MaxLength`, `Moderate` (OpenAI moderation / llama-guard-style), `TopicGuard`, `LLMJudge`.
- **Rubrics** (`timbal.guardrails.rubric`): `parse_rubric` (markdown bullets / list of str/dicts with weights) + `grade_rubric` (one isolated structured judge per criterion; verdicts pass/fail/unknown + reason; weighted score vs `pass_threshold`). Consumers: `LLMJudge(rubric=..., action="retry")` — grade → revise → re-grade loop with failing criteria as feedback, per-criterion results in verdict metadata — and the `rubric!` eval validator (`timbal/evals/validators/rubric.py`), whose failure message lists every failing criterion with the judge's reason. Write criteria around verifiable structure, not unverifiable facts.
- **Observability**: `GuardrailEvent` per triggered rail (stream + wire), report on `OutputEvent.metadata["guardrails"]`, usage keys `guardrails:triggered` / `guardrails:shadow_triggered`, `agent.explain_guardrails()`.
- **Testing**: `await check_guardrails(agent_or_spec, text, stage="input")` runs rails only (no LLM loop) and returns a per-rail report.
- Rail crashes fail **open** by default (recorded as `action="error"`); `strict=True` fails closed. Orchestrators never apply their own `guardrails` config as tool-local rails on themselves — only parent-injected rails apply to a sub-agent used as a tool.
- **Sampled monitoring**: `Guardrail(sample_rate=0.05, shadow=True)` grades ~5% of checks (online-evals pattern; sampled-out checks record nothing). Sampling an enforcing rail logs a warning — enforcement gaps + streaming still buffers every run.

---

## RunContext & Context Access

`RunContext` carries all execution state for a single run.

```python
from timbal.state import get_run_context, get_call_id, get_parent_call_id

ctx = get_run_context()   # RunContext | None
ctx.id                    # run ID (UUID7)
ctx.parent_id             # parent run ID for session chaining
ctx.platform_config       # PlatformConfig | None
ctx._trace                # Trace — all spans for this run
```

All context vars are concurrency-safe via `contextvars.ContextVar` — isolated per async task.

### `step_span(name, default=...)` — access step outputs in workflows

```python
# In workflow default params or when conditions:
output = get_run_context().step_span("fetch_data").output
```

Returns the `Span` for the named step. Raises `SpanNotFound` if missing and no default provided.

### `update_usage(key, value)`

```python
get_run_context().update_usage("my_api:calls", 1)
```

Propagates up the call stack. Usage accumulates in `OutputEvent.usage`.

### `emit(data)` — fire-and-forget custom DELTA events

```python
from timbal.state import emit  # no-op without a run context (unit tests)

get_run_context().emit({"kind": "ui-event", "event": "preview_ready", "url": "..."})
emit({"kind": "progress", "pct": 50})  # module-level convenience
```

Out-of-band event channel from anywhere inside a handler (including helpers deep in the call stack): wraps `data` in a `Custom` delta item (`item.type == "custom"`, `item.id` = current call id) and interleaves it with the current call's processed events. Foreground calls surface emissions on the parent event stream; detached background children surface them in their background log/transcript. Always ordered before that call's OUTPUT.

- Never passes through the collector — unlike a generator `yield`, it cannot alter the call's output or the persisted span.
- Thread-safe from `offload_blocking` / sync-generator executor threads (marshalled onto the owning loop).
- Fire-and-forget: no await, no backpressure, never raises; outside a run it's a silent no-op (`emit` module function) or log-and-drop (`RunContext.emit`).
- Zero cost when unused: the per-call sink is allocated on first `emit()`, not on every runnable invocation.
- Generator handlers: emits between yields surface at the next chunk boundary (or at completion, still before OUTPUT).
- Plain (non-generator) handlers: emits flush when the handler returns, still before OUTPUT. Not raced against the handler — Task-wrapping every tool/step would show up in the framework-overhead benches.

---

## Types

### Message

```python
from timbal.types.message import Message
from timbal.types.content import TextContent, ToolUseContent, ToolResultContent, FileContent

msg = Message(
    role="user",
    content=[TextContent(text="Hello"), FileContent(file=my_file)],
)
msg.collect_text()   # concatenate all TextContent.text
msg.to_anthropic_input()
msg.to_openai_chat_completions_input()
# Optional metadata (not sent to providers). Runtime control messages use:
# metadata={"source": "runtime", "kind": "background_task_completed"}
# Filter with msg.is_runtime() when painting human transcripts.
```

`dump()` caches each Message's serialized form (validated against `len(content)`). Reassigning a field (`msg.content = [...]`) drops the cache; editing a content block in place (`block.text = ...`) does not — call `invalidate_message_dump_caches(msg)` before the next dump, or serializing providers store the pre-edit text. Serializing providers store a span's `_memory_dump`, not `span.memory`: rewrite memory in place → re-dump it before saving.

### File

```python
from timbal.types.file import File

f = File.from_path("/path/to/doc.pdf")
f = File.from_url("https://...")
f = await File.from_upload(upload_obj)
```

Auto-detects MIME type. Serializes to base64 for LLM APIs.

### Content types
`TextContent`, `ToolUseContent`, `ToolResultContent`, `FileContent`, `ThinkingContent`, `CustomContent` — all in `timbal.types.content`.

---

## Built-in Tools

Large tool library in `python/timbal/tools/`. Import selectively:

```python
from timbal.tools import WebSearch, Bash, Edit, Write
from timbal.tools.slack import send_message
from timbal.tools.gmail import send_email
from timbal.tools.tavily import search
```

Full list: `python/timbal/tools/__init__.py`.

---

## Collectors

Collectors process event streams. The default (`TimbalCollector`) is used transparently via `.collect()`. You only interact with the collector system when building custom integrations.

```python
from timbal.collectors import BaseCollector, get_collector_registry

class MyCollector(BaseCollector):
    @classmethod
    def can_handle(cls, event): ...
    def process(self, event): ...
    def result(self): ...
```

Collectors are lazily loaded to avoid importing provider SDKs at module init.

---

## Key Patterns

### Structured output
```python
from pydantic import BaseModel

class Summary(BaseModel):
    title: str
    points: list[str]

agent = Agent(model="...", output_model=Summary)
result = await agent.collect(prompt="Summarise this...")
summary: Summary = result.output
```

### Streaming tokens
```python
from timbal.types.events import DeltaEvent
from timbal.types.events.delta import TextDelta

async for event in agent(prompt="Write a poem"):
    if isinstance(event, DeltaEvent) and isinstance(event.item, TextDelta):
        print(event.item.text_delta, end="", flush=True)
```

### Multi-step workflow with conditional skip
```python
workflow = (
    Workflow(name="pipeline")
    .step(validate_input)
    .step(
        process,
        when=lambda: get_run_context().step_span("validate_input").output["valid"],
        data=lambda: get_run_context().step_span("validate_input").output["data"],
    )
)
```

### Testing without API calls
```python
from timbal.core.test_model import TestModel

agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
result = await agent.collect(prompt="test")
assert result.status.code == "success"
```

### OTel observability
```python
from timbal.state.tracing.exporters import OTelExporter
from timbal.state.tracing.providers import JsonlTracingProvider
from pathlib import Path

async with OTelExporter(endpoint="http://localhost:4318") as exporter:
    provider = JsonlTracingProvider.configured(
        _path=Path("traces.jsonl"),
        _exporters=[exporter],
    )
    agent = Agent(model="...", tracing_provider=provider)
    result = await agent.collect(prompt="Hello")
# exporter.close() awaits all in-flight exports before exiting
```

---

## Testing Strategy

- Tests live under `python/tests/` mirroring the package (`core/`, `core/llm/`, `state/tracing/`, `collectors/`, …)
- All async tests use `pytest-asyncio` (mode=AUTO — no `@pytest.mark.asyncio` needed if configured)
- Use `TestModel` to avoid API calls in unit tests
- `tmp_path` pytest fixture for file-based provider tests
- A test must not be able to wait forever: every `await` on the network stack or another task gets a deadline (`test_voice_rtc.py` `_step`). Backstops: `faulthandler_timeout = 300` (`pyproject.toml`) prints every thread's stack for a test still running after 5 minutes, and the CI test job has `timeout-minutes: 60`
- Tests run in parallel (pytest-xdist) in CI and with `-n auto` locally: each worker is its own process and every worker must collect the same test ids, so a `parametrize` id must not depend on the process (`ids=repr` of an `object()` or of a value holding a timestamp breaks collection; `test_chat_session_durable.py` `_stable_id`), and a test must not share files, ports or global state with another test except through its own `tmp_path`
- Clocks: before Python 3.13, Windows' `time.monotonic()` / `time.time()` and asyncio's timers tick every 15.6 ms, so two events can get the same timestamp. Never order events by comparing their timestamps strictly: stamp them so they cannot tie (`VoiceSession._event_stamp`) or use a counter. A test deadline is a hang guard with headroom (a scenario that takes 0.2 s here can take seconds on a busy Windows runner), never a timing check. To find this class of bug on any OS, run tests with the clock in coarse ticks (`test_end_call.py` `_session_clock` does it for the voice session)
- CI (`.github/workflows/ci.yml`, planned by `scripts/ci_plan.py`) has two lanes. **Full**: every OS × Python 3.11–3.13, in the merge queue, on manual runs (`gh workflow run ci.yml --ref <branch> [-f os=windows-latest]`) and on pull requests until the merge queue is on. **Fast**: Ubuntu + Python 3.11 on pull requests into main once the repo variable `CI_MERGE_QUEUE=true`. Pull requests into `release/**` always run the full lane: GitHub's merge queue takes no branch pattern, so the `release` ruleset requires `CI result` without one and nothing else would run every OS before a backport lands. A PR, or a merge queue group (judged by everything it would merge), that changes nothing the tests read runs no tests. `CI result` is the one check to require. Each job runs the tests in parallel (one worker per core minus one), then the `serial` ones (`pytestmark = pytest.mark.serial`; none today) one at a time. A failed test is retried once (pytest-rerunfailures); one that passed only on retry is listed in the job summary and as a warning (`scripts/ci_flaky.py`): a flake to fix, never a reason to raise `--reruns`
- Test classes group related tests: `TestProviderName`, `TestFeature`
- `python/tests/guardrails/conftest.py` provides `StreamingTestModel`, which streams real
  `TextDelta`/`ThinkingDelta`/`ToolUse` items through the router — use it whenever a test
  depends on delta handling rather than just the final message
- `test_injection_corpus.py` is a regression fence for the injection pattern pack. Changes
  to the pack must keep it green; genuinely uncatchable attacks belong in `KNOWN_GAPS`
  (xfail) rather than being deleted
