# Working on Timbal

Timbal is a Python framework for agents, tools and workflows. A **run** is one execution. Each runnable call
in the run gets a **span**. A conversation links runs through `parent_id`. Start with the public call in
[Runnable](python/timbal/core/runnable.py) and follow `_stream` into the relevant handler.

[Earlier guide](https://github.com/timbal-ai/timbal/blob/a187c4c94967017b1dea68216bd13197755d32ca/CLAUDE.md)

## Commands

Run from the repository root. Python 3.11 is the minimum. Use Python 3.12 or newer for instruction counts.
The Python configuration and 120-character line length live in [pyproject.toml](pyproject.toml).

```sh
uv sync --dev
uv run pytest python/tests/core/test_agent.py -n auto
uv run pytest python/tests/core/test_agent.py::TestAgentCreation::test_minimal_agent
uv run ruff check
uv run ruff check --fix
uv run ruff format
uv run python benchmarks/instructions/gate.py --base origin/main
```

- Run the relevant test files first. Ask the owner before running the full suite (`uv run pytest -n auto`).
  Add `--cov=timbal --cov-report=term-missing` for coverage. Integration tests require `-m integration` and
  real services. The default selection excludes them.
- The [performance gate](.github/workflows/perf.yml) measures both revisions with the same interpreter,
  dependencies and harness. Any case over +1% fails. `uv run python benchmarks/instructions/count.py` prints
  counts for just this checkout.
- For the [3.0 consolidation](rfcs/3.0-performance.md), measure the affected workload before and after each change.
  Check the default path too. Record latency, peak allocations and relevant work such as writes or model calls.
  Compare against the fixed baselines at milestones. Run correctness tests alongside benchmarks.
- Keep tracing on. Compare equivalent workloads against pinned Mastra and LangGraph versions.
  Report differences in trace coverage, persistence and side effects alongside the timings.
- Check documentation offline with `uv run python scripts/audit_docs.py`. Register new pages in `docs/docs.json`.

### Branches and releases

Develop on `main` for 3.0. Nothing is published from it until 3.0. APIs can change there. Use merge commits
only and never force-push. Land changes on `main` first. Never commit directly to
a release branch. `scripts/backport.sh <pr> [<line>]` cherry-picks a merged PR and opens a backport PR.
Cut each new 2.x minor from the previous release branch. Versions come from tags. Follow
[RELEASING.md](RELEASING.md) for tagging and `scripts/release.sh <version>`.

## Repository layout

| Path | What lives here |
|---|---|
| `python/timbal/` | Python package with lazy exports in `__init__.py` and `core/__init__.py` |
| `python/tests/` | Tests by subsystem, shared fixtures in `conftest.py` |
| `cli/` and `tui/` | Command-line and terminal interfaces |
| `docs/` and `examples/` | User guides, API reference and example projects |
| `rfcs/` | Design proposals and trade-offs. Check status before assuming an API exists. |
| `benchmarks/` | [Benchmark guide](benchmarks/README.md), performance harnesses and results |
| `scripts/` and `.github/workflows/` | Code generation, checks, release tooling and CI |

Package paths below are relative to `python/timbal/`. Keep this guide short. Point to a feature's entry point
and tests. Explain implementation details beside the code and user-facing behaviour in `docs/`.

## Calling a runnable

`Agent`, `Workflow` and `Tool` share `Runnable`. Calling one returns a `TimbalCollector`. Iterate it for live
events or await its `collect()` for the root `OutputEvent`. This example runs offline.

```python
import asyncio

from timbal import Agent
from timbal.core import TestModel


async def main():
    agent = Agent(name="greeting", model=TestModel(responses=["Hello!"]), tracing_provider=None)
    result = await agent(prompt="Hi").collect()
    assert result.status.code == "success"
    assert result.output.collect_text() == "Hello!"


asyncio.run(main())
```

- `name` identifies the runnable in trace paths. `description` and the input schema describe it to the model.
  `default_params` accepts fixed or callable defaults. Call arguments take precedence. `pre_hook` and `post_hook`
  take no arguments and can read `get_run_context()`.
- `core/run_lifecycle.py` owns admission and final saves. `_spawn_background_task` handles new and live streams.
- `timeout` bounds one foreground call, including an agent's whole turn. The default is `None`. Use
  `offload_blocking=True` for blocking synchronous work. Detached tasks have their own timeouts.
- Each event has a `run_id`, `parent_run_id`, `path`, `call_id` and `parent_call_id`. Nested calls emit their own
  events. Filter by call or path when displaying an individual stream. See [events](docs/core-concepts/events.mdx).
- `StartEvent` opens a call. A `DeltaEvent.item` can carry text, thinking, tool input, block boundaries or custom
  data. Only read `item.text_delta` on a `TextDelta`. `GuardrailEvent`, `ApprovalEvent` and `InteractionEvent`
  report policy decisions or a request for input. See `types/events/` and `types/events/delta.py`.
- Check `OutputEvent.status.code` (`success`, `error`, `cancelled`, `timeout`, `blocked`) and `status.reason`
  before using `output`. The event also carries `input`, `error`, `usage`, `metadata`, `t0` and `t1`.
- `collectors/impl/timbal.py` collects the root result and pending requests. SDK-specific collectors are loaded
  lazily. See `collectors/base.py` and `collectors/registry.py` for `can_handle`, `process` and `result`.

## Core primitives

### Agent

[Agent](python/timbal/core/agent.py) runs a model, dispatches its tool calls and feeds results into the next
step. Construct it with `name` and `model`. Use `prompt=` for one message with automatic memory resolution,
or `messages=` to supply the history yourself. See the [agent guide](docs/agents/index.mdx).

- `system_prompt` accepts text, `SystemPrompt`, named sections or a sync or async callable. Named sections
  keep the root prompt stable across turns. See [dynamic prompts](docs/agents/dynamic.mdx).
- `tools` accepts callables, handler dictionaries, runnables and tool sets. `skills_path` loads skills with
  `skills_include` or `skills_exclude`. See `core/skill.py` and [skills](docs/agents/skills.mdx).
- `max_iter` defaults to 10. `on_max_iter` defaults to one final model call without tools. Options include
  `"stop"`, `"error"` and a callable. `stream_idle_timeout` bounds silence in a model stream (300 s by default).
- Set `max_tokens` for Anthropic. `temperature`, `model_params`, `api_key` and `base_url` configure requests.
  `provider_params` supplies provider options at call time. For a typed response, pass a Pydantic class as
  `output_model` and optionally `output_model_context`. See [structured output](docs/agents/structured-output.mdx).
- `delivery="text"` is the default. With `delivery="tool"` a root agent sends replies through `send_message`.
  Use the delivered messages for the transcript. The agent handles overrides in `_uses_tool_delivery`.
  In `core/delivery.py`, `in_send_order` controls publication and cleanup. `deliver_final` handles silence
  and checks fallback drafts with `_gate_draft`. `deliver_reply` screens replies from `on_max_iter`.
  In `core/commands.py`, `start_command` stores a marked call. `_AgentTurn.record_card` ties approvals
  and questions to it. `CommandRun.restore` keeps the call on pause. `reopen_command` retrieves it on resume.
  `ChatSession` reads the same marker for recovery. The agent streams events directly and forwards a stop
  before acting on it. See `python/tests/core/test_command_resume.py` and `test_delivery_tool.py`.
  `salience_tool=True` enables `mark_salient` on the root agent.
- In `core/prompt_sections.py`, `prepare_sections` adds updates before the memory snapshot.
  `_sections_untold` checks the prefix and surviving notes. After compaction, `PromptSections.refresh`
  rebuilds the prefix if an update was lost. The agent reapplies delivery and voice instructions.
  See `python/tests/core/test_prompt_sections.py`.
- `Agent.handler` starts with `_prepare_turn`. It calls the public `resolve_memory` hook through
  `_resolve_turn_memory`. After background completions and prompt updates, `snapshot_memory` captures the
  history. Input guardrails run before the handler reopens a command.
  `_turn_tools` checks peer messaging, salience and whether a turn might need tool search.
  `_AgentTurn.select_tools` keeps the current tools and providers even on a pause during search setup.
  `_resolve_step_tools` skips resolution at the iteration limit. Otherwise `core/tool_catalog.py` resolves
  once per step. Keep names and bindings for hidden tools and bind commands by identity.
  See `python/tests/core/test_step_tools.py`.
  `BuiltinTools.offer` reserves names for the turn. In `core/tool_search.py`, `plan_tool_search` separates
  the schemas offered to the model from the tools it can run. Keep client load order per agent path.
  `_score_tools` reads current schemas and descriptions on each search. Count a word once per field.
  Ignore words shared by all tools unless that removes every query word. Break ties in catalog order.
  Dispatch returns schemas in the search result. Only unwrap the actual dispatcher, even if a user
  tool has its usual name. See `python/tests/core/test_tool_search.py` and `test_tool_search_dispatch.py`.
  `StepTools` indexes executable tools and snapshots their result settings after search. Rebuild the
  index each step even if a dynamic catalog returns the same names.
  A shared tool can carry an injected guardrail runner. Preserve it when optimizing default settings.
  See `python/tests/core/test_agent_guardrails.py`.
  `_open_tool_batch` gives the hook the original calls, then resolves dispatch targets and delivery order.
  In `core/tool_execution.py`, `stream_tool` runs each child directly or in a worker.
  `stream_batch` merges concurrent calls and handles interruptions. Track each child by batch position.
  Provider IDs can repeat. Stamp the binding and result policy at START, before approval.
  For repeated IDs, `tool_calls.index_repeated` identifies each call before filtering or dispatch.
  Keep provider IDs in model history. Preserve `tool_call_index` in tool result message metadata.
  `resume.pending_calls` uses that position to exclude completed siblings. Ambiguous partial records
  cancel. Keep individual answers separate and tool-wide grants shared. See `test_repeated_pause.py`
  and `test_steer_now.py` in `python/tests/core/`.
  On interruption, `_AgentTurn.abandon` drops pending compaction and restores waiting calls.
  `_AgentTurn.close` closes the active stream before recovering partial output from its trace.
  See `test_command_resume.py` and `test_interrupted_between_steps.py` in `python/tests/core/`.
  `_max_iter_answer` applies the limit once per request, including across retries. A user notice lets
  the model answer without tools. An assistant message ends the turn. `_check_denials` consumes a pending
  denial for this agent's path and leaves sibling paths intact.
  In `core/turn_memory.py`, `append_memory` and `pop_memory` keep history and its serialized copy in sync.
  `_open_model_stream` prepares history and output checks for one request. `_compact_step_memory` refreshes
  stored history and prompt sections before request-only attachment limits. The turn owns background
  compaction even if setup fails. See `python/tests/core/test_background_compaction.py`.
  `core/model_events.py` handles interruption and redaction across blocks. Close before reading a partial answer.
  `_screen_model_answer` checks the reply. `_finish_model_answer` records usage. A correction costs a step.
  See `python/tests/core/test_agent_streams.py`.
  `_model_outcome` selects a new batch, correction, token retry, structured result or ordinary answer.
  A token retry raises the budget once without spending a step. See `python/tests/core/test_loop_controls.py`.
  Only new calls use `_prepare_model_batch` for deferred tools, the save before acting and peer send IDs.
  `prepare_deferred_calls` in `core/tool_search.py` checks which schemas the model has seen.
  In `core/tool_results.py`, `process_tool_event` handles direct completions for new calls, resumes
  and commands. Screen once before offload. Delivered commands retain the full screened reply.
  A pinned result stays whole.
  Forward guardrail events before the tool completion. See `python/tests/core/test_tool_result_offload.py`.
  `_select_batch_stop` handles cancellation immediately and prefers a lost claim to a pause.
  After siblings finish, `_raise_batch_stop` raises the selected stop. A fresh command stops at its first pause.

### Workflow

[Workflow](python/timbal/core/workflow.py) executes a directed acyclic graph. Chain
`Workflow(name=...).step(runnable, depends_on=..., when=..., while_=..., **kwargs)`. Unbound inputs become
workflow parameters. Independent steps run concurrently.

- Pass values or callables for step inputs. Read a previous result with
  `get_run_context().step_span("fetch").output`. Supply `default=` when a span may be missing.
- The dependency analyzer recognizes literal `step_span` references in resolvers and conditions. Use
  `depends_on=["fetch"]` for dynamic dependencies. See `state/dependency_analyzer.py` and `_step_dependencies`
  in `core/runnable.py`.
- `when` gates the first iteration. `while_` takes a positive count or a condition checked after each success.
  Parameters resolve once. Each iteration has its own span and `step_span` returns the latest.
  See [control flow](docs/workflows/control-flow.mdx).
- `core/_workflow_resume.py` verifies progress. Route resumes to a compatible worker even on rollback.
  See [resuming](docs/human-in-the-loop/resuming.mdx).

### Tool and ToolSet

[Tool](python/timbal/core/tool.py) wraps a handler. Type hints and docstrings supply its schema and description.
An agent wraps plain functions automatically. Use `Tool(name=..., handler=...)` to configure `requires_approval`,
`read_only`, `interruptible`, `defer_loading`, `result_limit` or `pin_result`. Mark a tool `read_only=True` only
when it has no external side effects. Integrations are exported from `tools/__init__.py`.

- A `ToolSet` resolves tools asynchronously at runtime. Give distinct backends distinct, stable names.
  See `core/tool_set.py` and `_tell_alike_sets_apart` in `core/tool_catalog.py`.
- `tool_search="auto"` uses native discovery when supported and client search otherwise. `"client"` loads
  matches through `search_tools`. `"dispatch"` returns schemas and calls matches via `call_tool`. `"off"` loads
  all tools. See [tool configuration](docs/agents/tools.mdx) and `python/tests/core/test_tool_search_dispatch.py`.
- Set `command` on a tool, agent or workflow to invoke it from a [slash command](docs/agents/commands.mdx)
  without a model call. The approval gate still applies.

### MCPServer

[MCPServer](python/timbal/core/mcp.py) is a `ToolSet`. Import it from `timbal.core`. Use `transport="stdio"`
with `command`, `args`, `env` or `transport="http"` with `url`, `headers`, `auth`. A named server exposes
`name__tool`. `service="api"` resolves the project endpoint and caller per run.

- `connect_timeout` covers setup. `timeout` and `tool_timeouts` bound requests. A standalone connection belongs
  to one event loop at a time. Await `server.close()` there. Construct servers after fork.
- `approval` selects gated tools. `elicitation` allows server questions. `sampling_model` handles sampling.
  `provenance` controls call metadata. See [MCP configuration and lifecycle](docs/agents/mcp.mdx).
- `mcp.py` owns the loop. See `mcp_transport.py`, `mcp_requests.py`, `mcp_schemas.py` and
  `mcp_connections.py`. Test MCP 1.x changes with `python/tests/core/test_mcp*.py`.

## Model routing and data

- Use `provider/model` IDs. Edit `models.yaml` and run `uv run python scripts/generate_models.py` to refresh
  the `Model` literal in `core/models.py`. That module also exposes `get_context_window`. Check
  `core/llm/effort.py` for reasoning effort and `scripts/audit_models.py` for catalog checks.
- `core/llm/router.py` dispatches through the registry and clients to `messages.py`, `chat_completions.py` or
  `responses.py`. Retry logic lives in `core/llm/retry.py`. Test adapters under `python/tests/core/llm/`.
- `FallbackModel(*models, fallback_on=...)` can switch before the first streamed chunk. Shared credentials,
  endpoint and provider options apply only to the primary provider. Use `ModelEntry` for explicit overrides.
  See `core/fallback_model.py` and the [model guide](docs/models/overview.mdx).
- `types/message.py` holds `Message(role=..., content=[...])`. Blocks in `types/content/` represent text,
  files, thinking, tool calls and results. Use `collect_text()` for visible text and `is_runtime()` to
  distinguish runtime notes. `types/file.py` handles `File.from_path`, `File.from_url` and `File.from_upload`.
- `utils/serialization.py` caches message dumps. Prefer replacing content. After editing a block in place,
  call `invalidate_message_dump_caches(message)` before persisting. Provider-specific media conversion
  belongs in the adapter. See `move_tool_result_media` in `core/llm/chat_completions.py`.

## Context, memory and tracing

[RunContext](python/timbal/state/context.py) carries state across a run. From `timbal.state` use
`get_run_context()`, `get_call_id()` and `get_parent_call_id()`. The context's `id` identifies the run.
`parent_id` points to an earlier run, while `parent_call_id` links calls within this run.

- `ctx._trace` maps call IDs to spans. `await ctx.get_session()` loads session data. `ctx.trigger` records why
  the run started. `ctx.update_usage(key, value)` propagates usage. `ctx.on_end(hook)` registers cleanup.
  `emit(data)` sends a custom delta independently of the handler's result.
  See [context](docs/core-concepts/context.mdx).
- `core/memory.py` loads a stored history or rebuilds interrupted turns from up to eight earlier traces.
  A stored empty list is complete. Explicit messages replace the past even if cleaning removes them all.
  Skip the placeholder prompt on resume. In `assemble_history`, adjust the measured prefix while cleaning.
  Invalidate cached dumps after nested edits. See `python/tests/core/test_history_reconstruction.py`,
  `python/tests/core/test_history_assembly.py` and `python/tests/utils/test_history_dump.py`.
- An override of `Agent.resolve_memory` normally awaits `super().resolve_memory()` first. Check
  `_previous_memory`, `_synthesize_missing_tool_results` and `python/tests/core/test_resolve_memory_override.py`
  when changing [history loading](docs/agents/memory.mdx). In `core/resume.py`, `pending_calls` matches
  only the latest assistant batch. Compaction can reuse `last_assistant` within the same check. Read
  history again after hooks or new results. See `python/tests/core/test_pending_calls.py`.
- On a fresh prompt, `_synthesize_missing_tool_results` delegates to `core/turn_memory.py`'s `repair_history`.
  Preserve recorded results in order, keep interruption notices outside the measured prefix and use client
  call positions for shared IDs. Leave approvals and `suspend()` questions for the resume path.
  See `python/tests/core/test_tool_result_pairing.py`.
- `tool_result_limit` reduces a result when it is produced. `ToolResultLimit` uses `Spill` with a store or
  `Truncate`. `read_offloaded` retrieves spilled content. `attachment_limit` bounds text attachments per request.
  See `core/tool_result_offload.py` and `core/attachment_limit.py`.
- `memory_compaction` runs one strategy or a list at `memory_compaction_ratio` (default 0.75). Strategies include
  `compact_tool_results`, `keep_last_n_turns` and `summarize`. A lower `memory_compaction_prepare_ratio` opts into
  background preparation. See `core/memory_compaction.py` and [compaction](docs/agents/memory-compaction.mdx).
- `core/context_usage.py` tracks the latest model call that reported context tokens. Its measurement
  covers a prefix of history. Estimate the rest, including new tool results. Update the boundary when
  repair, cleaning or compaction changes the prefix. See `python/tests/core/test_context_usage.py`.
- `core/memory.py` makes one decision per history between model calls. Count the complete request.
  Keep the last assistant message and its results out of inline compaction during resume and between
  calls. A strategy may edit the list it returns. After waiting for a stale summary, check the current
  token measurement and trace again. See `python/tests/core/test_compaction_boundary.py` and
  `python/tests/core/test_protected_compaction.py`.
- `core/memory_compaction.py` runs the same ordered strategies inline and in the background.
  Only background passes move synchronous work to a worker thread. Keep agent defaults for
  `summarize()` local to each call. Two agents can share a strategy but use different transcript
  stores. Check both cases in `python/tests/core/test_memory_compaction.py`.
- `core/background_compaction.py` starts or reuses one worker per session and passes summaries between turns.
  Check the live history before use. Consume a summary once per run and agent path. A successor
  can use it before the trace write finishes. After cancellation, keep a running worker’s slot until it returns.
  See `python/tests/core/test_background_compaction.py`.
- Pass a provider **class** as `tracing_provider`. Omit it for automatic selection or use `None` to disable.
  `InMemoryTracingProvider` is process-local. JSONL, SQLite and platform providers persist traces.
  `SqliteTracingProvider.configured(path=path)` creates an isolated subclass.
- In `state/tracing/providers/base.py`, `put` redacts, stores and exports. Implement `_store` and `get` for
  new providers. Preserve span start order and distinguish missing traces from read failures in `get_strict`.
  `state/tracing/exporters/otel.py` sends OTLP over HTTP. Await `exporter.close()` to drain it.
- `state/tracing/uploads.py` controls `sync`, `buffered` and `end` durability. The platform buffers by default.
  With `store_before_acting`, a buffered agent awaits a save before a batch containing a write-capable tool.
  `ChatSession._turn_provider` sets this for the buffered providers it configures. The platform cache, run paths,
  projections, deltas and size limits live in `state/tracing/providers/platform.py`.
  Use [one writer loop](docs/core-concepts/tracing.mdx#save-order) per run.
  See [platform storage](rfcs/platform-trace-storage.md).

## Approvals and guardrails

- `requires_approval` gates a runnable before its handler. `suspend(payload)` asks inside a handler. Resuming
  reruns the handler from the start, so ask before a non-idempotent action. On the new call pass
  `parent_id=paused.run_id` and either `resume={approval_id: True}` or `resume={interaction_id: answer}`.
- Read `pending_approvals` and `pending_interactions` from the collected output's metadata. A denial is a
  decision on one call. `Cancel` ends the run. A session grant can cover subsequent calls. See
  [approval gates](docs/human-in-the-loop/approval-gates.mdx) and [resume](docs/human-in-the-loop/resuming.mdx).
- Memory (one process), JSONL (one writer) and SQLite claim approvals and answers. Check other providers.
  `core/approval.py` applies decisions. `state/__init__.py` handles `suspend`. On a second setup pause,
  `state/pending.py` keeps the original bindings and claim keys. See `test_pending_batch.py`.
- `core/approval_reviewer.py` handles `approval_reviewer`.
  `max_consecutive_denials` defaults to 3 per streak. `max_denials_window=(denied, calls)` spans session turns.
  `core/tool_policy.py` restricts available tools. In `core/resume.py`, `note_pause` snapshots bindings before
  each card and on close. `PauseBatch` reuses built-in names within one batch. Keep each snapshot independent.
  `paused_calls` checks history after memory resolution. Keep unreadable parents distinct from
  legacy parents without bindings. `check_calls` retires refused answers before dispatch. `carry_peer_ids`
  preserves pending peer sends. Ordinary calls and `commands._can_resume_command` use `resume_bindings` and
  `matches_binding` in `core/tool_calls.py`. Run
  `python/tests/core/test_paused_call_binding.py`, its overrides and `test_approval_double_resume.py`.
- `guardrails/` contains the runner, presets, built-ins and rubric grading. Stages include `input`, `model_step`,
  `model_output`, `tool_args` and `tool_result`. `guardrail_mode="shadow"` records decisions without enforcement.
  `_ModelGuardrails` checks one stream of visible text across block IDs and separate thinking streams.
  `StreamScrubber` carries block boundaries through each rail. Check live output, buffered replay and
  saved history together in `python/tests/guardrails/test_streaming.py`.
  `max_guardrail_retries` bounds rewrites. Use `check_guardrails` to exercise a stage in isolation.
- A changed waiting input stops the agent with `resume_input_changed`.
  See [trace redaction](docs/agents/guardrails.mdx).

## Conversations, background work and voice

- [ChatSession](docs/agents/chat-sessions.mdx) runs a foreground agent across turns. Use `send`, `events`,
  `resume`, `interrupt` and `wake`. `busy_mode`, `collect_window` and per-message `options` control scheduling.
  In `core/chat_session.py` start with `_serve_turns` and `_run_turn`. `Agent.steering` controls mid-turn input.
  `_CuttableModelEvents` handles immediate interruptions. Close the stream before `_record_cut_answer`.
  `_steer` resets `_AgentTurn.steered` after each cut, answer or batch. Only user input kept in history
  restores tools and resets the step budget. See `python/tests/core/test_steer_now.py`.
- `state/chat_store.py` persists sessions. In `core/` see `chat_ownership.py`, `chat_inbox.py`,
  `chat_snapshot.py`, `chat_saves.py` and `chat_recovery.py`. Follow `_note_dispatch`, `_write_ahead`
  and `_recover`. SQLite startup uses `_ParentRead`. Routes live in `server/chat.py`.
  Tests in `python/tests/` include `core/test_chat_session_{durable,crash_points,inbox}.py`,
  `core/test_chat_message_options.py` and `server/test_chat_{durable,inbox}_http.py`.
- `background_mode="always"` detaches a child. `"auto"` allows handoff with `collector.background()` while the
  stream is consumed. `state/background.py` owns task records, logs, cancellation, progress and session events.
  Use `message_background_task` to steer a running background agent. `background_timeout` bounds elapsed time
  and `background_stall_timeout` bounds silence. `background_transcript_tool` exposes the task log to the agent.
  See [background tasks](docs/agents/background-tasks.mdx) for timeouts, retention and `on_background_cancel`.
- `core/session_scheduler.py` coordinates follow-up work. `core/continuation.py` drives `stream_until_idle`.
  `core/peers.py` provides `AgentDirectory` and `RemotePeer` for [peer messaging](docs/agents/peers.mdx).
- `VoiceSession(agent, stt, tts, ...)` in `voice/session.py` runs spoken turns. See `voice/config.py` for
  `VoiceConfig`, `voice/providers.py` for speech interfaces, `voice/turn_detection.py` for turn boundaries,
  `voice/playback.py` for playback and `core/speculative_gate.py` for tool execution during speculation.
  Start with [voice configuration](docs/voice/configuration.mdx) and `python/tests/voice/test_chat_and_call.py`.

## Other entry points

- [Server reference](python/timbal/server/README.md) covers HTTP, SSE, chat, voice and telephony. Start at
  `server/http.py`, `server/jobs.py`, `server/voice.py` or `server/rtc.py`. Platform clients live in `platform/`.
- [Code generation](python/timbal/codegen/README.md) lives in `codegen/`. `evals/` contains the runner,
  CLI and reporters. See [evals](docs/evals/index.mdx).

## Testing rules

- Mirror the package under `python/tests/`. Group related cases in `TestFeature` classes. Pytest-asyncio uses
  auto mode. Use `TestModel(responses=[...])` or `TestModel(handler=...)` in offline tests. When deltas matter,
  use `StreamingTestModel` from `python/tests/guardrails/conftest.py`.
- Isolate files with `tmp_path` and avoid shared ports and global state. Every xdist worker must collect
  identical test IDs. Avoid timestamps and object addresses in parameter IDs. `outside_any_run` clears ambient
  context. `close_test_databases` closes SQLite handles. See [shared fixtures](python/tests/conftest.py).
- Put a deadline on waits for network I/O or another task. Wait for an event or predicate. Avoid fixed sleeps
  and tick counts. Install faults before the operation they target. Give deadlines headroom on busy runners.
  `loop_watchdog` diagnoses event-loop stalls. `faulthandler_timeout` dumps stacks after 300 seconds.
- Coarse clocks can give two events the same timestamp, especially on Windows. Use counters or explicitly
  controlled clocks for ordering. Reuse a database within a test instead of creating one per iteration.
- After changing session tests, run them with `TIMBAL_TEST_SLOW_IO=0.08` and `0.25`, also with
  `TIMBAL_TEST_SLOW_IO_JITTER=1`. `TIMBAL_TEST_SLOW_IO_SEED` reproduces jitter. Account for `slow_io_s()`
  in bounds for stores that respond. Keep hung-store tests bounded.
- Keep `python/tests/guardrails/test_injection_corpus.py` green. Document genuinely uncatchable cases as
  expected failures in `KNOWN_GAPS` and retain their inputs.
- [CI](.github/workflows/ci.yml) runs parallel tests then `serial` tests separately. [The planner](scripts/ci_plan.py)
  defines the fast lane, full Python 3.11–3.13 matrix and paths that skip tests. `CI result` is the required
  check. Investigate tests that pass only on retry (`scripts/ci_flaky.py`). Do not increase reruns to hide flakes.
