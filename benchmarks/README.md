# Timbal — Benchmarks

Framework overhead benchmarks. Each subdirectory targets a specific framework or
internal optimization, and contains scripts, raw results, and methodology notes.

For end-to-end timings with real OpenAI and Anthropic calls, see the
[live HTTP server benchmark](live_http/README.md). Live calls are opt-in and billable.

## Philosophy

The framework comparisons measure **pure framework overhead** — what the framework costs on top
of the actual work. Handlers are trivial (e.g. `return a + b`, `asyncio.sleep(0.001)`)
so results isolate the machinery: parameter resolution, context management, tracing,
event construction, serialization.

**Observability is always included on both sides.** A bare-framework comparison is
misleading — nobody ships without tracing in production. Competing frameworks are
benchmarked with their standard observability layer, with HTTP export mocked to isolate
the in-process cost. Timbal's tracing is built-in and always on.

## Setup

Timbal itself must be installed in the environment. From the repo root:

```bash
uv sync --dev
```

Each benchmark subdirectory also requires the framework it benchmarks. Install those
before running — see the subdirectory README for the exact command. For example:

```bash
# LangChain benchmarks
uv pip install langchain-core langsmith langgraph

# CrewAI benchmarks
uv pip install crewai agentops

# Agno benchmarks
uv pip install agno

# OpenAI Agents SDK benchmarks
uv run --with openai-agents --with 'openai>=2.26,<3' python benchmarks/openai_agents/bench_agent.py --quick
uv run --with openai-agents --with 'openai>=2.26,<3' python benchmarks/openai_agents/bench_handoff.py --quick
uv run --with openai-agents --with 'openai>=2.26,<3' python benchmarks/openai_agents/bench_agent_as_tool.py --quick

# Google ADK benchmarks
uv run --with google-adk python benchmarks/google_adk/bench_agent.py --quick
uv run --with google-adk python benchmarks/google_adk/bench_transfer.py --quick
uv run --with google-adk python benchmarks/google_adk/bench_callbacks.py --quick

# Mastra benchmarks (TypeScript — needs Node >= 20)
cd benchmarks/mastra && npm install && cd ../..
uv run python benchmarks/mastra/bench_agent.py --quick
uv run python benchmarks/mastra/bench_workflow.py --quick

# Runtime calibration: LangGraph Python vs LangGraph.js (needs Node >= 20)
cd benchmarks/langgraph_js && npm install && cd ../..
uv run --no-sync --with langgraph --with langchain-core python benchmarks/langgraph_js/bench_agent.py --quick
uv run --no-sync --with langgraph --with langchain-core python benchmarks/langgraph_js/bench_workflow.py --quick
```

The framework comparisons above use simulated LLM calls and require no API keys.
OpenAI Agents SDK is the one exception to the simple `uv run python ...` command shape:
its current release requires `openai>=2.26,<3`, so use the `uv run --with ...` command
shown above instead of relying on the repo's locked `openai` version.

## Running benchmarks

```bash
# Quick mode — fewer iterations, useful for sanity-checking
uv run python benchmarks/<dir>/bench_<name>.py --quick

# Full mode — more iterations, stable percentiles, results worth keeping
uv run python benchmarks/<dir>/bench_<name>.py
```

For OpenAI Agents SDK specifically:

```bash
# Quick mode
uv run --with openai-agents --with 'openai>=2.26,<3' python benchmarks/openai_agents/bench_agent.py --quick
uv run --with openai-agents --with 'openai>=2.26,<3' python benchmarks/openai_agents/bench_handoff.py --quick
uv run --with openai-agents --with 'openai>=2.26,<3' python benchmarks/openai_agents/bench_agent_as_tool.py --quick

# Full mode
uv run --with openai-agents --with 'openai>=2.26,<3' python benchmarks/openai_agents/bench_agent.py
uv run --with openai-agents --with 'openai>=2.26,<3' python benchmarks/openai_agents/bench_handoff.py
uv run --with openai-agents --with 'openai>=2.26,<3' python benchmarks/openai_agents/bench_agent_as_tool.py
```

For Google ADK specifically:

```bash
# Quick mode
uv run --with google-adk python benchmarks/google_adk/bench_agent.py --quick
uv run --with google-adk python benchmarks/google_adk/bench_transfer.py --quick
uv run --with google-adk python benchmarks/google_adk/bench_callbacks.py --quick

# Full mode
uv run --with google-adk python benchmarks/google_adk/bench_agent.py
uv run --with google-adk python benchmarks/google_adk/bench_transfer.py
uv run --with google-adk python benchmarks/google_adk/bench_callbacks.py
```

## What to look at

- **p50 latency** — steady-state single-call cost
- **burst p50/p95** — behavior under concurrent load
- **memory per run** — allocations per invocation (tracemalloc, not RSS)
- **throughput at c=10** — ops/s with a realistic concurrency level

p99 numbers tend to be noisy in short runs and are shown for completeness, not as
headline figures.

## Codebase size

The core framework — `core`, `state`, `types`, `collectors`, and supporting modules — is **~10k lines** of Python (comments and blank lines excluded). That includes the agent engine, workflow DAG, tracing providers, event system, and all type definitions. It does not include code generation (~4k) or the evals harness (~3k), which are optional add-ons. The built-in tool library is excluded from all counts — tools are almost always a separate package for other frameworks, so including them would skew comparisons.

Total framework (excluding tools): **~17k lines**. For context, we'll be comparing this against LangChain/LangGraph, CrewAI, Agno, and PydanticAI. Spoiler: they're substantially larger for equivalent functionality.

### Test coverage

| Module       | Source | Tests  | Ratio  |
|--------------|-------:|-------:|-------:|
| core         |  ~3.6k | ~14.5k |  4.0×  |
| codegen      |  ~3.7k |  ~7.2k |  1.9×  |
| state        |  ~1.7k |  ~3.3k |  1.9×  |
| collectors   |  ~1.2k |  ~1.8k |  1.5×  |
| types        |  ~1.7k |  ~1.0k |  0.6×  |
| server       |  ~0.3k |  ~1.2k |  4.0×  |
| platform     |  ~0.4k |  ~0.7k |  1.8×  |
| utils        |  ~0.5k |  ~0.4k |  0.8×  |

Total: **~17k lines of source**, **~30k lines of tests**.

`core` and `server` are the most thoroughly tested (4× test-to-source). `types` is relatively under-tested because the types are simple data containers exercised indirectly through core tests.

## File handling

Timbal's `File` type is a single class that accepts any source — local path, URL, raw
bytes, or data-URL — and handles everything automatically: MIME detection, lazy loading,
async concurrent downloads, file validation, and transparent conversion to each LLM
provider's format. One line of code, works everywhere:

```python
agent = Agent(model="anthropic/claude-sonnet-4-6", ...)
result = await agent(prompt=[File.validate("https://example.com/report.pdf"), "Summarize this"]).collect()
```

No other framework we benchmark against offers anything comparable:

| Feature | Timbal | CrewAI | Pydantic-AI | LangChain | Agno |
|---------|:------:|:------:|:-----------:|:---------:|:----:|
| Unified File type (path/URL/bytes/data-URL) | **yes** | partial | no | no | no |
| Works across all providers transparently | **yes** | yes | no | no | no |
| Auto-detect MIME type | **yes** | partial | partial | no | no |
| Async concurrent downloads | **yes** | no | no | no | no |
| Lazy loading from URL | **yes** | no | partial | no | no |
| File validation before LLM call | **yes** | no | no | no | no |
| Format transformations (PDF → images) | **yes** | no | no | no | no |

**LangChain** has no File type at all — you manually build provider-specific dicts.
**Agno** has an `Image` class for images only; no PDFs, docs, or MIME detection.
**Pydantic-AI** fragments files into separate types (`ImageUrl`, `AudioUrl`,
`BinaryContent`, etc.) and requires manual `media_type` for local files.
**CrewAI** is the closest with a `File` class and auto-detection, but lacks async
loading, validation, lazy URL loading, and format transformations.

Timbal's file pipeline: store the source lazily → batch-preload all files concurrently
via a shared `httpx.AsyncClient` (connection reuse) → validate (PIL for images, fitz
for PDFs) → convert to the target provider's format automatically. Zero boilerplate,
zero provider-specific code in user land.

## Subdirectories

| Directory | What it compares | Status |
|-----------|-----------------|--------|
| `instructions/` | Bytecode instructions per run, this checkout vs a base revision — load-independent, the CI perf gate | stable |
| `timeout/` | Foreground timeout disabled vs enabled — token-like streaming overhead | stable |
| `langchain/` | Timbal vs LangGraph + LangSmith — agents and DAG workflows | stable |
| `crewai/` | Timbal vs CrewAI + AgentOps — multi-agent pipelines | stable |
| `agno/` | Timbal vs Agno — agents, workflows, fan-out | WIP |
| `pydantic/` | Timbal vs PydanticAI/Pydantic Graph + Logfire — agents, graph-style workflows, control flow | WIP |
| `openai_agents/` | Timbal vs OpenAI Agents SDK - agents, handoffs, agent-as-tool | WIP |
| `google_adk/` | Timbal vs Google ADK - agents, sub-agent transfer, callbacks | WIP |
| `mastra/` | Timbal vs Mastra (TypeScript) — cross-language: agents and DAG workflows, each in its native runtime; includes a raw Vercel AI SDK baseline | WIP |
| `langgraph_js/` | Runtime calibration: LangGraph Python vs LangGraph.js — same framework on CPython and V8, isolating the runtime factor for all cross-language tables | WIP |
| `rust/` | Timbal (Python) vs timbal-rs (Rust) — same agent loop, native runtimes | WIP |

**Coming next:** deeper Google ADK orchestration benchmarks.

Have a framework you'd like to see benchmarked? Open an issue or send a PR — we're happy to add more.

Raw benchmark outputs are stored in `<dir>/results/` after full-mode runs.
