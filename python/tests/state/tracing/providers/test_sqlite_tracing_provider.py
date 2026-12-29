import asyncio
import json
import sqlite3
import sys

import pytest
from timbal.state.context import RunContext
from timbal.state.tracing.providers.base import Exporter, TracingProvider
from timbal.state.tracing.providers.sqlite import SqliteTracingProvider
from timbal.state.tracing.span import Span
from timbal.state.tracing.trace import Trace

# Windows refuses to delete a file a connection has open: a database cannot disappear under one there.
unix_only_deletion = pytest.mark.skipif(sys.platform == "win32", reason="an open file cannot be deleted on Windows")


def _make_run_context(provider, run_id: str, parent_id: str | None = None) -> RunContext:
    """Create a minimal RunContext with a populated trace."""
    ctx = RunContext(tracing_provider=provider)
    object.__setattr__(ctx, "id", run_id)
    object.__setattr__(ctx, "parent_id", parent_id)
    span = Span(path="test.step", call_id="c1", parent_call_id=None, t0=0, t1=10)
    span._input_dump = {"x": 1}
    span._output_dump = {"result": 2}
    span._memory_dump = None
    span._session_dump = None
    ctx._trace["c1"] = span
    return ctx


class TestTracingProviderConfigured:
    """Tests for the base-class configured() factory (exercised via SqliteTracingProvider)."""

    def test_returns_a_subclass(self):
        sub = SqliteTracingProvider.configured()
        assert issubclass(sub, SqliteTracingProvider)
        assert issubclass(sub, TracingProvider)

    def test_sets_class_level_attributes(self, tmp_path):
        from pathlib import Path
        sub = SqliteTracingProvider.configured(_path=Path("my.db"), _lock=None)
        assert sub._path == Path("my.db")
        assert sub._lock is None

    def test_does_not_mutate_original(self):
        from pathlib import Path
        original_path = SqliteTracingProvider._path
        SqliteTracingProvider.configured(_path=Path("other.db"))
        assert SqliteTracingProvider._path == original_path

    def test_two_subclasses_are_independent(self):
        from pathlib import Path
        a = SqliteTracingProvider.configured(_path=Path("a.db"))
        b = SqliteTracingProvider.configured(_path=Path("b.db"))
        assert a._path == Path("a.db")
        assert b._path == Path("b.db")

    def test_subclass_name_preserved(self):
        sub = SqliteTracingProvider.configured()
        assert sub.__name__ == "SqliteTracingProvider"

    def test_subclass_inherits_methods(self):
        sub = SqliteTracingProvider.configured()
        assert hasattr(sub, "put")
        assert hasattr(sub, "get")
        assert hasattr(sub, "configured")


class TestExporter:
    @pytest.mark.asyncio
    async def test_exporter_called_after_store(self, tmp_path):
        calls = []

        class RecordingExporter(Exporter):
            async def export(self, run_context):
                calls.append(run_context.id)

        provider = SqliteTracingProvider.configured(
            _path=tmp_path / "traces.db",
            _exporters=[RecordingExporter()],
        )
        await provider.put(_make_run_context(provider, "run-1"))

        assert calls == ["run-1"]
        assert (tmp_path / "traces.db").exists()

    @pytest.mark.asyncio
    async def test_multiple_exporters_all_called(self, tmp_path):
        calls = []

        class RecordingExporter(Exporter):
            def __init__(self, name):
                self.name = name

            async def export(self, run_context):
                calls.append(self.name)

        provider = SqliteTracingProvider.configured(
            _path=tmp_path / "traces.db",
            _exporters=[RecordingExporter("a"), RecordingExporter("b")],
        )
        await provider.put(_make_run_context(provider, "run-1"))

        assert calls == ["a", "b"]

    @pytest.mark.asyncio
    async def test_exporter_exception_does_not_break_run(self, tmp_path):
        class BrokenExporter(Exporter):
            async def export(self, run_context):
                raise RuntimeError("exporter blew up")

        provider = SqliteTracingProvider.configured(
            _path=tmp_path / "traces.db",
            _exporters=[BrokenExporter()],
        )
        await provider.put(_make_run_context(provider, "run-1"))
        assert (tmp_path / "traces.db").exists()

    @pytest.mark.asyncio
    async def test_exporter_receives_run_context(self, tmp_path):
        received = []

        class CapturingExporter(Exporter):
            async def export(self, run_context):
                received.append((run_context.id, list(run_context._trace.keys())))

        provider = SqliteTracingProvider.configured(
            _path=tmp_path / "traces.db",
            _exporters=[CapturingExporter()],
        )
        await provider.put(_make_run_context(provider, "run-42"))

        assert received == [("run-42", ["c1"])]

    @pytest.mark.asyncio
    async def test_no_exporters_by_default(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
        await provider.put(_make_run_context(provider, "run-1"))
        assert (tmp_path / "traces.db").exists()

    @pytest.mark.asyncio
    async def test_exporters_isolated_between_providers(self, tmp_path):
        calls = []

        class RecordingExporter(Exporter):
            async def export(self, run_context):
                calls.append(run_context.id)

        provider_a = SqliteTracingProvider.configured(
            _path=tmp_path / "a.db",
            _exporters=[RecordingExporter()],
        )
        provider_b = SqliteTracingProvider.configured(_path=tmp_path / "b.db")

        await provider_a.put(_make_run_context(provider_a, "run-a"))
        await provider_b.put(_make_run_context(provider_b, "run-b"))

        assert calls == ["run-a"]


class TestSqliteTracingProviderPut:
    @pytest.mark.asyncio
    async def test_creates_db_and_writes_record(self, tmp_path):
        path = tmp_path / "traces.db"
        provider = SqliteTracingProvider.configured(_path=path)
        ctx = _make_run_context(provider, "run-1")

        await provider.put(ctx)

        assert path.exists()
        child = _make_run_context(provider, "child", parent_id="run-1")
        trace = await provider.get(child)
        assert isinstance(trace, Trace)
        assert trace["c1"].call_id == "c1"

    @pytest.mark.asyncio
    async def test_multiple_runs_coexist(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
        for i in range(3):
            await provider.put(_make_run_context(provider, f"run-{i}"))

        for i in range(3):
            trace = await provider.get(_make_run_context(provider, "child", parent_id=f"run-{i}"))
            assert trace is not None

    @pytest.mark.asyncio
    async def test_parent_id_is_stored(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
        await provider.put(_make_run_context(provider, "child", parent_id="parent"))

        import sqlite3
        conn = sqlite3.connect(str(tmp_path / "traces.db"))
        row = conn.execute("SELECT parent_id FROM runs WHERE run_id = 'child'").fetchone()
        conn.close()
        assert row[0] == "parent"

    @pytest.mark.asyncio
    async def test_raises_without_path(self):
        provider = SqliteTracingProvider.configured()
        ctx = _make_run_context(provider, "run-x")
        with pytest.raises(RuntimeError, match="_path is not set"):
            await provider.put(ctx)

    @pytest.mark.asyncio
    async def test_two_providers_write_to_separate_files(self, tmp_path):
        provider_a = SqliteTracingProvider.configured(_path=tmp_path / "a.db")
        provider_b = SqliteTracingProvider.configured(_path=tmp_path / "b.db")

        await provider_a.put(_make_run_context(provider_a, "run-a"))
        await provider_b.put(_make_run_context(provider_b, "run-b"))

        trace_a = await provider_a.get(_make_run_context(provider_a, "c", parent_id="run-a"))
        trace_b = await provider_b.get(_make_run_context(provider_b, "c", parent_id="run-b"))
        assert trace_a is not None
        assert trace_b is not None
        # Cross-provider isolation
        assert await provider_a.get(_make_run_context(provider_a, "c", parent_id="run-b")) is None

    @pytest.mark.asyncio
    async def test_concurrent_puts_no_corruption(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")

        await asyncio.gather(*[
            provider.put(_make_run_context(provider, f"run-{i}"))
            for i in range(20)
        ])

        for i in range(20):
            trace = await provider.get(_make_run_context(provider, "c", parent_id=f"run-{i}"))
            assert trace is not None, f"run-{i} missing after concurrent writes"


class TestSqliteTracingProviderGet:
    @pytest.mark.asyncio
    async def test_history_follows_span_sequence_after_rewrites(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "spans.db")
        parent = _make_run_context(provider, "parent", parent_id="earlier")
        # Repeated model calls share a path. Their IDs sort in the opposite order.
        for i, call_id in enumerate(("z", "a")):
            span = Span(path="test.step.llm", call_id=call_id, parent_call_id="c1", t0=i, t1=i + 1)
            span._input_dump = {"messages": ["history 🌍\n" * 2048, {"turn": i}]}
            parent._trace[call_id] = span
        await provider.put(parent)

        # A late update can change physical row order without changing span sequence.
        revised = parent._trace.pop("z")
        revised._input_dump["messages"].append("revised")
        parent._trace["z"] = revised
        await provider.put(parent)
        child = _make_run_context(provider, "child", parent_id="parent")
        trace = await provider.get_strict(child)
        assert trace.parent_id == "earlier"
        assert [span.call_id for span in trace.as_records()] == ["c1", "z", "a"]
        assert [span.input for span in trace.get_path("test.step.llm")] == [
            parent._trace[call_id]._input_dump for call_id in ("z", "a")
        ]

    @pytest.mark.asyncio
    async def test_returns_none_when_db_missing(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "nonexistent.db")
        assert await provider.get(_make_run_context(provider, "child", parent_id="parent")) is None

    @pytest.mark.asyncio
    async def test_returns_none_when_parent_id_not_in_db(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
        await provider.put(_make_run_context(provider, "run-a"))
        assert await provider.get(_make_run_context(provider, "child", parent_id="run-missing")) is None

    @pytest.mark.asyncio
    async def test_returns_none_when_no_parent_id(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
        await provider.put(_make_run_context(provider, "run-a"))
        assert await provider.get(_make_run_context(provider, "child", parent_id=None)) is None

    @pytest.mark.asyncio
    async def test_retrieves_correct_trace(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
        for run_id in ["run-a", "run-b", "run-c"]:
            await provider.put(_make_run_context(provider, run_id))

        result = await provider.get(_make_run_context(provider, "child", parent_id="run-b"))

        assert isinstance(result, Trace)
        assert result["c1"].call_id == "c1"

    @pytest.mark.asyncio
    async def test_roundtrip_put_then_get(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
        await provider.put(_make_run_context(provider, "parent-run"))

        retrieved = await provider.get(_make_run_context(provider, "child-run", parent_id="parent-run"))

        assert retrieved is not None
        assert retrieved["c1"].path == "test.step"
        assert retrieved["c1"].elapsed == 10


class TestSqliteUpdateInPlace:
    """Tests for the upsert (_store) behaviour.

    Providers emit intermediate snapshots on each span completion; _store must
    overwrite the existing row for a run_id rather than inserting duplicates.
    """

    @pytest.mark.asyncio
    async def test_same_run_id_twice_produces_one_row(self, tmp_path):
        import sqlite3 as _sqlite3

        provider = SqliteTracingProvider.configured(_path=tmp_path / "t.db")
        ctx = _make_run_context(provider, "run-1")
        await provider.put(ctx)
        await provider.put(ctx)

        conn = _sqlite3.connect(str(tmp_path / "t.db"))
        count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        conn.close()
        assert count == 1

    @pytest.mark.asyncio
    async def test_same_run_id_many_times_produces_one_row(self, tmp_path):
        import sqlite3 as _sqlite3

        provider = SqliteTracingProvider.configured(_path=tmp_path / "t.db")
        ctx = _make_run_context(provider, "run-1")
        for _ in range(10):
            await provider.put(ctx)

        conn = _sqlite3.connect(str(tmp_path / "t.db"))
        count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        conn.close()
        assert count == 1

    @pytest.mark.asyncio
    async def test_update_does_not_disturb_other_run_ids(self, tmp_path):
        import sqlite3 as _sqlite3

        provider = SqliteTracingProvider.configured(_path=tmp_path / "t.db")
        for rid in ["run-a", "run-b", "run-c"]:
            await provider.put(_make_run_context(provider, rid))
        await provider.put(_make_run_context(provider, "run-b"))
        await provider.put(_make_run_context(provider, "run-b"))

        conn = _sqlite3.connect(str(tmp_path / "t.db"))
        count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        conn.close()
        assert count == 3

    @pytest.mark.asyncio
    async def test_updated_row_has_latest_content(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "t.db")

        ctx1 = _make_run_context(provider, "run-1")
        await provider.put(ctx1)

        ctx2 = _make_run_context(provider, "run-1")
        span2 = ctx2._trace[list(ctx2._trace.keys())[0]]
        span2._input_dump = {"x": 99}
        await provider.put(ctx2)

        trace = await provider.get(_make_run_context(provider, "child", parent_id="run-1"))
        assert trace is not None
        assert trace["c1"].input["x"] == 99

    @pytest.mark.asyncio
    async def test_concurrent_puts_same_run_id_exactly_one_row(self, tmp_path):
        import sqlite3 as _sqlite3

        provider = SqliteTracingProvider.configured(_path=tmp_path / "t.db")
        ctx = _make_run_context(provider, "run-concurrent")

        await asyncio.gather(*[provider.put(ctx) for _ in range(20)])

        conn = _sqlite3.connect(str(tmp_path / "t.db"))
        count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        conn.close()
        assert count == 1

    @pytest.mark.asyncio
    async def test_concurrent_mixed_new_and_update(self, tmp_path):
        import sqlite3 as _sqlite3

        provider = SqliteTracingProvider.configured(_path=tmp_path / "t.db")
        for i in range(5):
            await provider.put(_make_run_context(provider, f"run-{i}"))

        await asyncio.gather(*[
            provider.put(_make_run_context(provider, f"run-{i}"))
            for _ in range(10)
            for i in range(5)
        ])

        conn = _sqlite3.connect(str(tmp_path / "t.db"))
        count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        conn.close()
        assert count == 5

    @pytest.mark.asyncio
    async def test_real_agent_run_produces_one_row_per_run(self, tmp_path):
        import sqlite3 as _sqlite3

        from timbal import Agent
        from timbal.core.test_model import TestModel

        provider = SqliteTracingProvider.configured(_path=tmp_path / "t.db")
        agent = Agent(
            name="sqlite_agent",
            model=TestModel(responses=["ok"]),
            tracing_provider=provider,
        )

        out = await agent(prompt="hello").collect()
        assert out.status.code == "success"

        conn = _sqlite3.connect(str(tmp_path / "t.db"))
        rows = conn.execute("SELECT run_id FROM runs").fetchall()
        conn.close()
        assert len(rows) == 1
        assert rows[0][0] == out.run_id

    @pytest.mark.asyncio
    async def test_get_returns_correct_data_after_multiple_puts(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "t.db")

        ctx = _make_run_context(provider, "run-1")
        await provider.put(ctx)
        span = ctx._trace[list(ctx._trace.keys())[0]]
        span._output_dump = {"final": True}
        await provider.put(ctx)

        child_ctx = _make_run_context(provider, "child", parent_id="run-1")
        trace = await provider.get(child_ctx)
        assert trace is not None
        assert trace[list(trace.keys())[0]].output == {"final": True}


class TestSqliteMemoryIntegration:
    """Integration tests for multi-turn session memory via SQLite."""

    @pytest.mark.asyncio
    async def test_memory_grows_correctly_across_turns(self, tmp_path):
        import sqlite3 as _sqlite3

        from timbal import Agent
        from timbal.core.test_model import TestModel

        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
        agent = Agent(
            name="sqlite_multiturn",
            model=TestModel(responses=["ok"]),
            tracing_provider=provider,
        )

        run_id = None
        for i in range(4):
            out = await agent(prompt=f"msg {i}", parent_id=run_id).collect()
            run_id = out.run_id

        conn = _sqlite3.connect(str(tmp_path / "traces.db"))
        rows = conn.execute("SELECT run_id, spans FROM runs ORDER BY stored_at").fetchall()
        conn.close()

        for turn, (_, spans_json) in enumerate(rows):
            spans = json.loads(spans_json)
            agent_span = next(s for s in spans if s["path"] == "sqlite_multiturn")
            memory = agent_span.get("memory", [])
            expected = (turn + 1) * 2  # user + assistant per turn
            assert len(memory) == expected, (
                f"Turn {turn + 1}: expected {expected} messages, got {len(memory)}"
            )

    @pytest.mark.asyncio
    async def test_roundtrip_with_parent_id_session_chain(self, tmp_path):
        from timbal import Agent
        from timbal.core.test_model import TestModel

        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
        agent = Agent(
            name="chain_agent",
            model=TestModel(responses=["resp1", "resp2"]),
            tracing_provider=provider,
        )

        out1 = await agent(prompt="first").collect()
        out2 = await agent(prompt="second", parent_id=out1.run_id).collect()

        assert out2.status.code == "success"
        # Turn 2 should have loaded turn 1's memory (2 msgs) and added 2 more
        trace2 = provider
        child_ctx = _make_run_context(provider, "verify", parent_id=out2.run_id)
        trace = await provider.get(child_ctx)
        assert trace is not None
        agent_span = next(s for s in trace.as_records() if s.path == "chain_agent")
        assert len(agent_span.memory) == 4

    @pytest.mark.asyncio
    async def test_sqlite_reloaded_root_span_uses_dict_status_for_memory_chain(self, tmp_path):
        """Regression: SQLite get() builds Span with status as a dict, not RunStatus;
        parent_id + turn 2 must not raise (AttributeError) and must succeed.

        Mirrors the JSONL regression (resolve_memory previously read
        previous_span.status.code and crashed when status was a dict).
        Same risk applies to SQLite: spans are stored as JSON in the spans
        column, so the reload path also produces dict-shaped status."""
        from timbal import Agent
        from timbal.core.test_model import TestModel

        provider = SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
        agent = Agent(
            name="chain_agent",
            model=TestModel(responses=["r1", "r2"]),
            tracing_provider=provider,
        )
        out1 = await agent(prompt="m0").collect()
        out2 = await agent(prompt="m1", parent_id=out1.run_id).collect()
        assert out2.status.code == "success", out2.error
        assert out2.error is None

    @pytest.mark.asyncio
    async def test_memory_dump_correct_after_sqlite_reload(self, tmp_path):
        """_memory_dump on turn 2 must equal a fresh dump of the full memory.

        Mirrors the JSONL ``test_memory_dump_correct_after_jsonl_reload``:
        proves the incremental ``_prev_memory_dump`` optimisation in
        ``Agent.resolve_memory`` is transparent when spans are reconstructed
        from the SQLite ``spans`` JSON column rather than carried in memory.
        """
        import sqlite3 as _sqlite3

        from timbal import Agent
        from timbal.core.test_model import TestModel
        from timbal.types.message import Message
        from timbal.utils import dump

        db_path = tmp_path / "traces.db"
        provider = SqliteTracingProvider.configured(_path=db_path)

        turn_count = 0

        def counting_handler(messages):  # noqa: ARG001 — TestModel handler signature
            nonlocal turn_count
            turn_count += 1
            return f"response {turn_count}"

        agent = Agent(
            name="sqlite_memdump",
            model=TestModel(handler=counting_handler),
            tracing_provider=provider,
        )

        out1 = await agent(prompt="message 0").collect()
        assert db_path.exists(), "SQLite db should be created after turn 1"

        out2 = await agent(prompt="message 1", parent_id=out1.run_id).collect()

        conn = _sqlite3.connect(str(db_path))
        try:
            row = conn.execute(
                "SELECT spans FROM runs WHERE run_id = ?",
                (out2.run_id,),
            ).fetchone()
        finally:
            conn.close()
        assert row is not None, "turn 2 row should exist in SQLite"
        spans = json.loads(row[0])
        agent_span = next(s for s in spans if s["path"] == "sqlite_memdump")
        stored_memory = agent_span.get("memory")

        assert stored_memory is not None, "memory should be persisted in turn 2 span"
        assert len(stored_memory) == 4, (
            f"Expected 4 messages (user0, assistant0, user1, assistant1), got {len(stored_memory)}"
        )

        expected = await dump([Message.validate(m) for m in stored_memory])
        assert stored_memory == expected, "_memory_dump stored in SQLite does not match full re-dump"


# -- Per-span storage ----------------------------------------------------------------


def _tool_loop_agent(provider, calls, probe=None):
    from timbal import Agent, Tool
    from timbal.core.test_model import TestModel
    from timbal.types.content import ToolUseContent
    from timbal.types.message import Message

    def handler(messages):
        done = sum(1 for m in messages if m.role == "tool")
        if done >= calls:
            return "done"
        return Message(
            role="assistant", content=[ToolUseContent(id=f"c{done}", name="step", input={})], stop_reason="tool_use"
        )

    async def step() -> str:
        if probe is not None:
            await probe()
        return "ok"

    return Agent(
        name="agent", model=TestModel(handler=handler), tools=[Tool(name="step", handler=step)],
        tracing_provider=provider, max_iter=calls + 5,
    )


class TestPerSpanStorage:
    async def test_running_turn_is_readable_mid_run(self, tmp_path):
        from timbal.state import get_run_context, set_run_context

        provider = SqliteTracingProvider.configured(_path=tmp_path / "t.db")
        seen = []

        async def probe():
            run_id = get_run_context().id
            reader = RunContext(parent_id=run_id, tracing_provider=provider)
            trace = await provider.get(reader)
            seen.append(sorted(s.path for s in trace.as_records()) if trace else None)

        set_run_context(None)
        out = await _tool_loop_agent(provider, 3, probe)(prompt="go").collect()
        assert out.status.code == "success"
        # The first call already sees the finished LLM span that asked for it.
        assert seen[0] is not None and "agent.llm" in seen[0]
        assert seen[-1].count("agent.step") == 2  # the earlier calls, finished
        conn = sqlite3.connect(str(tmp_path / "t.db"))
        (blob,) = conn.execute("SELECT spans FROM runs WHERE run_id = ?", (out.run_id,)).fetchone()
        assert len(json.loads(blob)) == len(conn.execute("SELECT 1 FROM spans WHERE run_id = ?", (out.run_id,)).fetchall())

    async def test_saves_stay_small_as_the_run_grows(self, tmp_path, monkeypatch):
        import timbal.state.tracing.providers.sqlite as sqlite_module
        from timbal.state import set_run_context

        sizes = []
        real = sqlite_module._Database.__init__

        def spy_init(self, *a, **k):
            real(self, *a, **k)
            conn = self.conn

            class Spy:
                def __getattr__(self, name):
                    return getattr(conn, name)

                def __enter__(self):
                    return conn.__enter__()

                def __exit__(self, *exc):
                    return conn.__exit__(*exc)

                def executemany(self, sql, rows):
                    rows = list(rows)
                    sizes.append(len(rows))
                    return conn.executemany(sql, rows)

            self.conn = Spy()

        monkeypatch.setattr(sqlite_module._Database, "__init__", spy_init)
        set_run_context(None)
        provider = SqliteTracingProvider.configured(_path=tmp_path / "grow.db")
        out = await _tool_loop_agent(provider, 30)(prompt="go").collect()
        assert out.status.code == "success"
        during, final = sizes[:-1], sizes[-1]
        assert max(during) <= 4  # the finished span, its parent, a new sibling — not the whole run
        assert final >= 60  # the end writes every span once

    async def test_compact_and_fallback_spans_match_the_full_trace(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "spans.db")
        ctx = _make_run_context(provider, "parent")
        ctx._trace["c1"]._input_dump = {"text": "世界 🌍\n", "values": [True, None, 42]}
        child = Span(path="test.step.child", call_id="c2", parent_call_id="c1", t0=1, t1=2)
        child._input_dump = {"path": tmp_path}
        ctx._trace["c2"] = child
        await provider.put(ctx)

        (blob,) = provider._db().conn.execute("SELECT spans FROM runs WHERE run_id = 'parent'").fetchone()
        expected = json.loads(json.dumps(ctx._trace.model_dump(), default=str))
        assert json.loads(blob) == expected
        trace = await provider.get_strict(_make_run_context(provider, "child", parent_id="parent"))
        assert [span.input for span in trace.as_records()] == [record["input"] for record in expected]

    async def test_span_rows_preserve_exact_inputs_and_take_precedence_over_the_legacy_copy(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "spans.db")
        ctx = _make_run_context(provider, "parent", parent_id="earlier")
        model_input = {"messages": [{"text": "🌍", "numbers": [2**95, 1.2345678901234567, 5e-324, -0.0]}]}
        ctx._trace["c1"]._input_dump = model_input
        ctx._trace["a"] = Span(path="test.step.child", call_id="a", parent_call_id="c1", t0=1, t1=2)
        nested = "leaf"
        for _ in range(250):
            nested = [nested]
        ctx._trace["a"]._input_dump = nested
        await provider.put(ctx)
        # Invalid UTF-8 makes the read fail if SQLite returns the redundant
        # full-run copy to Python, even if the caller later discards it.
        with provider._db().conn as conn:
            conn.execute("UPDATE runs SET spans = CAST(X'80' AS TEXT) WHERE run_id = 'parent'")
        trace = await provider.get_strict(_make_run_context(provider, "child", parent_id="parent"))
        assert trace.parent_id == "earlier"
        assert [span.call_id for span in trace.as_records()] == ["c1", "a"]
        assert json.dumps(trace["c1"].input) == json.dumps(model_input)
        assert trace["a"].input == nested

    def test_legacy_blob_rows_still_read(self, tmp_path):
        path = tmp_path / "legacy.db"
        conn = sqlite3.connect(str(path))
        conn.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, parent_id TEXT, spans TEXT NOT NULL, stored_at INTEGER NOT NULL)")
        span = Span(path="agent", call_id="c1", parent_call_id=None, t0=1).model_dump()
        conn.execute("INSERT INTO runs VALUES (?, ?, ?, ?)", ("old-run", None, json.dumps([span]), 1))
        conn.commit()
        conn.close()
        provider = SqliteTracingProvider.configured(_path=path)
        trace = asyncio.run(provider.get(RunContext(parent_id="old-run", tracing_provider=provider)))
        assert [s.call_id for s in trace.as_records()] == ["c1"]

    async def test_synchronous_setting(self, tmp_path):
        from timbal.state import set_run_context

        set_run_context(None)
        full = SqliteTracingProvider.configured(_path=tmp_path / "full.db", synchronous="FULL")
        out = await _tool_loop_agent(full, 2)(prompt="go").collect()
        assert out.status.code == "success"
        bad = SqliteTracingProvider.configured(_path=tmp_path / "bad.db", synchronous="OFF")
        with pytest.raises(ValueError, match="synchronous"):
            bad._db()

    @unix_only_deletion
    async def test_a_deleted_file_is_recreated(self, tmp_path):
        from timbal.state import set_run_context

        path = tmp_path / "gone.db"
        provider = SqliteTracingProvider.configured(_path=path)
        set_run_context(None)
        await _tool_loop_agent(provider, 1)(prompt="go").collect()
        for suffix in ("", "-wal", "-shm"):
            (tmp_path / f"gone.db{suffix}").unlink(missing_ok=True)
        set_run_context(None)
        out = await _tool_loop_agent(provider, 1)(prompt="go").collect()
        trace = await provider.get(RunContext(parent_id=out.run_id, tracing_provider=provider))
        assert trace is not None and path.exists()

    @unix_only_deletion
    def test_a_file_replaced_under_a_connection_is_opened_again(self, tmp_path):
        """A connection is to the file it opened, not to whatever is at that path now. Deleted and written
        again (by another process, by a restore), the path exists and the old connection still writes to the
        file that is gone."""
        from timbal.state.tracing.providers import sqlite as sqlite_module

        path = tmp_path / "replaced.db"
        first = sqlite_module.database(path)
        assert sqlite_module.database(path) is first
        for suffix in ("", "-wal", "-shm"):
            (tmp_path / f"replaced.db{suffix}").unlink(missing_ok=True)
        sqlite3.connect(str(path)).close()  # someone else puts a new file there
        assert path.exists() and not first.alive()
        second = sqlite_module.database(path)
        assert second is not first and second.alive()
        with second.lock, second.conn:
            second.conn.execute("INSERT INTO runs (run_id, spans, stored_at) VALUES ('r1', '[]', 0)")
        fresh = sqlite3.connect(str(path))
        try:
            assert fresh.execute("SELECT count(*) FROM runs").fetchone() == (1,)  # in the file that is there
        finally:
            fresh.close()

    @unix_only_deletion
    def test_a_connection_that_went_stale_while_another_thread_opened_is_not_handed_back(self, tmp_path, monkeypatch):
        """Two threads open the same file. The second one's connection is stored first; the file is then
        deleted under it; the first thread's open then finishes (and puts a new file there). The first thread
        must keep the connection it just opened: the stored one is to the file that is gone."""
        import threading

        from timbal.state.tracing.providers import sqlite as sqlite_module

        path = tmp_path / "raced.db"
        entered, go = threading.Event(), threading.Event()
        real, calls = sqlite3.connect, []

        def connect(target, *args, **kwargs):
            calls.append(target)
            if len(calls) == 1:  # the first thread's open: held until the test lets it go on
                entered.set()
                go.wait(30)
            return real(target, *args, **kwargs)

        monkeypatch.setattr(sqlite_module.sqlite3, "connect", connect)
        got = []
        slow = threading.Thread(target=lambda: got.append(sqlite_module.database(path)), daemon=True)
        slow.start()
        assert entered.wait(30)
        stored = sqlite_module.database(path)  # the other thread: opened and stored meanwhile
        for suffix in ("", "-wal", "-shm"):
            (tmp_path / f"raced.db{suffix}").unlink(missing_ok=True)  # ...and its file is deleted under it
        go.set()
        slow.join(30)
        (mine,) = got
        assert mine is not stored and mine.alive() and not stored.alive()
        assert sqlite_module.database(path) is mine  # and it is the one everybody gets from now on

    def test_two_threads_opening_one_file_look_at_it_outside_the_registrys_lock(self, tmp_path, monkeypatch):
        """Every file's callers take the registry's lock, the event loop's too. The thread that finds another
        one's connection stored meanwhile checks it (a stat) and closes its own without holding that lock: a
        slow file system holds up only that file's callers."""
        import threading

        from timbal.state.tracing.providers import sqlite as sqlite_module

        class Lock:
            """The registry's lock, saying which thread holds it."""

            def __init__(self):
                self.lock, self.owner = threading.Lock(), None

            def __enter__(self):
                self.lock.acquire()
                self.owner = threading.get_ident()

            def __exit__(self, *exc):
                self.owner = None
                self.lock.release()

        registry = Lock()
        monkeypatch.setattr(sqlite_module, "_DATABASES_LOCK", registry)
        real_file_at, under_lock = sqlite_module._file_at, []

        def file_at(path):
            under_lock.append(registry.owner == threading.get_ident())
            return real_file_at(path)

        monkeypatch.setattr(sqlite_module, "_file_at", file_at)
        path = tmp_path / "opened-twice.db"
        entered, go = threading.Event(), threading.Event()
        real, calls = sqlite3.connect, []

        def connect(target, *args, **kwargs):
            calls.append(target)
            if len(calls) == 1:  # the first thread's open: held until the other one stored its connection
                entered.set()
                go.wait(30)
            return real(target, *args, **kwargs)

        monkeypatch.setattr(sqlite_module.sqlite3, "connect", connect)
        got = []
        slow = threading.Thread(target=lambda: got.append(sqlite_module.database(path)), daemon=True)
        slow.start()
        assert entered.wait(30)
        stored = sqlite_module.database(path)
        go.set()
        slow.join(30)
        assert got == [stored]  # one connection per file: the one stored first
        assert under_lock and not any(under_lock)

    def test_a_path_is_resolved_once_while_it_names_the_same_file(self, tmp_path, monkeypatch):
        """Every store and trace call asks for its database. Resolving the path reads the file system each time
        (on Windows it opens the file, ~250 us): it is resolved once per spelling, and every call still checks
        that the spelling names the connection's file."""
        from pathlib import Path

        from timbal.state.tracing.providers import sqlite as sqlite_module

        real, resolves = Path.resolve, []

        def resolve(self, *args, **kwargs):
            resolves.append(str(self))
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", resolve)
        path = tmp_path / "once.db"
        first = sqlite_module.database(path)
        for _ in range(20):
            assert sqlite_module.database(path) is first
            assert sqlite_module.database(str(path)) is first  # the same spelling as a str
        assert resolves == [str(path)]

    def test_a_relative_path_follows_the_working_directory(self, tmp_path, monkeypatch):
        """A relative path names another file once the working directory changes: the connection and the session
        store's thread are that file's from the next call on, as when the path was resolved on every call."""
        from pathlib import Path

        from timbal.state import chat_store
        from timbal.state.tracing.providers import sqlite as sqlite_module

        here, there = tmp_path / "here", tmp_path / "there"
        here.mkdir()
        there.mkdir()
        monkeypatch.chdir(here)
        mine = sqlite_module.database("follows-the-cwd.db")
        assert mine.names(here / "follows-the-cwd.db")
        assert chat_store._store_thread(Path("follows-the-cwd.db")) is chat_store._store_thread(
            here / "follows-the-cwd.db"
        )
        monkeypatch.chdir(there)
        # The thread first, before any database() call: it is chosen when a store call is made, by the path's key.
        assert chat_store._store_thread(Path("follows-the-cwd.db")) is chat_store._store_thread(
            there / "follows-the-cwd.db"
        )
        theirs = sqlite_module.database("follows-the-cwd.db")
        assert theirs is not mine and theirs.names(there / "follows-the-cwd.db")
        assert sqlite_module.database(here / "follows-the-cwd.db") is mine  # still the other file's

    def test_a_path_with_a_trailing_slash_keeps_its_connection(self, tmp_path):
        """SQLite opens ``Path(path)``, which drops a trailing slash; a stat of the path as given fails on it.
        The file is checked by the name it was opened by, so the one connection is kept."""
        from timbal.state.tracing.providers import sqlite as sqlite_module

        path = tmp_path / "slash.db"
        first = sqlite_module.database(f"{path}/")
        assert sqlite_module.database(f"{path}/") is first
        assert sqlite_module.database(path) is first

    @pytest.mark.parametrize(
        "name",
        [":memory:", "file::memory:", "file::memory:?cache=shared", "file:sessions?mode=memory&cache=shared"],
        ids=["memory", "uri-memory", "uri-memory-shared", "uri-mode-memory"],
    )
    def test_a_database_in_memory_is_refused(self, tmp_path, monkeypatch, name):
        """One connection per file, checked against the file on every call: a database in memory has no file, so
        every call would open a new, empty one and lose what was written. Refused where it is configured (a store,
        a provider) and where it would be opened, before anything reaches SQLite or the disk."""
        from timbal.state.chat_store import SqliteChatSessionStore
        from timbal.state.tracing.providers import sqlite as sqlite_module

        monkeypatch.chdir(tmp_path)
        opened = []
        monkeypatch.setattr(sqlite_module.sqlite3, "connect", lambda *args, **_: opened.append(args))
        with pytest.raises(ValueError, match="InMemoryChatSessionStore"):
            SqliteChatSessionStore(name)
        with pytest.raises(ValueError, match="InMemoryTracingProvider"):
            SqliteTracingProvider.configured(_path=name)
        with pytest.raises(ValueError, match="in memory"):
            sqlite_module.database(name)
        assert opened == [] and list(tmp_path.iterdir()) == []

    def test_a_file_uri_reaches_sqlite_as_given(self, monkeypatch):
        """SQLite reads a ``file:`` name as a URI on a build that reads URIs. Resolved, it would be an ordinary
        file of that name in the working directory, so it is opened exactly as given, as it always was."""
        from timbal.state.tracing.providers import sqlite as sqlite_module

        opened = []

        def connect(target, *_args, **_kwargs):
            opened.append(target)
            raise sqlite3.OperationalError("not opened in this test")

        monkeypatch.setattr(sqlite_module.sqlite3, "connect", connect)
        with pytest.raises(sqlite3.OperationalError, match="not opened in this test"):
            sqlite_module.database("file:reaches-sqlite-as-given.db?mode=rwc")
        assert opened == ["file:reaches-sqlite-as-given.db?mode=rwc"]

    def test_a_path_through_a_moved_link_reaches_the_file_it_names_now(self, tmp_path):
        import os

        from timbal.state import chat_store
        from timbal.state.tracing.providers import sqlite as sqlite_module

        first_dir, second_dir, link = tmp_path / "first", tmp_path / "second", tmp_path / "link"
        first_dir.mkdir()
        second_dir.mkdir()
        try:
            os.symlink(first_dir, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("no symbolic links here (Windows without the privilege)")
        first = sqlite_module.database(link / "t.db")
        assert sqlite_module.database(first_dir / "t.db") is first  # one connection, whatever the spelling
        link.unlink()
        os.symlink(second_dir, link, target_is_directory=True)
        second = sqlite_module.database(link / "t.db")
        assert second is not first and second.names(second_dir / "t.db")
        assert sqlite_module.database(second_dir / "t.db") is second
        assert sqlite_module.database(first_dir / "t.db") is first
        assert chat_store._store_thread(link / "t.db") is chat_store._store_thread(second_dir / "t.db")

    async def test_a_failed_save_leaves_its_spans_to_the_next_and_the_connection_clean(self, tmp_path):
        from timbal.state import get_run_context, set_run_context

        provider = SqliteTracingProvider.configured(_path=tmp_path / "fail.db")
        db = provider._db()
        real = db.conn
        failures = {"left": 0}

        class Flaky:
            def __getattr__(self, name):
                return getattr(real, name)

            def __enter__(self):
                return real.__enter__()

            def __exit__(self, *exc):
                return real.__exit__(*exc)

            def executemany(self, sql, rows):
                if failures["left"]:
                    failures["left"] -= 1
                    raise sqlite3.OperationalError("disk I/O error")
                return real.executemany(sql, rows)

        db.conn = Flaky()
        seen = {}

        async def probe():
            run_context = get_run_context()
            calls = sum(1 for s in run_context._trace.as_records() if s.path == "agent.step")
            if calls == 1:
                failures["left"] = 1  # the save as this step ends fails: its finished span never lands
            if calls == 2:
                assert failures["left"] == 0  # it did fail
                assert not real.in_transaction  # rolled back, not left open on the shared connection
            if calls == 3:
                await provider._store(run_context)
                finished = {s.call_id for s in run_context._trace.as_records() if s.t1 is not None}
                trace = await provider.get(RunContext(parent_id=run_context.id, tracing_provider=provider))
                seen["missing"] = finished - {s.call_id for s in trace.as_records()}

        set_run_context(None)
        out = await _tool_loop_agent(provider, 3, probe)(prompt="go").collect()
        assert out.status.code == "success"
        assert seen["missing"] == set()

    @unix_only_deletion
    async def test_a_file_deleted_mid_run_gets_every_finished_span_again(self, tmp_path):
        from timbal.state import get_run_context, set_run_context

        path = tmp_path / "mid.db"
        provider = SqliteTracingProvider.configured(_path=path)
        seen = {}

        async def probe():
            run_context = get_run_context()
            calls = sum(1 for s in run_context._trace.as_records() if s.path == "agent.step")
            if calls == 2:
                for suffix in ("", "-wal", "-shm"):
                    (tmp_path / f"mid.db{suffix}").unlink(missing_ok=True)
            if calls == 3:
                await provider._store(run_context)
                finished = {s.call_id for s in run_context._trace.as_records() if s.t1 is not None}
                trace = await provider.get(RunContext(parent_id=run_context.id, tracing_provider=provider))
                seen["missing"] = finished - {s.call_id for s in trace.as_records()}

        set_run_context(None)
        out = await _tool_loop_agent(provider, 3, probe)(prompt="go").collect()
        assert out.status.code == "success"
        assert seen["missing"] == set()  # the new file holds the spans the old one had, not just the newest

    async def test_a_span_changed_after_the_root_ended_is_rewritten(self, tmp_path):
        from timbal.state import set_run_context

        provider = SqliteTracingProvider.configured(_path=tmp_path / "late.db")
        ctx = RunContext(tracing_provider=provider)
        set_run_context(ctx)
        await _tool_loop_agent(provider, 1)(prompt="go").collect()
        step = next(s for s in ctx._trace.as_records() if s.path == "agent.step")
        step._output_dump = "real output, arrived late"
        await provider._store(ctx)
        trace = await provider.get(RunContext(parent_id=ctx.id, tracing_provider=provider))
        assert next(s for s in trace.as_records() if s.path == "agent.step").output == "real output, arrived late"
