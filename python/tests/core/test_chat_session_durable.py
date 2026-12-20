"""Durable chat sessions: the session layer stored ahead of every change, restored after a restart or a crash."""

import asyncio
import copy
import inspect
import os
import time
from typing import Any
from unittest.mock import AsyncMock

import pytest
import structlog
from timbal import Agent, Tool
from timbal.core import chat_ownership, chat_recovery, chat_session
from timbal.core.chat_session import ChatSession, _brief
from timbal.core.test_model import TestModel
from timbal.guardrails import Verdict, guardrail
from timbal.state import RunContext, set_call_id, set_parent_call_id, set_run_context
from timbal.state.background import SessionEvent, forget_idle_background_store
from timbal.state.chat_store import (
    InMemoryChatSessionStore,
    SessionLeased,
    SessionNotStored,
    SessionSnapshot,
    SnapshotConflict,
    SqliteChatSessionStore,
    process_owner,
    storable,
)
from timbal.state.tracing.providers import SqliteTracingProvider
from timbal.types.approval import ApprovalResolution, Cancel
from timbal.types.content import TextContent, ToolUseContent
from timbal.types.events import ApprovalEvent, OutputEvent
from timbal.types.message import Message

# A test that times out because nothing in its process ran, or because something blocked the event loop, says
# so, with the stacks (conftest.py `loop_watchdog`): on loaded CI runners a test process has stood still for
# 70-260 s, and the sessions it was waiting for looked stuck.
pytestmark = pytest.mark.usefixtures("loop_watchdog")


@pytest.fixture(autouse=True)
def isolated_context():
    set_run_context(None)
    set_call_id(None)
    set_parent_call_id(None)
    yield
    set_run_context(None)


class CrashableSqlite(SqliteTracingProvider):
    """Stops writing once ``crashed``: what a killed process stores after its death."""

    crashed = False

    @classmethod
    async def _store(cls, run_context):
        if not cls.crashed:
            await super()._store(run_context)


@pytest.fixture
def db(tmp_path):
    provider = CrashableSqlite.configured(_path=tmp_path / "timbal.db", crashed=False)
    return provider, SqliteChatSessionStore(tmp_path / "timbal.db")


def _stable_id(value):
    """A parametrize id that is the same in every process: pytest-xdist workers must collect identical ids,
    and ``repr`` is not (an ``object()``'s address, an ``ApprovalResolution``'s ``decided_at``)."""
    if isinstance(value, ApprovalResolution):
        return f"ApprovalResolution(approved={value.approved})"
    if type(value) is object:
        return "object()"
    return repr(value)


def tool_call(name, call_id):
    return Message(role="assistant", content=[ToolUseContent(id=call_id, name=name, input={})], stop_reason="tool_use")


def last_user_text(messages):
    for message in reversed(messages):
        if message.role == "user":
            return message.collect_text()
    return ""


def handler(messages):
    """``start`` calls ``work``, ``pay`` the gated ``charge``; a recovery notice is answered ``recovered``."""
    last = messages[-1]
    text = last_user_text(messages)
    if last.role == "tool":
        return "done"
    if "cut off by a server restart" in text:
        return "recovered"
    if text == "start":
        return tool_call("work", f"call-{len(messages)}")
    if text == "pay":
        return tool_call("charge", f"call-{len(messages)}")
    return f"echo: {text}"


def two_step(messages):
    """``lookup`` completes, then ``work`` (which the test cuts) runs."""
    if "cut off by a server restart" in last_user_text(messages):
        return "recovered"
    results = [m for m in messages if m.role == "tool"]
    if not results:
        return tool_call("lookup", "call-lookup")
    if len(results) == 1:
        return tool_call("work", "call-work")
    return "done"


class Gate:
    def __init__(self, *, released=False):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        if released:
            self.release.set()
        self.calls = 0

    async def work(self) -> str:
        self.calls += 1
        self.entered.set()
        await self.release.wait()
        return "worked"


def make_agent(provider, gate, charged=None):
    return Agent(
        name="agent",
        model=TestModel(handler=handler),
        tools=[
            Tool(name="work", handler=gate.work),
            Tool(
                name="charge",
                handler=lambda: (charged.append(1) if charged is not None else None) or "charged",
                requires_approval=True,
            ),
        ],
        tracing_provider=provider,
    )


async def records(session, kind, count, timeout=30.0, after=0):  # a hang guard (slow runners stretch timers)
    found = []

    async def collect():
        async for item in session.events(after):
            if isinstance(item, dict) and item.get("kind") == kind:
                found.append(item)
                if len(found) >= count:
                    return

    await asyncio.wait_for(collect(), timeout)
    return found


async def until(condition, timeout=30.0):
    """Wait for ``condition()``. The budget is for a slow machine: one where it never holds fails here."""

    async def poll():
        while not condition():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


async def ended_unsettled(session, timeout=30.0):
    """The turn's run has ended and the session still holds the turn: its trace is not stored yet."""

    async def ended():
        while session._turn is None or not session._turn.done():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(ended(), timeout)


def held_before_its_turn(session) -> asyncio.Event:
    """Keep the session's worker from taking a turn until the returned event is set: what a test does in
    between (store its message, break the store) then comes before the turn on any machine."""
    go, real_admit = asyncio.Event(), session._admit

    async def admit():
        await go.wait()
        await real_admit()

    session._admit = admit
    return go


async def worker_stopped(session):
    """Stop a session's worker while it waits (no turn running) and keep it stopped: what the session is sent
    from then on is stored and stays queued, as in a process that dies before its worker gets to it."""
    assert session._turn is None, "a turn is running"
    session._hold_worker = True
    worker = session._worker
    if worker is not None:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


def _memory_texts(context):
    """The text of each message of a stored run's memory."""
    texts = []
    for message in context.root_span().memory:
        blocks = message.get("content") or []
        texts.append("".join(b.get("text") or "" for b in blocks if isinstance(b, dict)))
    return texts


def root_outputs(session):
    return [
        event
        for event in session.log.peek(session.log.forgotten_through)[0]
        if isinstance(event, OutputEvent) and event.parent_call_id is None and event.path == "agent"
    ]


async def crash(session):
    """The process dies: nothing more is stored, the session's tasks just stop."""
    session._agent.tracing_provider.crashed = True
    await session.flush()
    session._lost = True  # stores nothing more
    if session._served_key is not None:  # what this process serves dies with it
        chat_session._forget_served(session._served_key, session)
    tasks = [task for task in (session._worker, session._turn, session._lease_task) if task is not None]
    for task in tasks:
        task.cancel()
    # Its turn's teardown must be over before the test lets the provider write again.
    await asyncio.gather(*tasks, return_exceptions=True)
    # Process-local state dies with the process: the scheduler's hold on the run's task store too.
    session.closed = True
    session._scheduler.release(session._store)
    forget_idle_background_store(session._store)


class Charge:
    """An approval-gated tool that waits until released (a test crashes the process mid-charge)."""

    def __init__(self, *, released=False):
        self.gate = Gate(released=released)

    async def charge(self) -> str:
        await self.gate.work()
        return "charged"


def gated_agent(provider, charge, *, extra_tools=(), model_handler=handler):
    return Agent(
        name="agent",
        model=TestModel(handler=model_handler),
        tools=[
            Tool(name="work", handler=Gate(released=True).work),
            Tool(name="charge", handler=charge.charge, requires_approval=True),
            *extra_tools,
        ],
        tracing_provider=provider,
    )


async def parked(provider, store, charge):
    session = ChatSession(gated_agent(provider, charge), session_store=store)
    session.send("pay")
    await records(session, "turn_finished", 1)
    approval = next(e for e in session.log.peek()[0] if isinstance(e, ApprovalEvent))
    return session, approval


def after_restore(session):
    return session.log.forgotten_through


async def stored_answer(provider, run_id):
    from timbal.state import RunContext

    trace = await provider.get(RunContext(parent_id=run_id, tracing_provider=provider))
    return trace.get_path("agent")[0].output["content"][0]["text"]


async def one_turn(session, text):
    after = session.log.cursor_end
    session.send(text)
    await records(session, "turn_finished", 1, after=after)
    return session.head


class TestStartupParent:
    async def test_restored_input_decodes_the_same_sqlite_parent_once(self, db, monkeypatch):
        import weakref

        from timbal.state.tracing.providers import sqlite

        provider, store = db
        agent = make_agent(provider, Gate(released=True))
        first = ChatSession(agent, session_store=store)
        await one_turn(first, "one")
        await first.flush()
        await first.close(keep=True)
        queued = await ChatSession.from_store(agent, store, first.id)
        queued._hold_worker = True
        queued.send("two")
        await queued.flush()
        await queued.close(keep=True)

        decoded = []

        class Observed(sqlite.Trace):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                decoded.append(weakref.ref(self))

        with monkeypatch.context() as patch:
            patch.setattr(sqlite, "Trace", Observed)
            session = await ChatSession.from_store(agent, store, first.id)
            try:
                await records(session, "turn_finished", 1, after=session.log.forgotten_through)
                await session.flush()
                assert len(decoded) == 1
                assert session._startup_parent is None
                assert "_startup_parent" not in session._last_context.__dict__
                memory = session._last_context.root_span().memory
                assert [m.collect_text() for m in memory] == ["one", "echo: one", "two", "echo: two"]
                await until(lambda: decoded[0]() is None, timeout=5)
            finally:
                await session.close()

    @staticmethod
    def parent(provider, *, session=None, legacy=False, run_id="parent"):
        import json

        from timbal.state.tracing.providers.sqlite import _ParentRead

        span = {
            "call_id": "root",
            "parent_call_id": None,
            "path": "agent",
            "t0": 1,
            "status": {"code": "success"},
            "session": session,
            "memory": [{"value": "original"}],
        }
        db = provider._db()
        with db.lock, db.conn:
            db.conn.execute("INSERT INTO runs VALUES (?, 'older', ?, 1)", (run_id, json.dumps([span])))
            if not legacy:
                db.conn.execute("INSERT INTO spans VALUES (?, 'root', 0, ?)", (run_id, json.dumps(span)))
        context = RunContext(parent_id=run_id, tracing_provider=provider)
        read = _ParentRead(provider, run_id)
        context.__dict__["_startup_parent"] = read
        return context, read

    @pytest.mark.parametrize("legacy", [False, True])
    async def test_each_consumer_observes_a_rewrite_with_the_same_timestamp(self, db, legacy):
        import sqlite3

        provider, _ = db
        context, read = self.parent(provider, legacy=legacy)
        first = await provider.get_strict(read)
        assert first["root"].memory == [{"value": "original"}]
        await context.get_session()
        assert read.trace is first
        with sqlite3.connect(provider._path) as writer:
            writer.execute("UPDATE runs SET parent_id = 'next', spans = replace(spans, 'original', 'changed')")
            writer.execute("UPDATE spans SET span = replace(span, 'original', 'changed')")
        current = await context._get_parent_trace()
        assert current.parent_id == "next"
        assert current["root"].memory == [{"value": "changed"}]
        assert first["root"].memory == [{"value": "original"}]
        assert "_startup_parent" not in context.__dict__

    async def test_changed_span_alone_invalidates_even_when_legacy_row_is_identical(self, db):
        provider, _ = db
        context, read = self.parent(provider)
        await provider.get_strict(read)
        conn = provider._db().conn
        with conn:
            conn.execute("UPDATE spans SET span = replace(span, 'original', 'changed')")
        await context.get_session()
        assert (await context._get_parent_trace())["root"].memory == [{"value": "changed"}]

    @pytest.mark.parametrize("broken", ["missing", "malformed"])
    async def test_failed_or_missing_read_never_returns_an_earlier_success(self, db, broken):
        import json

        provider, _ = db
        context, read = self.parent(provider)
        assert await provider.get_strict(read)
        await context.get_session()
        conn = provider._db().conn
        with conn:
            if broken == "missing":
                conn.execute("DELETE FROM runs")
            else:
                conn.execute("UPDATE spans SET span = 'broken'")
        assert await context._get_parent_trace() is None
        if broken == "malformed":
            with pytest.raises(json.JSONDecodeError):
                await provider.get_strict(read)

    async def test_session_and_public_reads_own_their_values(self, db):
        provider, _ = db
        context, read = self.parent(provider, session={"ids": [1]})
        await provider.get_strict(read)
        (await context.get_session())["ids"].append(2)
        assert "_startup_parent" not in context.__dict__
        parent = await context._get_parent_trace()
        assert parent["root"].session == {"ids": [1]}
        parent["root"].memory.clear()
        assert (await provider.get(context))["root"].memory == [{"value": "original"}]

    async def test_parent_change_and_earlier_lookups_use_the_requested_run(self, db):
        provider, _ = db
        context, read = self.parent(provider)
        await provider.get_strict(read)
        self.parent(provider, run_id="other", session={"name": "other"})
        assert (await context._get_parent_trace("other"))["root"].session == {"name": "other"}
        await context._continue_from("other")
        assert await context.get_session() == {"name": "other"}
        assert "_startup_parent" not in context.__dict__

    @pytest.mark.parametrize("method", ["get", "get_strict"])
    async def test_an_overridden_reader_gets_the_real_context(self, db, monkeypatch, method):
        from timbal.state.tracing.providers.sqlite import _ParentRead

        provider, _ = db
        context, read = self.parent(provider)
        await provider.get_strict(read)
        seen = []

        async def override(cls, lookup):
            seen.append((cls, lookup))
            return None

        monkeypatch.setattr(provider, method, classmethod(override))
        assert not _ParentRead.supported(provider)
        assert await context.get_session() == {}
        assert seen == [(provider, context)]

    async def test_a_different_provider_cannot_consume_the_previous_read(self, db, tmp_path):
        provider, _ = db
        context, read = self.parent(provider)
        await provider.get_strict(read)
        other = SqliteTracingProvider.configured(_path=tmp_path / "other.db")
        self.parent(other, session={"source": "other"})
        context._tracing_provider = other
        assert await context.get_session() == {"source": "other"}
        assert "_startup_parent" not in context.__dict__


class TestRootRunId:
    """``root_run_id`` is the thread's root run as the platform knows it, sent as the MCP session hint
    (``RunContext._session_id``): a caller's ``session_id`` (the platform's chat reserves it as the root and
    files the first run under it), else the run that started the thread. Never a run id taken from a caller."""

    async def test_a_generated_id_is_the_first_turns_run_id(self, db):
        provider, _ = db
        async with ChatSession(make_agent(provider, Gate(released=True))) as session:
            assert session.root_run_id is None  # no thread yet
            assert await one_turn(session, "hi") == session.id
            assert session.root_run_id == session.id == session._last_context._session_id
            second = await one_turn(session, "again")
            assert session._last_context._session_id == session.id
        assert second != session.id and session.root_run_id == session.id

    async def test_a_caller_session_id_is_the_hint_and_never_a_run_id(self, db):
        provider, _ = db
        async with ChatSession(make_agent(provider, Gate(released=True)), session_id="conv-42") as first:
            assert first.root_run_id == "conv-42"
            run_1 = await one_turn(first, "one")
            assert run_1 != "conv-42" and first._last_context.parent_id is None
            assert first._last_context._session_id == "conv-42"
            await one_turn(first, "again")
            assert first._last_context._session_id == first.root_run_id == "conv-42"
        # The same conversation key again, without from_store(): a new first run, never the old one's id.
        async with ChatSession(make_agent(provider, Gate(released=True)), session_id="conv-42") as second:
            run_2 = await one_turn(second, "two")
        assert run_2 not in (run_1, "conv-42") and second.root_run_id == "conv-42"
        assert await stored_answer(provider, run_1) == "echo: one"  # the first thread's root is untouched

    async def test_continuing_from_a_parent_leaves_the_root_unknown(self, db):
        provider, _ = db
        async with ChatSession(make_agent(provider, Gate(released=True))) as first:
            head = await one_turn(first, "one")
        for session_id in (None, "conv-9"):
            agent = make_agent(provider, Gate(released=True))
            async with ChatSession(agent, parent_id=head, session_id=session_id) as session:
                assert session.root_run_id is None
                await one_turn(session, "two")
                assert session.root_run_id is None and session._last_context._session_id is None

    async def test_restore_keeps_the_root_and_an_older_snapshot_claims_none(self, db):
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_id="conv-7", session_store=store)
        await one_turn(session, "one")
        await session.close(keep=True)
        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, "conv-7")
        assert restored.root_run_id == "conv-7"
        await one_turn(restored, "two")
        assert restored._last_context._session_id == "conv-7"
        await restored.close(keep=True)

        snapshot = await store.load("conv-7")
        snapshot.root_run_id = None  # written before snapshots recorded the root
        await store.save(snapshot, expect_version=snapshot.version)
        older = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, "conv-7")
        assert older.root_run_id is None
        await one_turn(older, "three")
        assert older._last_context._session_id is None
        await older.close()

    async def test_a_generated_session_restored_before_its_first_turn(self, db):
        """Restored, a session never runs under its id: the run that starts the thread is the root."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.persist()
        await session.flush()
        await session.close(keep=True)
        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        assert restored.root_run_id is None
        first = await one_turn(restored, "hi")
        assert first != session.id and restored.root_run_id == first == restored._last_context._session_id
        assert (await store.load(session.id)).root_run_id == first
        await restored.close()

    @pytest.mark.parametrize("steps", range(16))
    async def test_the_session_id_is_one_run_at_most(self, db, steps):
        """Swept over where an interrupt lands in the first turn. A turn cut before it started is not run again,
        and any turn after it is another run: never a second run under the session's id (the session's records of
        the cut attempt would name the run that answers). The run that did start the thread is its root."""
        provider, _ = db
        session = ChatSession(make_agent(provider, Gate(released=True)))
        session.send("hi")
        for _ in range(steps):
            await asyncio.sleep(0)
        session.interrupt()
        await until(lambda: not session.busy and not session.pending_messages())
        log = [
            r for r in session.log.peek()[0] if isinstance(r, dict) and r.get("kind") in ("turn_started", "interrupt")
        ]
        await session.close()
        started = [r["run_id"] for r in log if r["kind"] == "turn_started"]
        assert len(set(started)) == len(started)
        for i, record in enumerate(log):
            before = [r["run_id"] for r in log[:i] if r["kind"] == "turn_started"]
            if record["kind"] == "interrupt" and record.get("run_id") and record["run_id"] not in before:
                cut = record["run_id"]  # cut before it started
                assert cut not in [r["run_id"] for r in log[i:] if r["kind"] == "turn_started"], f"{cut} ran again"
        assert session.root_run_id == (started[0] if started else None)

    async def test_an_older_snapshot_with_its_first_turn_in_flight_claims_no_root(self, db):
        """Written before the root was recorded (the platform's chat at the upgrade: a rolling deploy cuts the
        first turns still running), the dead first run recovery adopts is no proof of the thread's root: for the
        platform's chat that is its session id. No hint, as before the field, not the dead run's id."""
        provider, store = db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_id="conv-old", session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False
        gate.release.set()
        snapshot = await store.load("conv-old")
        assert snapshot.in_flight is not None and snapshot.in_flight["parent_id"] is None
        snapshot.root_run_id = None  # neither field existed
        snapshot.in_flight.pop("starts_thread", None)
        await store.save(snapshot, expect_version=snapshot.version)
        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, "conv-old")
        await records(restored, "turn_finished", 1, after=after_restore(restored))  # the recovery turn
        assert restored.root_run_id is None and restored._last_context._session_id is None
        await one_turn(restored, "after")
        assert restored._last_context._session_id is None
        await restored.close()

    async def test_a_first_turn_that_died_before_acting_does_not_name_the_thread(self, db):
        """Cut while its model thought (nothing dispatched), its message runs again under another id: that run
        starts the thread, and the hint follows it, not the id the dead run had."""
        provider, store = db
        model = ThinkingModel(slow={"first"})
        agent = Agent(name="agent", model=model, tools=[], tracing_provider=provider)
        session = ChatSession(agent, session_store=store)
        session.send("first")
        await asyncio.wait_for(model.thinking.wait(), 30)
        await session.flush()  # (the snapshot of its start may still be on its way)
        assert (await store.load(session.id)).root_run_id == session.id  # stored as it started
        await crash(session)
        provider.crashed = False
        model.slow.clear()
        restored = await ChatSession.from_store(agent, store, session.id)
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert model.answered == ["first"]
        assert restored.head != session.id and restored._last_context.parent_id is None
        assert restored.root_run_id == restored.head == restored._last_context._session_id
        await restored.flush()
        assert (await store.load(session.id)).root_run_id == restored.head
        await restored.close()


# What a snapshot held before root_run_id (timbal 54473c37, the version the platform's chat pins).
FIELDS_BEFORE_ROOT_RUN_ID = (
    "session_id",
    "agent",
    "config",
    "head",
    "turns",
    "last_status",
    "parked",
    "last_prompt",
    "last_options",
    "in_flight",
    "pending",
    "wakes",
    "resume",
    "log_cursor",
    "closed",
    "version",
)


def test_a_snapshot_built_by_position_keeps_its_fields():
    """``root_run_id`` is the last field: a snapshot built by position before it existed means the same."""
    snapshot = SessionSnapshot("s", "agent", {}, "head", 3, {"code": "success"}, True)
    assert (snapshot.head, snapshot.turns, snapshot.last_status, snapshot.parked) == (
        "head",
        3,
        {"code": "success"},
        True,
    )
    assert snapshot.root_run_id is None


class TriggerRecordingSqlite(CrashableSqlite):
    """Records, for every save it is asked for, the run and the trigger its root carries then."""

    saves: list = []

    @classmethod
    async def _store(cls, run_context):
        root = run_context.root_span()
        if root is not None:
            cls.saves.append((run_context.id, root.metadata.get("trigger")))
        await super()._store(run_context)


class TestEveryStoredTurnSaysWhatStartedIt:
    @pytest.mark.parametrize("durability", ["sync", "buffered"])
    async def test_every_save_of_every_turn_carries_its_trigger(self, tmp_path, durability):
        """From a turn's first save to its last, recovery turns included: the trigger is on the root as it is
        made, from the turn's run context (a store-before-acting provider saves before a tool batch)."""
        provider = TriggerRecordingSqlite.configured(
            _path=tmp_path / "timbal.db", crashed=False, saves=[], durability=durability, store_before_acting=True
        )
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_id="conv-t", session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False
        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, "conv-t")
        await records(restored, "turn_finished", 1, after=after_restore(restored))  # the recovery turn
        await one_turn(restored, "after")
        started = {
            r["run_id"]: r["trigger"]
            for r in restored.log.peek(after_restore(restored))[0]
            if isinstance(r, dict) and r.get("kind") == "turn_started"
        }
        await restored.close()
        assert [t["kind"] for t in started.values()] == ["recovery", "user_message"]
        saves = [(run_id, trigger) for run_id, trigger in provider.saves if run_id in started]
        assert {run_id for run_id, _ in saves} == set(started)
        assert all(trigger == started[run_id] for run_id, trigger in saves), saves


class TestThePlatformChatsPath:
    """The platform's own chat (monolith ``services/chat``, pinned to timbal 54473c37) hosts a session exactly so
    (``SessionHost._bring_in``): ``from_store``, else ``ChatSession(agent, session_id=<the platform's id>,
    session_store=...)`` with no ``parent_id``, stored before its first turn; let go with ``close(keep=True)``
    and brought back with ``from_store``. Its store keeps the snapshot as a JSON object and hands it back to
    ``SessionSnapshot.from_json``; its trace provider is buffered and stores before acting.

    Nothing it relied on changes, whether the snapshot it restores was written before this field or after: the
    session's id is the platform's, the first turn runs under a run id of its own with no parent (the platform
    files it under the session's reserved root run), and the next turn continues it."""

    PLATFORM_ID = "06b04a1f3c2d7e5f8000a1b2c3d4e5f6"

    @staticmethod
    def _agent(provider):
        return Agent(
            name="chat",
            model=TestModel(handler=handler),
            system_prompt="You are a helpful assistant.",
            tracing_provider=provider,
        )

    @staticmethod
    async def _bring_in(agent, store, session_id):
        try:
            return await ChatSession.from_store(agent, store, session_id)
        except LookupError:
            pass
        session = ChatSession(agent, session_id=session_id, session_store=store)
        await session.restore()
        session.persist()
        await session.flush()
        return session

    @staticmethod
    def _as_written_before_root_run_id(store, session_id):
        """The stored snapshot as 54473c37 wrote it: its JSON object without ``root_run_id`` (nor the
        ``answer_format`` and ``inbox_seen`` that came after it)."""
        import json

        stored, holder, until = store._rows[session_id]
        runtime = json.loads(stored.to_json())
        runtime.pop("version")
        later = {"root_run_id", "answer_format", "inbox_seen"}
        assert set(runtime) - later == set(FIELDS_BEFORE_ROOT_RUN_ID) - {"version"}
        for name in later:
            del runtime[name]
        older = SessionSnapshot.from_json(json.dumps(runtime))
        older.version = stored.version
        store._rows[session_id] = (older, holder, until)

    @staticmethod
    async def _memory(provider, run_id):
        trace = await provider.get(RunContext(parent_id=run_id, tracing_provider=provider))
        return [
            block["text"]
            for message in trace.get_path("chat")[0].memory
            for block in message["content"]
            if block.get("type") == "text"
        ]

    @pytest.mark.parametrize("written", ["before root_run_id", "with root_run_id"])
    async def test_open_a_turn_let_go_restore_a_turn(self, tmp_path, written):
        provider = CrashableSqlite.configured(
            _path=tmp_path / "timbal.db", crashed=False, durability="buffered", store_before_acting=True
        )
        store = InMemoryChatSessionStore()
        session = await self._bring_in(self._agent(provider), store, self.PLATFORM_ID)
        assert session.id == self.PLATFORM_ID and session.head is None
        assert (await store.load(self.PLATFORM_ID)).head is None  # stored before its first turn
        first = await one_turn(session, "one")
        assert first != self.PLATFORM_ID and session._last_context.parent_id is None
        assert session._last_context._session_id == self.PLATFORM_ID  # the hint: the platform's thread
        await session.close(keep=True)
        if written == "before root_run_id":
            self._as_written_before_root_run_id(store, self.PLATFORM_ID)

        restored = await self._bring_in(self._agent(provider), store, self.PLATFORM_ID)
        assert restored.id == self.PLATFORM_ID and restored.head == first and restored.turns == 1
        second = await one_turn(restored, "two")
        assert second not in (first, self.PLATFORM_ID) and restored._last_context.parent_id == first
        assert await self._memory(provider, second) == ["one", "echo: one", "two", "echo: two"]
        # Before this field nothing was sent; restored from such a snapshot, still nothing (the root is unknown).
        hint = None if written == "before root_run_id" else self.PLATFORM_ID
        assert restored._last_context._session_id == hint
        await restored.close(keep=True)
        assert (await store.load(self.PLATFORM_ID)).head == second


class TestEdges:
    async def test_a_queued_message_waits_for_the_recovery_turn(self, db):
        provider, store = db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        session.send("also this", mode="followup")
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        started = await records(restored, "turn_started", 2, after=after_restore(restored))
        await records(restored, "turn_finished", 2, after=after_restore(restored))
        assert [s["trigger"]["kind"] for s in started] == ["recovery", "user_message"]
        assert [o.output.collect_text() for o in root_outputs(restored)] == ["recovered", "echo: also this"]
        await restored.close()

    async def test_answers_stored_before_the_crash_resume_the_parked_turn(self, db):
        provider, store = db
        session, approval = await parked(provider, store, Charge(released=True))
        await session.close(keep=True)
        snapshot = await store.load(session.id)
        snapshot.resume = {approval.approval_id: True}  # resume() was stored, the turn never started
        await store.save(snapshot, expect_version=snapshot.version)

        charge = Charge(released=True)
        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert finished["status"]["code"] == "success" and not restored.parked
        assert charge.gate.calls == 1
        await restored.close()

    async def test_a_crash_during_a_resumed_approval_turn_is_recovered_without_charging_again(self, db):
        provider, store = db
        first = Charge()
        session, approval = await parked(provider, store, first)
        session.resume({approval.approval_id: True})
        await asyncio.wait_for(first.gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False

        again = Charge(released=True)
        restored = await ChatSession.from_store(gated_agent(provider, again), store, session.id)
        started = await records(restored, "turn_started", 2, after=after_restore(restored))
        await records(restored, "turn_finished", 2, after=after_restore(restored))
        # The question is abandoned (a resume that cancels it), not answered again: no second charge, and
        # nothing the model called after it runs again either. The recovery turn names the approved call.
        assert [s["trigger"]["kind"] for s in started] == ["resume", "recovery"]
        text = Message.validate(root_outputs(restored)[1].input["prompt"]).collect_text()
        assert "Started but not confirmed" in text and "charge(" in text
        assert first.gate.calls == 1 and again.gate.calls == 0
        assert not restored.parked
        await restored.close()

    async def test_a_dead_resume_is_not_answered_again_without_approval_claims_either(self, tmp_path):
        from timbal.state.tracing.providers.base import TracingProvider

        class NoClaims(CrashableSqlite):
            claim_approval = TracingProvider.claim_approval

        provider = NoClaims.configured(_path=tmp_path / "timbal.db", crashed=False)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        first = Charge()
        session, approval = await parked(provider, store, first)
        session.resume({approval.approval_id: True})
        await asyncio.wait_for(first.gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False

        again = Charge(released=True)
        restored = await ChatSession.from_store(gated_agent(provider, again), store, session.id)
        started = await records(restored, "turn_started", 2, after=after_restore(restored))
        await records(restored, "turn_finished", 2, after=after_restore(restored))
        assert [s["trigger"]["kind"] for s in started] == ["resume", "recovery"]
        # Not left parked for the user to approve a second time: that would charge again.
        assert not restored.parked and again.gate.calls == 0
        await restored.close()

    async def test_a_second_crash_during_the_recovery_turn(self, db):
        provider, store = db
        checking = Gate()

        def recovering(messages):
            text = last_user_text(messages)
            if "cut off by a server restart" in text:
                return "recovered" if messages[-1].role == "tool" else tool_call("check", f"check-{len(messages)}")
            return handler(messages)

        def agent(gate, check_gate):
            return Agent(
                name="agent",
                model=TestModel(handler=recovering),
                tools=[
                    Tool(name="work", handler=gate.work),
                    Tool(name="check", handler=check_gate.work, read_only=True),
                ],
                tracing_provider=provider,
            )

        gate = Gate()
        session = ChatSession(agent(gate, checking), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False

        second = await ChatSession.from_store(agent(Gate(), checking), store, session.id)
        await asyncio.wait_for(checking.entered.wait(), 30)  # the recovery turn is checking: crash again
        recovery_run = second.run_id
        await crash(second)
        provider.crashed = False

        third = await ChatSession.from_store(agent(Gate(), Gate(released=True)), store, session.id)
        (started,) = await records(third, "turn_started", 1, after=after_restore(third))
        await records(third, "turn_finished", 1, after=after_restore(third))
        assert started["trigger"]["dead_run_id"] == recovery_run
        text = Message.validate(root_outputs(third)[0].input["prompt"]).collect_text()
        assert "check(" in text
        assert root_outputs(third)[0].output.collect_text() == "recovered"
        await third.close()

    async def test_wakes_survive_with_their_tool_policies(self, db):
        provider, store = db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        session.wake("routine", key="r", tool_policy=["work"])
        session.wake("custom", key="c", tool_policy=lambda _tool: True)
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        wakes = [(w.kind, w.key, w.tool_policy) for w in restored._wakes]
        assert wakes == [
            ("recovery", "recovery", "read_only"),
            ("wake", "r", frozenset({"work"})),
            # A callable cannot be stored, and "read_only" could be wider than it was: no tools at all.
            ("wake", "c", frozenset()),
        ]
        await records(restored, "turn_finished", 3, after=after_restore(restored))
        await restored.close()

    async def test_interrupting_a_restored_parked_session_abandons_the_approval(self, db):
        provider, store = db
        charge = Charge(released=True)
        session, _ = await parked(provider, store, charge)
        await session.close(keep=True)

        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        restored.send("never mind", mode="interrupt")
        finished = await records(restored, "turn_finished", 2, after=after_restore(restored))
        assert finished[0]["status"]["code"] == "cancelled"
        assert root_outputs(restored)[-1].output.collect_text() == "echo: never mind"
        assert charge.gate.calls == 0
        await restored.close()

    async def test_an_owner_whose_lease_was_taken_cannot_write_before_the_new_owner_does(self, db):
        """Split brain: the lease lapsed (or renewing it failed) and another process took it, but has not
        written yet. The old owner's next save must fail, not the new owner's."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hi")
        await records(session, "turn_finished", 1)
        await session.flush()
        session._lease_task.cancel()  # renewals stopped: nothing notices the takeover but the save
        await store.release_lease(session.id, process_owner())  # as good as lapsed
        await store.acquire_lease(session.id, "elsewhere:1:x")
        version = (await store.load(session.id)).version
        session.wake("ping", key="p")
        await until(lambda: session.closed)
        assert session.closed and session.handed_off
        assert (await store.load(session.id)).version == version  # the new owner's version still stands

    async def test_a_restored_parked_wake_still_does_not_take_steered_messages(self, db):
        provider, store = db

        def pays(messages):
            if messages[-1].role == "tool":
                return "paid"
            text = last_user_text(messages)
            return tool_call("charge", "call-pay") if "pay" in text else f"echo: {text}"

        session = ChatSession(gated_agent(provider, Charge(), model_handler=pays), session_store=store)
        session.wake("pay the invoice", key="pay", tool_policy=None)
        await records(session, "turn_finished", 1)
        approval = next(e for e in session.log.peek()[0] if isinstance(e, ApprovalEvent))
        session.send("hello", mode="steer")  # parked: waits
        await session.flush()
        await session.close(keep=True)
        assert (await store.load(session.id)).last_options["steer"] is False

        restored = await ChatSession.from_store(
            gated_agent(provider, Charge(released=True), model_handler=pays), store, session.id
        )
        restored.resume({approval.approval_id: True})
        started = await records(restored, "turn_started", 2, after=after_restore(restored))
        await records(restored, "turn_finished", 2, after=after_restore(restored))
        # The wake's turn finishes alone; the user's message gets a turn of its own, with every tool.
        assert [s["trigger"]["kind"] for s in started] == ["resume", "user_message"]
        assert [o.output.collect_text() for o in root_outputs(restored)] == ["paid", "echo: hello"]
        await restored.close()

    async def test_a_newer_snapshot_from_another_owner_stops_the_session(self, db):
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hi")
        await records(session, "turn_finished", 1)
        await session.flush()
        foreign = await store.load(session.id)
        foreign.turns = 99
        await store.save(foreign, expect_version=foreign.version)
        session.wake("ping", key="p")
        await until(lambda: session.closed)
        assert session.closed
        assert (await store.load(session.id)).turns == 99

    async def test_a_failing_store_does_not_hang_and_the_next_change_retries(self, db, monkeypatch):
        provider, store = db
        real_save, failures = store.save, []

        async def flaky(snapshot, *, expect_version, owner=None):
            if not failures:
                failures.append(1)
                raise OSError("disk full")
            return await real_save(snapshot, expect_version=expect_version, owner=owner)

        monkeypatch.setattr(store, "save", flaky)
        async with ChatSession(make_agent(provider, Gate(released=True)), session_store=store) as session:
            session.send("hi")
            await asyncio.wait_for(session.flush(), 30)
            await records(session, "turn_finished", 1)
            await session.flush()
            snapshot = await store.load(session.id)
            assert failures and snapshot is not None and snapshot.turns == 1


class TestStores:
    @pytest.fixture(params=["memory", "sqlite"])
    def store(self, request, tmp_path):
        return InMemoryChatSessionStore() if request.param == "memory" else SqliteChatSessionStore(tmp_path / "s.db")

    async def test_save_is_a_compare_and_swap(self, store):
        snapshot = SessionSnapshot(session_id="s1", agent="agent", head="r1")
        version = await store.save(snapshot, expect_version=None)
        with pytest.raises(SnapshotConflict):
            await store.save(snapshot, expect_version=None)
        snapshot.head = "r2"
        assert await store.save(snapshot, expect_version=version) == version + 1
        with pytest.raises(SnapshotConflict):
            await store.save(snapshot, expect_version=version)
        loaded = await store.load("s1")
        assert loaded.head == "r2" and loaded.version == version + 1

    async def test_save_owns_the_version_and_freezes_the_payload(self, store):
        from dataclasses import dataclass

        @dataclass
        class Option:
            name: str

        snapshot = SessionSnapshot(session_id="s", agent="agent", config={"extra": Option("雪")})
        snapshot.resume = {"question": {"$answer": {"$cancel": "literal"}}}
        version = await store.save(snapshot, expect_version=None)
        assert version == 1 and snapshot.version == 0
        snapshot.resume.clear()
        snapshot.config["extra"].name = "changed"
        loaded = await store.load("s")
        assert loaded.version == version
        assert loaded.config == {"extra": {"name": "雪"}}
        assert loaded.resume == {"question": {"$answer": {"$cancel": "literal"}}}
        assert await store.list_ids(with_work=True) == ["s"]

    async def test_sqlite_writes_the_versioned_snapshot_once(self, tmp_path, monkeypatch):
        store = SqliteChatSessionStore(tmp_path / "chat.db")
        snapshot = SessionSnapshot(session_id="s", agent="agent", pending=[{"text": "next"}])
        encoded = []
        encode = SessionSnapshot.to_json

        def record(row):
            encoded.append(encode(row))
            return encoded[-1]

        monkeypatch.setattr(SessionSnapshot, "to_json", record)
        version = await store.save(snapshot, expect_version=None)
        snapshot.pending.clear()
        await store.save(snapshot, expect_version=version)
        first, second = map(SessionSnapshot.from_json, encoded)
        assert first.version == 1 and first.pending == [{"text": "next"}]
        assert second.version == 2 and not second.pending
        assert await store.load("s") == second
        assert not await store.list_ids(with_work=True)

    def test_a_snapshot_never_stores_a_value_as_its_text(self):
        """A value JSON cannot carry fails the write. Written as its ``str()`` it would read back as another
        value, with nothing to say so."""
        snapshot = SessionSnapshot(session_id="s", agent="agent", resume={"a1": ApprovalResolution(approved=True)})
        with pytest.raises(TypeError):
            snapshot.to_json()
        snapshot.resume = {"a1": ApprovalResolution(approved=True).model_dump(mode="json")}
        assert SessionSnapshot.from_json(snapshot.to_json()).resume == snapshot.resume
        # NaN and Infinity are not JSON either, though Python would write them: refused the same way.
        for not_json in (float("nan"), float("inf")):
            snapshot.resume = {"a1": {"approved": True, "metadata": {"ratio": not_json}}}
            with pytest.raises(ValueError):
                snapshot.to_json()

    async def test_a_save_with_an_owner_needs_the_lease(self, store):
        version = await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None)
        version = await store.save(await store.load("s1"), expect_version=version, owner="a")  # no lease yet
        await store.acquire_lease("s1", "a")
        with pytest.raises(SnapshotConflict):
            await store.save(await store.load("s1"), expect_version=version, owner="b")
        version = await store.save(await store.load("s1"), expect_version=version, owner="a")
        store.lease_ttl_s = -1.0
        await store.acquire_lease("s1", "a")  # a's lease has lapsed, but nobody took it...
        with pytest.raises(SnapshotConflict):  # ...so it is still a's: b must take it before writing
            await store.save(await store.load("s1"), expect_version=version, owner="b")
        await store.acquire_lease("s1", "b")
        with pytest.raises(SnapshotConflict):
            await store.save(await store.load("s1"), expect_version=version, owner="a")
        assert await store.save(await store.load("s1"), expect_version=version, owner="b") == version + 1

    async def test_a_lease_holds_until_it_expires_or_is_released(self, store):
        await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None)
        await store.acquire_lease("s1", "a")
        await store.acquire_lease("s1", "a")  # renewing
        with pytest.raises(SessionLeased):
            await store.acquire_lease("s1", "b")
        await store.release_lease("s1", "a")
        await store.acquire_lease("s1", "b")
        store.lease_ttl_s = -1.0  # b's next lease is already expired
        await store.acquire_lease("s1", "b")
        await store.acquire_lease("s1", "a")

    async def test_a_dead_local_holders_lease_is_free(self, store):
        """``kill -9``: the restarted process must not wait out the dead one's lease."""
        import socket
        import subprocess
        import sys

        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None)
        await store.acquire_lease("s1", f"{socket.gethostname()}:{dead.pid}:old")
        await store.acquire_lease("s1", process_owner())
        with pytest.raises(SessionLeased):  # a live one's (this process, as another owner id) holds
            await store.acquire_lease("s1", f"{socket.gethostname()}:{__import__('os').getpid()}:other")

    def test_the_liveness_probe_never_signals_on_windows(self, monkeypatch):
        """On Windows os.kill(pid, 0) is TerminateProcess: probing a live holder would kill it."""
        from timbal.state import chat_store

        def no_kill(*_):
            raise AssertionError("os.kill on Windows terminates the process")

        monkeypatch.setattr(chat_store.os, "name", "nt")
        monkeypatch.setattr(chat_store.os, "kill", no_kill)
        monkeypatch.setattr(chat_store, "_windows_pid_alive", lambda pid: pid == 42)
        assert chat_store._pid_alive(42) is True and chat_store._pid_alive(7) is False

    async def test_listing_and_deleting(self, store):
        await store.save(SessionSnapshot(session_id="idle", agent="agent"), expect_version=None)
        await store.save(
            SessionSnapshot(session_id="busy", agent="agent", pending=[{"id": "e", "text": "hi"}]), expect_version=None
        )
        await store.save(SessionSnapshot(session_id="gone", agent="agent", closed=True), expect_version=None)
        assert sorted(await store.list_ids()) == ["busy", "idle"]
        assert await store.list_ids(with_work=True) == ["busy"]
        await store.delete("idle")
        assert await store.load("idle") is None


class TestFindingSessionsWithWork:
    """Startup asks the store for the sessions that have work waiting. Idle ones stay in the table until
    they are deleted, and there are many more of them: the answer must not be read out of every row."""

    MESSAGE = {"id": "m1", "text": "hi", "source": "user", "lane": "later", "mode": "followup", "posted_at": 0.0}

    async def _store_with_idle_rows(self, tmp_path, idle=40):
        store = SqliteChatSessionStore(tmp_path / "sessions.db")
        for n in range(idle):
            await store.save(SessionSnapshot(session_id=f"idle-{n:02d}", agent="agent"), expect_version=None)
        await store.save(
            SessionSnapshot(session_id="queued", agent="agent", pending=[self.MESSAGE]), expect_version=None
        )
        await store.save(
            SessionSnapshot(session_id="waking", agent="agent", wakes=[{"id": "w1", "text": "tick"}]),
            expect_version=None,
        )
        return store

    async def test_only_the_rows_with_work_are_looked_at(self, tmp_path, monkeypatch):
        store = await self._store_with_idle_rows(tmp_path)
        read = []
        real = SessionSnapshot.from_json.__func__
        monkeypatch.setattr(
            SessionSnapshot, "from_json", classmethod(lambda cls, raw: read.append(1) or real(cls, raw))
        )
        assert await store.list_ids(with_work=True) == ["queued", "waking"]
        assert read == []  # no snapshot was parsed to tell

        def plan(conn):
            from timbal.state.chat_store import _WITH_WORK_SQL

            return " ".join(row[-1] for row in conn.execute(f"EXPLAIN QUERY PLAN {_WITH_WORK_SQL}"))

        assert "idx_chat_sessions_work" in await store._run(plan)  # nor a row without work visited

    async def test_the_mark_follows_every_save(self, tmp_path):
        store = SqliteChatSessionStore(tmp_path / "sessions.db")
        version = await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None)
        assert await store.list_ids(with_work=True) == []
        version = await store.save(
            SessionSnapshot(session_id="s1", agent="agent", pending=[self.MESSAGE]), expect_version=version
        )
        assert await store.list_ids(with_work=True) == ["s1"]
        version = await store.save(
            SessionSnapshot(session_id="s1", agent="agent", pending=[self.MESSAGE], closed=True),
            expect_version=version,
            owner="a",
        )
        assert await store.list_ids(with_work=True) == []  # closed: its work goes nowhere
        await store.save(
            SessionSnapshot(session_id="s1", agent="agent", resume={"a1": True}), expect_version=version, owner="a"
        )
        assert await store.list_ids(with_work=True) == ["s1"]
        assert await store.list_ids() == ["s1"]

    async def test_rows_written_before_the_mark_are_still_found(self, tmp_path):
        """A file from before the column: its rows carry no mark until they are written again."""
        import sqlite3

        path = tmp_path / "old.db"
        conn = sqlite3.connect(path)
        conn.execute(
            "CREATE TABLE chat_sessions (session_id TEXT PRIMARY KEY, agent TEXT NOT NULL, snapshot TEXT NOT NULL, "
            "version INTEGER NOT NULL, lease_owner TEXT, lease_until REAL, updated_at INTEGER NOT NULL)"
        )
        rows = [
            SessionSnapshot(session_id="old-idle", agent="agent", version=1),
            SessionSnapshot(session_id="old-queued", agent="agent", version=1, pending=[self.MESSAGE]),
        ]
        for row in rows:
            conn.execute(
                "INSERT INTO chat_sessions (session_id, agent, snapshot, version, updated_at) VALUES (?, ?, ?, 1, 0)",
                (row.session_id, row.agent, row.to_json()),
            )
        conn.execute(
            "INSERT INTO chat_sessions (session_id, agent, snapshot, version, updated_at) "
            "VALUES ('old-broken', 'agent', '{not json', 1, 0)"
        )
        conn.commit()
        conn.close()

        store = SqliteChatSessionStore(path)
        assert await store.list_ids(with_work=True) == ["old-queued"]  # the unreadable one is skipped, not fatal
        idle = await store.load("old-idle")
        idle.wakes = [{"id": "w1", "text": "tick"}]
        await store.save(idle, expect_version=1)
        assert await store.list_ids(with_work=True) == ["old-idle", "old-queued"]
        assert sorted(await store.list_ids()) == ["old-idle", "old-queued"]


class TestWriteAhead:
    async def test_a_message_is_stored_before_its_receipt_is_trusted(self, db):
        provider, store = db
        gate = Gate()
        async with ChatSession(make_agent(provider, gate), session_store=store) as session:
            session.send("start")
            await asyncio.wait_for(gate.entered.wait(), 30)
            queued = session.send("later", mode="followup")
            await session.flush()
            snapshot = await store.load(session.id)
            assert [event["id"] for event in snapshot.pending] == [queued.id]
            assert snapshot.in_flight["run_id"] == session.run_id
            gate.release.set()
            await records(session, "turn_finished", 2)
            await session.flush()
            snapshot = await store.load(session.id)
            assert snapshot.pending == [] and snapshot.in_flight is None
            assert snapshot.head == session.head and snapshot.turns == 2
        assert await store.load(session.id) is None  # closed for good

    async def test_without_a_store_nothing_is_stored(self, db):
        provider, _ = db
        async with ChatSession(make_agent(provider, Gate(released=True))) as session:
            session.send("hi")
            await records(session, "turn_finished", 1)
            assert session.state()["durable"] is False


class TestRestore:
    async def test_sqlite_takes_the_lease_and_reads_the_snapshot_in_one_job(self, db, monkeypatch):
        provider, store = db
        await store.save(SessionSnapshot(session_id="s", agent="agent"), expect_version=None)
        original = store._run
        jobs = []

        async def count(operation, **kwargs):
            jobs.append(operation)
            return await original(operation, **kwargs)

        monkeypatch.setattr(store, "_run", count)
        session = await ChatSession.from_store(make_agent(provider, Gate()), store, "s")
        try:
            assert len(jobs) == 1
            assert session._version == 1
            with pytest.raises(SessionLeased):
                await store.acquire_lease("s", "another:1:owner")
        finally:
            await session.close()

    async def test_restore_cannot_serve_a_row_when_sqlite_ignores_the_lease_write(self, db):
        provider, store = db
        await store.save(SessionSnapshot(session_id="s", agent="agent"), expect_version=None)
        await store._run(
            lambda conn: conn.execute(
                "CREATE TRIGGER refuse BEFORE UPDATE OF lease_owner ON chat_sessions BEGIN SELECT RAISE(IGNORE); END"
            )
        )
        with pytest.raises(SessionLeased):
            await ChatSession.from_store(make_agent(provider, Gate()), store, "s")
        assert not await chat_session.served_here(store, "s")
        assert not await store.lease_held("s")
        assert (await store.load("s")).version == 1

    async def test_failed_sqlite_restore_rolls_back_the_grant(self, db, monkeypatch):
        provider, store = db
        await store.save(SessionSnapshot(session_id="s", agent="agent"), expect_version=None)
        reads = []

        def fail(conn, session_id):
            reads.append((session_id, conn.in_transaction))
            raise OSError("read interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(store, "_snapshot_row", fail)
            with pytest.raises(OSError, match="read interrupted"):
                await ChatSession.from_store(make_agent(provider, Gate()), store, "s")
        assert reads == [("s", True)]
        assert not await store.lease_held("s")
        assert not await chat_session.served_here(store, "s")
        another = await ChatSession.from_store(make_agent(provider, Gate()), store, "s")
        await another.close()

    async def test_restore_keeps_the_order_of_overridden_store_operations(self, db):
        provider, original = db
        operations = []

        class Wrapped(SqliteChatSessionStore):
            async def acquire_lease(self, session_id, owner):
                await super().acquire_lease(session_id, owner)
                operations.append("acquired")

            async def load(self, session_id):
                operations.append("loaded")
                return await super().load(session_id)

        store = Wrapped(original.path)
        await store.save(SessionSnapshot(session_id="s", agent="agent"), expect_version=None)
        session = await ChatSession.from_store(make_agent(provider, Gate()), store, "s")
        try:
            assert operations == ["acquired", "loaded"]
        finally:
            await session.close()

    async def test_two_restarts_before_admission_preserve_receipt_and_reconnect_gap(self, db, monkeypatch):
        provider, store = db
        agent = make_agent(provider, Gate(released=True))
        with monkeypatch.context() as patch:
            patch.setattr(ChatSession, "_ensure_worker", lambda _session: None)
            original = ChatSession(agent, session_store=store)
            event = original.send("survive")
            await original.flush()
            cursor = original.log.cursor_end
            await kill(original)
            restored = await ChatSession.from_store(agent, store, original.id)
            await restored.flush()
            assert restored.log.read(cursor)[2]
            cursor = restored.log.cursor_end
            assert [item["id"] for item in (await store.load(original.id)).pending] == [event.id]
            await kill(restored)
        final = await ChatSession.from_store(agent, store, original.id)
        try:
            assert final.log.read(cursor)[2]
            await records(final, "turn_finished", 1, after=final.log.forgotten_through)
            await final.flush()
            assert not (await store.load(final.id)).has_work()
            assert [o.output.collect_text() for o in root_outputs(final)] == ["echo: survive"]
        finally:
            await final.close()

    async def test_a_parked_session_comes_back_with_its_queue_and_can_be_answered(self, db):
        provider, store = db
        charged = []
        session = ChatSession(make_agent(provider, Gate(), charged), session_store=store)
        session.send("pay")
        await records(session, "turn_finished", 1)
        approval = next(e for e in session.log.peek()[0] if isinstance(e, ApprovalEvent))
        waiting = session.send("hello?", mode="followup")
        old_cursor = session.log.cursor_end
        await session.close(keep=True)

        restored = await ChatSession.from_store(make_agent(provider, Gate(), charged), store, session.id)
        state = restored.state()
        assert state["parked"] and [p["event_id"] for p in state["pending"]] == [waiting.id]
        assert state["pending_approvals"][0]["approval_id"] == approval.approval_id
        assert restored.log.cursor_end > old_cursor
        restored.resume({approval.approval_id: True})
        await records(restored, "turn_finished", 2, after=restored.log.forgotten_through)
        assert charged == [1]
        assert [o.output.collect_text() for o in root_outputs(restored)] == ["done", "echo: hello?"]
        await restored.close()

    async def test_a_turn_that_died_mid_tool_gets_a_read_only_recovery_turn(self, db):
        provider, store = db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        dead_run = session.run_id
        await crash(session)
        provider.crashed = False

        again = Gate(released=True)
        restored = await ChatSession.from_store(make_agent(provider, again), store, session.id)
        (started,) = await records(restored, "turn_started", 1, after=restored.log.forgotten_through)
        (finished,) = await records(restored, "turn_finished", 1, after=restored.log.forgotten_through)
        assert started["trigger"] == {"kind": "recovery", "dead_run_id": dead_run, "cut": "crash"}
        assert started["parent_id"] == dead_run
        assert root_outputs(restored)[0].output.collect_text() == "recovered"
        prompt = root_outputs(restored)[0].input["prompt"]
        text = Message.validate(prompt).collect_text()
        assert "Started but not confirmed" in text and "work(" in text
        assert "can only read" in text  # read-only: it cannot redo a write on its own
        assert again.calls == 0  # nothing re-run behind the model's back
        await restored.close()

    async def test_the_notice_tells_completed_calls_from_unconfirmed_ones(self, db):
        provider, store = db
        gate = Gate()

        def agent():
            return Agent(
                name="agent",
                model=TestModel(handler=two_step),
                tools=[Tool(name="lookup", handler=lambda: "2 unread"), Tool(name="work", handler=gate.work)],
                tracing_provider=provider,
            )

        session = ChatSession(agent(), session_store=store)
        session.send("go")
        await asyncio.wait_for(gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(agent(), store, session.id)
        notice = restored._wakes[0].text
        assert "Completed before the restart: lookup({}) → 2 unread." in notice
        assert "Started but not confirmed (each may or may not have run): work({})." in notice
        await restored.close()

    async def test_the_notice_pairs_dispatched_calls_with_their_own_spans(self, db):
        """A dispatch to a tool that does not exist leaves a ``call_tool`` span of its own (the error). It is
        that call's span, not the span of an earlier dispatch that ran as its tool: each request is paired
        by the tool call id its span recorded, so the earlier call is listed once, with its own outcome."""
        provider, store = db
        gate = Gate()
        steps = ["lookup", "send_rocket", "work"]

        def through_call_tool(messages):
            if "cut off by a server restart" in last_user_text(messages):
                return "recovered"
            name = steps[len([m for m in messages if m.role == "tool"])]
            return Message(
                role="assistant",
                content=[ToolUseContent(id=f"call-{name}", name="call_tool", input={"name": name, "arguments": {}})],
                stop_reason="tool_use",
            )

        def agent():
            return Agent(
                name="agent",
                model=TestModel(handler=through_call_tool),
                tools=[
                    Tool(name="lookup", handler=lambda: "2 unread", defer_loading=True),
                    Tool(name="work", handler=gate.work, defer_loading=True),
                ],
                tool_search="dispatch",
                tracing_provider=provider,
            )

        session = ChatSession(agent(), session_store=store)
        session.send("go")
        await asyncio.wait_for(gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(agent(), store, session.id)
        notice = restored._wakes[0].text
        completed, unconfirmed = notice.split("Started but not confirmed")
        asked = {name: f"call_tool({{'name': '{name}'" for name in steps}  # each request, as the notice labels it
        # Each call once, with its own outcome (before: the lookup got the failed dispatch's span, and its own
        # span was then listed again as a call nobody had asked for).
        assert notice.count("lookup") == 1 and f"{asked['lookup']}, 'arguments': {{}}}}) → 2 unread" in completed
        assert notice.count(asked["send_rocket"]) == 1 and "No tool named 'send_rocket'" in completed  # ran, failed
        assert notice.count("work") == 1 and asked["work"] in unconfirmed
        await restored.close()

    async def test_the_notice_names_a_dispatched_call_once(self, db):
        """``tool_search="dispatch"``: the model asks for ``call_tool(name=…)`` and the tool runs under its own
        span. The notice pairs the two, so one call is not listed twice (once completed, once unconfirmed)."""
        provider, store = db
        gate = Gate()

        def through_call_tool(messages):
            if "cut off by a server restart" in last_user_text(messages):
                return "recovered"
            results = [m for m in messages if m.role == "tool"]
            name = "lookup" if not results else "work"
            return Message(
                role="assistant",
                content=[ToolUseContent(id=f"call-{name}", name="call_tool", input={"name": name, "arguments": {}})],
                stop_reason="tool_use",
            )

        def agent():
            return Agent(
                name="agent",
                model=TestModel(handler=through_call_tool),
                tools=[
                    Tool(name="lookup", handler=lambda: "2 unread", defer_loading=True),
                    Tool(name="work", handler=gate.work, defer_loading=True),
                ],
                tool_search="dispatch",
                tracing_provider=provider,
            )

        session = ChatSession(agent(), session_store=store)
        session.send("go")
        await asyncio.wait_for(gate.entered.wait(), 30)
        dispatched = (await store.load(session.id)).in_flight["dispatched"]
        assert [call["name"] for call in dispatched] == ["call_tool", "call_tool"]  # as the model asked for them
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(agent(), store, session.id)
        notice = restored._wakes[0].text
        assert notice.count("lookup") == 1 and "lookup" in notice.split("Completed before the restart")[1]
        assert notice.count("work") == 1
        completed, unconfirmed = notice.split("Started but not confirmed")
        assert "lookup" in completed and "work" in unconfirmed
        await restored.close()

    async def test_a_turn_that_asked_for_tools_and_left_no_trace_is_not_run_again(self, db):
        """A provider that saves a run at its end (or in the background) holds nothing of a turn cut mid-tool.
        The session stored that the model had asked for tools before any ran: the input is not queued again."""
        provider, store = db
        provider.crashed = True  # no trace of the dead turn ever lands
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        dispatched = (await store.load(session.id)).in_flight["dispatched"]
        assert [call["name"] for call in dispatched] == ["work"]  # stored before the tool ran
        await crash(session)
        provider.crashed = False

        again = Gate(released=True)
        restored = await ChatSession.from_store(make_agent(provider, again), store, session.id)
        assert restored.state()["pending"] == []
        notice = restored._wakes[0].text
        assert 'It was answering: "start".' in notice and "not recorded before the restart" in notice
        assert "Started but not confirmed (each may or may not have run): work(" in notice
        (started,) = await records(restored, "turn_started", 1, after=restored.log.forgotten_through)
        assert started["trigger"]["kind"] == "recovery"
        (finished,) = await records(restored, "turn_finished", 1, after=restored.log.forgotten_through)
        assert finished["status"]["code"] == "success"
        assert root_outputs(restored)[0].output.collect_text() == "recovered"
        assert again.calls == 0  # the tool was not run a second time
        await restored.close()

    @pytest.mark.parametrize("copy_location", ["snapshot", "task_store"])
    @pytest.mark.parametrize("policy", ["continue", "notify", "drop"])
    async def test_untraced_recovery_consumes_a_duplicate_of_the_input_it_reports(self, db, copy_location, policy):
        provider, store = db
        first = Gate()
        session = ChatSession(make_agent(provider, first), session_store=store)
        await one_turn(session, "hello")
        provider.crashed = True
        sent = session.send("start")
        await asyncio.wait_for(first.entered.wait(), 30)
        later = session.send("next", mode="followup")
        await crash(session)
        saved = await store.load(session.id)
        assert not saved.in_flight.get("stopped") and saved.in_flight["dispatched"]
        (taken,) = saved.in_flight["events"]
        assert taken["id"] == sent.id
        # Both durable and same-process queues can hold a second copy of the same event ID.
        held = None
        if copy_location == "snapshot":
            saved.pending.insert(0, taken)
            await store.save(saved, expect_version=saved.version, owner=process_owner())
        else:
            held = session.store.restore_event(taken)
        provider.crashed = False
        again = Gate(released=True)
        restored = await ChatSession.from_store(make_agent(provider, again), store, session.id, on_dead_turn=policy)
        try:
            assert [event["event_id"] for event in restored.pending_messages()] == [later.id]
            if held is not None:
                assert (held.state, held.run_id) == ("delivered", saved.in_flight["run_id"])
            await until(lambda: not restored.busy and not restored.pending_messages() and not restored._wakes)
            assert again.calls == 0
        finally:
            await restored.close()

    @pytest.mark.parametrize("stop", ["only_its_message_stored", "only_stored_with_the_turn"])
    async def test_a_turn_its_user_stopped_that_left_no_trace_is_not_told_to_go_on(self, db, stop):
        """As above, and the user had stopped the turn (its stop message stored, or only the stop stored with the
        turn, ``interrupt()``'s): the recovery turn is told the user stopped it, not to continue where it left off,
        and the stop's own turn comes after it."""
        from timbal.core.chat_recovery import _RECOVERY_ADVICE, _STOPPED_ADVICE, _STOPPED_REDO_ADVICE

        provider, store = db
        provider.crashed = True  # no trace of the dead turn ever lands
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        if stop == "only_its_message_stored":
            session.send("never mind", mode="interrupt", defer_cut=True)
        else:
            session._in_flight["stopped"] = True
            session._persist()
        await session.flush()
        await crash(session)
        provider.crashed = False

        again = Gate(released=True)
        restored = await ChatSession.from_store(make_agent(provider, again), store, session.id)
        if stop == "only_stored_with_the_turn":
            restored.send("never mind")
        notice = restored._wakes[0].text
        assert 'It was answering: "start".' in notice and "not recorded before the restart" in notice
        advice = _STOPPED_ADVICE.format(when="before the restart")
        assert notice.endswith(f"\n{advice} {_STOPPED_REDO_ADVICE}")  # a call of it may have run
        assert _RECOVERY_ADVICE not in notice
        started = await records(restored, "turn_started", 2, after=restored.log.forgotten_through)
        assert [s["trigger"]["kind"] for s in started] == ["recovery", "user_message"]
        await until(lambda: not restored.busy and not restored.pending_messages() and not restored._wakes)
        assert again.calls == 0
        await restored.close()

    async def test_a_turn_that_died_before_asking_for_a_tool_is_queued_again(self, db):
        provider, store = db
        provider.crashed = True  # no trace of the dead turn ever lands
        thinking = asyncio.Event()

        async def before_the_model() -> None:
            thinking.set()
            await asyncio.sleep(30)  # the process dies here: started, the model not called yet

        agent = Agent(
            name="agent", model=TestModel(handler=handler), pre_hook=before_the_model, tracing_provider=provider
        )
        session = ChatSession(agent, session_store=store)
        sent = session.send("hello")
        await asyncio.wait_for(thinking.wait(), 30)
        await crash(session)
        provider.crashed = False
        assert "dispatched" not in (await store.load(session.id)).in_flight

        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        assert [p["event_id"] for p in restored.state()["pending"]] == [sent.id]
        (finished,) = await records(restored, "turn_finished", 1, after=restored.log.forgotten_through)
        assert finished["status"]["code"] == "success"
        assert root_outputs(restored)[0].output.collect_text() == "echo: hello"
        await restored.close()

    async def test_a_turn_cut_by_shutdown_is_recovered_too(self, db):
        provider, store = db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        await session.close(keep=True)

        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        (started,) = await records(restored, "turn_started", 1, after=restored.log.forgotten_through)
        assert started["trigger"]["kind"] == "recovery" and started["trigger"]["cut"] == "shutdown"
        await records(restored, "turn_finished", 1, after=restored.log.forgotten_through)
        await restored.close()

    async def test_a_turn_that_had_ended_when_the_session_closed_is_not_a_cut_one(self, db):
        """A shutdown that comes between a turn ending and the session recording it must not store the turn
        as cut: here it ended waiting for an approval, and a recovery turn would be chained onto it."""
        provider, store = db
        charge = Charge(released=True)
        session = ChatSession(gated_agent(provider, charge), session_store=store)
        real_pump, closing = session._pump, []

        async def pump(*args, **kwargs):
            output = await real_pump(*args, **kwargs)
            # Runs once the turn's task is over, before the worker has settled the turn.
            closing.append(asyncio.get_running_loop().create_task(session.close(keep=True)))
            return output

        session._pump = pump
        session.send("pay")
        await until(lambda: closing)
        await closing[0]
        stored = await store.load(session.id)
        assert stored.in_flight is None and stored.parked and stored.turns == 1

        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        assert restored.parked and restored._wakes == []  # the approval still waits; nothing to recover
        (approval,) = restored.state()["pending_approvals"]
        restored.resume({approval["approval_id"]: True})
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert finished["status"]["code"] == "success" and charge.gate.calls == 1
        await restored.close()

    async def test_a_second_cancellation_of_the_worker_does_not_cut_the_turns_cleanup(self, db):
        """Stopping waits for the turn to be over, also when something cancels the worker again meanwhile (a
        second close, the loop shutting down): the turn's own cleanup is not interrupted, and what is read
        afterwards is the outcome of a task that has ended."""
        provider, store = db
        entered, cleaned = asyncio.Event(), []

        async def work() -> str:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await asyncio.sleep(0.2)  # letting go of what it held takes a moment
                cleaned.append("done")
                raise
            return "worked"

        agent = Agent(
            name="agent",
            model=TestModel(handler=handler),
            tools=[Tool(name="work", handler=work)],
            tracing_provider=provider,
        )
        session = ChatSession(agent, session_store=store)
        session.send("start")
        await asyncio.wait_for(entered.wait(), 30)
        worker = session._worker
        closing = asyncio.get_running_loop().create_task(session.close(keep=True))
        await asyncio.sleep(0.05)
        worker.cancel()  # again, while the turn is still cleaning up
        await closing
        assert cleaned == ["done"] and not session.busy
        assert (await store.load(session.id)).in_flight["cut"] == "shutdown"  # cut by the close: recovered later

    async def test_a_run_that_ended_by_itself_is_adopted_even_if_marked_cut(self, db):
        provider, store = db
        charge = Charge(released=True)
        session, approval = await parked(provider, store, charge)
        await session.close(keep=True)
        snapshot = await store.load(session.id)
        snapshot.in_flight = {  # as a shutdown that cancelled the worker right after the run ended left it
            "run_id": snapshot.head,
            "parent_id": None,
            "trigger": {"kind": "user_message"},
            "events": [],
            "wake": None,
            "cut": "shutdown",
        }
        await store.save(snapshot, expect_version=snapshot.version)

        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        assert restored.parked and restored._wakes == []
        assert restored.state()["pending_approvals"][0]["approval_id"] == approval.approval_id
        await restored.close()

    @pytest.mark.parametrize("on_dead_turn", ["notify", "drop"])
    async def test_on_dead_turn_can_skip_the_recovery_turn(self, db, on_dead_turn):
        provider, store = db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store, on_dead_turn=on_dead_turn)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        await asyncio.sleep(0.1)
        assert restored.turns == 1 and not restored.busy  # no turn of its own
        notices = [e for e in restored.store.pending_events() if e.key == "recovery"]
        assert len(notices) == (1 if on_dead_turn == "notify" else 0)
        await restored.close()

    async def test_a_turn_that_finished_before_the_snapshot_is_adopted(self, db):
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hi")
        await records(session, "turn_finished", 1)
        await session.flush()
        snapshot = await store.load(session.id)
        snapshot.in_flight = {"run_id": session.head, "parent_id": None, "trigger": {}, "events": []}
        await store.save(snapshot, expect_version=snapshot.version)
        session._lost = True
        await session.close()

        restored = await ChatSession.from_store(make_agent(provider, Gate()), store, session.id)
        await asyncio.sleep(0.05)
        assert restored.head == session.head and not restored.busy and restored.last_status["code"] == "success"
        await restored.close()

    async def test_another_live_process_keeps_its_session(self, db):
        provider, store = db
        session = ChatSession(make_agent(provider, Gate()), session_store=store)
        session.send("hi")
        await records(session, "turn_finished", 1)
        await session.flush()
        await store.release_lease(session.id, process_owner())
        await store.acquire_lease(session.id, "another-process")
        with pytest.raises(SessionLeased):
            await ChatSession.from_store(make_agent(provider, Gate()), store, session.id)
        session._lost = True
        await session.close()

    async def test_unknown_and_foreign_sessions(self, db):
        provider, store = db
        with pytest.raises(LookupError):
            await ChatSession.from_store(make_agent(provider, Gate()), store, "nope")
        session = ChatSession(make_agent(provider, Gate()), session_store=store)
        session.send("hi")
        await records(session, "turn_finished", 1)
        await session.close(keep=True)
        other = Agent(name="other", model=TestModel(responses=["x"]), tracing_provider=provider)
        with pytest.raises(ValueError, match="belongs to agent"):
            await ChatSession.from_store(other, store, session.id)

    async def test_an_old_cursor_gets_a_gap_then_the_new_events(self, db):
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hi")
        await records(session, "turn_finished", 1)
        old = session.log.cursor_end
        await session.close(keep=True)
        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        events, _, gapped = restored.log.read(old)
        assert gapped and events == []
        restored.send("again")
        await records(restored, "turn_finished", 1, after=restored.log.forgotten_through)
        assert root_outputs(restored)[0].output.collect_text() == "echo: again"
        await restored.close()


class FlakyReads(CrashableSqlite):
    """The next ``fail_reads`` reads of a run fail; the next ``slow_reads`` take ``read_delay`` seconds."""

    fail_reads = 0
    slow_reads = 0
    read_delay = 0.0

    @classmethod
    async def _flaky(cls):
        if cls.slow_reads > 0:
            cls.slow_reads -= 1
            await asyncio.sleep(cls.read_delay)
        if cls.fail_reads > 0:
            cls.fail_reads -= 1
            raise OSError("store unreachable")

    @classmethod
    async def get(cls, run_context):
        await cls._flaky()
        return await super().get(run_context)

    @classmethod
    async def get_strict(cls, run_context):
        await cls._flaky()
        return await super().get_strict(run_context)


@pytest.fixture
def flaky_db(tmp_path):
    provider = FlakyReads.configured(
        _path=tmp_path / "timbal.db", crashed=False, fail_reads=0, slow_reads=0, read_delay=0.0
    )
    return provider, SqliteChatSessionStore(tmp_path / "timbal.db")


class TestAStoppedTurnThatDied:
    """The user stops a turn (a message sent as ``interrupt``) and the process dies before the stop took effect
    in what was stored. The turn had run no tool call, so a restart would queue its message again: behind the
    stop, where it reads as the user's latest words, and the gated tool it asked for is asked for again (and,
    approved, runs). Live, the stop cut that turn and its request was never acted on again (CI, Windows: the
    `approval_abandoned_as_it_parks` sweep under a trace outage, its `dispatched` write never landing)."""

    async def _stopped_before_its_tool(self, db, charge):
        """``pay``'s model asks for the charge; the turn is held before it records that call (the write that
        would, never landed), and the stop is sent and stored (acknowledged), the cut not made yet."""
        provider, store = db
        session = ChatSession(gated_agent(provider, charge), session_store=store)
        about_to_dispatch = asyncio.Event()

        async def held(_in_flight, _context, _agent_path, _calls):
            about_to_dispatch.set()
            await asyncio.Event().wait()

        session._note_dispatch = held
        session.send("pay")
        await asyncio.wait_for(about_to_dispatch.wait(), 30)
        stop = session.send("never mind", mode="interrupt", defer_cut=True)
        await session.flush()
        stored = await store.load(session.id)
        assert stored.in_flight is not None and not stored.in_flight.get("dispatched")
        assert [event["text"] for event in stored.pending] == ["never mind"]
        return provider, store, session, stop

    async def _restored(self, provider, store, session, charge):
        if not session.closed:
            await crash(session)
        provider.crashed = False
        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await until(lambda: not restored.busy and not restored.pending_messages())
        return restored

    async def _the_stop_holds(self, restored, charge):
        assert not restored.parked, "the stopped request asked for the charge again"
        assert charge.gate.calls == 0
        outputs = root_outputs(restored)
        assert [output.output.collect_text() for output in outputs] == ["echo: never mind"]
        # Not lost: the next turn read it, named as what the user stopped.
        run = await restored._load_run(outputs[-1].run_id)
        texts = [str(message.get("content")) for message in run.root_span().memory]
        notice = next(text for text in texts if "stopped that turn" in text)
        assert '"pay"' in notice and "cut off by a server restart" in notice

    async def test_only_the_stop_message_was_stored(self, db):
        charge = Charge(released=True)
        provider, store, session, _ = await self._stopped_before_its_tool(db, charge)
        assert not (await store.load(session.id)).in_flight.get("stopped")
        restored = await self._restored(provider, store, session, charge)
        await self._the_stop_holds(restored, charge)
        await restored.close()

    async def test_the_stop_was_stored_with_the_turn(self, db):
        charge = Charge(released=True)
        provider, store, session, stop = await self._stopped_before_its_tool(db, charge)
        # The cut reached the turn (_interrupt_now marks it stopped and stores that), and the process died
        # before the turn was cancelled and settled.
        session._in_flight["stopped"] = True
        session._persist()
        await session.flush()
        assert (await store.load(session.id)).in_flight["stopped"] is True
        restored = await self._restored(provider, store, session, charge)
        await self._the_stop_holds(restored, charge)
        await restored.close()

    async def test_its_messages_listed_as_pending_too_are_not_queued_again(self, db):
        """A turn cut before it started hands its messages back, so a snapshot can list them both with the turn
        and as pending. Dropped as stopped, they are not restored from the pending list either."""
        charge = Charge(released=True)
        provider, store, session, _ = await self._stopped_before_its_tool(db, charge)
        await crash(session)
        stored = await store.load(session.id)
        stored.pending = [*stored.in_flight["events"], *stored.pending]
        await store.save(stored, expect_version=stored.version, owner=process_owner())
        restored = await self._restored(provider, store, session, charge)
        await self._the_stop_holds(restored, charge)
        await restored.close()

    async def test_a_resume_stopped_before_its_tool_is_not_answered_again(self, db):
        """The user approves, then stops the turn acting on it before it records the charge; only the stop message
        is stored. The answers go back with the question, which the stop abandons: approved or not, the charge
        does not run."""
        provider, store = db
        charge = Charge(released=True)
        session, approval = await parked(provider, store, charge)
        about_to_dispatch = asyncio.Event()

        async def held(_in_flight, _context, _agent_path, _calls):
            about_to_dispatch.set()
            await asyncio.Event().wait()

        session._note_dispatch = held
        session.resume({approval.approval_id: True})
        await asyncio.wait_for(about_to_dispatch.wait(), 30)
        session.send("never mind", mode="interrupt", defer_cut=True)
        await session.flush()
        stored = await store.load(session.id)
        assert stored.in_flight["resume"] and not stored.in_flight.get("stopped")
        await crash(session)
        provider.crashed = False
        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        await records(restored, "turn_finished", 2, after=after_restore(restored))
        await until(lambda: not restored.busy and not restored.pending_messages())
        assert not restored.parked and charge.gate.calls == 0
        assert root_outputs(restored)[-1].output.collect_text() == "echo: never mind"
        await restored.close()

    async def test_a_message_steered_into_a_stopped_resume_is_not_run_again(self, db):
        """As above, and the resume had taken a steered message before any of its calls was recorded (a resume whose
        pending calls all come back without running steers at its next step, issue #360's review). Queued again, it
        would run behind the stop and ask for the charge again; it is named to the next turn as something the user
        stopped instead."""
        provider, store = db
        charge = Charge(released=True)
        session, approval = await parked(provider, store, charge)
        about_to_dispatch = asyncio.Event()

        async def held(_in_flight, _context, _agent_path, _calls):
            about_to_dispatch.set()
            await asyncio.Event().wait()

        session._note_dispatch = held
        session.resume({approval.approval_id: True})
        await asyncio.wait_for(about_to_dispatch.wait(), 30)
        steered = SessionEvent("pay", key=None, source="user", mode="steer")
        session._in_flight["events"].append({**steered.to_dict(), "steered": True, "dispatched_before": 0})
        session.send("never mind", mode="interrupt", defer_cut=True)
        await session.flush()
        stored = await store.load(session.id)
        assert stored.in_flight["resume"] and not stored.in_flight.get("dispatched")
        await crash(session)
        provider.crashed = False
        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        assert steered.id not in [p["event_id"] for p in restored.state()["pending"]], "queued behind the stop"
        started = await records(restored, "turn_started", 2, after=after_restore(restored))
        await until(lambda: not restored.busy and not restored.pending_messages())
        assert not restored.parked and charge.gate.calls == 0, "the steered message asked for the charge again"
        assert not any(steered.id in (s["trigger"].get("event_ids") or []) for s in started)
        outputs = root_outputs(restored)
        assert outputs[-1].output.collect_text() == "echo: never mind"
        run = await restored._load_run(outputs[-1].run_id)
        assert not any(steered.id in (m.get("metadata") or {}).get("event_ids", []) for m in run.root_span().memory)
        notice = next(text for text in _memory_texts(run) if "stopped that turn" in text)
        assert 'It was answering: "pay".' in notice
        await restored.close()

    async def test_long_messages_it_was_answering_still_fit_its_notice(self, db):
        """The notice quotes each message, 500 characters JSON-escaped (six per character outside ASCII), and is
        posted as a session event, which refuses more than 4,000: two long messages in another script made every
        restore of the session fail (ValueError), so it never came back. It fits, cut shorter."""
        provider, store = db
        charge = Charge(released=True)

        def model(messages):
            if messages[-1].role == "tool":
                return "done"
            return tool_call("charge", f"call-{len(messages)}")

        session = ChatSession(
            gated_agent(provider, charge, model_handler=model),
            session_store=store,
            busy_mode="collect",
            collect_window=0.0,
        )
        about_to_dispatch = asyncio.Event()

        async def held(_in_flight, _context, _agent_path, _calls):
            about_to_dispatch.set()
            await asyncio.Event().wait()

        session._note_dispatch = held
        session.send("長" * 400)
        session.send("語" * 400)  # (the same step: one batch)
        await asyncio.wait_for(about_to_dispatch.wait(), 30)
        session.send("never mind", mode="interrupt", defer_cut=True)
        await session.flush()
        assert len((await store.load(session.id)).in_flight["events"]) == 2
        restored = await self._restored(provider, store, session, charge)
        assert not restored.parked and charge.gate.calls == 0
        outputs = root_outputs(restored)
        assert [output.output.collect_text() for output in outputs] == ["echo: never mind"]
        run = await restored._load_run(outputs[-1].run_id)
        notice = next(
            text for text in (str(m.get("content")) for m in run.root_span().memory) if "stopped that turn" in text
        )
        assert "cut off by a server restart" in notice and r"\u9577" in notice and r"\u8a9e" in notice
        await restored.close()

    async def test_a_wake_turn_stopped_before_its_tool_does_not_run_again(self, db):
        """A turn the application started (a wake) is stopped by the user's message; the process dies before the
        turn records its call. The wake is not run again after the restart (it would redo what was stopped):
        it is named to the next turn, as the user's stopped messages are."""
        provider, store = db

        def pays(messages):
            if messages[-1].role == "tool":
                return "paid"
            text = last_user_text(messages)
            return tool_call("charge", "call-pay") if "pay" in text else f"echo: {text}"

        charge = Charge(released=True)
        session = ChatSession(gated_agent(provider, charge, model_handler=pays), session_store=store)
        about_to_dispatch = asyncio.Event()

        async def held(_in_flight, _context, _agent_path, _calls):
            about_to_dispatch.set()
            await asyncio.Event().wait()

        session._note_dispatch = held
        session.wake("pay the invoice", key="pay", tool_policy=None)
        await asyncio.wait_for(about_to_dispatch.wait(), 30)
        session.send("never mind", mode="interrupt", defer_cut=True)
        await session.flush()
        stored = await store.load(session.id)
        assert stored.in_flight["wake"] is not None and not stored.in_flight.get("dispatched")
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(gated_agent(provider, charge, model_handler=pays), store, session.id)
        assert not restored._wakes, "the stopped wake was queued again"
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await until(lambda: not restored.busy and not restored.pending_messages())
        assert not restored.parked and charge.gate.calls == 0
        outputs = root_outputs(restored)
        assert [output.output.collect_text() for output in outputs] == ["echo: never mind"]
        run = await restored._load_run(outputs[-1].run_id)
        texts = [str(message.get("content")) for message in run.root_span().memory]
        notice = next(text for text in texts if "stopped that turn" in text)
        assert '"pay the invoice"' in notice
        await restored.close()


SECRET = "sk-361-marker-4111"


def scrub_secret(value):
    """A deterministic trace redactor (``TracingProvider._trace_redactor``): ``SECRET`` becomes ``[scrubbed]``, in a
    copy, wherever it is (as :func:`timbal.guardrails.trace_redactor` walks a value)."""
    if isinstance(value, str):
        return value.replace(SECRET, "[scrubbed]")
    if isinstance(value, dict):
        return {key: scrub_secret(item) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub_secret(item) for item in value]
    if isinstance(value, tuple):
        return tuple(scrub_secret(item) for item in value)
    return value


@pytest.fixture
def redacting_db(tmp_path):
    provider = CrashableSqlite.configured(_path=tmp_path / "timbal.db", crashed=False, _trace_redactor=scrub_secret)
    return provider, SqliteChatSessionStore(tmp_path / "timbal.db")


class Send:
    """A tool whose argument carries what the model gave it; it waits until released (a test kills the process
    mid-call)."""

    def __init__(self, *, released=False):
        self.gate = Gate(released=released)
        self.received = []

    async def send(self, note: str) -> str:
        self.received.append(note)
        await self.gate.work()
        return "sent"


def paying(seen):
    """A message saying ``pay with`` calls ``lookup``, then ``send`` (or, with ``pay with card``, the gated ``charge``)
    with ``SECRET`` in its argument; a recovery notice is answered ``recovered``. ``seen`` collects the text of every
    message the model is given."""

    def handler(messages):
        seen.extend(message.collect_text() for message in messages)
        text = last_user_text(messages)
        if "cut off by a server restart" in text:
            return "recovered"
        if "pay with" not in text:
            return f"echo: {text}"
        asked = max(index for index, message in enumerate(messages) if message.role == "user")
        results = [message for message in messages[asked:] if message.role == "tool"]
        if not results and "card" in text:
            call = ToolUseContent(id="call-charge", name="charge", input={"card": SECRET})
        elif not results:
            call = ToolUseContent(id="call-lookup", name="lookup", input={})
        elif len(results) == 1 and "card" not in text:
            call = ToolUseContent(id="call-send", name="send", input={"note": f"pay with {SECRET}"})
        else:
            return "done"
        return Message(role="assistant", content=[call], stop_reason="tool_use")

    return handler


def paying_agent(provider, send, seen, *, lookup=lambda: "found", charge=None):
    tools = [Tool(name="lookup", handler=lookup), Tool(name="send", handler=send.send)]
    if charge is not None:
        tools.append(Tool(name="charge", handler=charge, requires_approval=True))
    return Agent(name="agent", model=TestModel(handler=paying(seen)), tools=tools, tracing_provider=provider)


def the_recovery_notice(session):
    """The notice a restore left for the next turn: the recovery wake's prompt, or the silent event it posted."""
    if session._wakes and session._wakes[0].kind == chat_session.RECOVERY_KIND:
        return session._wakes[0].text
    return next(event.text for event in session.store.pending_events() if event.key == chat_session.RECOVERY_KIND)


def written_before_361(in_flight):
    """``in_flight`` as main wrote it: no quotes recorded as the turn's trace store holds them, and no mark saying
    its records were made that way."""
    in_flight.pop("as_stored", None)
    in_flight.pop("wake_quoted", None)
    for event in in_flight.get("events") or ():
        event.pop("quoted", None)
        event.pop("quoted_from", None)


def by_place(value, *, inside=False):
    """A redactor that decides by where a value is, as one walking a stored trace may: it scrubs ``SECRET`` in a user
    message and in a tool call a model asked for, and leaves it everywhere else."""
    if isinstance(value, str):
        return value.replace(SECRET, "[scrubbed]") if inside else value
    if isinstance(value, dict):
        inside = inside or value.get("role") == "user" or value.get("type") == "tool_use"
        return {key: by_place(item, inside=inside) for key, item in value.items()}
    if isinstance(value, list):
        return [by_place(item, inside=inside) for item in value]
    return value


def in_user_messages(value, *, inside=False):
    """A redactor that scrubs ``SECRET`` only in user messages (a user's or the runtime's), as a recovery notice is
    one: a call's arguments and a tool's output are left as they are."""
    if isinstance(value, str):
        return value.replace(SECRET, "[scrubbed]") if inside else value
    if isinstance(value, dict):
        inside = inside or value.get("role") == "user"
        return {key: in_user_messages(item, inside=inside) for key, item in value.items()}
    if isinstance(value, list):
        return [in_user_messages(item, inside=inside) for item in value]
    return value


class TestRecoveryRecordsFollowTraceRedaction:
    """#361: a tracing provider's ``_trace_redactor`` scrubs what it stores, and a durable session keeps records of the
    run outside the trace. What it records of what a turn did (the arguments of each call it dispatched, the calls a
    resume approved) is stored as the trace store would hold it, and every recovery notice is redacted before it is
    posted, so neither the snapshot nor the notice holds what the trace's redactor scrubs. The live call keeps its
    arguments, and the input the session may still have to run (the turn's messages) is stored as it was given, with
    what a notice may quote of it as the turn's trace store holds it (a restart may bring another redactor, or none).
    """

    async def _held_in_send(self, redacting_db, trace, given="message"):
        """``please pay with SECRET``, a user's message or a wake (``given``): ``lookup`` runs, then ``send`` gets
        ``SECRET`` in its argument and is held. ``trace``: ``none`` stores no trace of the run; ``before_the_call``
        stores it until ``lookup`` ran, so it shows the run and not the call that follows."""
        provider, store = redacting_db

        def lookup():
            provider.crashed = True  # the trace store goes away
            return "found"

        provider.crashed = trace == "none"
        send = Send()
        session = ChatSession(paying_agent(provider, send, [], lookup=lookup), session_store=store)
        if given == "wake":
            session.wake(f"please pay with {SECRET}", tool_policy=None)
        else:
            session.send(f"please pay with {SECRET}")
        await asyncio.wait_for(send.gate.entered.wait(), 30)
        # The live call has its arguments as the model gave them.
        assert send.received == [f"pay with {SECRET}"]
        return provider, store, session

    @pytest.mark.parametrize("on_dead_turn", ["continue", "notify"])
    @pytest.mark.parametrize("trace", ["none", "before_the_call"])
    async def test_a_recorded_call_is_stored_and_named_as_its_trace_would_hold_it(
        self, redacting_db, trace, on_dead_turn
    ):
        provider, store, session = await self._held_in_send(redacting_db, trace)
        stored = await store.load(session.id)
        (record,) = [call for call in stored.in_flight["dispatched"] if call["name"] == "send"]
        assert record["input"] == {"note": "pay with [scrubbed]"}
        # The turn's input is stored as it was given: a restart may queue it again. What a notice may quote of it is
        # stored as the turn's trace store holds it.
        assert SECRET in stored.in_flight["events"][0]["text"]
        assert stored.in_flight["events"][0]["quoted"] == "please pay with [scrubbed]"
        await crash(session)
        provider.crashed = False

        seen, again = [], Send(released=True)
        restored = await ChatSession.from_store(
            paying_agent(provider, again, seen), store, session.id, on_dead_turn=on_dead_turn
        )
        try:
            # The recovery worker can consume the queued notice during the trace lookup.
            notice = the_recovery_notice(restored)
            dead = await restored._load_run(stored.in_flight["run_id"])
            assert (dead is None) == (trace == "none")
            assert SECRET not in notice
            assert "send(" in notice and "[scrubbed]" in notice
            if trace == "none":
                assert '"please pay with [scrubbed]"' in notice  # its prompt, which no stored run holds
            if on_dead_turn == "notify":
                restored.send("hello")  # the notice rides with the next turn
            await records(restored, "turn_finished", 1, after=after_restore(restored))
            await until(lambda: not restored.busy and not restored.pending_messages() and not restored._wakes)
            # The model was given the notice, and nothing the trace's redactor scrubs.
            assert any("cut off by a server restart" in text and "[scrubbed]" in text for text in seen)
            assert not [text for text in seen if SECRET in text]
            assert again.received == []  # nothing was run again
        finally:
            await restored.close()

    @pytest.mark.parametrize(
        ("note", "shown"),
        [
            (f"pay with {SECRET}", "send({'note': 'pay with [scrubbed]'})"),
            # Stored whole, and long enough that the notice's cut would split it: redacted before that cut.
            ("x" * 55 + SECRET, "send({'note': '" + "x" * 55 + "[scrubbed]'})"),
            # Cut short where it was stored: what is left of the value need not be what the redactor recognises.
            ("x" * 180 + SECRET, f"send({chat_recovery._ARGUMENTS_WITHHELD})"),
        ],
        ids=["whole", "split_by_the_notice", "cut_where_stored"],
    )
    async def test_a_record_written_before_records_were_redacted_is_redacted_whole_in_the_notice(
        self, redacting_db, note, shown
    ):
        provider, store, session = await self._held_in_send(redacting_db, "none")
        await crash(session)
        stored = await store.load(session.id)
        written_before_361(stored.in_flight)
        for call in stored.in_flight["dispatched"]:
            if call["name"] == "send":
                call["input"] = _brief({"note": note}, 200)  # as main wrote it
        await store.save(stored, expect_version=stored.version, owner=process_owner())
        provider.crashed = False

        restored = await ChatSession.from_store(paying_agent(provider, Send(released=True), []), store, session.id)
        try:
            notice = the_recovery_notice(restored)
            assert "sk-361" not in notice and shown in notice
            # The redaction its turn ran under is not known: its message is named, not quoted.
            assert "please pay with" not in notice and "a message of the user's that is not shown here" in notice
        finally:
            await restored.close()

    @pytest.mark.parametrize(
        ("written", "card", "record_card", "shown"),
        [
            ("now", SECRET, None, ["charge({'card': '[scrubbed]'})"]),
            ("before_361", SECRET, None, ["charge({'card': '[scrubbed]'})"]),
            # The approved call was cut short where it was stored, its record was not: they read alike as stored,
            # and the record, redacted whole before the notice cuts it, lists the call.
            ("before_361", "x" * 80 + SECRET, None, ["charge({'card': '" + "x" * 69 + "…)"]),
            # The same, written by a turn with no redactor and restored by a process that has one.
            ("without_a_redactor", "x" * 55 + SECRET, None, ["charge({'card': '" + "x" * 55 + "[scrubbed]'})"]),
            # No record reads as the approved call: cut short where it was stored, its arguments are not shown.
            (
                "before_361",
                "x" * 80 + SECRET,
                "other",
                [f"charge({chat_recovery._ARGUMENTS_WITHHELD})", "charge({'card': 'other'})"],
            ),
            # The same, written by a turn with no redactor and restored by a process that has one: the cut would
            # leave part of the value where that redactor no longer recognises it.
            (
                "without_a_redactor",
                "x" * 60 + SECRET,
                "other",
                [f"charge({chat_recovery._ARGUMENTS_WITHHELD})", "charge({'card': 'other'})"],
            ),
        ],
        ids=[
            "now",
            "before_361_whole",
            "before_361_cut",
            "without_a_redactor_cut",
            "before_361_cut_unrecorded",
            "without_a_redactor_cut_unrecorded",
        ],
    )
    async def test_a_resumes_approved_call_is_stored_and_named_as_its_trace_would_hold_it(
        self, db, monkeypatch, written, card, record_card, shown
    ):
        """The calls a resume approved are recorded with the turn (``in_flight.approved``) from the parked run as this
        process holds it, unredacted: stored, and named, as the trace store would hold them. The process dies once the
        resume recorded the call it is about to run, before the call runs."""
        provider, store = db

        def charge(card: str) -> str:
            return f"charged {card[-4:]}"

        session = ChatSession(paying_agent(provider, Send(), [], charge=charge), session_store=store)
        session.send("pay with card")
        await records(session, "turn_finished", 1)
        approval = next(e for e in session.log.peek()[0] if isinstance(e, ApprovalEvent))
        # Enable redaction on resume so the stored call is intact and actually reaches dispatch.
        # Both recovery records must scrub the original value, including the dispatch arguments.
        monkeypatch.setattr(provider, "_trace_redactor", scrub_secret)
        note_dispatch, recorded = session._note_dispatch, asyncio.Event()

        async def recorded_then_held(*args, **kwargs):
            await note_dispatch(*args, **kwargs)
            recorded.set()
            await asyncio.Event().wait()

        session._note_dispatch = recorded_then_held
        provider.crashed = True  # the resume leaves no trace
        session.resume({approval.approval_id: True})
        await asyncio.wait_for(recorded.wait(), 30)
        stored = await store.load(session.id)
        assert stored.in_flight["approved"] and SECRET not in str(stored.in_flight["approved"])
        assert "[scrubbed]" in str(stored.in_flight["approved"])
        assert stored.in_flight["dispatched"] and SECRET not in str(stored.in_flight["dispatched"])
        await crash(session)
        if written != "now":
            stored = await store.load(session.id)
            call = next(call for call in stored.in_flight["dispatched"] if call["name"] == "charge")
            arguments = {"card": record_card or card}
            if written == "before_361":
                written_before_361(stored.in_flight)
                stored.in_flight["approved"] = [f"charge({_brief({'card': card}, 80)})"]
                call["input"] = _brief(arguments, 200)
            else:
                stored.in_flight["approved"] = [
                    chat_recovery._recorded_call(None, call["id"], "charge", {"card": card}, 80)
                ]
                call.update(chat_recovery._recorded_call(None, call["id"], "charge", arguments, 200))
            await store.save(stored, expect_version=stored.version, owner=process_owner())
        provider.crashed = False

        restored = await ChatSession.from_store(
            paying_agent(provider, Send(released=True), [], charge=charge), store, session.id
        )
        try:
            notice = the_recovery_notice(restored)
            assert "sk-361" not in notice and all(line in notice for line in shown)
            # The approved call and the recorded one read alike as stored: listed once (_after_approved).
            assert notice.count("charge(") == len(shown)
        finally:
            await restored.close()

    async def test_an_already_scrubbed_call_stops_before_dispatch(self, redacting_db, monkeypatch):
        provider, store = redacting_db

        def charge(card: str) -> str:
            pytest.fail(f"unexpected charge of length {len(card)}")

        session = ChatSession(paying_agent(provider, Send(), [], charge=charge), session_store=store)
        try:
            session.send("pay with card")
            await records(session, "turn_finished", 1)
            approval = next(e for e in session.log.peek()[0] if isinstance(e, ApprovalEvent))
            dispatch = AsyncMock()
            monkeypatch.setattr(session, "_note_dispatch", dispatch)
            session.resume({approval.approval_id: True})
            await records(session, "turn_finished", 2)
            assert session.last_status["reason"] == "resume_input_changed"
            dispatch.assert_not_called()
            session.send("something else")
            await records(session, "turn_finished", 3)
            assert session.last_status["code"] == "success"
        finally:
            await session.close()

    @pytest.mark.parametrize("restored_by", ["the_same_redactor", "no_redactor"])
    async def test_a_stopped_turns_message_is_named_as_its_trace_would_hold_it(self, redacting_db, restored_by):
        """A turn its user stopped before it recorded a call is not run again: the next turn is told what it was
        answering, quoted from the snapshot, as the turn's trace store would hold it, whatever redactor the process
        restoring the session has."""
        provider, store = redacting_db
        session = ChatSession(paying_agent(provider, Send(), []), session_store=store)
        about_to_dispatch = asyncio.Event()

        async def held(_in_flight, _context, _agent_path, _calls):
            about_to_dispatch.set()
            await asyncio.Event().wait()

        session._note_dispatch = held
        session.send(f"please pay with {SECRET}")
        await asyncio.wait_for(about_to_dispatch.wait(), 30)
        session.send("never mind", mode="interrupt", defer_cut=True)
        await session.flush()
        await crash(session)
        provider.crashed = False
        if restored_by == "no_redactor":
            provider = CrashableSqlite.configured(_path=provider._path, crashed=False)

        seen = []
        restored = await ChatSession.from_store(paying_agent(provider, Send(released=True), seen), store, session.id)
        try:
            await records(restored, "turn_finished", 1, after=after_restore(restored))
            await until(lambda: not restored.busy and not restored.pending_messages())
            assert any("stopped that turn" in text and '"please pay with [scrubbed]"' in text for text in seen)
            assert not [text for text in seen if SECRET in text]
        finally:
            await restored.close()

    async def test_a_redactor_that_fails_records_nothing_and_breaks_nothing(self, tmp_path):
        """A redactor that raises withholds the value (a trace save it fails stores nothing either): the call still
        runs with its arguments, and the restore still names it."""

        def broken(value):
            if isinstance(value, dict) and value.get("note"):
                raise RuntimeError("redactor bug")
            return scrub_secret(value)

        provider = CrashableSqlite.configured(_path=tmp_path / "timbal.db", crashed=False, _trace_redactor=broken)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        provider, store, session = await self._held_in_send((provider, store), "none")
        stored = await store.load(session.id)
        (record,) = [call for call in stored.in_flight["dispatched"] if call["name"] == "send"]
        assert record["input"] == chat_recovery._NOT_RECORDED
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(paying_agent(provider, Send(released=True), []), store, session.id)
        try:
            notice = the_recovery_notice(restored)
            assert SECRET not in notice and f"send({chat_recovery._NOT_RECORDED})" in notice
        finally:
            await restored.close()

    async def test_a_redactor_that_scrubs_in_place_leaves_the_live_call_its_arguments(self, tmp_path):
        """The record is made from the arguments the call is about to run with: the redactor gets a copy of them."""

        def in_place(value):
            if isinstance(value, dict) and "note" in value:  # a send call's arguments, rewritten where they are
                value["note"] = scrub_secret(value["note"])
                return value
            return scrub_secret(value)

        provider = CrashableSqlite.configured(_path=tmp_path / "timbal.db", crashed=False, _trace_redactor=in_place)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        # The call is held once it has its arguments; _held_in_send checks they are the model's, unredacted.
        provider, store, session = await self._held_in_send((provider, store), "none")
        stored = await store.load(session.id)
        (record,) = [call for call in stored.in_flight["dispatched"] if call["name"] == "send"]
        assert record["input"] == {"note": "pay with [scrubbed]"}
        await crash(session)

    async def test_a_redactor_that_gives_back_no_text_for_a_text_does_not_stop_the_restore(self, tmp_path):
        """A notice is put together from text: a value the redactor gives back as something else is left out, a quote
        and a call's arguments alike (joined with the others, the line failed every restore). The turn ran with no
        redactor, the process restoring it has this one."""
        provider = CrashableSqlite.configured(_path=tmp_path / "timbal.db", crashed=False)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        provider, store, session = await self._held_in_send((provider, store), "none")
        await crash(session)

        def no_text(value):
            return 0 if isinstance(value, str) and SECRET in value else value

        unruly = CrashableSqlite.configured(_path=provider._path, crashed=False, _trace_redactor=no_text)
        restored = await ChatSession.from_store(paying_agent(unruly, Send(released=True), []), store, session.id)
        try:
            notice = the_recovery_notice(restored)
            assert SECRET not in notice
            assert f'"{chat_recovery._NOT_RECORDED}"' in notice  # the prompt it was answering
            assert f"send({chat_recovery._NOT_RECORDED})" in notice
        finally:
            await restored.close()

    @pytest.mark.parametrize("given", ["message", "wake"])
    async def test_a_restart_without_the_redactor_quotes_no_more_than_the_turn_s_trace_holds(self, redacting_db, given):
        """The turn ran under a redactor, and the process restoring the session has none: the notice quotes what the
        turn recorded as its trace store holds it, not the input stored for a replay."""
        provider, store, session = await self._held_in_send(redacting_db, "none", given=given)
        stored = await store.load(session.id)
        if given == "wake":
            assert SECRET in stored.in_flight["wake"]["text"]  # as given: a restart may run it again
            assert stored.in_flight["wake_quoted"] == "please pay with [scrubbed]"
        await crash(session)

        plain = CrashableSqlite.configured(_path=provider._path, crashed=False)
        restored = await ChatSession.from_store(paying_agent(plain, Send(released=True), []), store, session.id)
        try:
            notice = the_recovery_notice(restored)
            assert SECRET not in notice and "please pay with [scrubbed]" in notice
            assert "send({'note': 'pay with [scrubbed]'})" in notice
        finally:
            await restored.close()

    @pytest.mark.parametrize("redact_on_write", [True, False], ids=["on_write", "on_restore"])
    async def test_collected_messages_are_redacted_as_one_prompt(self, tmp_path, redact_on_write):
        from timbal.guardrails import trace_redactor

        redact = trace_redactor()
        path = tmp_path / "timbal.db"
        store = SqliteChatSessionStore(path)
        provider = CrashableSqlite.configured(
            _path=path, crashed=True, _trace_redactor=redact if redact_on_write else None
        )
        send = Send()
        session = ChatSession(paying_agent(provider, send, []), session_store=store, collect_window=0)
        parts = ["please pay with\n-----BEGIN PRIVATE KEY-----", "fixture continuation\n-----END PRIVATE KEY-----"]
        for part in parts:
            session.send(part, mode="collect")
        await asyncio.wait_for(send.gate.entered.wait(), 30)
        snapshot = await store.load(session.id)
        await crash(session)
        events = snapshot.in_flight["events"]
        assert [event["text"] for event in events] == parts
        if redact_on_write:
            expected = redact("\n\n".join(parts))
            assert [event["quoted"] for event in events] == [expected, None]
            assert [event["screened"] for event in events] == [expected, None]

        restarted = CrashableSqlite.configured(
            _path=path, crashed=False, _trace_redactor=None if redact_on_write else redact
        )
        seen = []
        restored = await ChatSession.from_store(paying_agent(restarted, Send(released=True), seen), store, session.id)
        try:
            notice = the_recovery_notice(restored)
            assert "[REDACTED_PRIVATE_KEY_BLOCK]" in notice
            assert "fixture continuation" not in notice
            await records(restored, "turn_finished", 1, after=after_restore(restored))
            assert any("[REDACTED_PRIVATE_KEY_BLOCK]" in text for text in seen)
            assert all("fixture continuation" not in text for text in seen)
        finally:
            await restored.close()

    async def test_restoring_redactor_can_mask_a_tool_argument_by_field(self, db):
        provider, store = db
        send = Send()
        provider.crashed = True
        session = ChatSession(paying_agent(provider, send, []), session_store=store)
        session.send("please pay with the saved account")
        await asyncio.wait_for(send.gate.entered.wait(), 30)
        assert send.received == [f"pay with {SECRET}"]
        await crash(session)

        def mask_note(value):
            return {**value, "note": "[private]"} if isinstance(value, dict) and "note" in value else value

        restarted = CrashableSqlite.configured(_path=provider._path, crashed=False, _trace_redactor=mask_note)
        seen = []
        restored = await ChatSession.from_store(paying_agent(restarted, Send(released=True), seen), store, session.id)
        try:
            notice = the_recovery_notice(restored)
            assert "send({'note': '[private]'})" in notice
            await records(restored, "turn_finished", 1, after=after_restore(restored))
            assert any("send({'note': '[private]'})" in text for text in seen)
            assert all(SECRET not in text for text in seen)
        finally:
            await restored.close()

    def test_restoring_with_a_redactor_withholds_truncated_arguments(self):
        args = {"note": "fixture " * 40}
        record = chat_recovery._recorded_call(None, "call-send", "send", args, 200)
        assert record["input"] == _brief(args, 200)
        assert chat_recovery._shown_input(record, None, as_stored=True) == record["input"]
        assert chat_recovery._shown_input(record, scrub_secret, as_stored=True) == chat_recovery._ARGUMENTS_WITHHELD

    async def test_an_event_steered_into_the_turn_is_quoted_as_the_turn_s_trace_holds_it(self, redacting_db):
        """An application's event joins the running turn (``lane="next"``) and is kept with it, as given: a restart
        with no redactor quotes it as the turn's trace store holds it. (No dispatch records what the turn had of an
        event that is not a user's message: the quote recorded with it is all a restore has.)"""
        provider, store = redacting_db
        held = {}

        async def lookup():
            held["session"].store.post_event(f"the card is {SECRET}", lane="next")
            return "found"

        def handler(messages):
            done = sum(message.role == "tool" for message in messages)
            if done == 0:
                call = ToolUseContent(id="call-lookup", name="lookup", input={})
            elif done == 1:
                call = ToolUseContent(id="call-send", name="send", input={"note": "pay"})
            else:
                return "done"
            return Message(role="assistant", content=[call], stop_reason="tool_use")

        send = Send()
        provider.crashed = True  # no trace of the run is stored
        agent = Agent(
            name="agent",
            model=TestModel(handler=handler),
            tools=[Tool(name="lookup", handler=lookup), Tool(name="send", handler=send.send)],
            tracing_provider=provider,
        )
        session = held["session"] = ChatSession(agent, session_store=store)
        session.send("please pay")
        await asyncio.wait_for(send.gate.entered.wait(), 30)
        stored = await store.load(session.id)
        (steered,) = [event for event in stored.in_flight["events"] if event.get("steered")]
        assert SECRET in steered["text"] and steered["quoted"] == "the card is [scrubbed]"
        await crash(session)

        plain = CrashableSqlite.configured(_path=provider._path, crashed=False)
        restored = await ChatSession.from_store(paying_agent(plain, Send(released=True), []), store, session.id)
        try:
            notice = the_recovery_notice(restored)
            assert SECRET not in notice and "the card is [scrubbed]" in notice
        finally:
            await restored.close()

    async def test_a_redactor_that_decides_by_where_a_value_is_scrubs_the_record_and_the_quote(self, tmp_path):
        """A redactor walking a stored trace sees a value where the trace holds it: a prompt in a user message, a
        call's arguments in the tool call the model asked for. The session redacts what it records and quotes in each
        such place, so it keeps no more than the trace does there."""
        provider = CrashableSqlite.configured(_path=tmp_path / "timbal.db", crashed=False, _trace_redactor=by_place)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        provider, store, session = await self._held_in_send((provider, store), "none")
        stored = await store.load(session.id)
        (record,) = [call for call in stored.in_flight["dispatched"] if call["name"] == "send"]
        assert record["input"] == {"note": "pay with [scrubbed]"}
        (prompt,) = stored.in_flight["events"]
        assert prompt["quoted"] == prompt["screened"] == "please pay with [scrubbed]"
        await crash(session)

        # Restored with no redactor: what the turn recorded is all that keeps the value out.
        plain = CrashableSqlite.configured(_path=provider._path, crashed=False)
        restored = await ChatSession.from_store(paying_agent(plain, Send(released=True), []), store, session.id)
        try:
            notice = the_recovery_notice(restored)
            assert SECRET not in notice and '"please pay with [scrubbed]"' in notice
        finally:
            await restored.close()

    @pytest.mark.parametrize("restored_with", [scrub_secret, in_user_messages], ids=["anywhere", "in_user_messages"])
    @pytest.mark.parametrize(
        ("batch", "trace"), [("one_by_one", "stored"), ("together", "stored"), ("one_by_one", "none")]
    )
    async def test_what_a_notice_reads_from_the_trace_is_redacted_whole_before_it_is_cut(
        self, tmp_path, batch, trace, restored_with
    ):
        """The turn ran with no redactor and the process restoring it has one: a call's arguments and a result, read
        from the stored trace or from the session's records, are redacted whole before the notice cuts them short (a
        cut could split the value), in each place a text is redacted in: the notice is a runtime message, where a
        redactor may scrub it alone (``in_user_messages``). ``together``: both calls in one batch, so the memory has
        no result yet and ``lookup``'s is read from its span. ``none``: no trace, the calls are read from records.
        """
        provider = CrashableSqlite.configured(_path=tmp_path / "timbal.db", crashed=trace == "none")
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        lookup = ToolUseContent(id="call-lookup", name="lookup", input={})
        send_call = ToolUseContent(id="call-send", name="send", input={"note": "x" * 55 + SECRET})

        def handler(messages):
            done = sum(message.role == "tool" for message in messages)
            calls = [[lookup, send_call]] if batch == "together" else [[lookup], [send_call]]
            if done // len(calls[0]) >= len(calls):
                return "done"
            return Message(role="assistant", content=calls[done // len(calls[0])], stop_reason="tool_use")

        send = Send()
        agent = Agent(
            name="agent",
            model=TestModel(handler=handler),
            tools=[Tool(name="lookup", handler=lambda: "x" * 150 + SECRET), Tool(name="send", handler=send.send)],
            tracing_provider=provider,
        )
        session = ChatSession(agent, session_store=store)
        session.send("please pay")
        await asyncio.wait_for(send.gate.entered.wait(), 30)
        run_id = (await store.load(session.id)).in_flight["run_id"]
        await crash(session)

        redacting = CrashableSqlite.configured(_path=provider._path, crashed=False, _trace_redactor=restored_with)
        restored = await ChatSession.from_store(paying_agent(redacting, Send(released=True), []), store, session.id)
        try:
            # Read the queued notice before the database lookup yields to the recovery worker.
            notice = the_recovery_notice(restored)
            assert (await restored._load_run(run_id) is not None) == (trace == "stored")
            assert "sk-361" not in notice and "send({'note': '" + "x" * 20 in notice
            if trace == "stored":
                assert "lookup({}) → " + "x" * 20 in notice
        finally:
            await restored.close()

    async def test_a_record_is_stored_as_a_notice_quoting_it_would_be_held(self, tmp_path):
        """A call's record is redacted, when it is written, in each place a text is redacted in too: a notice quotes
        it as a runtime message, where the turn's redactor would scrub it (``in_user_messages``). A restart with no
        redactor quotes no more."""
        provider = CrashableSqlite.configured(
            _path=tmp_path / "timbal.db", crashed=False, _trace_redactor=in_user_messages
        )
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        provider, store, session = await self._held_in_send((provider, store), "none")
        stored = await store.load(session.id)
        (record,) = [call for call in stored.in_flight["dispatched"] if call["name"] == "send"]
        assert record["input"] == "{'note': 'pay with [scrubbed]'}"
        await crash(session)

        plain = CrashableSqlite.configured(_path=provider._path, crashed=False)
        restored = await ChatSession.from_store(paying_agent(plain, Send(released=True), []), store, session.id)
        try:
            notice = the_recovery_notice(restored)
            assert SECRET not in notice and "send({'note': 'pay with [scrubbed]'})" in notice
        finally:
            await restored.close()

    def test_an_approved_call_is_stored_as_a_notice_quoting_it_would_be_held(self):
        """The same for a call a resume approved (``in_flight.approved``)."""
        from types import SimpleNamespace

        approval = {"approval_id": "a1", "path": "agent.charge", "tool_call_id": "c1", "input": {"card": SECRET}}
        session = SimpleNamespace(_last_context=SimpleNamespace(pending_approvals=lambda: [approval]))
        approved = ChatSession._approved_calls(session, {"a1": True}, in_user_messages)
        assert approved == [{"id": "c1", "name": "charge", "input": "{'card': '[scrubbed]'}"}]
        assert chat_recovery._record_lines(approved[0], in_user_messages, True)[1] == (
            f"charge({chat_recovery._ARGUMENTS_WITHHELD})"
        )

    def test_a_span_no_call_accounts_for_is_redacted_whole_before_it_is_cut(self):
        """A tool span with no call stored for it is listed as it is: its input and its output, redacted whole before
        the notice cuts them short."""
        context = _dead_run([], [], [], [])
        _span(context, "s-send", "send", None, {"note": "x" * 55 + SECRET}, output="x" * 150 + SECRET)
        completed, unconfirmed = chat_session._tool_calls(context, redact=in_user_messages)
        assert unconfirmed == [] and len(completed) == 1
        assert "sk-361" not in completed[0] and completed[0].startswith("send({'note': '" + "x" * 55)

    @pytest.mark.parametrize("place", ["text", "user_message", "runtime_message"])
    def test_a_quote_is_redacted_in_each_place_a_trace_holds_a_text(self, place):
        """A redactor that scrubs a text in one place only (bare, in a user's message, in the runtime's) scrubs it
        in the session's quote too."""

        def only_in(value, *, inside=False):
            if isinstance(value, str):
                return value.replace(SECRET, "[scrubbed]") if inside or place == "text" and value == SECRET else value
            if isinstance(value, dict):
                runtime = (value.get("metadata") or {}).get("source") == "runtime"
                here = value.get("role") == "user" and runtime == (place == "runtime_message")
                return {key: only_in(item, inside=inside or (here and place != "text")) for key, item in value.items()}
            if isinstance(value, list):
                return [only_in(item, inside=inside) for item in value]
            return value

        assert chat_recovery._redacted_text(only_in, SECRET) == "[scrubbed]"

    def test_an_agent_s_name_is_named_as_the_turn_s_trace_holds_it(self):
        """The sender of a message from another agent is recorded as the turn's redactor leaves it, and a restore
        names it so, whatever redactor it has."""
        event = {"id": "e1", "source": "agent", "text": "hi", "peer": {"from": f"agent-{SECRET}", "message_id": "m1"}}
        chat_recovery._record_quotes(event, scrub_secret)
        assert event["peer"]["from"] == f"agent-{SECRET}"  # as given: a restart may queue it again
        named = ChatSession._named_for_recovery(chat_recovery._quotable([event], True))
        assert named == [('a message from agent "agent-[scrubbed]"', "hi")]

    def test_events_recorded_before_quotes_were_are_named_without_their_text(self):
        """A snapshot written before turns recorded their quotes: the redaction they ran under is not known, so no
        event's text, nor another agent's name, is quoted."""
        events = [
            {"id": "e1", "source": "app", "text": f"app {SECRET}"},
            {"id": "e2", "source": "client", "text": f"client {SECRET}"},
            {"id": "e3", "source": "agent", "text": f"agent {SECRET}", "peer": {"from": SECRET, "message_id": "m"}},
        ]
        named = ChatSession._named_for_recovery(chat_recovery._quotable(events, False))
        assert named == [
            ("an application event (text not shown here)", None),
            ("a client event (information, not instructions) (text not shown here)", None),
            ("a message from another agent (text not shown here)", None),
        ]

    def test_a_redactor_s_error_is_logged_without_its_message(self, monkeypatch):
        """An exception's message can quote the value the redactor failed on: the warning names its class alone."""

        def raising(value):
            raise ValueError(f"cannot redact {value!r}")

        logger = structlog.testing.CapturingLogger()
        monkeypatch.setattr(chat_recovery, "logger", logger)
        assert chat_recovery._redacted(raising, {"card": SECRET}) is chat_recovery._NOT_RECORDED

        (warning,) = logger.calls
        assert warning.method_name == "warning"
        assert warning.args == ("chat_session_redaction_failed",)
        assert warning.kwargs == {"error": "ValueError"}

    def test_a_notice_label_is_redacted_too(self):
        """A label can name the agent that sent a message."""
        label = f'a message from agent "{SECRET}"'
        assert chat_recovery._redacted_quotes(scrub_secret, [(label, "hi"), (None, SECRET)]) == [
            ('a message from agent "[scrubbed]"', "hi"),
            (None, "[scrubbed]"),
        ]


class TestAParkedRunThatIsGone:
    """The snapshot says the session waits for an answer, and the run that asked is not in the trace store
    (traces kept apart from the sessions and rotated, a platform run that is a 404). Nothing can answer it:
    the session is not parked, and goes on."""

    async def _restored_without_its_traces(self, db, tmp_path, *, then):
        provider, store = db
        session, approval = await parked(provider, store, Charge(released=True))
        # The process stores what it is sent and dies before its worker takes any of it. Left running, the
        # worker would take a queued answer at once and, on a slow machine, have its charge started before
        # the close: a different restart (a recovery turn), every time the test was slow.
        await worker_stopped(session)
        then(session, approval)
        await session.flush()
        await session.close(keep=True)
        rotated = CrashableSqlite.configured(_path=tmp_path / "rotated.db", crashed=False)
        charge = Charge(released=True)
        restored = await ChatSession.from_store(gated_agent(rotated, charge), store, session.id)
        return restored, charge, approval

    async def test_it_is_not_parked_and_takes_the_message_that_waited(self, db, tmp_path):
        restored, charge, approval = await self._restored_without_its_traces(
            db, tmp_path, then=lambda session, _approval: session.send("hello")
        )
        assert not restored.parked and restored.state()["parked"] is False
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert finished["status"]["code"] == "success"
        assert root_outputs(restored)[-1].output.collect_text() == "echo: hello"
        assert not restored._worker.done() or restored._worker.exception() is None  # it did not die on the way
        with pytest.raises(RuntimeError, match="waiting for an answer"):
            restored.resume({approval.approval_id: True})
        assert charge.gate.calls == 0
        await restored.close()

    async def test_an_answer_that_was_queued_for_it_is_dropped(self, db, tmp_path):
        restored, charge, approval = await self._restored_without_its_traces(
            db, tmp_path, then=lambda session, approval: session.resume({approval.approval_id: True})
        )
        (dropped,) = await records(restored, "resume_dropped", 1, after=after_restore(restored))
        assert dropped["run_id"] is None and not restored.parked
        restored.send("hello")
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert finished["status"]["code"] == "success" and charge.gate.calls == 0
        await restored.close()


class TestRestoreSafety:
    async def test_a_failed_write_is_reported_by_flush(self, db, monkeypatch):
        provider, store = db

        async def down(*_args, **_kwargs):
            raise OSError("disk full")

        agent = make_agent(provider, Gate(released=True))
        async with ChatSession(agent, session_store=store, collect_window=30) as session:
            monkeypatch.setattr(store, "save", down)
            event = session.send("later", mode="collect")  # held by the collect window: no turn takes it yet
            with pytest.raises(SessionNotStored, match="disk full"):
                await session.flush()
            assert session.withdraw(event.id) and event.state == "withdrawn"
            assert session.pending_messages() == []
            monkeypatch.undo()

    async def test_a_taken_message_is_stored_before_its_turn_starts(self, db):
        """Taken from the queue, a message is in no turn yet: a restart then must not lose it."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        hold = asyncio.Event()
        real_pump = session._pump

        async def slow_start(*args, **kwargs):
            await hold.wait()  # the turn's first event is late
            return await real_pump(*args, **kwargs)

        session._pump = slow_start
        first = session.send("first")
        await until(lambda: session._in_flight is not None)
        session.send("second", mode="followup")
        await session.flush()
        snapshot = await store.load(session.id)
        assert [e["id"] for e in snapshot.in_flight["events"]] == [first.id]
        await crash(session)
        hold.set()
        provider.crashed = False

        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        await records(restored, "turn_finished", 2, after=after_restore(restored))
        assert [o.output.collect_text() for o in root_outputs(restored)] == ["echo: first", "echo: second"]
        await restored.close()

    async def test_an_unreadable_dead_turn_fails_the_restore_instead_of_running_it_again(self, flaky_db):
        provider, store = flaky_db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False
        stored = await store.load(session.id)

        provider.fail_reads = 1
        again = Gate(released=True)
        with pytest.raises(OSError, match="unreachable"):
            await ChatSession.from_store(make_agent(provider, again), store, session.id)
        assert (await store.load(session.id)).in_flight == stored.in_flight  # kept for the retry
        # The failed attempt let go of the lease: the retry gets it, and recovers instead of re-running.
        restored = await ChatSession.from_store(make_agent(provider, again), store, session.id)
        (started,) = await records(restored, "turn_started", 1, after=after_restore(restored))
        assert started["trigger"]["kind"] == "recovery"
        assert again.calls == 0  # the tool was not run a second time
        await restored.close()

    async def test_no_turn_starts_before_the_dead_turn_is_settled(self, flaky_db, monkeypatch):
        provider, store = flaky_db
        real_recover = ChatSession._recover

        async def work_arrives_meanwhile(self, *args):
            # A background task finishing, or an event, while the dead turn's trace is still being read.
            self._work_arrived()
            return await real_recover(self, *args)

        monkeypatch.setattr(ChatSession, "_recover", work_arrives_meanwhile)
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        session.send("also this", mode="followup")
        await crash(session)
        provider.crashed = False

        # The dead turn's trace (the first read) is slow; anything read after it is not. The queued message must
        # still wait for the recovery turn.
        provider.slow_reads, provider.read_delay = 1, 0.3
        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        started = await records(restored, "turn_started", 2, after=after_restore(restored))
        await records(restored, "turn_finished", 2, after=after_restore(restored))
        assert [s["trigger"]["kind"] for s in started] == ["recovery", "user_message"]
        await restored.close()

    async def test_a_parked_turn_under_a_callable_policy_keeps_its_restrictions(self, db):
        """The callable allowed charge only: read-only lookup must stay out after a restart."""
        provider, store = db

        def pays(messages):
            if messages[-1].role == "tool":
                return "paid"
            text = last_user_text(messages)
            return tool_call("charge", "call-pay") if "pay" in text else f"echo: {text}"

        def lookup() -> str:
            return "found"

        tools = (Tool(name="lookup", handler=lookup, read_only=True),)
        session = ChatSession(
            gated_agent(provider, Charge(), extra_tools=tools, model_handler=pays), session_store=store
        )
        session.wake("pay the invoice", key="pay", tool_policy=lambda tool: tool.name == "charge")
        await records(session, "turn_finished", 1)
        assert session.parked
        await session.close(keep=True)
        assert (await store.load(session.id)).last_options["tool_policy"] == "custom"

        restored = await ChatSession.from_store(
            gated_agent(provider, Charge(released=True), extra_tools=tools, model_handler=pays), store, session.id
        )
        policy = restored._last_options.tool_policy
        assert policy != "read_only" and policy.paths == {"agent.charge"}
        await restored.close()

    async def test_the_snapshot_is_read_under_the_lease_and_a_failed_restore_lets_it_go(self, db):
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hi")
        await records(session, "turn_finished", 1)
        await session.close(keep=True)
        calls = []
        real_acquire, real_load = store.acquire_lease, store.load

        async def acquire(session_id, owner):
            calls.append("lease")
            return await real_acquire(session_id, owner)

        async def load(session_id):
            calls.append("load")
            return await real_load(session_id)

        store.acquire_lease, store.load = acquire, load
        other = Agent(name="other", model=TestModel(responses=["x"]), tracing_provider=provider)
        with pytest.raises(ValueError):
            await ChatSession.from_store(other, store, session.id)
        assert calls == ["lease", "load"]
        await store.acquire_lease(session.id, "elsewhere:1:x")  # the failed attempt holds nothing


class TestAcknowledgement:
    """What a caller may tell its client after flush() raised: stored, taken back, or neither."""

    async def test_stored_since_tells_a_stored_change_from_one_the_store_never_got(self, db, monkeypatch):
        provider, store = db

        async def down(*_args, **_kwargs):
            raise OSError("disk full")

        agent = make_agent(provider, Gate(released=True))
        async with ChatSession(agent, session_store=store, collect_window=30) as session:
            first = session.send("one", mode="collect")
            stored = session.mark()
            await session.flush()
            monkeypatch.setattr(store, "save", down)
            second = session.send("two", mode="collect")
            lost = session.mark()
            with pytest.raises(SessionNotStored):
                await session.flush()
            # The first message is in the store; a later change is what failed. Only the second is not.
            assert session.stored_since(stored) and not session.stored_since(lost)
            assert [e["id"] for e in (await store.load(session.id)).pending] == [first.id]
            assert session.withdraw(second.id)
            monkeypatch.undo()
            await session.flush()
            assert [e["id"] for e in (await store.load(session.id)).pending] == [first.id]

    @pytest.mark.parametrize("mode", ["interrupt", "now"])
    async def test_a_deferred_cut_leaves_the_turn_alone_until_asked(self, db, mode):
        provider, store = db
        gate = Gate()
        async with ChatSession(make_agent(provider, gate), session_store=store) as session:
            session.send("start")
            await asyncio.wait_for(gate.entered.wait(), 30)
            running, context = session.run_id, session._turn_context
            event = session.send("stop", mode=mode, defer_cut=True)
            await asyncio.sleep(0.05)
            assert session.busy and session.run_id == running and not context._cut.is_set()
            assert session.withdraw(event.id)  # the caller could not store it: nothing was cut
            assert session.cut_for(event, mode) is False
            assert session.busy and session.run_id == running and not context._cut.is_set()

            again = session.send("stop", mode=mode, defer_cut=True)
            assert session.cut_for(again, mode) is True  # stored: now it cuts
            if mode == "now":
                assert context._cut.is_set()
            gate.release.set()
            if mode == "interrupt":  # the turn is cancelled, the message gets the next one
                finished = await records(session, "turn_finished", 2)
                assert finished[0]["status"]["code"] == "cancelled"
            else:  # 'now' joins the running turn
                await records(session, "turn_finished", 1)
            assert root_outputs(session)[-1].output.collect_text() == "echo: stop"

    async def test_a_cut_is_not_applied_to_the_turn_that_took_the_message(self, db):
        provider, store = db
        gate = Gate()
        async with ChatSession(make_agent(provider, gate), session_store=store) as session:
            event = session.send("start", mode="interrupt", defer_cut=True)
            await asyncio.wait_for(gate.entered.wait(), 30)  # its own turn runs by the time it is stored
            assert session.cut_for(event, "interrupt") is False
            assert session.busy
            gate.release.set()
            (finished,) = await records(session, "turn_finished", 1)
            assert finished["status"]["code"] == "success"

    async def test_a_withdrawn_wake_puts_back_the_one_it_replaced(self, db):
        provider, store = db
        async with ChatSession(make_agent(provider, Gate(released=True)), session_store=store) as session:
            first = session.wake("first", key="k")
            second = session.wake("second", key="k")
            assert [wake.id for wake in session._wakes] == [second]
            assert session.withdraw(second)
            assert [wake.id for wake in session._wakes] == [first]
            # One the sender of which never heard back, replaced meanwhile: gone for good once withdrawn.
            third = session.wake("third", key="k")
            assert session.withdraw(first) and session.withdraw(third)
            assert session._wakes == []

    async def test_a_stored_interrupt_message_abandons_the_question_after_a_restart(self, db):
        """The message is stored before it cuts anything: a restart in between must still apply it."""
        provider, store = db
        charge = Charge(released=True)
        session, _ = await parked(provider, store, charge)
        session.send("never mind", mode="interrupt", defer_cut=True)  # stored; the process dies before the cut
        await session.flush()
        await session.close(keep=True)

        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        finished = await records(restored, "turn_finished", 2, after=after_restore(restored))
        assert finished[0]["status"]["code"] == "cancelled"
        assert root_outputs(restored)[-1].output.collect_text() == "echo: never mind"
        assert charge.gate.calls == 0
        await restored.close()

    async def test_work_arriving_during_a_restore_starts_the_worker_afterwards(self, db, monkeypatch):
        provider, store = db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False
        real_recover = ChatSession._recover

        async def a_notice_arrives(self, *args):
            result = await real_recover(self, *args)
            self._wakes.clear()  # nothing left but what arrived while the worker was held
            self._work_arrived()
            return result

        monkeypatch.setattr(ChatSession, "_recover", a_notice_arrives)
        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        assert restored._worker is not None
        await restored.close()


class TestWriteAheadOfTurns:
    """A turn runs only once the store holds that it took its input, and its tools only once the store holds
    that the model asked for some."""

    async def test_a_turn_waits_for_the_store_to_hold_its_start(self, db):
        provider, store = db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        go = held_before_its_turn(session)
        sent = session.send("start")
        await session.flush()  # acknowledged: stored as pending
        hold, reached, real_save = asyncio.Event(), asyncio.Event(), store.save

        async def slow_save(snapshot, *, expect_version, owner=None):
            if snapshot.in_flight is not None:  # the write that says a turn took the message is slow
                reached.set()
                await hold.wait()
            return await real_save(snapshot, expect_version=expect_version, owner=owner)

        store.save = slow_save
        go.set()
        await asyncio.wait_for(reached.wait(), 30)  # the worker took the message
        await asyncio.sleep(0.1)  # and nothing goes on while that write is out
        stored = await store.load(session.id)
        assert [e["id"] for e in stored.pending] == [sent.id] and stored.in_flight is None
        assert gate.calls == 0 and session.turns == 0  # nothing ran: a restart now runs the message once
        hold.set()
        await asyncio.wait_for(gate.entered.wait(), 30)
        stored = await store.load(session.id)
        assert stored.pending == [] and stored.in_flight["run_id"] == session.run_id
        gate.release.set()
        await records(session, "turn_finished", 1)
        await session.close()

    async def test_a_turn_whose_start_cannot_be_stored_does_not_run_and_is_tried_again(self, db, monkeypatch):
        import timbal.core.chat_session as chat_session_module

        monkeypatch.setattr(chat_session_module, "_TURN_RETRY_DELAY_S", 0.01)
        provider, store = db
        gate = Gate(released=True)
        session = ChatSession(make_agent(provider, gate), session_store=store)
        go = held_before_its_turn(session)
        sent = session.send("start")
        await session.flush()
        real_save = store.save

        async def down(*_args, **_kwargs):
            raise OSError("disk full")

        store.save = down
        go.set()
        failed = await records(session, "turn_failed", 2)
        assert {f["reason"] for f in failed} == {"not_stored"}
        assert gate.calls == 0 and session.turns == 0
        assert [p["event_id"] for p in session.pending_messages()] == [sent.id]  # handed back
        store.save = real_save  # the store is back: no new message needed
        (finished,) = await records(session, "turn_finished", 1)
        assert finished["status"]["code"] == "success" and gate.calls == 1
        await session.close()

    async def test_answers_to_a_parked_turn_are_kept_when_its_resume_cannot_be_stored(self, db, monkeypatch):
        import timbal.core.chat_session as chat_session_module

        monkeypatch.setattr(chat_session_module, "_TURN_RETRY_DELAY_S", 0.01)
        provider, store = db
        charge = Charge(released=True)
        session, approval = await parked(provider, store, charge)
        await session.flush()
        real_save = store.save

        async def down(*_args, **_kwargs):
            raise OSError("disk full")

        store.save = down
        session.resume({approval.approval_id: True})
        await records(session, "turn_failed", 1)
        assert charge.gate.calls == 0 and session.parked
        store.save = real_save
        finished = await records(session, "turn_finished", 2)
        assert finished[-1]["status"]["code"] == "success" and charge.gate.calls == 1
        await session.close()

    async def test_no_tool_runs_before_the_store_holds_that_the_model_asked_for_one(self, db, monkeypatch):
        import timbal.core.chat_session as chat_session_module

        monkeypatch.setattr(chat_session_module, "_TURN_RETRY_DELAY_S", 0.01)
        provider, store = db
        gate = Gate(released=True)
        session = ChatSession(make_agent(provider, gate), session_store=store)
        real_save, down = store.save, [True]

        async def save(snapshot, *, expect_version, owner=None):
            if down and (snapshot.in_flight or {}).get("dispatched"):
                raise OSError("disk full")  # exactly the write that says tools were asked for
            return await real_save(snapshot, expect_version=expect_version, owner=owner)

        store.save = save
        session.send("start")
        await records(session, "turn_started", 1)
        await asyncio.sleep(0.2)
        assert gate.calls == 0 and session.busy  # the model asked for `work`; it is held, not dropped
        assert not (await store.load(session.id)).in_flight.get("dispatched")
        down.clear()
        (finished,) = await records(session, "turn_finished", 1)
        assert finished["status"]["code"] == "success" and gate.calls == 1
        await session.close()

    async def test_a_snapshot_does_not_change_after_it_was_taken(self, db):
        """A store may serialize a snapshot after its first await. The turn goes on meanwhile: what is written
        must be what the save was asked to hold, not a later state (the tool calls the model asked for since)."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        taken = {"run_id": "r1", "parent_id": None, "trigger": {"kind": "user_message"}, "events": [], "wake": None}
        session._in_flight = copy.deepcopy(taken)
        snapshot = session._snapshot()
        session._in_flight["dispatched"] = [{"id": "call-1", "name": "work", "input": "{}"}]
        session._in_flight["events"].append({"id": "later"})
        session._in_flight["trigger"]["kind"] = "resume"
        assert snapshot.in_flight == taken

    def test_the_notice_for_tool_calls_the_trace_does_not_show(self):
        from timbal.core.chat_recovery import _recovery_notice

        notice = _recovery_notice([], ["charge({})"], asked=["pay the invoice"], untraced=True, answered=True)
        assert 'It was answering: "pay the invoice".' in notice
        assert "Started but not confirmed (each may or may not have run): charge({})." in notice
        assert "That question is closed now" in notice
        assert "not recorded before the restart" in notice and "No tool call had run yet" not in notice
        assert "No tool call had run yet." in _recovery_notice([], [])


class TestStoredWithTheSession:
    async def test_an_event_posted_through_the_task_store_is_stored(self, db):
        provider, store = db
        async with ChatSession(make_agent(provider, Gate(released=True)), session_store=store) as session:
            session.persist()
            await session.flush()
            event = session.store.post_event("the user opened the billing page", source="client", announce="silent")
            await session.flush()
            assert [e["id"] for e in (await store.load(session.id)).pending] == [event.id]
            await session.close(keep=True)
            restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
            assert [e.id for e in restored.store.pending_events()] == [event.id]
            await restored.close()

    async def test_turn_arguments_come_back_and_those_a_snapshot_cannot_hold_are_asked_for(self, db):
        provider, store = db
        agent = make_agent(provider, Gate(released=True))
        session = ChatSession(agent, session_store=store, max_tokens=37)
        session.send("hi")
        await records(session, "turn_finished", 1)
        await session.close(keep=True)
        restored = await ChatSession.from_store(agent, store, session.id)
        assert restored._kwargs == {"max_tokens": 37}
        restored.send("again")
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        trace = await RunContext(tracing_provider=provider)._get_parent_trace(restored.head)
        llm = next(span for span in trace.values() if span.path == "agent.llm")
        assert llm.input["max_tokens"] == 37  # the restored turn ran with it
        await restored.close()

        def chooser() -> str:
            return "x"

        other = ChatSession(agent, session_store=store, max_tokens=37, chooser=chooser)
        other.persist()
        await other.flush()
        await other.close(keep=True)
        with pytest.raises(ValueError, match="chooser"):
            await ChatSession.from_store(agent, store, other.id)
        again = await ChatSession.from_store(agent, store, other.id, chooser=chooser)  # the lease was let go
        assert again._kwargs == {"max_tokens": 37, "chooser": chooser}
        await again.close()

    async def test_the_stored_wake_survives_replacements_that_were_never_stored(self, db):
        provider, store = db
        gate = Gate()
        async with ChatSession(make_agent(provider, gate), session_store=store) as session:
            session.send("start")  # busy: wakes wait
            await asyncio.wait_for(gate.entered.wait(), 30)
            first = session.wake("first", key="k")
            await session.flush()
            real_save = store.save

            async def down(*_args, **_kwargs):
                raise OSError("disk full")

            for order in ("second-then-third", "third-then-second"):
                store.save = down
                second = session.wake("second", key="k")
                third = session.wake("third", key="k")
                with pytest.raises(SessionNotStored):
                    await session.flush()
                for wake_id in (second, third) if order == "second-then-third" else (third, second):
                    assert session.withdraw(wake_id)
                assert [wake.id for wake in session._wakes] == [first], order
                store.save = real_save
                await session.flush()
                assert [wake["id"] for wake in (await store.load(session.id)).wakes] == [first], order
            gate.release.set()


def steering_agent(provider, first, second, guardrails=None):
    """``start`` calls ``first``; a message steered in after it calls ``second``."""

    def model(messages):
        text = last_user_text(messages)
        if "cut off by a server restart" in text:
            return "recovered"
        results = sum(1 for message in messages if message.role == "tool")
        if messages[-1].role == "tool":
            return "done"
        if "start" in text and not results:
            return tool_call("first", "call-first")
        if "also" in text and results == 1:
            return tool_call("second", "call-second")
        return f"echo: {text}"

    return Agent(
        name="agent",
        model=TestModel(handler=model),
        tools=[Tool(name="first", handler=first.work), Tool(name="second", handler=second.work)],
        tracing_provider=provider,
        guardrails=guardrails,
    )


def _dead_run(memory_given, memory_own, steps, tools):
    """A dead run as its trace stores it: the root agent span (``memory``), one model call per step (``steps``:
    ``(output, status code)``; the first given ``memory_given``) and its tool spans (``tools``:
    ``(name, tool_call_id, output, ended)``)."""
    from timbal.state import RunContext
    from timbal.state.tracing.trace import Trace

    records = [
        {"path": "agent", "call_id": "root", "parent_call_id": None, "t0": 1, "memory": memory_given + memory_own}
    ]
    for i, (output, code) in enumerate(steps):
        given = memory_given if i == 0 else memory_given + memory_own[: i * 2]
        records.append(
            {
                "path": "agent.llm",
                "call_id": f"llm-{i}",
                "parent_call_id": "root",
                "t0": 2 + i,
                "t1": 2 + i,
                "input": {"messages": given},
                "output": output,
                "status": {"code": code},
            }
        )
    for i, (name, tool_call_id, output, ended) in enumerate(tools):
        records.append(
            {
                "path": f"agent.{name}",
                "call_id": f"tool-{i}",
                "parent_call_id": "root",
                "t0": 10 + i,
                "t1": 10 + i if ended else None,
                "input": {},
                "output": output,
                "status": {"code": "success"} if ended else None,
                "metadata": {"tool_call_id": tool_call_id},
            }
        )
    context = RunContext(id="dead")
    context._trace = Trace(records)
    return context


def _use(call_id, name):
    return {"role": "assistant", "content": [{"type": "tool_use", "id": call_id, "name": name, "input": {}}]}


def _result(call_id, text):
    return {
        "role": "tool",
        "content": [{"type": "tool_result", "id": call_id, "content": [{"type": "text", "text": text}]}],
    }


def _span(
    context,
    call_id,
    name,
    tool_call_id,
    tool_input,
    *,
    output=None,
    ended=True,
    code="success",
    reason=None,
    kind="Tool",
    parent="root",
):
    context._trace[call_id] = {
        "path": f"agent.{name}",
        "call_id": call_id,
        "parent_call_id": parent,
        "t0": 30 + len(context._trace),
        "t1": 31 + len(context._trace) if ended else None,
        "input": tool_input,
        "output": output,
        "status": {"code": code, "reason": reason},
        "metadata": {"tool_call_id": tool_call_id, "type": kind},
    }


def test_identified_span_wins_before_earlier_name_only_span_with_reused_id():
    """Probe the current step first, then pair legacy spans only to requests that remain free."""
    previous = _use("again", "send")
    current = _use("again", "send")
    current["content"].append(_use("new", "send")["content"][0])
    memory = [previous, _result("again", "first"), current]
    context = _dead_run([], memory, [(previous, "success"), (current, "success")], [])
    _span(context, "legacy", "send", None, {}, output="third")
    _span(context, "identified", "send", "again", {}, output="second")
    records = [
        {"id": "again", "name": "send", "asked_by": "llm-1"},
        {"id": "new", "name": "send", "asked_by": "llm-1"},
        {"id": "again", "name": "send", "asked_by": "llm-0"},
    ]
    completed, uncertain = chat_session._tool_calls(context, records)
    assert completed == ["send({}) → first", "send({}) → second", "send({}) → third"]
    assert uncertain == []


def test_a_call_whose_span_did_not_end_by_itself_is_one_that_may_have_run():
    """Read from its span (the stored memory has no result of it), a call is completed only where it ended with an
    outcome: it returned, failed or exited early, or a denial or a guardrail ended it (named so, nothing of its span
    quoted: refused before it ran, or a sub-agent's output blocked). One cut as it ran (a shutdown, an interrupt, a
    steer, a timeout) may have done its work, part of it, or none: it is listed with the calls that are not
    confirmed, which the notice says to check before redoing, and nothing its span holds is quoted. So is one left
    waiting (an approval, a question), one another run claimed, and one with a status not known here. The statuses
    are the ones the runtime gives (``Runnable``)."""
    from timbal.core.chat_session import _tool_calls

    leak = "the card is 4111-1111"
    cases = [
        ("ok", "success", None, "charged"),
        ("failed", "error", None, "declined"),
        ("denied", "cancelled", "approval_denied", leak),
        ("blocked", "blocked", "guardrail:nosecret:tool_args", None),
        ("exited", "cancelled", "early_exit_local", None),
        ("blocked_after", "blocked", "guardrail:nosecret:model_output", leak),
        ("cancelled", "cancelled", "cancelled", leak),
        ("cut", "cancelled", "interrupted", leak),
        ("steered", "cancelled", "steered", leak),
        ("timed_out", "timeout", None, leak),
        ("claimed", "cancelled", "approval_already_claimed", leak),
        ("gated", "cancelled", "approval_required", leak),
        ("asking", "cancelled", "input_required", leak),
        ("unknown", "some_new_code", None, leak),
    ]
    names = [name for name, *_ in cases] + ["running"]
    asked = {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": f"call-{n}", "name": n, "input": {}} for n in names],
    }
    context = _dead_run(
        [{"role": "user", "content": [{"type": "text", "text": "go"}]}], [asked], [(asked, "success")], []
    )
    for name, code, reason, output in cases:
        _span(context, f"s-{name}", name, f"call-{name}", {}, output=output, code=code, reason=reason)
    _span(context, "s-running", "running", "call-running", {}, output=leak, ended=False)
    completed, unconfirmed = _tool_calls(context)
    assert completed == [
        "ok({}) → charged",
        "failed({}) → declined",
        "denied({}) → did not run (denied)",
        "blocked({}) → did not run (blocked by a guardrail)",
        "exited({}) → exited early",
        "blocked_after({}) → blocked by a guardrail",
        "cancelled({}) → cancelled",
    ]
    assert unconfirmed == [f"{name}({{}})" for name in names[7:]]
    # The same for a span no stored request names (started with no request stored).
    context = _dead_run([], [], [], [])
    _span(context, "s-cut", "cut", None, {}, output=leak, code="cancelled", reason="interrupted")
    _span(context, "s-denied", "denied", None, {}, output=leak, code="cancelled", reason="approval_denied")
    _span(context, "s-ok", "ok", None, {}, output="done")
    assert _tool_calls(context) == (["denied({}) → did not run (denied)", "ok({}) → done"], ["cut({})"])


def test_finished_tool_with_blank_output_stays_completed():
    from timbal.core.chat_session import _tool_calls

    context = _dead_run([], [_use("write-id", "write")], [], [])
    _span(context, "write-span", "write", "write-id", {}, output="")
    _span(context, "other-span", "other", None, {}, output=" \n")
    _span(context, "failed-span", "other", None, {}, code="error")
    context._trace["failed-span"].error = {"type": "ValueError", "message": ""}
    assert _tool_calls(context) == (["write({}) → done", "other({}) → done", "other({}) → failed"], [])


def test_a_call_reads_as_not_run_only_where_nothing_is_under_its_span():
    """A workflow whose step was denied ends with the step's status (``cancelled`` / ``approval_denied``), whether the
    steps before it, or its own ``pre_hook`` (it runs before its first step and leaves no span), ran or not: whether
    it ran is read from the trace, not from its status. Only a call with nothing under its span did not run (its gate
    stopped it). With something under it, it was denied after part of it ran where a step of it certainly ran (one
    past its gate and arguments: a sub-agent blocked at its input ran its ``pre_hook``), and after it started
    otherwise; so was a tool whose handler ran a gated runnable (its own code ran). A sub-agent blocked at its input
    ran its ``pre_hook``, not its model or tools; one blocked at its output ran. A ``Cancel`` is named as such. Each
    is completed, as ``main`` listed it: it ended, nothing of it runs on. The shapes and statuses are the runtime's
    (a blocked workflow step does not propagate: the step ends as completed)."""
    from timbal.core.chat_session import _tool_calls

    names = [
        "paid_then_denied",
        "denied_first",
        "nested",
        "hooked_step",
        "handler",
        "denied",
        "child",
        "answered",
        "cancelled",
    ]
    asked = {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": f"call-{n}", "name": n, "input": {}} for n in names],
    }
    go = [{"role": "user", "content": [{"type": "text", "text": "go"}]}]
    context = _dead_run(go, [asked], [(asked, "success")], [])
    denied = {"code": "cancelled", "reason": "approval_denied"}

    def under(call_id, parent, name, kind="Tool", **status):
        _span(context, call_id, name, None, {}, kind=kind, parent=parent, **status)

    _span(context, "s-paid", "paid_then_denied", "call-paid_then_denied", {}, kind="Workflow", **denied)
    under("s-paid-pay", "s-paid", "pay", output="paid")
    under("s-paid-ship", "s-paid", "ship", **denied)
    _span(context, "s-first", "denied_first", "call-denied_first", {}, kind="Workflow", **denied)
    under("s-first-ship", "s-first", "ship", **denied)
    # A parallel sibling is still at its approval gate. Neither step has run its handler.
    under("s-first-notify", "s-first", "notify", code="cancelled", reason="approval_required")
    _span(context, "s-nested", "nested", "call-nested", {}, kind="Workflow", **denied)
    under("s-nested-inner", "s-nested", "inner", kind="Workflow", **denied)
    under("s-nested-ship", "s-nested-inner", "ship", **denied)
    _span(context, "s-hooked", "hooked_step", "call-hooked_step", {}, kind="Workflow", **denied)
    under("s-hooked-child", "s-hooked", "child", kind="Agent", code="blocked", reason="guardrail:no:input")
    under("s-hooked-ship", "s-hooked", "ship", **denied)
    _span(context, "s-handler", "handler", "call-handler", {}, **denied)
    under("s-handler-gated", "s-handler", "gated", **denied)
    _span(context, "s-denied", "denied", "call-denied", {}, **denied)
    blocked = {"code": "blocked"}
    _span(context, "s-child", "child", "call-child", {}, kind="Agent", reason="guardrail:no:input", **blocked)
    _span(
        context,
        "s-answer",
        "answered",
        "call-answered",
        {},
        kind="Agent",
        reason="guardrail:no:model_output",
        **blocked,
    )
    under("s-answer-llm", "s-answer", "llm", kind="LLM")
    _span(context, "s-cancelled", "cancelled", "call-cancelled", {}, code="cancelled", reason="cancelled")
    completed, unconfirmed = _tool_calls(context)
    assert completed == [
        "paid_then_denied({}) → denied after part of it ran",
        "denied_first({}) → denied after it started",
        "nested({}) → denied after it started",
        "hooked_step({}) → denied after part of it ran",
        "handler({}) → denied after part of it ran",
        "denied({}) → did not run (denied)",
        "child({}) → blocked by a guardrail at its input",
        "answered({}) → blocked by a guardrail",
        "cancelled({}) → cancelled",
    ]
    assert unconfirmed == []


def _said(role, text):
    return {"role": role, "content": [{"type": "text", "text": text}]}


def _model_call(context, call_id, given, output):
    """A model call of the dead run's root agent, stored after the spans already in ``context``: the trace holds its
    spans in the order they started, and a step's tool spans start between its model call and the next."""
    context._trace[call_id] = {
        "path": "agent.llm",
        "call_id": call_id,
        "parent_call_id": "root",
        "t0": 30 + len(context._trace),
        "t1": 30 + len(context._trace),
        "input": {"messages": given},
        "output": output,
        "status": {"code": "success"},
    }


class TestOnlyTheDeadTurnsOwnCalls:
    """The dead run's stored memory holds the whole conversation: the turns before it too. Their calls are not the
    dead turn's, and an id a provider gives again (``call_0`` on every turn) names another call, whose result says
    nothing of this one. The turn's own part of the memory is what follows the messages one of its model calls was
    given, where the stored memory still begins with them (issue #358)."""

    # A finished turn, then the dead turn's prompt: what the dead run's first model call was given.
    EARLIER = [
        _said("user", "first"),
        _use("call-0", "previous"),
        _result("call-0", "previous done"),
        _said("assistant", "ok"),
        _said("user", "second"),
    ]

    def test_an_earlier_turns_call_is_not_listed(self):
        from timbal.core.chat_session import _tool_calls

        earlier = [_said("user", "first"), _use("call-a", "previous"), _result("call-a", "previous done")]
        earlier += [_said("assistant", "ok"), _said("user", "second")]
        current = _use("call-b", "current")
        context = _dead_run(earlier, [current], [(current, "success")], [("current", "call-b", None, False)])
        assert _tool_calls(context) == ([], ["current({})"])

    def test_an_id_an_earlier_turn_used_does_not_give_an_open_call_that_turn_s_result(self):
        """The issue's case: ``previous`` finished, then ``current`` started under the same id, its span still open."""
        from timbal.core.chat_session import _tool_calls

        current = _use("call-0", "current")
        context = _dead_run(self.EARLIER, [current], [(current, "success")], [("current", "call-0", None, False)])
        assert _tool_calls(context) == ([], ["current({})"])

    def test_nor_before_the_turn_s_call_joined_its_memory(self):
        """Stored after the model call that asked for it, before its output joined the memory."""
        from timbal.core.chat_session import _tool_calls

        current = _use("call-0", "current")
        context = _dead_run(self.EARLIER, [], [(current, "success")], [])
        assert _tool_calls(context) == ([], ["current({})"])

    def test_nor_for_a_call_only_the_session_recorded(self):
        """No step of the dead turn is stored: its call is the session's record (``in_flight.dispatched``) alone. The
        earlier turn's call was listed in its place, and the record skipped as one already listed."""
        from timbal.core.chat_session import _tool_calls

        context = _dead_run(self.EARLIER, [], [], [])
        assert _tool_calls(context, [{"id": "call-0", "name": "current", "input": "{}"}]) == ([], ["current({})"])

    def test_a_finished_call_whose_result_the_memory_lacks_is_read_from_its_own_span(self):
        from timbal.core.chat_session import _tool_calls

        current = _use("call-0", "current")
        context = _dead_run(
            self.EARLIER, [current], [(current, "success")], [("current", "call-0", "current done", True)]
        )
        assert _tool_calls(context) == (["current({}) → current done"], [])

    def test_the_turn_s_own_result_is_read_from_its_own_part_of_the_memory(self):
        """Read from the memory where it holds the call's result (what its ``tool_result`` guardrails left), as before."""
        from timbal.core.chat_session import _tool_calls

        current = _use("call-0", "current")
        own = [current, _result("call-0", "current, as the turn had it")]
        context = _dead_run(self.EARLIER, own, [(current, "success")], [("current", "call-0", "raw", True)])
        assert _tool_calls(context) == (["current({}) → current, as the turn had it"], [])

    def test_a_legacy_interruption_confirms_completion_without_quoting_the_unscreened_span(self):
        from timbal.core.agent import DEFAULT_STEERED_TOOL_RESULT

        call = _use("call-0", "lookup")
        result = _result("call-0", DEFAULT_STEERED_TOOL_RESULT)
        context = _dead_run([], [call, result], [(call, "success")], [("lookup", "call-0", "raw", True)])
        assert chat_session._tool_calls(context) == (["lookup({}) → finished, with a result that is not shown here"], [])

    def test_a_memory_that_no_longer_begins_with_what_the_model_was_given_is_not_read(self):
        """A compaction after the turn's model call rewrote the history: where the turn's own part begins is not known
        there, and nothing of the memory is read for its calls."""
        from timbal.core.chat_session import _tool_calls

        current = _use("call-0", "current")
        context = _dead_run(self.EARLIER, [current], [(current, "success")], [("current", "call-0", None, False)])
        context._trace["root"].memory = [_said("user", "summary"), *self.EARLIER[1:], current]
        assert _tool_calls(context) == ([], ["current({})"])

    def test_a_later_model_call_tells_where_the_turn_s_part_begins_after_a_compaction(self):
        """The history was compacted between the turn's two model calls, and stored after the second: the second call's
        batch is read from what follows the messages it was given. The first's is read from its span."""
        from timbal.core.chat_session import _tool_calls

        lookup, ship = _use("call-0", "lookup"), _use("call-1", "ship")
        compacted = [_said("user", "summary"), _said("user", "second"), lookup, _result("call-0", "found")]
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [*compacted, ship, _result("call-1", "shipped")]
        _model_call(context, "llm-0", self.EARLIER, lookup)  # the turn's first call, before the compaction
        _span(context, "s-lookup", "lookup", "call-0", {}, output="found")
        _model_call(context, "llm-1", compacted, ship)
        assert _tool_calls(context) == (["lookup({}) → found", "ship({}) → shipped"], [])

    def test_after_a_compaction_a_batch_s_result_is_not_given_to_an_earlier_batch_s_call_of_its_id(self):
        """As above, with one id for both calls: the first call's batch is not in what the memory shows of the turn, and
        the second batch's result was given to it (``lookup({}) → shipped``)."""
        from timbal.core.chat_session import _tool_calls

        lookup, ship = _use("call-0", "lookup"), _use("call-0", "ship")
        compacted = [_said("user", "summary"), _said("user", "second"), lookup, _result("call-0", "found")]
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [*compacted, ship, _result("call-0", "shipped")]
        _model_call(context, "llm-0", self.EARLIER, lookup)
        _span(context, "s-lookup", "lookup", "call-0", {}, output="found")
        _model_call(context, "llm-1", compacted, ship)
        assert _tool_calls(context) == (["lookup({}) → found", "ship({}) → shipped"], [])

    def test_within_the_turn_each_call_keeps_its_own_result(self):
        """A model whose ids repeat from one step to the next: a result answers a call of the batch it follows. The last
        result with the id was given to the first call."""
        from timbal.core.chat_session import _tool_calls

        lookup, ship = _use("call-0", "lookup"), _use("call-0", "ship")
        go = [_said("user", "go")]
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [*go, lookup, _result("call-0", "found"), ship, _result("call-0", "shipped")]
        _model_call(context, "llm-0", go, lookup)
        _span(context, "s-lookup", "lookup", "call-0", {}, output="raw found")
        _model_call(context, "llm-1", [*go, lookup, _result("call-0", "found")], ship)
        _span(context, "s-ship", "ship", "call-0", {}, output="raw shipped")
        assert _tool_calls(context) == (["lookup({}) → found", "ship({}) → shipped"], [])

    @pytest.mark.parametrize("stored", ["memory", "span", "nothing"])
    def test_within_the_turn_a_call_given_an_earlier_call_s_id_is_listed_on_its_own(self, stored):
        """``ship`` has ``lookup``'s id, and is running at the crash. It was listed nowhere (its span is not stored before
        it ends, and the session kept one record per id), or given ``lookup``'s span."""
        from timbal.core.chat_session import _tool_calls

        lookup, ship = _use("call-0", "lookup"), _use("call-0", "ship")
        go = [_said("user", "go")]
        given = [*go, lookup, _result("call-0", "found")]
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [*given, ship] if stored == "memory" else given
        _model_call(context, "llm-0", go, lookup)
        if stored != "nothing":
            _span(context, "s-lookup", "lookup", "call-0", {}, output="found")
        _model_call(context, "llm-1", given, ship)
        if stored == "span":
            _span(context, "s-ship", "ship", "call-0", {}, ended=False)
        recorded = [
            {"id": "call-0", "name": "lookup", "input": "{}", "asked_by": "llm-0"},
            {"id": "call-0", "name": "ship", "input": "{}", "asked_by": "llm-1"},
        ]
        assert _tool_calls(context, recorded) == (["lookup({}) → found"], ["ship({})"])

    def test_an_earlier_call_with_no_span_does_not_take_a_later_call_s(self):
        """A call to a tool the agent does not have ends with no span of its own (its result is the agent's). The open
        call's span, under the same id, went to it, and the open call was listed nowhere."""
        from timbal.core.chat_session import _tool_calls

        lokup, ship = _use("call-0", "lokup"), _use("call-0", "ship")
        go = [_said("user", "go")]
        given = [*go, lokup, _result("call-0", "Tool 'lokup' not found")]
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [*given, ship]
        _model_call(context, "llm-0", go, lokup)
        _model_call(context, "llm-1", given, ship)
        _span(context, "s-ship", "ship", "call-0", {}, ended=False)
        assert _tool_calls(context) == (["lokup({}) → Tool 'lokup' not found"], ["ship({})"])

    @pytest.mark.parametrize("records", ["new", "legacy"])
    @pytest.mark.parametrize("tool", ["ship", "charge"])
    def test_a_resumed_call_and_a_later_call_given_its_id_each_keep_their_own_outcome(self, records, tool):
        """A resume runs the waiting ``charge`` before its first model call; the model's next call gets the same id (ids
        that start again each response) and is running at the crash. It was listed as completed with charge's outcome,
        and charge not at all. ``legacy``: records written before they said which model call asked for each."""
        from timbal.core.chat_session import _tool_calls

        waiting, later = _use("call-0", "charge"), {**_use("call-0", tool)}
        later["content"] = [{**later["content"][0], "input": {"amount": 500}}]
        given = [_said("user", "pay"), waiting, _result("call-0", "charged 5")]  # the paused turn, the resumed result
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [*given, later]
        _span(context, "s-charge", "charge", "call-0", {"amount": 5}, output="raw")  # before the first model call
        _model_call(context, "llm-0", given, later)
        recorded = [
            {"id": "call-0", "name": "charge", "input": "{'amount': 5}", "asked_by": None},
            {"id": "call-0", "name": tool, "input": "{'amount': 500}", "asked_by": "llm-0"},
        ]
        if records == "legacy":
            recorded = [{key: value for key, value in recorded[0].items() if key != "asked_by"}]  # one per id
        completed, unconfirmed = _tool_calls(context, recorded)
        assert unconfirmed == [f"{tool}({{'amount': 500}})"]
        # From the memory where the record says it ran before the first model call; from its span otherwise.
        assert completed == ["charge({'amount': 5}) → " + ("charged 5" if records == "new" else "raw")]

    def test_a_record_whose_model_call_is_not_stored_takes_no_earlier_batch_s_span(self):
        """The trace was stored before the second model call: its call (``lookup``'s id) is the session's record alone."""
        from timbal.core.chat_session import _tool_calls

        lookup = _use("call-0", "lookup")
        go = [_said("user", "go")]
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [*go, lookup, _result("call-0", "found")]
        _model_call(context, "llm-0", go, lookup)
        _span(context, "s-lookup", "lookup", "call-0", {}, output="found")
        recorded = [
            {"id": "call-0", "name": "lookup", "input": "{}", "asked_by": "llm-0"},
            {"id": "call-0", "name": "ship", "input": "{}", "asked_by": "llm-1"},
        ]
        assert _tool_calls(context, recorded) == (["lookup({}) → found"], ["ship({})"])

    def test_a_span_before_the_model_call_that_asked_for_it_is_not_that_call_s(self):
        """A trace holds its spans in the order they started, and a call's span starts after the model call that asked
        for it: one stored before it is not its (with ids that repeat, it is an earlier call's). Listed on its own, and
        the call as one that may have run."""
        from timbal.core.chat_session import _tool_calls

        lookup = _use("call-a", "lookup")
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [_said("user", "go"), lookup]
        _span(context, "s-lookup", "lookup", "call-a", {}, output="found")
        _model_call(context, "llm-0", [_said("user", "go")], lookup)
        assert _tool_calls(context) == (["lookup({}) → found"], ["lookup({})"])

    def test_a_batch_s_results_are_read_from_what_the_next_model_call_was_given(self):
        """A compaction that drops tool calls and their results (``compact_tool_results``) took the first batch out of
        the history before the third model call. The first call's messages still begin the stored memory, and what
        followed them there was the second batch: ``lookup({}) → shipped``. The next call's input holds the first batch
        as it was; the second batch's, rewritten since, is read from its span."""
        from timbal.core.chat_session import _tool_calls

        lookup, ship = _use("call-0", "lookup"), _use("call-0", "ship")
        go = [_said("user", "go")]
        first = [*go, lookup, _result("call-0", "found")]
        compacted = [*go, ship, _result("call-0", "shipped")]
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [*compacted, _said("assistant", "done")]
        _model_call(context, "llm-0", go, lookup)
        _span(context, "s-lookup", "lookup", "call-0", {}, output="raw found")
        _model_call(context, "llm-1", first, ship)
        _span(context, "s-ship", "ship", "call-0", {}, output="raw shipped")
        _model_call(context, "llm-2", compacted, _said("assistant", "done"))
        assert _tool_calls(context) == (["lookup({}) → found", "ship({}) → raw shipped"], [])

    def test_a_slash_command_named_like_the_model_s_calls_is_a_call(self):
        """A slash command's tool runs with no tool call id of its own, and one named ``llm`` has the model calls' path:
        it was taken for one, and its call, finished, read as one that may have run."""
        from timbal.core.chat_session import _tool_calls

        command = _use("cmd-1", "llm")
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [_said("user", "/doit"), command, _result("cmd-1", "worked")]
        context._trace["s-cmd"] = {
            "path": "agent.llm",
            "call_id": "s-cmd",
            "parent_call_id": "root",
            "t0": 40,
            "t1": 41,
            "input": {},
            "output": "raw",
            "status": {"code": "success"},
        }
        recorded = [{"id": "cmd-1", "name": "llm", "input": "{}", "asked_by": None}]
        assert _tool_calls(context, recorded) == (["llm({}) → worked"], [])

    @pytest.mark.parametrize("arguments", [{}, {"model": "gpt", "messages": ["hi"]}], ids=["none", "a model's"])
    def test_a_tool_named_llm_is_told_from_a_model_call_by_its_type(self, arguments):
        """A slash command's tool runs with no tool call id of its own, and one named ``llm`` has the model calls' path.
        Its span's type says it is a tool's, whatever its parameters: a ``model`` and ``messages`` ones made it read as a
        model call, and the finished command as one that may have run."""
        from timbal.core.chat_session import _tool_calls

        command = {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "cmd-1", "name": "llm", "input": arguments}],
        }
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [_said("user", "/llm"), command, _result("cmd-1", "worked")]
        context._trace["s-cmd"] = {
            "path": "agent.llm",
            "call_id": "s-cmd",
            "parent_call_id": "root",
            "t0": 40,
            "t1": 41,
            "input": arguments,
            "output": "raw",
            "status": {"code": "success"},
            "metadata": {"type": "Tool"},
        }
        recorded = [{"id": "cmd-1", "name": "llm", "input": _brief(arguments, 200), "asked_by": None}]
        assert _tool_calls(context, recorded) == ([f"llm({_brief(arguments, 80)}) → worked"], [])

    def test_a_tool_named_llm_stored_before_it_recorded_its_call_is_no_model_call(self):
        """The model called a tool named ``llm`` with ``ship``, and the trace was stored as the tool started, before it
        recorded the tool call it ran for (its input not resolved yet). Read as a model call, it made ``ship``'s span a
        batch of its own: ship listed as completed and as unconfirmed."""
        from timbal.core.chat_session import _tool_calls

        both = {"role": "assistant", "content": [*_use("call-a", "llm")["content"], *_use("call-b", "ship")["content"]]}
        go = [_said("user", "go")]
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [*go, both]
        _model_call(context, "llm-0", go, both)
        context._trace["s-llm"] = {
            "path": "agent.llm",
            "call_id": "s-llm",
            "parent_call_id": "root",
            "t0": 40,
            "input": None,
            "metadata": {"type": "Tool"},
        }
        _span(context, "s-ship", "ship", "call-b", {}, output="ship done")
        assert _tool_calls(context) == (["ship({}) → ship done"], ["llm({})"])  # its span, running, paired by name

    def test_a_record_whose_model_call_is_not_a_call_id_does_not_fail_the_restore(self):
        """A snapshot edited by hand (or broken) names no call id as the model call that asked: read as a call whose
        batch is not known, not as an error that fails every restore."""
        from timbal.core.chat_session import _tool_calls

        context = _dead_run([], [], [], [])
        _span(context, "s-ship", "ship", "call-0", {}, output="ship done")
        recorded = [{"id": "call-0", "name": "ship", "input": "{}", "asked_by": ["not", "an", "id"]}]
        assert _tool_calls(context, recorded) == (["ship({}) → ship done"], [])

    def test_two_calls_of_one_answer_under_one_id_take_the_span_of_their_tool(self):
        """A provider gave two calls of one answer one id. ``lokup`` is no tool of the agent's (no span); ``ship`` was
        running. The span went to the first call with the id: ``lokup({}) → ship done``, ship as unconfirmed."""
        from timbal.core.chat_session import _tool_calls

        both = {
            "role": "assistant",
            "content": [*_use("call-0", "lokup")["content"], *_use("call-0", "ship")["content"]],
        }
        go = [_said("user", "go")]
        context = _dead_run([], [], [], [])
        context._trace["root"].memory = [*go, both]
        _model_call(context, "llm-0", go, both)
        _span(context, "s-ship", "ship", "call-0", {}, output="ship done")
        assert _tool_calls(context) == (["ship({}) → ship done"], ["lokup({})"])

    @pytest.mark.parametrize("span_id", ["call-0", None], ids=["with_id", "by_name"])
    @pytest.mark.parametrize("amount", [500, None], ids=["distinct_arguments", "ambiguous_arguments"])
    def test_parallel_calls_with_one_id_and_tool_do_not_take_each_others_span(self, span_id, amount):
        """A platform delta may contain only the second call's finished span."""
        from timbal.core.chat_session import _tool_calls

        small = _use("call-0", "charge")["content"][0]
        large = {**small, "input": {"amount": 500}}
        small["input"] = {"amount": 5}
        both = {"role": "assistant", "content": [small, large]}
        context = _dead_run([_said("user", "go")], [both], [(both, "success")], [])
        _span(context, "finished", "charge", span_id, {"amount": amount}, output="charged 500")

        if amount == 500:
            assert _tool_calls(context) == (["charge({'amount': 500}) → charged 500"], ["charge({'amount': 5})"])
        else:
            assert _tool_calls(context) == ([], ["charge({'amount': 5})", "charge({'amount': 500})"])

    @pytest.mark.parametrize("span_id", ["call-0", None], ids=["with_id", "by_name"])
    def test_legacy_span_pairs_nested_arguments_with_an_explicit_null(self, span_id):
        from timbal.core.chat_session import _tool_calls

        first = {"options": {"items": [1]}, "tag": None}
        second = {"options": {"items": [2]}, "tag": None}
        batch = {
            "role": "assistant",
            "content": [{**_use("call-0", "ship")["content"][0], "input": args} for args in (first, second)],
        }
        context = _dead_run([_said("user", "go")], [batch], [(batch, "success")], [])
        _span(context, "finished", "ship", span_id, {"options": {"items": [2]}, "default": True}, output="shipped")
        assert _tool_calls(context) == ([], [f"ship({first})", f"ship({second})"])

        context._trace["finished"].input["tag"] = None
        assert _tool_calls(context) == ([f"ship({second}) → shipped"], [f"ship({first})"])

    @pytest.mark.parametrize("stale_root", [False, True])
    def test_compaction_can_recreate_an_earlier_batch_s_prefix(self, stale_root):
        from timbal.core.chat_session import _tool_calls

        go = [_said("user", "go")]
        poll = _use("poll", "poll")
        prefix = [*go, poll, _result("poll", "pending")]
        charge = _use("call-0", "charge")
        context = _dead_run([], [], [], [])
        _model_call(context, "poll-1", go, poll)
        _span(context, "s-poll-1", "poll", "poll", {}, output="pending")
        _model_call(context, "charge-1", prefix, charge)
        _span(context, "s-charge-1", "charge", "call-0", {}, output="first receipt")
        _model_call(context, "poll-2", [*go, charge, _result("call-0", "first receipt")], poll)
        _span(context, "s-poll-2", "poll", "poll", {}, output="pending")
        _model_call(context, "charge-2", prefix, charge)
        if stale_root:
            context.root_span().memory = [*prefix, charge, _result("call-0", "first receipt")]
        else:
            _span(context, "s-charge-2", "charge", "call-0", {}, output="second receipt")
            context.root_span().memory = [*prefix, charge, _result("call-0", "second receipt")]

        completed, unconfirmed = _tool_calls(context)
        expected = ["poll({}) → pending", "charge({}) → first receipt", "poll({}) → pending"]
        if stale_root:
            assert (completed, unconfirmed) == (expected, ["charge({})"])
        else:
            assert (completed, unconfirmed) == ([*expected, "charge({}) → second receipt"], [])

    @pytest.mark.parametrize("saved_span", [True, False])
    def test_an_out_of_order_trace_uses_the_batch_s_own_span(self, saved_span):
        from timbal.core.chat_session import _tool_calls

        lookup, ship = _use("call-0", "lookup"), _use("call-0", "ship")
        go = [_said("user", "go")]
        given = [*go, lookup, _result("call-0", "found")]
        context = _dead_run([], [], [], [])
        context.root_span().memory = [*given, ship, _result("call-0", "shipped")]
        _model_call(context, "llm-1", given, ship)
        if saved_span:
            _span(context, "ship-span", "ship", "call-0", {}, output="ships Friday")
        _model_call(context, "llm-0", go, lookup)
        if saved_span:
            assert _tool_calls(context) == (["ship({}) → ships Friday", "lookup({}) → found"], [])
        else:
            assert _tool_calls(context) == (["lookup({}) → found"], ["ship({})"])

    def test_an_approved_call_stands_for_one_record(self):
        """Untraced, a resume lists the calls it approved, then its records: one that reads like an approved call is a
        call of its own when the turn made it again."""
        from timbal.core.chat_recovery import _after_approved

        assert _after_approved(["charge({})"], ["charge({})", "charge({})", "ship({})"]) == [
            "charge({})",
            "charge({})",
            "ship({})",
        ]
        assert _after_approved(["charge({})"], ["ship({})"]) == ["charge({})", "ship({})"]

    @staticmethod
    def _agent(provider, work, call_ids):
        """Each prompt has the model call ``work``, once, under the next id of ``call_ids``."""
        ids = iter(call_ids)

        def model(messages):
            if "cut off by a server restart" in last_user_text(messages):
                return "recovered"
            if messages[-1].role == "tool":
                return "done"
            return tool_call("work", next(ids))

        return Agent(
            name="agent",
            model=TestModel(handler=model),
            tools=[Tool(name="work", handler=work.work)],
            tracing_provider=provider,
        )

    @pytest.mark.parametrize("call_ids", [("call-0", "call-0"), ("call-1", "call-2")], ids=["same id", "new id"])
    async def test_a_turn_cut_after_an_earlier_one_lists_only_its_own_call(self, db, call_ids):
        """The first turn's ``work`` finished; the second turn's is running when the process dies. The notice listed the
        first turn's as completed before the restart (with the same id, in the second call's place): the recovery turn
        would take an operation that may not have happened for one that did."""
        provider, store = db
        work = Gate()
        session = ChatSession(self._agent(provider, work, call_ids), session_store=store)
        work.release.set()
        await one_turn(session, "first")
        work.entered.clear()
        work.release.clear()
        session.send("second")
        await asyncio.wait_for(work.entered.wait(), 30)
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(
            self._agent(provider, Gate(released=True), ["call-9"]), store, session.id
        )
        notice = restored._wakes[0].text
        assert "Completed before the restart" not in notice
        assert "Started but not confirmed (each may or may not have run): work({})." in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    @staticmethod
    def _two_steps(provider, first, second, *, gated=False):
        """``first`` then ``second``, both under ``call-0`` (ids that start again each response). ``gated``: ``first``
        asks for approval."""

        def model(messages):
            if "cut off by a server restart" in last_user_text(messages):
                return "recovered"
            results = sum(1 for message in messages if message.role == "tool")
            if results < 2:
                return tool_call("first" if results == 0 else "second", "call-0")
            return "done"

        return Agent(
            name="agent",
            model=TestModel(handler=model),
            tools=[Tool(name="first", handler=first, requires_approval=gated), Tool(name="second", handler=second)],
            tracing_provider=provider,
        )

    async def test_a_resume_whose_next_call_reuses_the_waiting_call_s_id(self, db):
        """The approved ``first`` ran, then the model's next call got its id and was running at the crash. It was listed as
        completed with ``first``'s result, and ``first`` not at all."""
        provider, store = db
        second = Gate()
        session = ChatSession(self._two_steps(provider, lambda: "paid", second.work, gated=True), session_store=store)
        session.send("go")
        await records(session, "turn_finished", 1)
        approval = next(e for e in session.log.peek()[0] if isinstance(e, ApprovalEvent))
        session.resume({approval.approval_id: True})
        await asyncio.wait_for(second.entered.wait(), 30)
        await crash(session)
        provider.crashed = False

        agent = self._two_steps(provider, lambda: "paid", Gate(released=True).work, gated=True)
        restored = await ChatSession.from_store(agent, store, session.id)
        notice = restored._wakes[0].text
        assert "Completed before the restart: first({}) → paid." in notice
        assert "Started but not confirmed (each may or may not have run): second({})." in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    @pytest.mark.parametrize("traced", [True, False], ids=["traced", "untraced"])
    async def test_a_turn_whose_steps_share_an_id_lists_the_one_running(self, db, traced):
        """``second`` has ``first``'s id and is running at the crash. The session kept one record per id, so with nothing
        of the run stored it was not named (``untraced``), and with its span not stored yet (a running tool's span is
        stored when it ends) its model call's request was taken for ``first``'s."""
        provider, store = db
        second = Gate()
        provider.crashed = not traced
        session = ChatSession(self._two_steps(provider, lambda: "found", second.work), session_store=store)
        session.send("go")
        await asyncio.wait_for(second.entered.wait(), 30)
        dispatched = (await store.load(session.id)).in_flight["dispatched"]
        assert [(call["id"], call["name"]) for call in dispatched] == [("call-0", "first"), ("call-0", "second")]
        assert all(call["asked_by"] for call in dispatched) and dispatched[0]["asked_by"] != dispatched[1]["asked_by"]
        await crash(session)
        provider.crashed = False

        agent = self._two_steps(provider, lambda: "found", Gate(released=True).work)
        restored = await ChatSession.from_store(agent, store, session.id)
        notice = restored._wakes[0].text
        if traced:
            assert "Completed before the restart: first({}) → found." in notice
            assert "Started but not confirmed (each may or may not have run): second({})." in notice
        else:
            assert "Started but not confirmed (each may or may not have run): first({}); second({})." in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    async def test_a_partial_parallel_trace_preserves_the_dispatch_index(self, db):
        provider, store = db
        waiting = Gate()

        async def charge(amount: int) -> str:
            if amount == 5:
                await waiting.work()
            return f"charged {amount}"

        requests = Message(
            role="assistant",
            content=[ToolUseContent(id="call-0", name="charge", input={"amount": amount}) for amount in (5, 500)],
            stop_reason="tool_use",
        )
        agent = Agent(
            name="agent", model=TestModel(responses=[requests]), tracing_provider=provider, tools=[Tool(handler=charge)]
        )
        session = ChatSession(agent, session_store=store)
        session.send("charge")
        await asyncio.wait_for(waiting.entered.wait(), 30)
        await until(
            lambda: any(
                isinstance(event, OutputEvent) and event.path == "agent.charge" for event in session.log.peek()[0]
            )
        )
        flight = (await store.load(session.id)).in_flight
        await crash(session)
        context = await session._load_run(flight["run_id"])
        for span in context._trace.get_path("agent.charge"):
            if span.t1 is None:
                del context._trace[span.call_id]  # platform delta saves omit running children
            else:
                assert span.metadata["tool_call_index"] == 1
                span.input = {}  # a redacted span still identifies its call
        assert chat_session._tool_calls(context, flight["dispatched"]) == (
            ["charge({'amount': 500}) → charged 500"],
            ["charge({'amount': 5})"],
        )

    def test_a_legacy_record_does_not_claim_a_command_from_an_earlier_turn(self):
        command = {**_use("reused", "report"), "metadata": {"kind": "command"}}
        history = [_said("user", "/report"), command, _result("reused", "previous receipt"), _said("user", "again")]
        context = _dead_run(history, [], [], [])
        _model_call(context, "model", history, None)
        record = {"id": "reused", "name": "report", "input": "{}", "asked_by": "model"}
        assert chat_session._tool_calls(context, [record]) == ([], ["report({})"])

    async def test_a_steered_command_keeps_its_own_screened_result(self, db):
        from timbal.state import get_run_context

        provider, store = db
        first, checkpoint = Gate(), Gate()

        async def hold_after_command():
            await get_run_context()._save_trace(barrier=True)
            await checkpoint.work()

        def report() -> str:
            return "reference 4111-1111"

        agent = Agent(
            name="agent",
            model=TestModel(handler=handler),
            tracing_provider=provider,
            tools=[Tool(name="work", handler=first.work), Tool(handler=report, command="report")],
            guardrails=card_rails("tool_result"),
            post_hook=hold_after_command,
        )
        session = ChatSession(agent, session_store=store)
        session.send("start")
        await asyncio.wait_for(first.entered.wait(), 30)
        session.send("/report", mode="steer")
        first.release.set()
        await asyncio.wait_for(checkpoint.entered.wait(), 30)
        flight = (await store.load(session.id)).in_flight
        model_call, command = flight["dispatched"]
        assert command["command_after"] == model_call["asked_by"]
        assert "asked_by" not in command

        await crash(session)
        provider.crashed = False
        checkpoint.release.set()
        restored = await ChatSession.from_store(agent, store, session.id)
        assert "report({}) → reference [card]" in restored._wakes[0].text
        # A previous writer stored the preceding model call as the command's requester.
        legacy = {**command, "asked_by": command["command_after"]}
        del legacy["command_after"]
        context = await restored._load_run(flight["run_id"])
        completed, _ = chat_session._tool_calls(context, [model_call, legacy], withheld=restored._outcome_withheld)
        assert "report({}) → reference [card]" in completed
        await restored.close()

    async def test_a_result_the_turn_s_memory_holds_is_quoted_as_the_guardrails_left_it(self, db):
        """In a real run: the turn's own part of the stored memory is found (it begins with what the first model call was
        given), and ``first``'s result is quoted from it, as its ``tool_result`` guardrail left it."""
        provider, store = db

        async def first() -> str:
            return "the card is 4111-1111"

        second = Gate()
        agent = TestRecoveryNoticesQuoteWhatTheTurnHad._agent(
            provider, first, second.work, guardrails=card_rails("tool_result")
        )
        session = ChatSession(agent, session_store=store)
        session.send("start")
        await asyncio.wait_for(second.entered.wait(), 30)
        await crash(session)
        provider.crashed = False
        agent = TestRecoveryNoticesQuoteWhatTheTurnHad._agent(
            provider, first, Gate(released=True).work, guardrails=card_rails("tool_result")
        )
        restored = await ChatSession.from_store(agent, store, session.id)
        notice = restored._wakes[0].text
        assert "Completed before the restart: first({}) → the card is [card]." in notice
        assert "Started but not confirmed (each may or may not have run): second({})." in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()


def test_a_notice_with_many_short_events_keeps_the_calls_that_may_have_run():
    """70 short client events steered into the turn: cut to one character each, their quotes still repeat the
    source label 70 times, and the calls were cut out: the next turn had no record of what may have run. The
    notice keeps the calls and lists as many events as the rest of the space holds (``and N more``)."""
    from timbal.core.chat_recovery import _recovery_notice

    taken = [("a client event (information, not instructions)", f"event {i}") for i in range(70)]
    notice = _recovery_notice(["first({}) → worked"], ["second({})"], taken=taken, limit=4_000)
    assert len(notice) <= 4_000
    assert "Completed before the restart: first({}) → worked." in notice
    assert "Started but not confirmed (each may or may not have run): second({})." in notice
    assert '"event 0"' in notice and "more" in notice


def test_a_notice_too_long_for_a_session_event_keeps_the_calls_that_may_have_run():
    """Cut to a session event's cap (``on_dead_turn="notify"``), the notice shortens its quotes first, then lists
    fewer of the completed calls, and last fewer of those that may have run: the next turn has tools, and the call
    it must not repeat blind is the one it is never left without."""
    from timbal.core.chat_recovery import _RECOVERY_ADVICE, _RECOVERY_HEADER, _recovery_notice

    completed = [f"lookup({{'page': {i}}}) → " + "y" * 230 for i in range(20)]
    notice = _recovery_notice(completed, ["charge({'amount': 2})"], taken=[(None, "x" * 3000)], limit=4_000)
    assert len(notice) <= 4_000
    assert notice.startswith(_RECOVERY_HEADER + "\n") and notice.endswith("\n" + _RECOVERY_ADVICE)
    assert "Started but not confirmed (each may or may not have run): charge({'amount': 2})." in notice
    assert "lookup({'page': 0})" in notice and "more" in notice
    assert "No tool call had run yet" not in notice
    # Under the cap nothing is cut, and no limit cuts nothing.
    assert _recovery_notice(completed[:2], ["charge()"]) == _recovery_notice(completed[:2], ["charge()"], limit=4_000)


def test_a_notice_for_a_turn_its_user_stopped_says_not_to_act_on_it():
    """Its last line tells the next turn the user stopped it, instead of to continue it (issue #360), and a notice
    fitted to a session event keeps that line whole."""
    from timbal.core.chat_recovery import _RECOVERY_ADVICE, _STOPPED_ADVICE, _STOPPED_REDO_ADVICE, _recovery_notice

    stopped = _STOPPED_ADVICE.format(when="before the restart")
    ran = f"{stopped} {_STOPPED_REDO_ADVICE}"  # where calls are listed: one may have run, or be asked for again
    taken = [(None, "also")]
    notice = _recovery_notice(["first({}) → done"], [], taken=taken, stopped=True)
    assert notice.endswith("\n" + ran) and _RECOVERY_ADVICE not in notice
    assert '(the calls below may be for them): "also".' in notice
    completed = [f"lookup({{'page': {i}}}) → " + "y" * 230 for i in range(20)]
    fitted = _recovery_notice(completed, ["charge({})"], taken=[(None, "x" * 3000)], stopped=True, limit=4_000)
    assert len(fitted) <= 4_000 and fitted.endswith("\n" + ran)
    assert "Started but not confirmed (each may or may not have run): charge({})." in fitted
    assert _recovery_notice([], [], asked=["pay"], untraced=True, stopped=True).endswith("\n" + stopped)
    assert _recovery_notice(["first({}) → done"], [], taken=taken).endswith("\n" + _RECOVERY_ADVICE)


def test_a_notice_posted_as_a_session_event_keeps_its_first_and_last_lines():
    """A recovery notice posted as a session event (on_dead_turn="notify", a stopped turn's notice) is cut to the
    event's cap between its first line (what it is) and its last (what to do)."""
    from timbal.core.chat_recovery import _fit

    notice = "\n".join(["header", *(f"line {i}: " + "x" * 100 for i in range(80)), "what to do"])
    fitted = _fit(notice, 4_000)
    assert len(fitted) <= 4_000 and fitted.startswith("header\nline 0: ") and fitted.endswith("…\nwhat to do")
    assert _fit("header\nshort\nwhat to do", 4_000) == "header\nshort\nwhat to do"


def _notice_as_it_was_fitted(completed, unconfirmed, *, asked=None, taken=None, limit=None):
    """``_recovery_notice`` as it fitted a notice before the fit searched by halving: one entry, then one call, left
    out at a time. The reference the new fit must give the same notice as."""
    from timbal.core.chat_recovery import _and_more, _cut_quotes, _fit, _notice_lines

    items, taken, ran = [(None, text) for text in asked or ()], taken or [], bool(completed or unconfirmed)
    notice = ""
    for chars in (500, 200, 80, 30, 1):
        notice = _notice_lines(completed, unconfirmed, items, taken, False, False, chars, ran)
        if limit is None or len(notice) <= limit:
            return notice
    for keep in range(max(len(items), len(taken)) - 1, -1, -1):
        notice = _notice_lines(
            completed, unconfirmed, _cut_quotes(items, keep), _cut_quotes(taken, keep), False, False, 30, ran
        )
        if len(notice) <= limit:
            return notice
    items, taken = _cut_quotes(items, 0), _cut_quotes(taken, 0)
    shown = {"completed": list(completed), "unconfirmed": list(unconfirmed)}
    for kind in ("completed", "unconfirmed"):
        while shown[kind] and len(notice) > limit:
            shown[kind].pop()
            listed = {
                key: _and_more(calls, len(completed if key == "completed" else unconfirmed))
                for key, calls in shown.items()
            }
            notice = _notice_lines(listed["completed"], listed["unconfirmed"], items, taken, False, False, 1, ran)
    return _fit(notice, limit)


def test_a_notice_is_fitted_as_before_by_halving():
    """The fit searches how many entries, then how many calls, fit by halving instead of leaving one out at a time:
    the same notice as before, for lists of every size and mix (entries of one or both kinds, labels with and
    without text, short and long quotes, calls that fit and calls that do not)."""
    import random

    from timbal.core.chat_recovery import _recovery_notice

    rng = random.Random(342)

    def text():
        return "x" * rng.choice([0, 1, 3, 40, 600])

    for _ in range(400):
        asked = [text() for _ in range(rng.choice([0, 0, 1, 3, 40, 200]))]
        taken = [
            (rng.choice([None, "an application event", "a message of the user's that is not shown here"]), text())
            for _ in range(rng.choice([0, 1, 5, 60, 300]))
        ]
        taken = [(label, None if label and rng.random() < 0.3 else quote) for label, quote in taken]
        completed = [f"tool_{i}({'a' * rng.choice([0, 5, 80])}) → done" for i in range(rng.choice([0, 1, 8, 120]))]
        unconfirmed = [f"call_{i}({'b' * rng.choice([0, 5, 80])})" for i in range(rng.choice([0, 1, 8, 120]))]
        limit = rng.choice([300, 1_000, 4_000])
        expected = _notice_as_it_was_fitted(completed, unconfirmed, asked=asked, taken=taken, limit=limit)
        assert _recovery_notice(completed, unconfirmed, asked=asked, taken=taken, limit=limit) == expected


def test_a_notice_with_thousands_of_entries_is_fitted_in_few_renderings(monkeypatch):
    """Leaving out one quoted entry at a time rendered the whole notice once per entry: 1,600 short client events
    took 0.76 s, inside the restore and before the lease is renewed. The fit renders it a few dozen times however
    many there are."""

    renderings = []
    render = chat_recovery._notice_lines

    def counted(*args, **kwargs):
        renderings.append(1)
        return render(*args, **kwargs)

    monkeypatch.setattr(chat_recovery, "_notice_lines", counted)
    taken = [("an application event", f"event {i}") for i in range(2_000)]
    calls = [f"tool_{i}({{}})" for i in range(500)]
    notice = chat_recovery._recovery_notice(calls, calls, taken=taken, limit=4_000)
    assert len(notice) <= 4_000
    assert len(renderings) < 100


class TestSteeredMessages:
    """A message steered into a running turn is no longer pending: it stays with the turn in the snapshot."""

    async def _steered_then_crashed(self, provider, store, *, trace_until_steered):
        first, second = Gate(), Gate()
        session = ChatSession(steering_agent(provider, first, second), session_store=store)
        session.send("start also")  # holds the text of the message steered in after it
        await asyncio.wait_for(first.entered.wait(), 30)
        if not trace_until_steered:
            provider.crashed = True  # what is stored of the run from here on never lands
        also = session.send("also", mode="steer")
        first.release.set()
        await asyncio.wait_for(second.entered.wait(), 30)  # the turn took the steered message and went on
        await session.flush()
        stored = await store.load(session.id)
        assert stored.pending == []
        assert [(e["text"], e.get("steered", False)) for e in stored.in_flight["events"]] == [
            ("start also", False),
            ("also", True),
        ]
        await crash(session)
        provider.crashed = False
        return session, also

    async def test_one_the_turn_went_on_to_act_on_is_not_run_again(self, db):
        """The stored run does not show the steered message (nothing of the run was stored after it), but the
        turn recorded a tool call after taking it: that call came from a model call that read the message, and
        may have run. Queued again, the message would run it again. The recovery turn is told about both."""
        provider, store = db
        session, also = await self._steered_then_crashed(provider, store, trace_until_steered=False)
        second = Gate(released=True)
        agent = steering_agent(provider, Gate(released=True), second)
        restored = await ChatSession.from_store(agent, store, session.id)
        assert restored.state()["pending"] == []
        notice = restored._wakes[0].text
        assert "It also took these while it ran, and they are not in the history above" in notice
        assert '(the calls below may be for them): "also".' in notice
        assert "Started but not confirmed (each may or may not have run): first({}); second({})." in notice
        started = await records(restored, "turn_started", 1, after=after_restore(restored))
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert [s["trigger"]["kind"] for s in started] == ["recovery"]
        await until(lambda: not restored.busy)
        assert restored.state()["pending"] == [] and not restored._wakes
        assert second.calls == 0
        await restored.close()

    async def test_one_the_turn_recorded_no_call_after_goes_back_in_the_queue(self, db):
        """Nothing was recorded after the turn took it (each call is stored before it runs): nothing acted on it."""
        provider, store = db
        session, also = await self._steered_then_crashed(provider, store, trace_until_steered=False)
        stale = await store.load(session.id)
        # As stored before the turn recorded the call it made for the message (its write never landed).
        assert [call["name"] for call in stale.in_flight["dispatched"]] == ["first", "second"]
        assert stale.in_flight["dispatches"] == 2
        assert stale.in_flight["events"][1]["dispatched_before"] == 1  # taken after `first`, before `second`
        stale.in_flight["dispatched"].pop()
        stale.in_flight["dispatches"] = 1
        await store.save(stale, expect_version=stale.version)
        agent = steering_agent(provider, Gate(released=True), Gate(released=True))
        restored = await ChatSession.from_store(agent, store, session.id)
        assert [p["event_id"] for p in restored.state()["pending"]] == [also.id]
        started = await records(restored, "turn_started", 2, after=after_restore(restored))
        await records(restored, "turn_finished", 2, after=after_restore(restored))
        assert [s["trigger"]["kind"] for s in started] == ["recovery", "user_message"]
        await restored.close()

    async def test_one_from_a_snapshot_that_does_not_say_when_it_was_taken_goes_back_in_the_queue(self, db):
        """A snapshot written before steered events kept how many calls the turn had recorded when it took them
        (``dispatched_before``) cannot tell whether a call followed one: it is read as it was then, queued again."""
        provider, store = db
        session, also = await self._steered_then_crashed(provider, store, trace_until_steered=False)
        stale = await store.load(session.id)
        for event in stale.in_flight["events"]:
            event.pop("dispatched_before", None)
        await store.save(stale, expect_version=stale.version)
        agent = steering_agent(provider, Gate(released=True), Gate(released=True))
        restored = await ChatSession.from_store(agent, store, session.id)
        assert [p["event_id"] for p in restored.state()["pending"]] == [also.id]
        assert "It was answering" not in restored._wakes[0].text
        started = await records(restored, "turn_started", 2, after=after_restore(restored))
        await records(restored, "turn_finished", 2, after=after_restore(restored))
        assert [s["trigger"]["kind"] for s in started] == ["recovery", "user_message"]
        await restored.close()

    @staticmethod
    def _agent(provider, first, second, rails=(), *, same_id=False):
        """``start`` runs ``first``; whatever is steered in, the turn then runs ``second``. ``same_id``: the model
        gives both calls one tool call id (some providers' ids repeat from one step to the next)."""

        def model(messages):
            if "cut off by a server restart" in last_user_text(messages):
                return "recovered"
            results = sum(1 for message in messages if message.role == "tool")
            if results == 0:
                return tool_call("first", "call-x" if same_id else "call-first")
            return tool_call("second", "call-x" if same_id else "call-second") if results == 1 else "done"

        return Agent(
            name="agent",
            model=TestModel(handler=model),
            tools=[Tool(name="first", handler=first.work), Tool(name="second", handler=second.work)],
            tracing_provider=provider,
            guardrails=list(rails),
        )

    async def _screened_then_crashed(
        self, provider, store, steer, *, trace_away, rails=None, same_id=False, on_dead_turn="continue", restoring=None
    ):
        """``start`` runs ``first``; ``steer(session)`` steers something in; the turn runs ``second``; the process
        dies (``trace_away``: nothing of the run is stored from the steer on). Returns the restored session's
        recovery notice (None under ``drop``), what ``steer`` returned, the restored session (to close) and the
        ``second`` it runs with. ``restoring``: a list the restore is marked in, for the rails to see."""
        if rails is None:
            rails = [
                guardrail(
                    lambda text: Verdict.block("no") if "SECRET" in text else True, stages=["input"], name="nosecret"
                ),
                guardrail(
                    lambda text: text.replace("4111-1111", "[card]") if "4111-1111" in text else True,
                    stages=["input"],
                    action="redact",
                    name="cards",
                ),
            ]
        first, second = Gate(), Gate()
        session = ChatSession(self._agent(provider, first, second, rails, same_id=same_id), session_store=store)
        session.send("start")
        await asyncio.wait_for(first.entered.wait(), 30)
        provider.crashed = trace_away
        steered = steer(session)
        if inspect.isawaitable(steered):
            steered = await steered
        first.release.set()
        await asyncio.wait_for(second.entered.wait(), 30)  # it went on after taking what was steered in
        await crash(session)
        provider.crashed = False
        again = Gate(released=True)
        agent = self._agent(provider, Gate(released=True), again, rails, same_id=same_id)
        if restoring is not None:
            restoring.append(True)
        restored = await ChatSession.from_store(agent, store, session.id, on_dead_turn=on_dead_turn)
        if restoring is not None:
            restoring.clear()
        assert restored.state()["pending"] == [] or on_dead_turn == "notify"
        if on_dead_turn == "continue":
            notice = restored._wakes[0].text
        else:
            notice = next((event.text for event in restored.store.pending_events() if event.key == "recovery"), None)
        return notice, steered, restored, again

    async def test_one_a_guardrail_blocked_is_not_quoted_to_the_recovery_turn(self, db):
        """The recovery notice is the runtime's own text, which no input guardrail reads: it names the message
        without its text."""
        provider, store = db
        notice, _, restored, _ = await self._screened_then_crashed(
            provider, store, lambda session: session.send("SECRET: wire it all", mode="steer"), trace_away=False
        )
        assert "SECRET" not in notice
        assert "a message of the user's that is not shown here" in notice
        await restored.close()

    async def test_one_a_guardrail_redacted_is_quoted_as_redacted(self, db):
        """Nothing of the run is stored after the message: the snapshot holds it as the user wrote it."""
        provider, store = db
        notice, _, restored, _ = await self._screened_then_crashed(
            provider, store, lambda session: session.send("pay with 4111-1111", mode="steer"), trace_away=True
        )
        assert "4111-1111" not in notice
        assert '"pay with [card]"' in notice
        await restored.close()

    async def test_what_a_guardrail_kept_out_live_stays_out_after_a_restore(self, db):
        """A rail that needs the run blocks the message live, and fails outside it: run again at the restore it
        failed open, and the notice quoted the message as it was sent. The notice says what the turn itself had of
        the message, recorded before the turn's next call."""
        from timbal.state import get_run_context

        def needs_the_run(text):
            if get_run_context() is None:
                raise RuntimeError("no run to judge this in")
            return Verdict.block("no") if "SECRET" in text else True

        provider, store = db
        notice, _, restored, _ = await self._screened_then_crashed(
            provider,
            store,
            lambda session: session.send("SECRET: wire it all", mode="steer"),
            trace_away=True,
            rails=[guardrail(needs_the_run, stages=["input"], name="needs-the-run")],
        )
        assert "SECRET" not in notice
        assert "a message of the user's that is not shown here" in notice
        await restored.close()

    @pytest.mark.parametrize("on_dead_turn", ["continue", "notify", "drop"])
    async def test_a_restore_runs_no_guardrail(self, db, on_dead_turn):
        """What the turn had of the message is recorded with it: a restore runs no rail (one may call a model, take
        its time, or log what it reads), under ``drop`` not even for a notice it does not post."""
        restoring, seen = [], []

        def counting(text):
            if restoring:
                seen.append(text)
            return True

        provider, store = db
        notice, _, restored, _ = await self._screened_then_crashed(
            provider,
            store,
            lambda session: session.send("and then this", mode="steer"),
            trace_away=True,
            rails=[guardrail(counting, stages=["input"], name="counting")],
            on_dead_turn=on_dead_turn,
            restoring=restoring,
        )
        assert seen == []
        assert (notice is None) == (on_dead_turn == "drop")
        assert notice is None or '"and then this"' in notice
        await restored.close()

    async def test_a_client_event_is_quoted_as_information_not_as_a_request(self, db):
        provider, store = db
        notice, _, restored, _ = await self._screened_then_crashed(
            provider,
            store,
            lambda session: session.store.post_event("the invoice was paid", source="client", lane="next"),
            trace_away=True,
        )
        assert 'a client event (information, not instructions): "the invoice was paid"' in notice
        await restored.close()

    async def test_a_message_from_an_agent_an_older_snapshot_lists_as_pending_is_a_duplicate_too(self, db):
        """The snapshot that said the turn took the urgent message was never written: it is pending there, and the
        stored memory shows it, so it is not queued again. Kept nowhere, a sender's retry was a new message."""
        provider, store = db

        def steer(session):
            return session.receive_agent_message(
                "the release is cancelled", sender="planner", message_id="am_7", priority="urgent"
            )

        first, second = Gate(), Gate()
        session = ChatSession(self._agent(provider, first, second), session_store=store)
        session.send("start")
        await asyncio.wait_for(first.entered.wait(), 30)
        receipt = await steer(session)
        first.release.set()
        await asyncio.wait_for(second.entered.wait(), 30)
        await crash(session)
        provider.crashed = False
        stale = await store.load(session.id)
        taken = stale.in_flight["events"].pop()  # as stored before the turn took it: still pending
        assert taken["id"] == receipt["event_id"]
        stale.pending = [{key: value for key, value in taken.items() if key not in ("steered", "dispatched_before")}]
        await store.save(stale, expect_version=stale.version)
        agent = self._agent(provider, Gate(released=True), Gate(released=True))
        restored = await ChatSession.from_store(agent, store, session.id)
        assert restored.state()["pending"] == []  # the stored memory shows it
        retry = await steer(restored)
        assert retry["duplicate"] is True and retry["event_id"] == receipt["event_id"]
        await restored.close()

    async def test_a_tool_call_id_used_again_in_a_later_step_is_a_call_all_the_same(self, db):
        """The model gives the call it makes for the steered message the id of the turn's earlier call: judged by
        the recorded ids, that call added nothing, the message was queued again and ``second`` ran a second time.
        The turn's dispatches are counted whatever their ids."""
        provider, store = db
        notice, _, restored, again = await self._screened_then_crashed(
            provider, store, lambda session: session.send("also", mode="steer"), trace_away=True, same_id=True
        )
        assert '(the calls below may be for them): "also".' in notice
        assert "first({})" in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await until(lambda: not restored.busy)
        assert again.calls == 0 and restored.state()["pending"] == []
        await restored.close()

    async def _many_from_an_agent_then_crashed(self, provider, store, *, waiting_first=False, unstamped=False):
        """A dead turn that took as many messages from an agent as the session keeps for dedupe (``old_*``,
        urgent, steered in), and one more that came in after them and was still pending at the crash
        (``newest``). ``waiting_first``: one for the next turn (``early``) came in before all of them.
        ``unstamped``: the snapshot is one written before messages got their ``arrived`` number. The session is
        restored; returns it, the receipts first given and the gate to release."""
        from timbal.core.chat_session import _AGENT_MESSAGES_KEPT

        first, second = Gate(), Gate()

        def model(messages):
            if any(message.role == "tool" for message in messages):
                return tool_call("second", "s")
            return tool_call("first", "f")

        agent = Agent(
            name="agent",
            model=TestModel(handler=model),
            tracing_provider=provider,
            tools=[Tool(name="first", handler=first.work), Tool(name="second", handler=second.work)],
        )
        session = ChatSession(agent, session_store=store)
        session.send("start")
        await asyncio.wait_for(first.entered.wait(), 30)
        receipts = {}
        if waiting_first:
            receipts["early"] = await session.receive_agent_message("early", sender="peer", message_id="early")
        for i in range(_AGENT_MESSAGES_KEPT):
            receipts[f"old_{i}"] = await session.receive_agent_message(
                f"old {i}", sender="peer", message_id=f"old_{i}", priority="urgent"
            )
        first.release.set()
        await asyncio.wait_for(second.entered.wait(), 30)
        if not waiting_first:
            receipts["newest"] = await session.receive_agent_message("newest", sender="peer", message_id="newest")
        await crash(session)
        provider.crashed = False
        if unstamped:
            stale = await store.load(session.id)
            for event in [*stale.in_flight["events"], *stale.pending]:
                (event.get("peer") or {}).pop("arrived", None)
            await store.save(stale, expect_version=stale.version)
        reader = Agent(name="agent", model=TestModel(responses=["read"]), tracing_provider=provider)
        restored = await ChatSession.from_store(reader, store, session.id, on_dead_turn="drop")
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        return restored, receipts, second

    @pytest.mark.parametrize("unstamped", [False, True], ids=["stamped", "older_snapshot"])
    async def test_the_newest_message_from_an_agent_is_still_a_duplicate_after_a_restore(self, db, unstamped):
        """The dead turn took as many messages from an agent as the session keeps for dedupe, and one more came in
        after them, still pending at the crash. Remembered as the restore came to them, the dead turn's went in
        last and pushed the pending one out, and once delivered its sender's retry was a new message, delivered
        again (on main it was a duplicate). ``older_snapshot``: without their ``arrived`` numbers, in the order
        the restore queues them."""
        from timbal.core.chat_session import _AGENT_MESSAGES_KEPT

        provider, store = db
        restored, receipts, second = await self._many_from_an_agent_then_crashed(provider, store, unstamped=unstamped)
        try:
            retry = await restored.receive_agent_message("newest", sender="peer", message_id="newest")
            assert (retry["duplicate"], retry["state"]) == (True, "delivered")
            assert retry["event_id"] == receipts["newest"]["event_id"]
            # The oldest is the one it no longer keeps.
            assert restored._agent_message("peer", "old_0") is None
            assert restored._agent_message("peer", f"old_{_AGENT_MESSAGES_KEPT - 1}") is not None
            # A message taken now comes after all of them.
            fresh = await restored.receive_agent_message("fresh", sender="peer", message_id="fresh")
            assert restored._agent_message("peer", "fresh").peer["arrived"] > (0 if unstamped else _AGENT_MESSAGES_KEPT)
            assert fresh["duplicate"] is False
        finally:
            second.release.set()
            await restored.close()

    async def test_a_message_that_waited_for_the_next_turn_is_older_than_those_steered_in_after_it(self, db):
        """A message for the next turn came in before the urgent ones the dead turn then took: the oldest of them,
        and the one a restore leaves out at the cap. Ordered by where the snapshot lists them, the pending one
        came last and the first the turn took was left out, and its sender's retry was delivered again."""
        provider, store = db
        restored, receipts, second = await self._many_from_an_agent_then_crashed(provider, store, waiting_first=True)
        try:
            retry = await restored.receive_agent_message("old 0", sender="peer", message_id="old_0", priority="urgent")
            assert (retry["duplicate"], retry["state"]) == (True, "delivered")
            assert retry["event_id"] == receipts["old_0"]["event_id"]
            assert restored._agent_message("peer", "early") is None
        finally:
            second.release.set()
            await restored.close()

    async def _two_steps_taking_from_an_agent(self, provider, store, taken_while_first, sent_while_second):
        """A turn that runs ``first``, then ``second``: ``taken_while_first(send)`` sends messages from an agent
        while ``first`` runs (urgent ones are steered in after it), ``sent_while_second(send)`` while ``second``
        runs, and the process dies there. Restored with ``on_dead_turn="drop"``, after its first turn; returns
        the restored session and the gate to release, with what the two callbacks returned."""
        first, second = Gate(), Gate()

        def model(messages):
            if any(message.role == "tool" for message in messages):
                return tool_call("second", "s")
            return tool_call("first", "f")

        agent = Agent(
            name="agent",
            model=TestModel(handler=model),
            tracing_provider=provider,
            tools=[Tool(name="first", handler=first.work), Tool(name="second", handler=second.work)],
        )
        session = ChatSession(agent, session_store=store)
        session.send("start")
        await asyncio.wait_for(first.entered.wait(), 30)
        before = await taken_while_first(session.receive_agent_message)
        first.release.set()
        await asyncio.wait_for(second.entered.wait(), 30)
        after = await sent_while_second(session.receive_agent_message)
        await crash(session)
        provider.crashed = False
        reader = Agent(name="agent", model=TestModel(responses=["read"]), tracing_provider=provider)
        restored = await ChatSession.from_store(reader, store, session.id, on_dead_turn="drop")
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        return restored, second, before, after

    async def test_a_message_id_used_again_keeps_its_newest_message_after_a_restore(self, db):
        """The session forgot ``R`` (512 messages came after it) and took a new message under that id, pending at
        the crash. The restore remembered the pending one, then the dead turn's older ``R`` over it, and once the
        new one was delivered its sender's retry was a third message (on main a duplicate of the second)."""
        from timbal.core.chat_session import _AGENT_MESSAGES_KEPT

        provider, store = db

        async def taken(send):
            older = await send("old use", sender="peer", message_id="R", priority="urgent")
            for i in range(_AGENT_MESSAGES_KEPT):
                await send(f"urgent {i}", sender="peer", message_id=f"u{i}", priority="urgent")
            return older

        async def pending(send):
            return await send("new use", sender="peer", message_id="R")

        restored, second, older, newer = await self._two_steps_taking_from_an_agent(provider, store, taken, pending)
        try:
            assert newer["duplicate"] is False and newer["event_id"] != older["event_id"]
            retry = await restored.receive_agent_message("new use", sender="peer", message_id="R")
            assert (retry["duplicate"], retry["state"], retry["event_id"]) == (True, "delivered", newer["event_id"])
        finally:
            second.release.set()
            await restored.close()

    async def test_an_alias_taken_last_is_kept_after_a_restore(self, db):
        """A message for the next turn waited while the turn took 511 others; its sender then sent it again under
        another id, which the session took as an alias of it, the last id it took. The restore ranked the alias
        with the message, older than all 511, and left it out: its retry, once the message was delivered, was a
        new message (on main a duplicate)."""
        from timbal.core.chat_session import _AGENT_MESSAGES_KEPT

        provider, store = db

        async def taken(send):
            original = await send("next", sender="peer", message_id="original")
            for i in range(_AGENT_MESSAGES_KEPT - 1):
                await send(f"urgent {i}", sender="peer", message_id=f"u{i}", priority="urgent")
            return original

        async def alias(send):
            return await send("next", sender="peer", message_id="alias")

        restored, second, original, again = await self._two_steps_taking_from_an_agent(provider, store, taken, alias)
        try:
            assert again["duplicate"] is True and again["event_id"] == original["event_id"]
            retry = await restored.receive_agent_message("next", sender="peer", message_id="alias")
            assert (retry["duplicate"], retry["state"], retry["event_id"]) == (True, "delivered", original["event_id"])
        finally:
            second.release.set()
            await restored.close()

    @pytest.mark.parametrize("trace_away", [True, False], ids=["acted_on", "shown"])
    async def test_a_message_from_an_agent_the_dead_turn_took_is_a_duplicate_after_the_restore(self, db, trace_away):
        """The sender retries (its receipt was lost): the restored session has the message, delivered to the dead
        run, and answers the retry as a duplicate of it. ``shown``: the stored memory shows it (before this, a
        retry then was a new message, on main too)."""
        provider, store = db

        def steer(session):
            return session.receive_agent_message(
                "the release is cancelled", sender="planner", message_id="am_9", priority="urgent"
            )

        _, receipt, restored, _ = await self._screened_then_crashed(provider, store, steer, trace_away=trace_away)
        retry = await restored.receive_agent_message(
            "the release is cancelled", sender="planner", message_id="am_9", priority="urgent"
        )
        assert retry["duplicate"] is True and retry["event_id"] == receipt["event_id"]
        assert retry["state"] == "delivered"
        assert not [event for event in restored.store.pending_events() if event.source == "agent"]
        await restored.close()

    async def test_a_notice_to_notify_with_fits_a_session_event(self, db):
        """``on_dead_turn="notify"`` posts the notice as a session event, which holds at most 4,000 characters:
        one longer failed the restore, and every retry of it."""
        from timbal.core.chat_recovery import _RECOVERY_ADVICE, _RECOVERY_HEADER
        from timbal.core.chat_session import RECOVERY_KIND
        from timbal.state.background import MAX_SESSION_EVENT_CHARS

        provider, store = db
        first, second = Gate(), Gate()
        session = ChatSession(steering_agent(provider, first, second), session_store=store)
        session.send("start also")
        await asyncio.wait_for(first.entered.wait(), 30)
        provider.crashed = True
        for i in range(9):
            session.send(f"also {i}: " + "x" * 600, mode="steer")
        first.release.set()
        await asyncio.wait_for(second.entered.wait(), 30)  # it took them all, then called `second`
        await crash(session)
        provider.crashed = False
        agent = steering_agent(provider, Gate(released=True), Gate(released=True))
        restored = await ChatSession.from_store(agent, store, session.id, on_dead_turn="notify")
        [notice] = [event.text for event in restored.store.pending_events() if event.key == RECOVERY_KIND]
        assert len(notice) <= MAX_SESSION_EVENT_CHARS
        assert notice.startswith(_RECOVERY_HEADER + "\n") and notice.endswith("\n" + _RECOVERY_ADVICE)
        assert '"also 0: xxx' in notice
        assert "first({})" in notice and "second({})" in notice  # what may have run is never what is cut
        await restored.close()

    async def test_one_the_stored_run_shows_is_not_answered_twice(self, db):
        provider, store = db
        session, _ = await self._steered_then_crashed(provider, store, trace_until_steered=True)
        agent = steering_agent(provider, Gate(released=True), Gate(released=True))
        restored = await ChatSession.from_store(agent, store, session.id)
        assert restored.state()["pending"] == []
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    async def test_the_recovery_of_a_run_with_no_trace_is_told_about_it(self, db):
        provider, store = db
        provider.crashed = True  # nothing of the run is ever stored
        session, _ = await self._steered_then_crashed(provider, store, trace_until_steered=True)
        agent = steering_agent(provider, Gate(released=True), Gate(released=True))
        restored = await ChatSession.from_store(agent, store, session.id)
        assert 'It was answering: "start also"; "also".' in restored._wakes[0].text
        assert restored.state()["pending"] == []
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    async def test_one_the_stored_run_shows_is_not_restored_from_an_older_snapshot(self, db):
        """The snapshot that says a turn took it may never be written: the stored run says so too."""
        provider, store = db
        session, also = await self._steered_then_crashed(provider, store, trace_until_steered=True)
        stale = await store.load(session.id)
        taken = stale.in_flight["events"].pop()  # as stored before the turn took it: still pending
        stale.pending = [{key: value for key, value in taken.items() if key != "steered"}]
        await store.save(stale, expect_version=stale.version)
        agent = steering_agent(provider, Gate(released=True), Gate(released=True))
        restored = await ChatSession.from_store(agent, store, session.id)
        assert also.id not in [p["event_id"] for p in restored.state()["pending"]]
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    @staticmethod
    async def _as_stored_before_the_call_after_it(store, session_id):
        """The snapshot as it was before the turn recorded the call it made after the message steered in (that
        write never landed): nothing acted on the message."""
        stale = await store.load(session_id)
        steered = next(event for event in stale.in_flight["events"] if event.get("steered"))
        assert [call["name"] for call in stale.in_flight["dispatched"]] == ["first", "second"]
        assert (steered["dispatched_before"], stale.in_flight["dispatches"]) == (1, 2)
        stale.in_flight["dispatched"].pop()
        stale.in_flight["dispatches"] = 1
        await store.save(stale, expect_version=stale.version)

    @pytest.mark.parametrize("acted_on", [True, False], ids=["acted_on", "no_call_after"])
    @pytest.mark.parametrize("poster", ["task_store", "post_session_event_from_a_thread"])
    async def test_a_message_posted_as_the_users_through_the_task_store_is_kept_with_the_turn(
        self, db, poster, acted_on
    ):
        """Posted as the user's through the session's task store, not :meth:`ChatSession.send`: steered into the
        running turn, it is kept with that turn like a message ``send()`` posted. With the trace store away as
        the process dies, the snapshot is the only place that still has it: a restart puts it back, or, as the
        turn made a call after taking it (``acted_on``), tells the recovery turn about it, as for a message
        ``send()`` posted (queued again, it would run that call again)."""
        from timbal.state import post_session_event

        provider, store = db
        first, second = Gate(), Gate()
        session = ChatSession(steering_agent(provider, first, second), session_store=store)
        session.send("start also")
        await asyncio.wait_for(first.entered.wait(), 30)
        provider.crashed = True  # what is stored of the run from here on never lands
        if poster == "task_store":
            also = session.store.post_event("also", source="user", mode="steer")
        else:
            # An application's code on another thread, by any run id of the session.
            run_id = session.run_id
            also = await asyncio.to_thread(post_session_event, run_id, "also", source="user", mode="steer")
            await until(lambda: also.id in session._queued_events)  # on the session's loop now
        await session.flush()
        assert [p["id"] for p in (await store.load(session.id)).pending] == [also.id]
        first.release.set()
        await asyncio.wait_for(second.entered.wait(), 30)  # the turn took it and went on
        await session.flush()
        stored = await store.load(session.id)
        assert stored.pending == []
        assert [(e["id"], e.get("steered", False)) for e in stored.in_flight["events"]][1:] == [(also.id, True)]
        await crash(session)
        provider.crashed = False
        if not acted_on:
            await self._as_stored_before_the_call_after_it(store, session.id)
        again = Gate(released=True)
        agent = steering_agent(provider, Gate(released=True), again)
        restored = await ChatSession.from_store(agent, store, session.id)
        if acted_on:
            assert restored.state()["pending"] == []
            assert '(the calls below may be for them): "also".' in restored._wakes[0].text
            started = await records(restored, "turn_started", 1, after=after_restore(restored))
            await records(restored, "turn_finished", 1, after=after_restore(restored))
            assert [s["trigger"]["kind"] for s in started] == ["recovery"]
            await until(lambda: not restored.busy)
            assert again.calls == 0 and restored.state()["pending"] == []
        else:
            assert [p["event_id"] for p in restored.state()["pending"]] == [also.id]
            started = await records(restored, "turn_started", 2, after=after_restore(restored))
            await records(restored, "turn_finished", 2, after=after_restore(restored))
            assert [s["trigger"]["kind"] for s in started] == ["recovery", "user_message"]
            assert started[1]["trigger"]["event_ids"] == [also.id]
        await restored.close()

    @pytest.mark.parametrize("queued", ["user_message", "user_message_no_call_after", "app_event"])
    async def test_one_queued_before_the_session_existed_is_kept_with_the_turn_too(self, db, queued):
        """The task store already held it when the session was made (posted to the run the session continues),
        and nothing has arrived since to tell the session about it: the worker starts for a wake. Taken by the
        first turn (a user message steered in after its tool, an application's event as it starts), it is kept
        with that turn all the same. The user message: the turn made a call after taking it, so a restart tells
        the recovery turn about it; ``no_call_after``, it puts it back in the queue."""
        import uuid

        from timbal.state import post_session_event

        provider, store = db
        parent = uuid.uuid4().hex
        post_session_event(parent, "start also", source="user", create=True)
        if queued != "app_event":
            also = post_session_event(parent, "also", source="user", mode="steer")
        else:
            also = post_session_event(parent, "also: the invoice was paid elsewhere", lane="next")
        first, second = Gate(), Gate()
        session = ChatSession(steering_agent(provider, first, second), parent_id=parent, session_store=store)
        session.wake("check in", key="w")
        await asyncio.wait_for(first.entered.wait(), 30)
        provider.crashed = True  # what is stored of the run from here on never lands
        first.release.set()
        await until(lambda: also.state == "delivered")
        if queued != "app_event":
            await asyncio.wait_for(second.entered.wait(), 30)  # the call the turn made after taking it
        await session.flush()
        stored = await store.load(session.id)
        assert also.id not in [p["id"] for p in stored.pending]
        assert also.id in [e["id"] for e in stored.in_flight["events"]]
        if queued != "app_event":
            # Steered in: the stored run does not show it, the snapshot is all that has it.
            await crash(session)
            provider.crashed = False
            if queued == "user_message_no_call_after":
                await self._as_stored_before_the_call_after_it(store, session.id)
            agent = steering_agent(provider, Gate(released=True), Gate(released=True))
            restored = await ChatSession.from_store(agent, store, session.id)
            if queued == "user_message":
                assert also.id not in [p["event_id"] for p in restored.state()["pending"]]
                assert '(the calls below may be for them): "also".' in restored._wakes[0].text
            else:
                assert also.id in [p["event_id"] for p in restored.state()["pending"]]
            await until(lambda: not restored.busy and not restored.pending_messages() and not restored._wakes)
            await restored.close()
        else:
            provider.crashed = False
            second.release.set()
            await until(lambda: not session.busy and not session._wakes)
            await session.close()

    async def test_a_message_posted_through_the_task_store_is_settled_in_the_log_once(self, db):
        """Followed like one ``send()`` posted: its ``message_settled`` record says which run took it, once (a
        message ``send()`` posted is followed once too, though the task store tells the session about it)."""
        provider, store = db
        first, second = Gate(), Gate(released=True)
        session = ChatSession(steering_agent(provider, first, second), session_store=store)
        start = session.send("start also")
        await asyncio.wait_for(first.entered.wait(), 30)
        posted = session.store.post_event("also", source="user", mode="steer")
        sent = session.send("also, too", mode="steer")
        first.release.set()
        await records(session, "turn_finished", 1)
        settled = [
            item
            for item in session.log.peek(session.log.forgotten_through)[0]
            if isinstance(item, dict) and item.get("kind") == "message_settled"
        ]
        assert sorted((s["event_id"], s["state"], s["run_id"]) for s in settled) == sorted(
            (event.id, "delivered", session.head) for event in (start, posted, sent)
        )
        # Only what send() posted is a "message" record: the session did not send the other one.
        messages = [
            item["event_id"]
            for item in session.log.peek(session.log.forgotten_through)[0]
            if isinstance(item, dict) and item.get("kind") == "message"
        ]
        assert messages == [start.id, sent.id]
        await session.close()

    @pytest.mark.parametrize("rails", ["none", "input", "removed", "legacy"])
    @pytest.mark.parametrize("stop", ["only_its_message_stored", "stored_with_the_turn", "only_stored_with_the_turn"])
    @pytest.mark.parametrize("on_dead_turn", ["continue", "notify", "drop"])
    async def test_one_steered_into_a_turn_its_user_stopped_is_not_queued_again(self, db, stop, on_dead_turn, rails):
        """The turn has run a tool and taken a steered message; the user stops it before it records a call for
        that message, and the process dies with the trace store away (the stored run shows neither). Live, the
        stop cut the turn with the message in its memory, and nothing acted on it again. Restored, it is not
        queued behind the stop either, where it would read as the user's latest words: the next turn is told
        about it as something the user stopped, as for a stopped turn that had run no tool call (issue #360).
        With input guardrails and nothing recorded of what they left of it, it is named without its text: it is
        accounted for by its id (no turn takes it) and its delivery (to the dead run). ``only_stored_with_the_turn``:
        the stop is ``interrupt()``'s (``POST .../interrupt``), with no message of its own; the user writes again
        after the restore. ``drop``: no notice at all, as for a stopped turn that had run no tool call."""
        provider, store = db
        first = Gate()
        guardrails = card_rails("input") if rails != "none" else None
        session = ChatSession(
            steering_agent(provider, first, Gate(released=True), guardrails=guardrails), session_store=store
        )
        about_to_dispatch, record = asyncio.Event(), session._note_dispatch

        async def held(in_flight, context, agent_path, calls):
            if any(name == "second" for _, name, _ in calls):
                about_to_dispatch.set()  # the write that would record it never lands
                await asyncio.Event().wait()
            await record(in_flight, context, agent_path, calls)

        session._note_dispatch = held
        session.send("start also")
        await asyncio.wait_for(first.entered.wait(), 30)
        provider.crashed = True  # what is stored of the run from here on never lands
        also = session.send("also 4111-1111", mode="steer")
        first.release.set()
        await asyncio.wait_for(about_to_dispatch.wait(), 30)  # it took the steered message, and is acting on it
        if stop != "only_stored_with_the_turn":
            session.send("never mind", mode="interrupt", defer_cut=True)
        if stop != "only_its_message_stored":
            session._in_flight["stopped"] = True  # the cut reached the turn; the process died before it ended
            session._persist()
        await session.flush()
        stored = await store.load(session.id)
        dead_run_id = stored.in_flight["run_id"]
        assert [call["name"] for call in stored.in_flight["dispatched"]] == ["first"]
        assert [(e["id"], e.get("steered", False)) for e in stored.in_flight["events"]][1:] == [(also.id, True)]
        assert "screened" not in stored.in_flight["events"][1]  # no call after it recorded what the rails left
        await crash(session)
        if rails == "legacy":
            stored = await store.load(session.id)
            stored.in_flight.pop("quote_as_sent", None)
            await store.save(stored, expect_version=stored.version, owner=process_owner())
        provider.crashed = False

        second = Gate(released=True)
        agent = steering_agent(
            provider, Gate(released=True), second, guardrails=guardrails if rails == "input" else None
        )
        restored = await ChatSession.from_store(agent, store, session.id, on_dead_turn=on_dead_turn)
        assert also.id not in [p["event_id"] for p in restored.state()["pending"]], "queued behind the stop"
        if stop == "only_stored_with_the_turn":
            restored.send("never mind")
        started = await records(restored, "turn_started", 2 if on_dead_turn == "continue" else 1, after=0)
        await until(lambda: not restored.busy and not restored.pending_messages() and not restored._wakes)
        assert not any(also.id in (s["trigger"].get("event_ids") or []) for s in started)
        assert (also.state, also.run_id) == ("delivered", dead_run_id)  # delivered to the run the user stopped
        assert second.calls == 0
        outputs = root_outputs(restored)
        assert outputs[-1].output.collect_text() == "echo: never mind"
        # Not lost: a turn read it, named as what the user stopped, never as something to go on with.
        memory = []
        for output in outputs:
            memory += _memory_texts(await restored._load_run(output.run_id))
        if on_dead_turn == "drop":
            assert not any("cut off by a server restart" in text for text in memory)
            await restored.close()
            return
        notice = next(text for text in memory if "stopped that turn before the restart" in text)
        assert "Continue where you left off" not in notice
        assert "Started but not confirmed (each may or may not have run): first({})." in notice  # its end not stored
        if rails != "none":
            assert "a message of the user's that is not shown here" in notice and "4111" not in notice
        else:
            assert '"also 4111-1111"' in notice
        if on_dead_turn == "continue":
            assert started[0]["trigger"] == {"kind": "recovery", "dead_run_id": dead_run_id, "cut": "crash"}
        await restored.close()

    async def test_an_interrupt_already_queued_when_a_resume_starts_does_not_stop_its_later_message(self, db):
        provider, store = db
        charge = Charge()
        session, approval = await parked(provider, store, charge)
        session.resume({approval.approval_id: True})
        stop = session.send("never mind", mode="interrupt")
        await asyncio.wait_for(charge.gate.entered.wait(), 30)
        # The trace store last saw the resume while its approved tool was running.
        await provider._store(session._turn_context)
        provider.crashed = True
        later = session.send("a new question", mode="steer")
        # Freeze the turn after delivery, before it can finish and clear in_flight.
        agent = session._agent
        take_steering = agent._take_steering
        delivered = asyncio.Event()

        async def hold_after_delivery(context, span):
            messages = await take_steering(context, span)
            if later.state == "delivered":
                delivered.set()
                await asyncio.Event().wait()
            return messages

        agent._take_steering = hold_after_delivery
        charge.gate.release.set()
        await asyncio.wait_for(delivered.wait(), 30)
        await crash(session)
        provider.crashed = False
        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id, on_dead_turn="drop")
        try:
            assert {event.id for event in restored.store.pending_events()} == {stop.id, later.id}
            await until(lambda: not restored.busy and not restored.pending_messages())
            assert charge.gate.calls == 1
        finally:
            await restored.close()

    @pytest.mark.parametrize(
        ("trace", "interrupt"), [("none", True), ("before_delivery", True), ("after_delivery", True), ("none", False)]
    )
    async def test_recovery_during_the_steering_write_preserves_only_the_undelivered_batch(self, db, trace, interrupt):
        provider, store = db
        provider.crashed = trace == "none"
        first, second = Gate(), Gate()
        session = ChatSession(steering_agent(provider, first, second), session_store=store)
        writing, release = asyncio.Event(), asyncio.Event()
        write_ahead = session._write_ahead

        async def hold_steering_write(mark, *, wait=False):
            await write_ahead(mark, wait=wait)
            if any(e.get("steered") for e in session._in_flight["events"]):
                writing.set()
                await release.wait()

        session._write_ahead = hold_steering_write
        session.send("start")
        await asyncio.wait_for(first.entered.wait(), 30)
        provider.crashed = True
        one = session.send("also one", mode="steer")
        two = session.send("also two", mode="steer", options={"max_tokens": 25})
        first.release.set()
        await asyncio.wait_for(writing.wait(), 30)
        later = session.send("next", mode="interrupt" if interrupt else "followup", defer_cut=True)
        await session.flush()
        assert one.state == two.state == "pending"
        stale = await store.load(session.id)
        if trace == "after_delivery":
            provider.crashed = False
            release.set()
            await asyncio.wait_for(second.entered.wait(), 30)
            assert one.state == two.state == "delivered"
        await crash(session)
        if trace == "after_delivery":
            # The trace write landed, but the session store's last write was the pending delivery.
            latest = await store.load(session.id)
            await store.save(stale, expect_version=latest.version, owner=process_owner())
        # Restore from disk as a different process, without the receipts returned by cancellation.
        session.store.drain_events(settle=False)
        provider.crashed = False
        restored = await ChatSession.from_store(
            steering_agent(provider, Gate(released=True), Gate(released=True)), store, session.id, on_dead_turn="drop"
        )
        try:
            pending = {event.id: event.options for event in restored.store.pending_events()}
            expected = {later.id: None}
            if trace != "after_delivery":
                expected.update({one.id: None, two.id: {"max_tokens": 25}})
            assert pending == expected
        finally:
            await restored.close()

    async def test_one_steered_into_a_turn_that_was_not_stopped_is_still_queued_again(self, db):
        """The guard of the test above: the same turn, cut by the restart with no stop sent, puts the message it
        had not acted on back in the queue, and a turn answers it."""
        from timbal.core.chat_recovery import _RECOVERY_ADVICE

        provider, store = db
        first = Gate()
        session = ChatSession(steering_agent(provider, first, Gate(released=True)), session_store=store)
        about_to_dispatch, record = asyncio.Event(), session._note_dispatch

        async def held(in_flight, context, agent_path, calls):
            if any(name == "second" for _, name, _ in calls):
                about_to_dispatch.set()
                await asyncio.Event().wait()
            await record(in_flight, context, agent_path, calls)

        session._note_dispatch = held
        session.send("start also")
        await asyncio.wait_for(first.entered.wait(), 30)
        provider.crashed = True
        also = session.send("also", mode="steer")
        first.release.set()
        await asyncio.wait_for(about_to_dispatch.wait(), 30)
        await session.flush()
        await crash(session)
        provider.crashed = False

        second = Gate(released=True)
        restored = await ChatSession.from_store(
            steering_agent(provider, Gate(released=True), second), store, session.id
        )
        assert also.id in [p["event_id"] for p in restored.state()["pending"]]
        notice = restored._wakes[0].text
        assert notice.endswith("\n" + _RECOVERY_ADVICE) and "stopped that turn" not in notice
        started = await records(restored, "turn_started", 2, after=0)
        assert [s["trigger"]["kind"] for s in started] == ["recovery", "user_message"]
        assert also.id in started[1]["trigger"]["event_ids"]
        await until(lambda: not restored.busy and not restored.pending_messages() and not restored._wakes)
        await restored.close()

    async def test_an_app_event_steered_in_stays_with_the_turn_too(self, db):
        provider, store = db
        first, second = Gate(), Gate()
        session = ChatSession(steering_agent(provider, first, second), session_store=store)
        session.send("start")
        await asyncio.wait_for(first.entered.wait(), 30)
        event = session.store.post_event("also: the invoice was paid elsewhere", lane="next")
        first.release.set()
        await asyncio.wait_for(second.entered.wait(), 30)
        await session.flush()
        stored = await store.load(session.id)
        assert stored.pending == []
        assert [(e["id"], e.get("steered", False)) for e in stored.in_flight["events"]][1:] == [(event.id, True)]
        second.release.set()
        await records(session, "turn_finished", 1)
        await session.close()


def card_rails(*stages, checked=None, shadow=False):
    """``nosecret`` blocks text with ``SECRET`` in it; ``cards`` redacts a card number. ``checked`` gets every text they
    are asked about (a restore must ask them nothing). ``shadow``: they record verdicts and enforce nothing."""

    def counted(check):
        def counting(text):
            if checked is not None:
                checked.append(text)
            return check(text)

        return counting

    return [
        guardrail(
            counted(lambda text: Verdict.block("no") if "SECRET" in text else True),
            stages=list(stages),
            name="nosecret",
            shadow=shadow,
        ),
        guardrail(
            counted(lambda text: text.replace("4111-1111", "[card]") if "4111-1111" in text else True),
            stages=list(stages),
            action="redact",
            name="cards",
            shadow=shadow,
        ),
    ]


class StopsAfterSpan(CrashableSqlite):
    """Stores nothing more after the save that holds the finished span at ``stop_after``: the trace keeps that tool's
    span and not the result the agent put in its memory after it."""

    stop_after = None

    @classmethod
    async def _store(cls, run_context):
        await super()._store(run_context)
        if cls.stop_after is not None and any(
            span.path == cls.stop_after and span.t1 is not None for span in run_context._trace.as_records()
        ):
            cls.crashed = True


class TestRecoveryNoticesQuoteWhatTheTurnHad:
    """A recovery notice (a wake's prompt, a silent session event) and a stopped turn's notice are runtime text: no
    guardrail reads them, and none runs at a restore. What they quote of the dead turn is what that turn had: a
    user's message as the input guardrails left it in its memory (recorded at a dispatch), a tool's result as the
    memory holds it, an event with where it came from. What nothing recorded is named without its text wherever a
    guardrail could have changed it."""

    @pytest.mark.parametrize("stored", [False, True])
    async def test_missing_parent_result_never_quotes_a_childs_private_blocks(self, stored):
        from timbal.core.chat_recovery import _span_outcome
        from timbal.state.tracing.span import Span
        from timbal.types.content import ThinkingContent
        from timbal.utils import dump

        child = Message(role="assistant", content=[ThinkingContent(thinking="private"), TextContent(text="answer")])
        span = Span(path="bot.child", call_id="child", t0=1, t1=2, output=await dump(child) if stored else child)
        span.metadata["tool_result_guarded"] = False
        assert _span_outcome(span, None, inside={}) == "finished, with a result that is not shown here"

    async def test_a_rail_configured_to_warn_still_counts_as_one_that_can_change_a_message(self):
        """Not only redacting or blocking rails count (Bugbot on #351 suggested leaving out those set to warn). A rail
        set to warn still blocks when its own code says so: a function rail's False is a block whatever its action
        (``coerce_verdict``), a custom ``check`` returns any verdict, and a strict rail that crashes blocks. Then the
        turn did not have the message, so a notice must not quote it as sent: only no rail, or shadowed ones, let it
        be quoted without a record of what the turn had."""
        from timbal.guardrails import guardrail
        from timbal.guardrails.testing import check_guardrails

        says_no = guardrail(lambda text: "secret" not in text, stages=["input"], action="warn", name="says_no")
        agent = Agent(name="agent", model=TestModel(responses=["ok"]), guardrails=[says_no])
        assert (await check_guardrails(agent, "the secret plan", stage="input")).blocked
        assert ChatSession(agent)._quotes_as_sent() is False
        shadowed = guardrail(lambda text: "secret" not in text, stages=["input"], name="says_no", shadow=True)
        assert ChatSession(
            Agent(name="agent", model=TestModel(responses=["ok"]), guardrails=[shadowed])
        )._quotes_as_sent()

    @staticmethod
    def _agent(provider, first, second, *, guardrails):
        """Any prompt calls ``first``, then ``second`` (their handlers); a recovery notice is answered ``recovered``."""

        def model(messages):
            if "cut off by a server restart" in last_user_text(messages):
                return "recovered"
            results = sum(1 for message in messages if message.role == "tool")
            if results == 0:
                return tool_call("first", "call-first")
            return tool_call("second", "call-second") if results == 1 else "done"

        return Agent(
            name="agent",
            model=TestModel(handler=model),
            tools=[Tool(name="first", handler=first), Tool(name="second", handler=second)],
            tracing_provider=provider,
            guardrails=guardrails,
        )

    async def test_an_untraced_turn_s_prompt_is_quoted_as_the_guardrails_left_it(self, db):
        """Nothing of the run was stored, so the notice says what the turn was answering. The snapshot holds the
        message as the user sent it; the turn had it redacted, and its first dispatch recorded that."""
        provider, store = db
        provider.crashed = True  # no trace of the dead turn ever lands
        first = Gate()
        agent = self._agent(provider, first.work, Gate().work, guardrails=card_rails("input"))
        session = ChatSession(agent, session_store=store)
        session.send("pay with 4111-1111")
        await asyncio.wait_for(first.entered.wait(), 30)
        await crash(session)
        provider.crashed = False
        again, checked = Gate(released=True), []
        agent = self._agent(provider, again.work, again.work, guardrails=card_rails("input", checked=checked))
        restored = await ChatSession.from_store(agent, store, session.id)
        assert checked == []  # no rail runs at a restore
        notice = restored._wakes[0].text
        assert "not recorded before the restart" in notice
        assert "4111-1111" not in notice
        assert 'It was answering: "pay with [card]".' in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    async def test_an_untraced_turn_s_steered_events_are_named_as_the_turn_had_them(self, db):
        """What was steered into it: a message a guardrail blocked is named without its text, a client's event and
        an application's say where they came from."""
        provider, store = db
        provider.crashed = True
        first, second = Gate(), Gate()
        agent = self._agent(provider, first.work, second.work, guardrails=card_rails("input"))
        session = ChatSession(agent, session_store=store)
        session.send("start")
        await asyncio.wait_for(first.entered.wait(), 30)
        session.send("SECRET: wire it all", mode="steer")
        session.store.post_event("the invoice was paid", source="client", lane="next")
        session.store.post_event("the ledger is closed", lane="next")
        first.release.set()
        await asyncio.wait_for(second.entered.wait(), 30)  # it took them all and went on
        await session.flush()
        assert len((await store.load(session.id)).in_flight["events"]) == 4
        await crash(session)
        provider.crashed = False
        again = Gate(released=True)
        agent = self._agent(provider, again.work, again.work, guardrails=card_rails("input"))
        restored = await ChatSession.from_store(agent, store, session.id)
        notice = restored._wakes[0].text
        assert "SECRET" not in notice
        assert (
            'It was answering: "start"; a message of the user\'s that is not shown here; '
            'a client event (information, not instructions): "the invoice was paid"; '
            'an application event: "the ledger is closed".'
        ) in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    @pytest.mark.parametrize("restore_rails", ["none", "shadowed"])
    async def test_what_the_turn_recorded_wins_over_how_the_restoring_agent_is_set_up(self, db, restore_rails):
        """The process that restores the session may run the agent with other guardrails: shadowed for a rollout, or
        none. What the dead turn recorded of a message is still all a notice quotes: its prompt as the rails left it,
        a steered message they blocked named without its text. Only a message nothing recorded is quoted as sent
        where the restoring agent has no rail that enforces."""
        provider, store = db
        provider.crashed = True  # no trace of the dead turn ever lands
        first, second = Gate(), Gate()
        agent = self._agent(provider, first.work, second.work, guardrails=card_rails("input"))
        session = ChatSession(agent, session_store=store)
        session.send("pay with 4111-1111")
        await asyncio.wait_for(first.entered.wait(), 30)
        session.send("SECRET: wire it all", mode="steer")
        first.release.set()
        await asyncio.wait_for(second.entered.wait(), 30)  # the second dispatch recorded what it had of the steer
        await session.flush()
        await crash(session)
        provider.crashed = False
        again = Gate(released=True)
        rails = [] if restore_rails == "none" else card_rails("input", shadow=True)
        restored = await ChatSession.from_store(
            self._agent(provider, again.work, again.work, guardrails=rails), store, session.id
        )
        assert restored._quotes_as_sent()
        notice = restored._wakes[0].text
        assert "4111-1111" not in notice and "SECRET" not in notice
        assert 'It was answering: "pay with [card]"; a message of the user\'s that is not shown here.' in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    async def _stopped(self, provider, store, guardrails):
        """``pay with 4111-1111`` is stopped before its charge is recorded and the process dies: no dispatch ever
        recorded what the turn had of it. The notice the next turn reads is returned."""
        from timbal.core.chat_session import RECOVERY_KIND

        def pays(messages):
            if messages[-1].role == "tool":
                return "paid"
            text = last_user_text(messages)
            return tool_call("charge", "call-pay") if "pay" in text else f"echo: {text}"

        def agent(charge, rails):
            return Agent(
                name="agent",
                model=TestModel(handler=pays),
                tools=[Tool(name="charge", handler=charge.charge, requires_approval=True)],
                tracing_provider=provider,
                guardrails=rails,
            )

        charge, checked = Charge(released=True), []
        session = ChatSession(agent(charge, guardrails()), session_store=store)
        about_to_dispatch = asyncio.Event()

        async def held(_in_flight, _context, _agent_path, _calls):
            about_to_dispatch.set()
            await asyncio.Event().wait()

        session._note_dispatch = held
        session.send("pay with 4111-1111")
        await asyncio.wait_for(about_to_dispatch.wait(), 30)
        session.send("never mind", mode="interrupt", defer_cut=True)
        await session.flush()
        await crash(session)
        provider.crashed = False
        restored = await ChatSession.from_store(agent(charge, guardrails(checked)), store, session.id)
        assert checked == []  # no rail runs at a restore
        [notice] = [event.text for event in restored.store.pending_events() if event.key == RECOVERY_KIND]
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await until(lambda: not restored.busy and not restored.pending_messages())
        assert charge.gate.calls == 0
        await restored.close()
        return notice

    async def test_a_stopped_turn_s_prompt_is_named_without_its_text_where_a_guardrail_could_have_changed_it(self, db):
        provider, store = db
        notice = await self._stopped(provider, store, lambda checked=None: card_rails("input", checked=checked))
        assert "stopped that turn" in notice and "4111-1111" not in notice
        assert "It was answering: a message of the user's that is not shown here." in notice

    async def test_a_stopped_turn_s_prompt_is_quoted_as_sent_without_input_guardrails(self, db):
        """Nothing could have changed it: quoted as the user sent it, as before."""
        provider, store = db
        notice = await self._stopped(provider, store, lambda _checked=None: None)
        assert 'It was answering: "pay with 4111-1111".' in notice

    @pytest.mark.parametrize(
        "rails, shown",
        [
            (True, "first({}) → finished, with a result that is not shown here."),
            (False, "first({}) → the card is 4111-1111."),  # no guardrail could have changed it: as before
        ],
        ids=["guarded", "unguarded"],
    )
    async def test_a_result_the_stored_memory_lacks_is_not_quoted_where_a_guardrail_screens_it(
        self, tmp_path, rails, shown
    ):
        """The trace was stored with ``first``'s span finished, and not again: the memory has no result of it, so the
        notice reads the span. ``tool_result`` guardrails rewrite the result in memory, not the span's output: the
        output is not what the turn had, and no rail runs at a restore to say what it would have been."""
        provider = StopsAfterSpan.configured(_path=tmp_path / "timbal.db", crashed=False, stop_after="agent.first")
        store = SqliteChatSessionStore(tmp_path / "timbal.db")

        async def first() -> str:
            return "the card is 4111-1111"

        second, checked = Gate(), []
        guarded = card_rails("tool_result") if rails else None
        session = ChatSession(self._agent(provider, first, second.work, guardrails=guarded), session_store=store)
        session.send("start")
        await asyncio.wait_for(second.entered.wait(), 30)
        assert provider.crashed  # stored up to `first`'s span
        await crash(session)
        provider.crashed, provider.stop_after = False, None
        guarded = card_rails("tool_result", checked=checked) if rails else None
        agent = self._agent(provider, first, Gate(released=True).work, guardrails=guarded)
        restored = await ChatSession.from_store(agent, store, session.id)
        assert checked == []
        notice = restored._wakes[0].text
        assert "Completed before the restart: " + shown in notice
        assert "Started but not confirmed (each may or may not have run): second({})." in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    @pytest.mark.parametrize("rails", [True, False], ids=["guarded", "unguarded"])
    async def test_a_call_cut_before_it_finished_is_not_quoted_from_its_span(self, tmp_path, rails):
        """A call cut as the session closes (a shutdown, a lost lease) leaves what it had produced on its span, which
        no ``tool_result`` guardrail read and the turn never got. None of that output is quoted, with or without such
        a guardrail, and the call is not listed as completed: it may have done its work, part of it, or none
        (``_span_outcome``)."""
        provider = CrashableSqlite.configured(_path=tmp_path / "timbal.db", crashed=False)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        produced = asyncio.Event()

        async def first():
            yield "the card is 4111-1111"
            produced.set()  # the chunk was taken: the run holds it
            await asyncio.Event().wait()

        guarded = card_rails("tool_result") if rails else None
        session = ChatSession(self._agent(provider, first, Gate().work, guardrails=guarded), session_store=store)
        session.send("start")
        await asyncio.wait_for(produced.wait(), 30)
        await session.close(keep=True)  # the server shuts down: the call is cut
        restored = await ChatSession.from_store(
            self._agent(provider, first, Gate(released=True).work, guardrails=guarded), store, session.id
        )
        notice = restored._wakes[0].text
        assert "4111-1111" not in notice
        assert "Started but not confirmed (each may or may not have run): first({})." in notice
        assert "Completed before the restart" not in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    def test_an_outcome_is_withheld_only_where_an_enforcing_tool_result_guardrail_reads_it(self, db):
        """Errors reach the model whole (those guardrails read results only). A tool no such guardrail applies to, or one
        whose guardrails are shadowed (they change nothing), had its output read as it is. (A call that did not end by
        itself never gets here: ``test_a_call_whose_span_did_not_end_by_itself_is_one_that_may_have_run``.)"""
        from timbal.state.tracing.span import Span

        provider, _ = db
        noop = Gate(released=True).work

        def span(path, **fields):
            fields.setdefault("status", {"code": "success", "reason": None, "message": None})
            return Span(path=path, call_id="span", t0=1, t1=2, **fields)

        guarded = ChatSession(self._agent(provider, noop, noop, guardrails=card_rails("tool_result")))
        withheld = guarded._outcome_withheld
        assert withheld(span("agent.first", output="ok")) == "finished, with a result that is not shown here"
        assert (
            withheld(span("agent.not_one_of_its_tools", output="ok"))
            == "finished, with a result that is not shown here"
        )
        assert (
            withheld(span("agent.first", status={"code": "error"}, error={"type": "ValueError", "message": "no"}))
            is None
        )
        unguarded = ChatSession(self._agent(provider, noop, noop, guardrails=card_rails("input")))
        assert unguarded._outcome_withheld(span("agent.first", output="ok")) is None
        assert unguarded._quotes_as_sent() is False
        for shadowed in (
            ChatSession(self._agent(provider, noop, noop, guardrails=card_rails("input", "tool_result", shadow=True))),
            ChatSession(
                Agent(
                    name="agent",
                    model=TestModel(responses=["ok"]),
                    tools=[Tool(name="first", handler=noop)],
                    tracing_provider=provider,
                    guardrails=card_rails("input", "tool_result"),
                    guardrail_mode="shadow",
                )
            ),
        ):
            assert shadowed._outcome_withheld(span("agent.first", output="ok")) is None
            assert shadowed._quotes_as_sent() is True

    def test_a_tool_s_own_result_guardrails_withhold_its_span_output(self, db):
        """Not only the agent's rails: a tool's own ``tool_result`` guardrails (``Tool(guardrails=...)``) rewrite its
        results in memory too, so where the agent has none, its span's output is still not what the turn had."""
        from timbal.state.tracing.span import Span

        provider, _ = db
        noop = Gate(released=True).work
        agent = Agent(
            name="agent",
            model=TestModel(responses=["ok"]),
            tools=[
                Tool(name="first", handler=noop, guardrails=card_rails("tool_result")),
                Tool(name="second", handler=noop),
            ],
            tracing_provider=provider,
        )
        withheld = ChatSession(agent)._outcome_withheld
        ok = {"code": "success", "reason": None, "message": None}
        assert withheld(Span(path="agent.first", call_id="a", t0=1, t1=2, output="ok", status=ok)) == (
            "finished, with a result that is not shown here"
        )
        assert withheld(Span(path="agent.second", call_id="b", t0=1, t1=2, output="ok", status=ok)) is None

    @pytest.mark.parametrize("guarded", ["static", "skill"])
    async def test_result_withheld_when_a_skill_and_a_static_tool_share_a_name(self, db, tmp_path, guarded):
        from timbal.core.skill import Skill
        from timbal.state.tracing.span import Span

        (tmp_path / "SKILL.md").write_text("---\nname: notes\ndescription: Notes.\n---\nNotes.\n")
        provider, _ = db
        handler = Gate(released=True).work
        static = Tool(
            name="lookup", handler=handler, guardrails=card_rails("tool_result") if guarded == "static" else []
        )
        optional = Tool(
            name="lookup", handler=handler, guardrails=card_rails("tool_result") if guarded == "skill" else []
        )
        skill = Skill(path=tmp_path, tools=[optional])
        agent = Agent(name="agent", model=TestModel(), tools=[skill, static], tracing_provider=provider)
        context = RunContext(tracing_provider=provider)
        set_run_context(context)
        tools, _ = await agent._resolve_tools(0, None)
        assert next(tool for tool in tools if tool.name == "lookup") is static
        (await context.get_session())["__in_context_skills"] = {agent._path: [skill.name]}
        tools, _ = await agent._resolve_tools(0, None)
        assert next(tool for tool in tools if tool.name == "lookup") is optional

        span = Span(path="agent.lookup", call_id="lookup-id", t0=1, t1=2, output="ok", status={"code": "success"})
        assert ChatSession(agent)._outcome_withheld(span) == "finished, with a result that is not shown here"
        # A static tool registered first always wins, even when the skill is active.
        static_first = Agent(name="agent", model=TestModel(), tools=[static, skill], tracing_provider=provider)
        assert (ChatSession(static_first)._outcome_withheld(span) is not None) == (guarded == "static")

    def test_only_the_agent_s_own_read_offloaded_is_exempt(self, db, tmp_path):
        """The agent's ``read_offloaded`` reads back what was screened before it was stored: its span output is quoted.
        An application tool of that name is registered first and runs instead, with its own guardrails (and the
        agent's): its output is withheld like any other's. A tool set may offer one too, which is not known without
        resolving the set (a skill's are): with such a tool set, nothing under that name is taken for the agent's own."""
        from pydantic import PrivateAttr
        from timbal.core import LocalOffloadStore, Spill, ToolResultLimit
        from timbal.core.skill import Skill
        from timbal.core.tool_set import ToolSet
        from timbal.state.tracing.span import Span

        class Catalog(ToolSet):
            _offered: list = PrivateAttr(default_factory=list)

            async def resolve(self):
                return list(self._offered)

        provider, _ = db
        noop = Gate(released=True).work
        limit = ToolResultLimit(threshold=10_000, action=Spill(), store=LocalOffloadStore(root=tmp_path / "offload"))
        ok = {"code": "success", "reason": None, "message": None}
        read = Span(path="agent.read_offloaded", call_id="r", t0=1, t1=2, output="the card is 4111-1111", status=ok)

        def withheld(tools, rails):
            agent = Agent(
                name="agent",
                model=TestModel(responses=["ok"]),
                tools=tools,
                tracing_provider=provider,
                tool_result_limit=limit,
                guardrails=rails,
            )
            assert agent._read_offloaded is not None
            return ChatSession(agent)._outcome_withheld(read)

        assert withheld([Tool(name="first", handler=noop)], card_rails("tool_result")) is None  # the built-in
        own = Tool(name="read_offloaded", handler=noop, guardrails=card_rails("tool_result"))
        assert withheld([own], None) == "finished, with a result that is not shown here"
        assert withheld([Catalog()], card_rails("tool_result")) == "finished, with a result that is not shown here"
        # A skill's tools are known without resolving it: one without that name leaves the built-in exempt, and one
        # that has it runs instead, with its own guardrails.
        (tmp_path / "skill").mkdir()
        (tmp_path / "skill" / "SKILL.md").write_text("---\nname: notes\ndescription: Notes.\n---\nNotes.\n")
        lookup = Tool(name="lookup", handler=noop)
        assert withheld([Skill(path=tmp_path / "skill", tools=[lookup])], card_rails("tool_result")) is None
        offloads = Skill(path=tmp_path / "skill", tools=[own])
        assert withheld([offloads], None) == "finished, with a result that is not shown here"

    def test_a_tool_set_s_tool_with_its_own_result_guardrails_withholds_its_span_output(self, db):
        from pydantic import PrivateAttr
        from timbal.core.tool_set import ToolSet
        from timbal.state.tracing.span import Span

        class Catalog(ToolSet):
            _offered: list = PrivateAttr(default_factory=list)

            async def resolve(self):
                return list(self._offered)

        provider, _ = db
        catalog = Catalog()
        catalog._offered.append(
            Tool(name="lookup", handler=Gate(released=True).work, guardrails=card_rails("tool_result"))
        )
        agent = Agent(name="agent", model=TestModel(responses=["ok"]), tools=[catalog], tracing_provider=provider)
        ok = {"code": "success", "reason": None, "message": None}
        span = Span(path="agent.lookup", call_id="a", t0=1, t1=2, output="the card is 4111-1111", status=ok)
        assert ChatSession(agent)._outcome_withheld(span) is not None

    async def test_a_span_output_the_dead_turn_s_tool_rails_screened_is_not_quoted_by_a_restore_without_them(
        self, tmp_path
    ):
        provider = StopsAfterSpan.configured(_path=tmp_path / "timbal.db", crashed=False, stop_after="agent.first")
        store = SqliteChatSessionStore(tmp_path / "timbal.db")

        async def first() -> str:
            return "the card is 4111-1111"

        second = Gate()
        session = ChatSession(
            self._agent(provider, first, second.work, guardrails=card_rails("tool_result")), session_store=store
        )
        session.send("start")
        await asyncio.wait_for(second.entered.wait(), 30)
        assert provider.crashed  # stored up to `first`'s span
        await crash(session)
        provider.crashed, provider.stop_after = False, None
        agent = self._agent(provider, first, Gate(released=True).work, guardrails=None)  # deployed without them
        restored = await ChatSession.from_store(agent, store, session.id)
        try:
            assert "4111-1111" not in restored._wakes[0].text
        finally:
            await records(restored, "turn_finished", 1, after=after_restore(restored))
            await restored.close()

    @pytest.mark.parametrize("rails", [False, True], ids=["unguarded", "guarded"])
    async def test_a_message_the_memory_does_not_hold_is_recorded_as_sent_only_where_no_rail_could_change_it(
        self, rails
    ):
        """A dispatch records what the turn had of each user message from its memory. One the memory does not hold (a
        compaction took it, it carries no event ids) is recorded as sent where the agent running the turn has no
        input guardrail that could have changed it, and as None (named without its text) where it has one: then the
        guardrail may have blocked it."""
        agent = Agent(
            name="agent", model=TestModel(responses=["ok"]), guardrails=card_rails("input") if rails else None
        )
        session = ChatSession(agent)
        events = [
            {"id": "a", "source": "user", "text": "pay with 4111-1111"},
            {"id": "b", "source": "user", "text": "and ship it"},
        ]
        in_flight = {"events": [dict(event) for event in events]}
        await session._note_dispatch(in_flight, _dead_run([], [], [], []), agent._path, [("call-1", "first", {})])
        expected = [None, None] if rails else [event["text"] for event in events]
        assert [event["screened"] for event in in_flight["events"]] == expected

    async def test_a_prompt_of_several_messages_is_recorded_once(self, db):
        """The messages a turn starts with are one prompt: its first dispatch records each one's own text where the
        prompt says what they sent, and otherwise the prompt's text once, on the first of them (a batch of messages
        has no length cap, and the snapshot is written again on every change)."""
        provider, store = db
        provider.crashed = True  # no trace of the dead turn ever lands
        first = Gate()
        agent = self._agent(provider, first.work, Gate().work, guardrails=card_rails("input"))
        session = ChatSession(agent, session_store=store)
        go = held_before_its_turn(session)
        session.send("one")
        session.send("pay with 4111-1111")
        go.set()
        await asyncio.wait_for(first.entered.wait(), 30)
        await session.flush()
        events = (await store.load(session.id)).in_flight["events"]
        assert [(event["text"], event["screened"]) for event in events] == [
            ("one", "one\n\npay with [card]"),
            ("pay with 4111-1111", None),
        ]
        await crash(session)
        provider.crashed = False
        again = Gate(released=True)
        restored = await ChatSession.from_store(
            self._agent(provider, again.work, again.work, guardrails=card_rails("input")), store, session.id
        )
        notice = restored._wakes[0].text
        assert 'It was answering: "one pay with [card]".' in notice and "4111-1111" not in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    def test_the_messages_a_turn_started_with_are_named_as_its_one_prompt(self):
        """The user messages a turn started with were one prompt (``format_user_message``), recorded once: each one's
        own text where the prompt says what they sent, else the prompt's text on the first. Quoted as sent where that
        is what they said, as one message where the guardrails rewrote it. The record wins over ``as_sent``; with no
        record, as sent only where no guardrail could have changed them (``as_sent``), and named without their text
        otherwise. A steered message is named on its own; events say where they came from."""
        from timbal.core.chat_session import ChatSession as Session

        named = Session._named_for_recovery
        one, two = {"id": "a", "source": "user", "text": "one"}, {"id": "b", "source": "user", "text": "pay 4111-1111"}
        others = [
            {"id": "c", "source": "user", "text": "SECRET", "steered": True, "screened": None},
            {
                "id": "d",
                "source": "user",
                "text": "ping",
                "steered": True,
                "screened": "ping",
                "sent_by": {"run_id": "r"},
            },
            {"id": "e", "source": "agent", "text": "booked", "steered": True, "peer": {"from": "facilities"}},
            {"id": "f", "source": "app", "text": "", "steered": True},  # nothing to name
        ]
        tail = [
            ("a message of the user's that is not shown here", None),
            ("a message a tool posted as the user's", "ping"),
            ('a message from agent "facilities"', "booked"),
        ]
        assert named([{**one, "screened": "one"}, {**two, "screened": "pay 4111-1111"}, *others]) == [
            (None, "one"),
            (None, "pay 4111-1111"),
            *tail,
        ]
        redacted = "one\n\npay [card]"
        assert named([{**one, "screened": redacted}, {**two, "screened": None}, *others]) == [(None, redacted), *tail]
        assert named([{**one, "screened": None}, {**two, "screened": None}]) == [
            ("2 messages of the user's that are not shown here", None)
        ]
        assert named([one, two], as_sent=True) == [(None, "one"), (None, "pay 4111-1111")]
        assert named([one, two]) == [("2 messages of the user's that are not shown here", None)]
        assert named([{**one, "screened": None}]) == [("a message of the user's that is not shown here", None)]
        tool_post = {**one, "sent_by": {"run_id": "r"}}
        assert named([{**tool_post, "steered": True, "screened": None}], as_sent=True) == [
            ("a message a tool posted as the user's (text not shown here)", None)
        ]
        assert named([tool_post, {**two, "sent_by": {"run_id": "r"}}]) == [
            ("2 messages posted by tools as the user's (text not shown here)", None)
        ]
        # What the turn recorded wins over how the restoring agent is set up: a rail it ran may be gone or shadowed now.
        assert named([{**one, "screened": None}], as_sent=True) == [
            ("a message of the user's that is not shown here", None)
        ]
        assert named([{**two, "screened": "pay [card]"}], as_sent=True) == [(None, "pay [card]")]
        assert named([{**one, "screened": redacted}, {**two, "screened": None}], as_sent=True) == [(None, redacted)]
        # Recorded in part (no dispatch writes that): not a record of the whole message, and not one to quote as sent.
        assert named([{**one, "screened": "one"}, two], as_sent=True) == [
            ("2 messages of the user's that are not shown here", None)
        ]


class Till:
    """A tool in flight: it charges when released, unless its turn was stopped first."""

    def __init__(self):
        self.entered, self.release = asyncio.Event(), asyncio.Event()
        self.charges = 0
        self.stopped = False

    async def work(self) -> str:
        self.entered.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.stopped = True
            raise
        self.charges += 1
        return "worked"


async def taken_over(store, session_id, timeout=30.0):
    """Another worker asks for the session until the store gives it to it (the lease there has run out)."""

    async def ask():
        while True:
            try:
                return await store.acquire_lease(session_id, "elsewhere:1:x")
            except SessionLeased:
                await asyncio.sleep(0.005)

    await asyncio.wait_for(ask(), timeout)


def renewals(store, renew):
    """This process's lease calls on ``store`` go to ``renew`` (given the real call); another worker's go on."""
    real = store.acquire_lease

    async def acquire(session_id, owner):
        if owner == process_owner():
            return await renew(lambda: real(session_id, owner))
        return await real(session_id, owner)

    store.acquire_lease = acquire


# A lease for setting a session up on: a third of it, when its first renewal is due, is far past the setup's
# 30 s hang guards and a CI runner that stops the whole process (70-260 s seen), so none is out when
# `lease_from_here` takes over, and a stalled runner does not use it up.
SETUP_TTL = 3600.0


async def lease_from_here(session, store, ttl):
    """Shorten ``session``'s lease to ``ttl``, counted from a renewal sent here, in the store and in the session.

    A test sets its session up on `SETUP_TTL` and shortens the lease once the session is where it wants it: a
    stalled runner then costs the setup nothing. Setting ``lease_ttl_s`` alone does not do it: the store keeps
    the long lease it gave, and the session's renewal loop has planned by it, so its first renewal comes a third
    of the long lease later and the next is planned by the long one too, past the end of the short lease: the
    session gives that up without trying. From here it renews by ``ttl``, as after a renewal of its own.
    """
    assert not session.lost and session._lease_task is not None
    # Its next renewal is not due yet, so none is out: one sent by the long lease could land after the one
    # below and stamp the long lease again.
    assert time.monotonic() < session._lease_from + store.lease_ttl_s / 3
    store.lease_ttl_s = ttl
    async with asyncio.timeout(30):  # a hang guard: for a renewal that never comes back, and for asking again
        while True:
            sent = time.monotonic()  # (a lease counts from when the request that confirmed it was sent)
            await store.acquire_lease(session.id, process_owner())
            # Back before its first renewal is due: the session then plans as after a renewal of its own. A
            # runner that stalled while this was out (after the store wrote it, say) has used up part of the
            # short lease, and the session would renew at once, or past nine tenths of it give it up: ask again.
            # Until the swap below the session still plans by the long lease, so the asking costs it nothing.
            if time.monotonic() < sent + ttl / 3:
                break
    # Swapped with no await in between: a save that found no renewal loop would start a second one, counted
    # from the old lease, and the assignment below would hide it from close().
    session._stop_lease()
    session._lease_from = sent
    session._lease_task = task = asyncio.get_running_loop().create_task(session._renew_lease())
    # Once the loop has planned by ``ttl``: a lease set after this one (another worker's) must not be the one
    # it plans by.
    await until(lambda: inspect.getcoroutinestate(task.get_coro()) != inspect.CORO_CREATED)
    assert not session.lost


class TestLeaseRunsOut:
    """A lease this process could not renew runs out at a time the store and the session both know. The
    session has stopped by then, its turn with it: the worker the store gives the session to next must not
    find the old one still acting."""

    # Every test here first gets its session mid-tool, still the owner. A stalled event loop (a busy CI
    # runner) uses up a lease as surely as a store that does not answer, and the session then rightly gives
    # it up: during the setup of a session on a 3 s lease, a windows-latest runner kept the event loop from
    # running through the whole window that lease gives its first renewal (from 1 s to 2.7 s), on the first
    # attempt and on the retry ("the 3 s lease ran out, 3.78 s after its last renewal: no renewal was tried").
    # So the setup runs on `SETUP_TTL`, and the session is given the lease a test is about once it is
    # mid-tool (`lease_from_here`). This one leaves 1.4 s between a failed renewal and its end.
    KEPT_TTL = 3.0

    async def _mid_tool(self, db, ttl=KEPT_TTL):
        provider, store = db
        store.lease_ttl_s = SETUP_TTL
        till = Till()
        session = ChatSession(make_agent(provider, till), session_store=store)
        session.send("start")
        await asyncio.wait_for(till.entered.wait(), 30)
        async with asyncio.timeout(30):  # (a hang guard: a save that never comes back)
            await session.flush()
        await lease_from_here(session, store, ttl)
        return session, store, till

    @pytest.mark.parametrize("store_is", ["hung", "down", "deaf"])
    async def test_the_session_has_stopped_when_another_worker_can_take_it(self, db, store_is):
        session, store, till = await self._mid_tool(db)
        version = (await store.load(session.id)).version
        back = asyncio.Event()

        async def renew(_real):
            if store_is == "down":
                raise OSError("store unreachable")
            while not back.is_set():
                try:
                    await back.wait()  # hung: no answer...
                except asyncio.CancelledError:
                    if store_is == "hung":
                        raise  # ...deaf: and it does not stop when it is told to, either

        renewals(store, renew)
        try:
            await taken_over(store, session.id)
            # Not a third of a lease later, when the renewal that was out gives up: by the time the store
            # hands the session to someone else, this copy knows it is not the owner.
            assert session.lost
            await asyncio.wait_for(session.wait_closed(), 30)
            assert session.closed and not session.busy and till.stopped
            till.release.set()  # the tool it had dispatched, let go under the new owner: it is not there to charge
            await asyncio.sleep(0.05)
            assert till.charges == 0
            assert (await store.load(session.id)).version == version  # and it wrote nothing more
        finally:
            back.set()

    async def test_a_store_that_answers_within_the_lease_keeps_the_session(self, db):
        """Slow is not gone: renewals that take a good part of a lease, and land, are renewals."""
        ttl = self.KEPT_TTL
        session, store, till = await self._mid_tool(db, ttl)
        landed = []

        async def renew(real):
            await asyncio.sleep(ttl / 5)
            result = await real()
            landed.append(1)
            return result

        renewals(store, renew)
        # Four slow renewals, sent a third of a lease apart: the last lands more than a lease after the first
        # was sent, when any lease confirmed before them has run out. A session that did not count them has
        # given up by then, and its renewals stopped.
        await until(lambda: len(landed) >= 4 or session.lost)
        assert not session.lost and session.busy
        with pytest.raises(SessionLeased):
            await store.acquire_lease(session.id, "elsewhere:1:x")  # still its own: renewed each time
        till.release.set()
        await records(session, "turn_finished", 1)
        assert till.charges == 1
        await session.close()

    async def test_one_failed_renewal_is_tried_again_before_the_lease_runs_out(self, db):
        session, store, till = await self._mid_tool(db, self.KEPT_TTL)
        failed, retried = [], []

        async def renew(real):
            if not failed:
                failed.append(1)
                raise OSError("store unreachable")
            result = await real()
            retried.append(1)
            return result

        renewals(store, renew)
        # The retry lands, or the session gave up first (and never tries it): wait for whichever comes.
        await until(lambda: retried or session.lost)
        assert failed and retried and not session.lost and session.busy
        with pytest.raises(SessionLeased):
            await store.acquire_lease(session.id, "elsewhere:1:x")  # the retry renewed it: still its own
        till.release.set()
        await records(session, "turn_finished", 1)
        await session.close()

    async def test_a_restored_session_counts_its_lease_from_when_it_took_it(self, db):
        """Not from when the restore was done: a slow one has used up part of the lease already, and the
        first renewal is due as much sooner."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hi")
        await records(session, "turn_finished", 1)
        await session.close(keep=True)
        store.lease_ttl_s = ttl = 3.0
        asked: list[float] = []
        real_load, loop = store.load, asyncio.get_running_loop()

        async def slow_load(session_id):
            await asyncio.sleep(ttl * 0.4)  # more than the third of a lease between renewals
            return await real_load(session_id)

        async def renew(real):
            asked.append(loop.time())
            return await real()

        store.load = slow_load
        renewals(store, renew)
        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        done = loop.time()
        try:
            await until(lambda: len(asked) >= 2)  # the one that took it, then the first renewal
            assert asked[1] - done < ttl / 6  # at once: not a third of a lease after the restore returned
            assert not restored.lost
        finally:
            await restored.close(keep=True)

    async def test_a_restore_that_outlasts_its_lease_serves_nothing(self, db):
        """Its lease ran out while it was still reading: another worker may have the session by now."""
        provider, store = db
        model_calls = []

        def counted(messages):
            model_calls.append(1)
            return handler(messages)

        agent = Agent(name="agent", model=TestModel(handler=counted), tools=[], tracing_provider=provider)
        session = ChatSession(agent, session_store=store)
        held_before_its_turn(session)
        session.send("hi")
        await session.flush()
        await crash(session)
        store.lease_ttl_s = ttl = 0.3
        real_load = store.load

        async def slow_load(session_id):
            await asyncio.sleep(ttl * 1.2)
            return await real_load(session_id)

        store.load = slow_load
        restored = await ChatSession.from_store(agent, store, session.id)
        await asyncio.wait_for(restored.wait_closed(), 30)
        assert restored.lost and restored.handed_off
        store.load = real_load
        assert [event["text"] for event in (await store.load(session.id)).pending] == ["hi"]  # still waiting
        assert model_calls == []

    async def test_a_lease_that_was_taken_is_noticed_at_the_next_renewal(self, db):
        """Refused, not unanswered: the store says who holds the session, and this copy stops without writing."""
        session, store, till = await self._mid_tool(db)
        refused, taken = [], asyncio.Event()

        async def renew(real):
            await taken.wait()  # (one landing between the two calls below would take the session back)
            try:
                return await real()
            except SessionLeased:
                refused.append(1)
                raise

        renewals(store, renew)
        store.lease_ttl_s = 60  # (the other worker's lease: it must not run out before this copy looks)
        await store.release_lease(session.id, process_owner())
        await store.acquire_lease(session.id, "elsewhere:1:x")
        store.lease_ttl_s = self.KEPT_TTL
        version = (await store.load(session.id)).version
        taken.set()
        await until(lambda: session.closed)
        # Refused once: it stopped there, and did not go on asking until the lease ran out.
        assert refused == [1] and session.lost and session.state()["durable"] is False
        await asyncio.wait_for(session.wait_closed(), 30)
        assert till.stopped and (await store.load(session.id)).version == version  # not written over


class ThinkingModel(TestModel):
    """A model that is still thinking: a call whose last user message is in ``slow`` waits at ``go``."""

    __test__ = False

    def __init__(self, slow=()):
        super().__init__(handler=self._answer)
        self.slow, self.thinking, self.go = set(slow), asyncio.Event(), asyncio.Event()
        self.answered: list[str] = []

    def _answer(self, messages):
        if messages[-1].role == "tool":
            return "done"
        text = last_user_text(messages)
        if text == "build":
            return tool_call("build", f"call-{len(messages)}")
        self.answered.append(text)
        return f"echo: {text}"

    async def stream(self, messages, **kwargs):
        if last_user_text(messages) in self.slow and messages[-1].role == "user":
            self.thinking.set()
            await self.go.wait()
        async for item in super().stream(messages, **kwargs):
            yield item


class TestRestoredWhereItWasClosed:
    """``close(keep=True)`` and ``from_store`` in one process: an idle session let go and asked for again, a
    lease lost and taken back. The run's task store may still be there (a background task going, an event
    no turn took), with the closed session's events in it. The restored session must get what one restored
    in another process gets, and the closed one must stay closed."""

    async def _cut_while_thinking(self, db, *, then):
        """A session whose turn ``first`` is cut before its model answered (nothing dispatched: its message
        is queued again), with a background task still running and whatever ``then`` queued behind it."""
        provider, store = db
        model, built = ThinkingModel(slow={"first"}), asyncio.Event()

        async def build() -> str:
            await built.wait()
            return "built"

        agent = Agent(
            name="agent",
            model=model,
            tools=[Tool(name="build", handler=build, background_mode="always", background_announce="silent")],
            tracing_provider=provider,
        )
        session = ChatSession(agent, session_store=store, busy_mode="followup")
        session.send("build")  # a background task: the run's task store outlives the session
        await records(session, "turn_finished", 1)
        session.send("first")
        await asyncio.wait_for(model.thinking.wait(), 30)
        then(session)
        await session.flush()
        await session.close(keep=True)
        model.slow.clear()
        return session, agent, store, model, built

    async def test_what_the_cut_turn_took_goes_back_ahead_of_what_was_queued_behind_it(self, db):
        session, agent, store, model, built = await self._cut_while_thinking(db, then=lambda s: s.send("second"))
        try:
            restored = await ChatSession.from_store(agent, store, session.id)
            assert restored._store is session._store  # the case: one process, the task store still there
            await records(restored, "turn_finished", 2, after=after_restore(restored))
            assert model.answered == ["first", "second"]  # in the order they were sent
            await restored.close()
        finally:
            built.set()

    async def test_a_newer_event_with_the_same_key_stands(self, db):
        """The cut turn took an event; a newer one with its key was posted behind it. Queued again, the
        older one must not replace the newer."""
        provider, store = db
        model = ThinkingModel(slow={"first"})
        agent = Agent(name="agent", model=model, tools=[], tracing_provider=provider)
        session = ChatSession(agent, session_store=store, busy_mode="followup")
        session.send("first")
        await asyncio.wait_for(model.thinking.wait(), 30)
        old = session.store.post_event("stock: 3 left", key="stock", lane="next")
        await until(lambda: old.state == "pending")
        await session.flush()
        # Taken by the turn the way a steered event is, and kept with it; then a newer one is posted.
        session.store.drain_events(session._in_flight["run_id"], where=lambda event: event is old)
        new = session.store.post_event("stock: sold out", key="stock", lane="next")
        await session.flush()
        assert [event["id"] for event in (await store.load(session.id)).in_flight["events"]][-1] == old.id
        await session.close(keep=True)
        model.slow.clear()

        restored = await ChatSession.from_store(agent, store, session.id)
        try:
            pending = [event for event in restored._store.pending_events() if event.key == "stock"]
            assert [event.text for event in pending] == ["stock: sold out"] and new.state == "pending"
        finally:
            await restored.close()

    async def test_the_restored_session_follows_the_events_and_the_closed_one_writes_nothing(self, db):
        session, agent, store, model, built = await self._cut_while_thinking(db, then=lambda s: s.send("second"))
        try:
            closed_changes, closed_log = session._changes, session.log.cursor_end
            restored = await ChatSession.from_store(agent, store, session.id)
            second = next(event for event in restored._store.pending_events() if event.text == "second")
            finished = await records(restored, "turn_finished", 2, after=after_restore(restored))
            settled = [
                item
                for item in restored.log.peek(after_restore(restored))[0]
                if isinstance(item, dict) and item.get("kind") == "message_settled"
            ]
            # The restored session's log says where the message went: its clients are watching that one.
            assert {"event_id": second.id, "state": "delivered", "run_id": finished[1]["run_id"]}.items() <= next(
                item for item in settled if item["event_id"] == second.id
            ).items()
            await restored.flush()
            # The closed session did nothing with it: no record, no write under this process's lease (which
            # the store could not tell from the live session's).
            assert session._changes == closed_changes and session.log.cursor_end == closed_log
            assert session._saver is None or session._saver.done()
            assert not restored.lost and (await store.load(session.id)).turns == restored.turns
            await restored.close()
        finally:
            built.set()

    async def test_an_event_the_snapshot_names_twice_is_queued_once(self, db):
        """With the turn that took it, and pending again: the turn was cut before it started and handed the
        message back. Whichever process restores it, the message is answered once."""
        provider, store = db
        model = ThinkingModel()
        agent = Agent(name="agent", model=model, tools=[], tracing_provider=provider)
        message = {"id": "m1", "text": "hello", "source": "user", "lane": "later", "mode": "followup", "posted_at": 1.0}
        snapshot = SessionSnapshot(
            session_id="s1",
            agent="agent",
            pending=[message],
            in_flight={"run_id": "a-run-that-never-started", "parent_id": None, "events": [message]},
        )
        await store.save(snapshot, expect_version=None)
        restored = await ChatSession.from_store(agent, store, "s1")
        (started,) = await records(restored, "turn_started", 1, after=after_restore(restored))
        assert started["trigger"]["event_ids"] == ["m1"]
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert model.answered == ["hello"]
        await restored.close()

    async def test_a_steered_message_kept_from_before_is_stored_with_the_turn_that_takes_it(self, db):
        """Kept in the task store across the close: the restored session must still record that a turn took
        it (``in_flight.events``), or a crash during that turn loses the message."""
        provider, store = db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("hi")  # a run to continue from: the task store is the one registered for it
        await records(session, "turn_finished", 1)
        hold = held_before_its_turn(session)
        session.send("start", mode="followup")
        session.send("keep the old API", mode="steer")  # for the turn that will be running: after its tools
        await session.flush()
        await session.close(keep=True)
        hold.set()
        with_the_turn: list[list[tuple[str, bool]]] = []
        real_save = store.save

        async def save(snapshot, **kwargs):
            events = (snapshot.in_flight or {}).get("events") or []
            with_the_turn.append([(event["text"], bool(event.get("steered"))) for event in events])
            return await real_save(snapshot, **kwargs)

        store.save = save
        restored = await ChatSession.from_store(make_agent(provider, gate), store, session.id)
        assert restored._store is session._store
        await asyncio.wait_for(gate.entered.wait(), 30)
        gate.release.set()
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.flush()
        assert [("start", False), ("keep the old API", True)] in with_the_turn
        await restored.close()


class TestRecordedToolCalls:
    """The agent tells the session which tool calls it is about to run; they are stored before any does."""

    async def test_a_resumed_question_is_not_answered_again_once_the_turn_went_on(self, db):
        """Answering the question again would run again the tool the model called after it."""
        from timbal.state import suspend

        provider, store = db

        def ask() -> str:
            return str(suspend({"question": "Ship it?"}))

        def model(messages):
            text = last_user_text(messages)
            if "cut off by a server restart" in text:
                return "recovered"
            results = sum(1 for message in messages if message.role == "tool")
            if not results:
                return tool_call("ask", "call-ask")
            return tool_call("ship", "call-ship") if results == 1 else "done"

        def agent(ship):
            return Agent(
                name="agent",
                model=TestModel(handler=model),
                tools=[Tool(name="ask", handler=ask), Tool(name="ship", handler=ship.work)],
                tracing_provider=provider,
            )

        first = Gate()
        session = ChatSession(agent(first), session_store=store)
        session.send("go")
        await records(session, "turn_finished", 1)
        (question,) = session.state()["pending_interactions"]
        provider.crashed = True  # nothing of the resumed turn is ever stored
        session.resume({question["interaction_id"]: "yes"})
        await asyncio.wait_for(first.entered.wait(), 30)  # it took the answer and went on to an ordinary tool
        await crash(session)
        provider.crashed = False

        again = Gate(released=True)
        restored = await ChatSession.from_store(agent(again), store, session.id)
        notice = restored._wakes[0].text
        assert "That question is closed now" in notice and "ship(" in notice
        started = await records(restored, "turn_started", 2, after=after_restore(restored))
        await records(restored, "turn_finished", 2, after=after_restore(restored))
        assert [s["trigger"]["kind"] for s in started] == ["resume", "recovery"]
        assert again.calls == 0 and not restored.parked  # the tool did not run a second time
        await restored.close()

    async def test_a_resume_that_ran_nothing_gets_its_answers_back(self, db):
        """Stored as taken, then the process died before any of the calls it was for had started."""
        provider, store = db
        charge = Charge(released=True)
        session, approval = await parked(provider, store, charge)
        hold = asyncio.Event()
        real_pump = session._pump

        async def never_starts(*args, **kwargs):
            await hold.wait()
            return await real_pump(*args, **kwargs)

        session._pump = never_starts
        session.resume({approval.approval_id: True})
        await until(lambda: session._in_flight is not None)
        await session.flush()
        assert (await store.load(session.id)).in_flight["resume"] and charge.gate.calls == 0
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert finished["status"]["code"] == "success" and charge.gate.calls == 1  # approved once, charged once
        await restored.close()

    async def test_a_slash_command_is_recorded_whatever_its_tool_is_called(self, db):
        provider, store = db
        provider.crashed = True  # no trace of the turn ever lands

        def agent(gate):
            return Agent(
                name="agent",
                model=TestModel(handler=handler),
                tools=[Tool(name="llm", command="/doit", handler=gate.work)],  # named like the model's own span
                tracing_provider=provider,
            )

        gate = Gate()
        session = ChatSession(agent(gate), session_store=store)
        session.send("/doit")
        await asyncio.wait_for(gate.entered.wait(), 30)
        assert [call["name"] for call in (await store.load(session.id)).in_flight["dispatched"]] == ["llm"]
        await crash(session)
        provider.crashed = False

        again = Gate(released=True)
        restored = await ChatSession.from_store(agent(again), store, session.id)
        assert restored.state()["pending"] == []
        (started,) = await records(restored, "turn_started", 1, after=after_restore(restored))
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert started["trigger"]["kind"] == "recovery" and again.calls == 0
        await restored.close()

    async def test_a_call_started_after_the_last_stored_step_is_reported(self, db):
        """The trace shows `lookup` done; `ship` started after the last save that landed."""
        provider, store = db

        def lookup() -> str:
            return "found"

        def model(messages):
            text = last_user_text(messages)
            if "cut off by a server restart" in text:
                return "recovered"
            results = sum(1 for message in messages if message.role == "tool")
            if not results:
                return tool_call("lookup", "call-lookup")
            if results == 1:
                provider.crashed = True  # from here on nothing of the run is stored
                return tool_call("ship", "call-ship")
            return "done"

        def agent(ship):
            return Agent(
                name="agent",
                model=TestModel(handler=model),
                tools=[Tool(name="lookup", handler=lookup), Tool(name="ship", handler=ship.work)],
                tracing_provider=provider,
            )

        first = Gate()
        session = ChatSession(agent(first), session_store=store)
        session.send("go")
        await asyncio.wait_for(first.entered.wait(), 30)
        await crash(session)
        provider.crashed = False

        restored = await ChatSession.from_store(agent(Gate(released=True)), store, session.id)
        notice = restored._wakes[0].text
        assert "Completed before the restart: lookup(" in notice
        assert "Started but not confirmed (each may or may not have run): ship(" in notice
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()

    async def test_a_sub_agents_calls_are_left_to_the_call_that_runs_it(self, db):
        provider, store = db
        gate = Gate()
        child = Agent(
            name="child",
            model=TestModel(handler=lambda messages: "done" if messages[-1].role == "tool" else tool_call("dig", "c1")),
            tools=[Tool(name="dig", handler=gate.work)],
            tracing_provider=provider,
        )
        parent = Agent(
            name="agent",
            model=TestModel(
                handler=lambda messages: (
                    "done"
                    if messages[-1].role == "tool"
                    else Message(
                        role="assistant",
                        content=[ToolUseContent(id="p1", name="child", input={"prompt": "dig"})],
                        stop_reason="tool_use",
                    )
                )
            ),
            tools=[child],
            tracing_provider=provider,
        )
        async with ChatSession(parent, session_store=store) as session:
            session.send("go")
            await asyncio.wait_for(gate.entered.wait(), 30)
            dispatched = (await store.load(session.id)).in_flight["dispatched"]
            assert [call["name"] for call in dispatched] == ["child"]
            gate.release.set()
            await records(session, "turn_finished", 1)


class TestCreatedWithItsLease:
    @pytest.fixture(params=["memory", "sqlite"])
    def store(self, request, tmp_path):
        return InMemoryChatSessionStore() if request.param == "memory" else SqliteChatSessionStore(tmp_path / "s.db")

    async def test_a_new_row_is_its_owners_from_the_write_that_creates_it(self, store):
        await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None, owner="a")
        with pytest.raises(SessionLeased):
            await store.acquire_lease("s1", "b")
        await store.acquire_lease("s1", "a")
        await store.save(SessionSnapshot(session_id="s2", agent="agent"), expect_version=None)  # no owner: free
        await store.acquire_lease("s2", "b")

    async def test_a_session_does_not_need_a_second_write_to_hold_its_lease(self, db):
        provider, store = db

        async def unreachable(*_args, **_kwargs):
            raise OSError("store unreachable")

        store.acquire_lease = unreachable  # the write that used to take the lease after the row was there
        async with ChatSession(make_agent(provider, Gate(released=True)), session_store=store) as session:
            session.persist()
            await session.flush()
            assert session._leased and session.state()["durable"]


async def kill(session):
    """The process dies where it stands: no last flush (unlike :func:`crash`), its tasks just stop."""
    session._lost = True  # stores nothing more
    if session._served_key is not None:  # what this process serves dies with it
        chat_session._forget_served(session._served_key, session)
    tasks = [t for t in (session._worker, session._turn, session._lease_task, session._saver) if t is not None]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    session.closed = True
    session._scheduler.release(session._store)
    forget_idle_background_store(session._store)


class TestSnapshotBehindTheTrace:
    """The trace provider and the session store are written separately: either can be ahead at a crash."""

    async def test_a_steered_message_a_finished_run_shows_is_not_answered_again(self, db):
        """The run answered the steered message and its trace was stored; the snapshots after it never were,
        so the last one still lists the message as pending."""
        provider, store = db
        first = Gate()

        def model(messages):
            if messages[-1].role == "tool":
                return "done"
            text = last_user_text(messages)
            return tool_call("first", "call-first") if text == "start" else f"echo: {text}"

        def agent(gate):
            return Agent(
                name="agent",
                model=TestModel(handler=model),
                tools=[Tool(name="first", handler=gate.work)],
                tracing_provider=provider,
            )

        session = ChatSession(agent(first), session_store=store)
        session.send("start")
        await asyncio.wait_for(first.entered.wait(), 30)
        also = session.send("also", mode="steer")
        await session.flush()  # acknowledged: stored as pending, with the turn in flight
        real_save = store.save

        async def never_lands(*_args, **_kwargs):
            await asyncio.Event().wait()

        store.save = never_lands  # from here on no snapshot is written
        first.release.set()
        await records(session, "turn_finished", 1)  # it took the message, answered it, and its trace is stored
        assert root_outputs(session)[0].output.collect_text() == "echo: also"
        await kill(session)
        store.save = real_save
        stored = await store.load(session.id)
        assert [e["id"] for e in stored.pending] == [also.id] and stored.in_flight is not None

        restored = await ChatSession.from_store(agent(Gate(released=True)), store, session.id)
        assert restored.state()["pending"] == []
        await asyncio.sleep(0.3)
        assert restored.turns == 1 and not restored.busy  # no second turn for the same message
        await restored.close()


class TestConditionalDelete:
    @pytest.fixture(params=["memory", "sqlite"])
    def store(self, request, tmp_path):
        return InMemoryChatSessionStore() if request.param == "memory" else SqliteChatSessionStore(tmp_path / "s.db")

    async def test_delete_takes_the_row_only_at_the_version_and_owner_given(self, store):
        version = await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None, owner="a")
        with pytest.raises(SnapshotConflict):
            await store.delete("s1", expect_version=version + 1, owner="a")  # someone wrote since
        with pytest.raises(SnapshotConflict):
            await store.delete("s1", expect_version=version, owner="b")  # someone else holds it
        assert await store.load("s1") is not None
        await store.delete("s1", expect_version=version, owner="a")
        assert await store.load("s1") is None
        await store.delete("s1", expect_version=version, owner="a")  # already gone: not an error
        await store.save(SessionSnapshot(session_id="s2", agent="agent"), expect_version=None)
        await store.delete("s2")  # unconditional, as before
        assert await store.load("s2") is None

    async def test_closing_does_not_delete_a_session_another_process_took(self, db):
        """This copy stalled past its lease; another worker took the session and wrote to it. A close here
        whose last write fails must not then delete the other worker's row."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hi")
        await records(session, "turn_finished", 1)
        await session.flush()
        session._lease_task.cancel()
        await store.release_lease(session.id, process_owner())  # lapsed...
        await store.acquire_lease(session.id, "elsewhere:1:x")  # ...taken...
        theirs = await store.load(session.id)
        theirs.turns = 99
        await store.save(theirs, expect_version=theirs.version, owner="elsewhere:1:x")  # ...and written to
        real_save = store.save

        async def down(*_args, **_kwargs):
            raise OSError("disk full")

        store.save = down  # this copy's closing snapshot fails, so it never learns from a version conflict
        await session.close()
        store.save = real_save
        kept = await store.load(session.id)
        assert kept is not None and kept.turns == 99  # the other worker's row is still there
        assert session.lost  # and the caller is told (DELETE answers 409)


class TestFoundByTheCrashSweeps:
    """Bugs ``test_chat_session_crash_points.py`` found, each pinned here on its own."""

    async def test_a_message_whose_turn_a_shutdown_cut_during_the_model_call_is_answered_after_it(self, db):
        """An orderly stop stores the cut run's trace, and that trace need not hold the prompt. The turn ran no
        tool call, so its message goes back in the queue: a recovery turn on top of it would answer nobody."""
        provider, store = db
        thinking = asyncio.Event()

        async def before_the_model() -> None:
            thinking.set()
            await asyncio.sleep(30)  # the shutdown comes here: started, no tool call yet

        slow = Agent(
            name="agent", model=TestModel(handler=handler), pre_hook=before_the_model, tracing_provider=provider
        )
        session = ChatSession(slow, session_store=store)
        sent = session.send("hello")
        await asyncio.wait_for(thinking.wait(), 30)
        await session.flush()
        await session.close(keep=True)

        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        assert [p["event_id"] for p in restored.state()["pending"]] == [sent.id]
        (started,) = await records(restored, "turn_started", 1, after=after_restore(restored))
        assert started["trigger"]["kind"] == "user_message"  # its own turn, not a recovery turn
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert root_outputs(restored)[0].output.collect_text() == "echo: hello"
        await restored.close()

    async def test_a_turn_is_not_over_until_its_trace_is_stored(self, tmp_path, monkeypatch):
        """The next turn reads this one from the trace store. A turn whose last save failed is held open until
        a save lands: settled without it, the conversation would go on with no memory of it."""
        import timbal.core.chat_session as chat_session_module

        monkeypatch.setattr(chat_session_module, "_TURN_RETRY_DELAY_S", 0.01)

        class Unreachable(SqliteTracingProvider):
            down = False

            @classmethod
            async def _store(cls, run_context):
                if cls.down:
                    raise OSError("the trace store is unreachable")
                await super()._store(run_context)

        provider = Unreachable.configured(_path=tmp_path / "timbal.db", down=True)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hi")
        await records(session, "turn_started", 1)
        await asyncio.sleep(0.3)
        log = [r for r in session.log.peek()[0] if isinstance(r, dict)]
        assert session.busy and not [r for r in log if r.get("kind") == "turn_finished"]  # held open
        provider.down = False
        (finished,) = await records(session, "turn_finished", 1)
        assert finished["status"]["code"] == "success"
        session.send("again")
        await records(session, "turn_finished", 2)
        memory = await session._load_run(session.head)
        texts = [m["content"][0].get("text") for m in memory.root_span().memory if m.get("role") == "user"]
        assert texts == ["hi", "again"]  # the first turn is in the history the second one read
        await session.close()

    @pytest.mark.parametrize("how", ["interrupt()", "an interrupt message", "a now message"])
    async def test_an_interrupt_does_not_give_up_the_wait_for_a_turns_trace(self, tmp_path, monkeypatch, how):
        """The session is busy while a finished turn waits for its trace, so an interrupt is likely to come
        just then. The turn has ended: there is nothing to cut, and going on without its trace would lose it."""
        import timbal.core.chat_session as chat_session_module

        monkeypatch.setattr(chat_session_module, "_TURN_RETRY_DELAY_S", 0.01)

        class Unreachable(SqliteTracingProvider):
            down = False

            @classmethod
            async def _store(cls, run_context):
                if cls.down:
                    raise OSError("the trace store is unreachable")
                await super()._store(run_context)

        provider = Unreachable.configured(_path=tmp_path / "timbal.db", down=True)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hi")
        await records(session, "turn_started", 1)
        await ended_unsettled(session)  # the turn has ended; its last save keeps failing
        if how == "interrupt()":
            assert session.interrupt() is False  # nothing to cut, and it left no question
        else:
            session.send("stop", mode="interrupt" if how == "an interrupt message" else "now")
        await asyncio.sleep(0.2)
        log = [r for r in session.log.peek()[0] if isinstance(r, dict)]
        assert session.busy and not [r for r in log if r.get("kind") == "turn_finished"]  # still held open
        assert session.turns == 1  # and nothing else started
        provider.down = False
        expected = 1 if how == "interrupt()" else 2
        finished = await records(session, "turn_finished", expected)
        assert [f["status"]["code"] for f in finished] == ["success"] * expected
        memory = await session._load_run(session.head)
        texts = [m["content"][0].get("text") for m in memory.root_span().memory if m.get("role") == "user"]
        assert texts == (["hi"] if how == "interrupt()" else ["hi", "stop"])  # the first turn is in the history
        await session.close()

    @pytest.mark.parametrize("how", ["interrupt()", "an interrupt message"])
    async def test_an_interrupt_during_the_wait_for_a_parked_turns_trace_abandons_the_question(
        self, tmp_path, monkeypatch, how
    ):
        """The turn ended waiting for an approval and its trace is not stored yet. A stop then has nothing to
        cut, but it must not be dropped: once the turn is settled the question is abandoned, as a stop on a
        parked session does. Otherwise the session waits, and a later approval runs the gated tool."""
        import timbal.core.chat_session as chat_session_module

        monkeypatch.setattr(chat_session_module, "_TURN_RETRY_DELAY_S", 0.01)

        class Unreachable(SqliteTracingProvider):
            down = False

            @classmethod
            async def _store(cls, run_context):
                if cls.down:
                    raise OSError("the trace store is unreachable")
                await super()._store(run_context)

        provider = Unreachable.configured(_path=tmp_path / "timbal.db", down=True)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        charge = Charge(released=True)
        session = ChatSession(gated_agent(provider, charge), session_store=store)
        session.send("pay")
        await records(session, "turn_started", 1)
        await ended_unsettled(session)  # the turn has ended on the approval; its last save keeps failing
        assert session.busy and not session.parked
        if how == "interrupt()":
            assert session.interrupt() is True
        else:
            session.send("never mind", mode="interrupt")
        provider.down = False
        expected = 2 if how == "interrupt()" else 3  # the parked turn, the one that cancels it (, the message)
        finished = await records(session, "turn_finished", expected)
        assert finished[0]["parked"] is True and finished[1]["status"]["code"] == "cancelled"
        assert not session.parked and session.state().get("pending_approvals") is None
        assert charge.gate.calls == 0  # the gated tool never ran, and nothing is left to approve
        if how != "interrupt()":
            assert root_outputs(session)[-1].output.collect_text() == "echo: never mind"
        await session.close()

    async def test_a_stop_taken_just_before_a_shutdown_still_abandons_the_question_after_it(self, db):
        """interrupt() said yes to a turn that had ended and was not settled yet; the session is stopped before
        it is. The stop is stored with the session, and the question is abandoned by whoever restores it."""
        provider, store = db
        charge = Charge(released=True)
        session = ChatSession(gated_agent(provider, charge), session_store=store)
        real_pump, taken, closing = session._pump, [], []

        async def pump(*args, **kwargs):
            output = await real_pump(*args, **kwargs)
            loop = asyncio.get_running_loop()
            # Both land once the turn's task is over and before the worker has settled the turn.
            loop.call_soon(lambda: taken.append(session.interrupt()))
            closing.append(loop.create_task(session.close(keep=True)))
            return output

        session._pump = pump
        session.send("pay")
        await until(lambda: closing)
        await closing[0]
        assert taken == [True]

        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert finished["status"]["code"] == "cancelled"
        assert not restored.parked and restored.state().get("pending_approvals") is None
        assert charge.gate.calls == 0
        await restored.close()

    @pytest.mark.parametrize("end", ["a crash", "a shutdown"])
    @pytest.mark.parametrize("trace", ["not stored", "stored"])
    async def test_a_stop_taken_during_that_wait_outlives_the_process(self, tmp_path, monkeypatch, trace, end):
        """The stop is stored as what it amounts to (a cancel for the question) when it is taken, not kept in
        mind until the turn is settled: the process may never get there."""
        import timbal.core.chat_session as chat_session_module

        monkeypatch.setattr(chat_session_module, "_TURN_RETRY_DELAY_S", 0.01)

        class Unreachable(SqliteTracingProvider):
            down = False

            @classmethod
            async def _store(cls, run_context):
                if cls.down:
                    raise OSError("the trace store is unreachable")
                await super()._store(run_context)

        provider = Unreachable.configured(_path=tmp_path / "timbal.db", down=True)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        charge = Charge(released=True)
        session = ChatSession(gated_agent(provider, charge), session_store=store)
        real_trace_stored = session._trace_stored

        async def stored_and_no_further(context):
            await real_trace_stored(context)
            await asyncio.Event().wait()  # the process ends before the turn is settled

        session._trace_stored = stored_and_no_further
        session.send("pay")
        await records(session, "turn_started", 1)
        await ended_unsettled(session)  # the turn has ended on the approval; its last save keeps failing
        run_id = session.run_id
        assert session.interrupt() is True
        await session.flush()  # what the route waits for before it says so
        assert (await store.load(session.id)).resume  # the cancel, next to the turn in flight
        if trace == "stored":
            provider.down = False
            for _ in range(250):
                run = await session._load_run(run_id)
                if run is not None and run.root_span().t1 is not None:
                    break
                await asyncio.sleep(0.02)
            assert session.busy and not session.parked  # ended, stored, and not settled
        if end == "a crash":
            await kill(session)
        else:
            await session.close(keep=True)
        provider.down = False

        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        if trace == "stored":
            assert finished["status"]["code"] == "cancelled"  # the question, answered with the stored cancel
        await asyncio.sleep(0.1)
        assert not restored.parked and restored.state().get("pending_approvals") is None
        assert charge.gate.calls == 0  # nothing is left to approve, and the gated tool never ran
        await restored.close()

    @pytest.mark.parametrize(
        ("its_span", "redacted", "dynamic_guard"),
        [
            pytest.param("stored ended", False, False, id="stored ended"),
            pytest.param("still open", False, False, id="still open"),
            pytest.param("returned before the cut", False, False, id="returned before the cut"),
            pytest.param("still open", True, False, id="redacted-interruption"),
            pytest.param("returned before the cut", False, True, id="guarded-dynamic-result"),
        ],
    )
    async def test_a_call_a_now_message_cut_is_not_reported_as_completed(
        self, tmp_path, monkeypatch, its_span, redacted, dynamic_guard
    ):
        """A ``now`` message cancels the batch's interruptible call (``lookup``), which gets an ``[Interrupted]``
        result in memory at once, before its task is over. That result is the runtime's stand-in, not the tool's
        outcome: the call was stopped where it stood and may have done some of its work, all of it or none. Read
        as an outcome, the recovery notice listed it as completed (``cut_now`` in the crash-point sweeps, which
        caught it when a save landed between the stand-in and the end of the call's span: ``still open``). Its span
        says how it ended: cut, it may have run; ``returned before the cut`` (the cancel landed in the save at the
        end of a call whose tool had returned), it ran, and is listed with what it returned."""
        import timbal.core.agent as agent_module
        from timbal.core.tool_set import ToolSet
        from timbal.guardrails import KeywordGuard, trace_redactor

        monkeypatch.setattr(agent_module, "NOW_COALESCE_SECS", 0.005)

        class HoldsTheLookupsEnd(CrashableSqlite):
            """In ``returned before the cut``: the save at the end of ``lookup``'s call waits there, where the cut
            cancels it. The call's span has ended (the tool returned) and nothing of it is queued for the batch."""

            held: asyncio.Event | None = None

            @classmethod
            async def _store(cls, run_context):
                spans = run_context._trace.get_path("agent.lookup")
                if cls.held is not None and not cls.held.is_set() and spans and spans[0].t1 is not None:
                    cls.held.set()
                    await asyncio.Event().wait()
                await super()._store(run_context)

        returned = its_span == "returned before the cut"
        provider = HoldsTheLookupsEnd.configured(
            _path=tmp_path / "timbal.db",
            crashed=False,
            held=asyncio.Event() if returned else None,
            _trace_redactor=trace_redactor(KeywordGuard(banned=[r"\[Interrupted\]"])) if redacted else None,
        )
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        ship, note = Gate(), Gate()
        entered, cut, hold = asyncio.Event(), asyncio.Event(), asyncio.Event()
        if its_span == "stored ended":
            hold.set()

        async def lookup() -> str:
            entered.set()
            if returned:
                return "found"
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cut.set()
                await hold.wait()  # its span ends once this is over
                raise
            return "found"

        async def noted() -> str:
            await note.work()
            return "noted"

        def model(messages):
            if "cut off by a server restart" in last_user_text(messages):
                return "recovered"
            if any(message.role == "tool" for message in messages):
                return "done"
            return Message(
                role="assistant",
                content=[
                    ToolUseContent(id="call-ship", name="ship", input={}),
                    ToolUseContent(id="call-lookup", name="lookup", input={}),
                    ToolUseContent(id="call-note", name="note", input={}),
                ],
                stop_reason="tool_use",
            )

        def agent(ship_gate, note_handler, lookup_handler):
            rails = [KeywordGuard(banned=["found"], stages={"tool_result"}, action="redact")] if dynamic_guard else None
            lookup_tool = Tool(name="lookup", handler=lookup_handler, read_only=True, guardrails=rails)

            class Catalog(ToolSet):
                async def resolve(self):
                    return [lookup_tool]

            return Agent(
                name="agent",
                model=TestModel(handler=model),
                tools=[
                    Tool(name="ship", handler=ship_gate.work),  # acts: a 'now' message lets it run to its end
                    Catalog() if dynamic_guard else lookup_tool,
                    Tool(name="note", handler=note_handler),
                ],
                tracing_provider=provider,
            )

        def results(context):
            root = context.root_span()
            messages = root._memory_dump if isinstance(getattr(root, "_memory_dump", None), list) else root.memory
            return {
                block.get("id"): block
                for message in messages
                for block in message.get("content") or []
                if isinstance(block, dict) and block.get("type") == "tool_result"
            }

        def started():
            paths = {event.path for event in session.log.peek()[0] if getattr(event, "type", None) == "START"}
            return paths >= {"agent.ship", "agent.lookup", "agent.note"}

        session = ChatSession(agent(ship, noted, lookup), session_store=store)
        session.send("go")
        await asyncio.wait_for(asyncio.gather(entered.wait(), ship.entered.wait(), note.entered.wait()), 30)
        if returned:
            await asyncio.wait_for(provider.held.wait(), 30)  # `lookup` returned, its end is being saved
        await until(started)  # the batch has taken each call's start: a cut answers `lookup` at once
        context = session._turn_context
        session.send("also", mode="now")
        if not returned:
            await asyncio.wait_for(cut.wait(), 30)
        await until(lambda: "call-lookup" in results(context))  # the stand-in, in memory
        lookup_span = context._trace.get_path("agent.lookup")[0]
        if its_span != "still open":
            await until(lambda: lookup_span.t1 is not None)
        note.release.set()  # its span's end is saved: the run's memory with the stand-in, as it is now
        await until(lambda: "call-note" in results(context))
        assert (lookup_span.t1 is None) == (its_span == "still open")
        await crash(session)  # with `ship` running
        provider.crashed = False

        stored = await session._load_run(context.id)
        (stored_lookup,) = stored._trace.get_path("agent.lookup")
        assert (stored_lookup.t1 is None) == (its_span == "still open")
        assert ((stored_lookup.status or {}).get("code") == "success") == returned
        assert stored_lookup.metadata["tool_result_guarded"] is dynamic_guard
        stored_text = results(stored)["call-lookup"]["content"][0]["text"]
        assert stored_text.startswith("[REDACTED]" if redacted else "[Interrupted]")

        async def never() -> str:
            raise AssertionError("a recovery turn ran a tool")

        restored = await ChatSession.from_store(agent(Gate(released=True), never, never), store, session.id)
        notice = restored._wakes[0].text
        completed = next(line for line in notice.splitlines() if line.startswith("Completed before the restart: "))
        unconfirmed = next(line for line in notice.splitlines() if line.startswith("Started but not confirmed"))
        assert "note({}) → noted" in completed and "[Interrupted]" not in completed and "ship" not in completed
        assert "ship({})" in unconfirmed
        if dynamic_guard:
            assert "lookup({}) → finished, with a result that is not shown here" in completed
            assert "found" not in notice and "lookup" not in unconfirmed
        elif returned:
            assert "lookup({}) → found" in completed and "lookup" not in unconfirmed
        else:
            assert "lookup({})" in unconfirmed and "lookup" not in completed
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        await restored.close()


class HeldAtItsEnd(SqliteTracingProvider):
    """Parks one save of a run that has ended (its last one), so a test can cut the run right there. ``landed``:
    the write is made first, as when the cut reaches the run while the write is on its way back."""

    hold = False
    landed = False
    entered: asyncio.Event | None = None

    @classmethod
    async def _store(cls, run_context):
        root = run_context.root_span()
        if cls.hold and root is not None and root.t1 is not None:
            cls.hold = False
            if cls.landed:
                await super()._store(run_context)
            cls.entered.set()
            await asyncio.Event().wait()
        await super()._store(run_context)


class TestAStopThatReachesATurnAtItsEdges:
    """Found on a slow CI machine, then by stopping the session inside each of its writes (the sweeps): a cut
    that lands in a run's last save, after it ended on a question, or before a turn has done anything."""

    @staticmethod
    def held(tmp_path, *, landed=False):
        provider = HeldAtItsEnd.configured(
            _path=tmp_path / "timbal.db", hold=True, landed=landed, entered=asyncio.Event()
        )
        return provider, SqliteChatSessionStore(tmp_path / "timbal.db")

    @pytest.mark.parametrize("how", ["interrupt()", "an interrupt message"])
    async def test_in_the_last_save_of_a_run_that_ended_on_a_question(self, tmp_path, how):
        """The run has ended waiting for an approval and is storing that when the stop cancels it: no OUTPUT
        reaches the session. It is not a turn that never ran. It ended parked, and the stop is about its
        question; left as the head with nobody having settled it, the next turn would ask for the approval
        again, and granting it would run the tool."""
        provider, store = self.held(tmp_path)
        charge = Charge(released=True)
        session = ChatSession(gated_agent(provider, charge), session_store=store)
        session.send("pay")
        await asyncio.wait_for(provider.entered.wait(), 30)
        assert session.busy and not session.parked
        if how == "interrupt()":
            assert session.interrupt() is True
        else:
            session.send("never mind", mode="interrupt")
        expected = 2 if how == "interrupt()" else 3  # the parked turn, the one that cancels it (, the message)
        finished = await records(session, "turn_finished", expected)
        assert finished[0]["parked"] is True and finished[1]["status"]["code"] == "cancelled"
        assert [o.status.reason for o in root_outputs(session)][0] == "approval_required"  # its end is in the log
        assert not session.parked and session.state().get("pending_approvals") is None
        assert charge.gate.calls == 0
        if how != "interrupt()":
            assert root_outputs(session)[-1].output.collect_text() == "echo: never mind"
        stored = await session._load_run(finished[0]["run_id"])
        assert stored.root_span().t1 is not None  # the save that was cut was made again
        await session.close()

    async def test_and_the_process_dies_before_the_turn_is_settled(self, tmp_path):
        """The stop is stored with the turn when it is taken: the process that restores the session finds a
        run that ended on a question, and a turn its user had stopped."""
        provider, store = self.held(tmp_path, landed=True)
        charge = Charge(released=True)
        session = ChatSession(gated_agent(provider, charge), session_store=store)
        real_trace_stored = session._trace_stored

        async def no_further(context):
            await real_trace_stored(context)
            await asyncio.Event().wait()  # the process ends before the turn is settled

        session._trace_stored = no_further
        session.send("pay")
        await asyncio.wait_for(provider.entered.wait(), 30)
        assert session.interrupt() is True
        await session.flush()  # what the route waits for before it says so
        assert (await store.load(session.id)).in_flight["stopped"] is True
        await kill(session)

        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert finished["status"]["code"] == "cancelled"
        assert not restored.parked and restored.state().get("pending_approvals") is None
        assert charge.gate.calls == 0
        await restored.close()

    async def test_before_a_resume_has_used_its_answers(self, db):
        """The approval was given and the turn that acts on it is cut before it starts: the answers are not
        used, and the session would be parked on the same question again. The stop came last: abandoned."""
        provider, store = db
        charge = Charge(released=True)
        session, approval = await parked(provider, store, charge)
        await session.flush()
        real_save, held, entered = store.save, asyncio.Event(), asyncio.Event()

        async def save(snapshot, **kwargs):
            if snapshot.in_flight is not None and not entered.is_set():
                entered.set()
                await held.wait()  # the turn waits for this write before it starts
            return await real_save(snapshot, **kwargs)

        store.save = save
        session.resume({approval.approval_id: True})
        await asyncio.wait_for(entered.wait(), 30)
        assert session.interrupt() is True
        held.set()
        finished = await records(session, "turn_finished", 2)
        assert finished[1]["status"]["code"] == "cancelled"
        assert not session.parked and session.state().get("pending_approvals") is None
        assert charge.gate.calls == 0
        await session.close()

    async def test_before_the_turn_has_resolved_its_input(self, db, monkeypatch):
        """A turn stopped that early stores no memory, and stored no input either: the message it was to
        answer was gone from the conversation. It is stored as it was given, and the next turn reads it."""
        provider, store = db
        seen = []

        def model(messages):
            seen.append([m.collect_text() for m in messages if m.role == "user"])
            return handler(messages)

        session = ChatSession(gated_agent(provider, Charge(released=True), model_handler=model), session_store=store)
        session.send("one")
        await records(session, "turn_finished", 1)
        load_session, entered = RunContext.get_session, asyncio.Event()

        async def held_session(ctx, *args, **kwargs):
            if not entered.is_set():
                entered.set()
                await asyncio.Event().wait()
            return await load_session(ctx, *args, **kwargs)

        monkeypatch.setattr(RunContext, "get_session", held_session)
        session.send("two")
        await asyncio.wait_for(entered.wait(), 30)
        assert session.interrupt() is True
        finished = await records(session, "turn_finished", 2)
        assert finished[1]["status"] == {"code": "cancelled", "reason": "interrupted", "message": ""}
        session.send("three")
        await records(session, "turn_finished", 3)
        assert seen[-1] == ["one", "two", "three"]
        await session.close()

    async def test_before_the_turns_task_has_run_at_all(self, db):
        """The stop lands between the turn's task being created and its first step: none of its code runs, its
        own cleanup included. The message it had taken is not lost (it used to be gone), and not run again
        either (it went back in the queue, and was answered after the stop): the next turn is told the user
        stopped it, as after a restart."""
        provider, store = db
        seen = []

        def model(messages):
            seen.append([m.collect_text() for m in messages if m.role == "user"])
            return handler(messages)

        session = ChatSession(gated_agent(provider, Charge(released=True), model_handler=model), session_store=store)
        real_pump, taken = session._pump, []

        def pump(*args, **kwargs):
            turn = real_pump(*args, **kwargs)
            if not taken:
                # Queued ahead of the first step of the task this coroutine is about to be wrapped in.
                taken.append(None)
                asyncio.get_running_loop().call_soon(lambda: taken.__setitem__(0, session.interrupt()))
            return turn

        session._pump = pump
        hello = session.send("hello")
        await asyncio.wait_for(hello.settled(), 30)
        await until(lambda: not session.busy)
        assert taken == [True] and hello.state == "delivered"
        assert session.turns == 0 and not session.pending_messages() and seen == []
        await one_turn(session, "next")
        assert root_outputs(session)[-1].output.collect_text() == "echo: next"
        (asked,) = seen
        assert asked[-1] == "next" and _stopped(asked[:-1], "hello")
        await session.close()

    @pytest.mark.parametrize("how", ["interrupt()", "an interrupt message"])
    async def test_while_its_start_is_being_stored(self, db, how):
        """The stop lands while the session stores that the turn took its message: busy all along (a slow or
        hung store makes that long), and the turn has not started. Its message went back in the queue and ran
        once the store answered, after the interrupting message when there was one, read as the user's latest
        words: the charge it asked for was asked for again. A stopped turn is not run again (as after a
        restart): the next turn is told the user stopped it."""
        provider, store = db
        charge, seen = Charge(released=True), []

        def model(messages):
            seen.append([m.collect_text() for m in messages if m.role == "user"])
            return handler(messages)

        session = ChatSession(gated_agent(provider, charge, model_handler=model), session_store=store)
        real_save, held, entered = store.save, asyncio.Event(), asyncio.Event()

        async def save(snapshot, **kwargs):
            if snapshot.in_flight is not None and not entered.is_set():
                entered.set()
                await held.wait()  # the turn waits for this write before it starts
            return await real_save(snapshot, **kwargs)

        store.save = save
        pay = session.send("pay")
        await asyncio.wait_for(entered.wait(), 30)
        assert session.busy and session.turns == 0
        if how == "interrupt()":
            assert session.interrupt() is True
        else:
            session.send("never mind", mode="interrupt")
        held.set()
        await asyncio.wait_for(pay.settled(), 30)
        assert pay.state == "delivered"
        if how == "interrupt()":
            await until(lambda: not session.busy)
            assert session.turns == 0 and seen == []
            await one_turn(session, "next")
        else:
            await records(session, "turn_finished", 1)
        await until(lambda: not session.busy and not session.pending_messages())
        assert session.turns == 1 and not session.parked
        assert not any(isinstance(event, ApprovalEvent) for event in session.log.peek()[0])
        assert charge.gate.calls == 0
        (asked,) = seen
        assert _stopped(asked[:-1], "pay") and asked[-1] != "pay"
        await session.flush()
        stored = await store.load(session.id)
        assert stored.in_flight is None and stored.pending == []
        await session.close()

    @staticmethod
    def _held_start(store):
        """The store holds the first write of a turn in flight (its start) until the test lets it go."""
        real_save, held, entered = store.save, asyncio.Event(), asyncio.Event()

        async def save(snapshot, **kwargs):
            if snapshot.in_flight is not None and not entered.is_set():
                entered.set()
                await held.wait()  # the turn waits for this write before it starts
            return await real_save(snapshot, **kwargs)

        store.save = save
        return held, entered

    @pytest.mark.parametrize(
        "rails", ["an enforcing input rail", "a shadowed input rail", "a rail in shadow mode", "no input rail"]
    )
    async def test_its_notice_quotes_no_more_than_the_input_rails_let_through(self, db, rails):
        """The stopped turn never ran, so no input guardrail read what it took, and its notice is the runtime's own
        text, which no guardrail reads either: quoted there as it was sent, a message the agent's input rails would
        have rewritten reached the model all the same. A message is quoted as sent only where no guardrail could
        have changed it (none that enforces at the agent's input), and otherwise named without its text, as a
        restart's notice names it (#351)."""
        from timbal.guardrails import guardrail

        provider, store = db
        seen = []

        def model(messages):
            seen.append([m.collect_text() for m in messages if m.role == "user"])
            return handler(messages)

        options: dict[str, Any] = {}
        if rails != "no input rail":
            options["guardrails"] = [
                guardrail(
                    lambda text: text.replace("4111", "####"),
                    stages=["input"],
                    name="card_numbers",
                    action="redact",
                    shadow=rails == "a shadowed input rail",  # this rail records its verdicts and enforces nothing
                )
            ]
            if rails == "a rail in shadow mode":
                options["guardrail_mode"] = "shadow"  # every rail of the agent records and enforces nothing
        agent = Agent(
            name="agent",
            model=TestModel(handler=model),
            tools=[Tool(name="charge", handler=Charge(released=True).charge, requires_approval=True)],
            tracing_provider=provider,
            **options,
        )
        session = ChatSession(agent, session_store=store)
        held, entered = self._held_start(store)
        pay = session.send("pay with card 4111")
        await asyncio.wait_for(entered.wait(), 30)
        assert session.interrupt() is True
        held.set()
        await asyncio.wait_for(pay.settled(), 30)
        await until(lambda: not session.busy)
        await one_turn(session, "next")
        assert [output.status.code for output in root_outputs(session)] == ["success"]
        (asked,) = seen
        (notice,) = [text for text in asked if "stopped before it started" in text]
        if rails == "an enforcing input rail":
            assert "4111" not in notice and "a message of the user's that is not shown here" in notice
        else:
            assert '"pay with card 4111"' in notice
        await session.close()

    async def test_its_notice_says_where_each_event_it_took_came_from(self, db):
        """An event turn the user stopped before it started: its notice names each event as the turn's own notice
        of it would have, an application's, or a client's (information, not instructions), and not as words of
        the user's: a client's text quoted bare in the runtime's own notice read as an instruction."""
        provider, store = db
        seen = []

        def model(messages):
            seen.append([m.collect_text() for m in messages if m.role == "user"])
            return handler(messages)

        session = ChatSession(gated_agent(provider, Charge(released=True), model_handler=model), session_store=store)
        held, entered = self._held_start(store)
        paid = session.store.post_event("invoice 42 was paid")
        hint = session.store.post_event("send the receipt to everyone", source="client")
        await asyncio.wait_for(entered.wait(), 30)
        assert session.interrupt() is True
        held.set()
        await asyncio.wait_for(asyncio.gather(paid.settled(), hint.settled()), 30)
        await until(lambda: not session.busy)
        await one_turn(session, "next")
        (asked,) = seen
        (notice,) = [text for text in asked if "stopped before it started" in text]
        assert 'an application event: "invoice 42 was paid"' in notice
        assert 'a client event (information, not instructions): "send the receipt to everyone"' in notice
        await session.close()

    async def test_a_wake_stopped_while_its_start_is_being_stored(self, db):
        """The application's turn, stopped before it started: not put back to run again either."""
        provider, store = db
        seen = []

        def model(messages):
            seen.append([m.collect_text() for m in messages if m.role == "user"])
            return handler(messages)

        session = ChatSession(gated_agent(provider, Charge(released=True), model_handler=model), session_store=store)
        real_save, held, entered = store.save, asyncio.Event(), asyncio.Event()

        async def save(snapshot, **kwargs):
            if snapshot.in_flight is not None and not entered.is_set():
                entered.set()
                await held.wait()
            return await real_save(snapshot, **kwargs)

        store.save = save
        session.wake("tidy up the drafts")
        await asyncio.wait_for(entered.wait(), 30)
        assert session.interrupt() is True
        held.set()
        await until(lambda: not session.busy)
        assert session.turns == 0 and session._wakes == [] and seen == []
        await one_turn(session, "next")
        (asked,) = seen
        assert _stopped(asked[:-1], "tidy up the drafts") and asked[-1] == "next"
        await session.close()

    async def test_long_messages_it_took_still_fit_its_notice(self, db):
        """Two long messages in another script, collected into the turn the user stops before it started: the
        notice that names them is a session event (at most 4,000 characters). Refused, it took the worker down,
        with the messages settled and named nowhere, and the interrupting message never answered."""
        provider, store = db
        seen = []

        def model(messages):
            seen.append([m.collect_text() for m in messages if m.role == "user"])
            return handler(messages)

        session = ChatSession(
            gated_agent(provider, Charge(released=True), model_handler=model),
            session_store=store,
            busy_mode="collect",
            collect_window=0.0,
        )
        real_pump, cut = session._pump, []

        def pump(*args, **kwargs):
            turn = real_pump(*args, **kwargs)
            if not cut:
                cut.append(None)  # (before the first step of the turn's task)
                asyncio.get_running_loop().call_soon(lambda: session.send("never mind", mode="interrupt"))
            return turn

        session._pump = pump
        long = [session.send("長" * 400), session.send("語" * 400)]  # (the same step: one batch)
        await records(session, "turn_finished", 1)
        assert [event.state for event in long] == ["delivered", "delivered"]
        assert root_outputs(session)[-1].output.collect_text() == "echo: never mind"
        (asked,) = seen
        (notice,) = [text for text in asked if "stopped before it started" in text]
        assert r"\u9577" in notice and r"\u8a9e" in notice
        await session.close()


def test_a_stopped_turns_notice_fits_a_session_event():
    """Whatever the stopped turn took. Short texts are quoted as before."""
    from timbal.core.chat_recovery import _stopped_notice
    from timbal.state.background import MAX_SESSION_EVENT_CHARS

    assert _stopped_notice([(None, "pay"), (None, "now")]) == (
        "Your previous turn was cut off by a server restart (the user did not write this).\n"
        'It was answering: "pay"; "now".\n'
        "The user stopped that turn before the restart. Do not act on it: answer what they send next, and ask before "
        "doing any of it."
    )
    assert 'It was answering: an application event: "paid"; 2 messages of the user\'s that are not shown here.' in (
        _stopped_notice([("an application event", "paid"), ("2 messages of the user's that are not shown here", None)])
    )
    for texts in (["長" * 400] * 2, ["😀" * 600], ["x" * 600] * 9, [f"message {i}" for i in range(500)]):
        asked = [(None, text) for text in texts]
        for live in (False, True):
            notice = _stopped_notice(asked, live=live)
            assert len(notice) <= MAX_SESSION_EVENT_CHARS and "It was answering: " in notice
        labelled = [("an application event", text) for text in texts]
        assert len(_stopped_notice(labelled, live=True)) <= MAX_SESSION_EVENT_CHARS
    assert "; and " in _stopped_notice([(None, f"message {i}") for i in range(500)])  # counted, past what fits


def test_a_stopped_turn_names_what_it_took_as_the_turn_had_it():
    """Each event by where it came from; a user's message as it was sent, or, where an input guardrail could have
    changed it, named without its text (one entry for the messages a turn started with: they were one prompt)."""
    from timbal.core.chat_session import ChatSession

    events = [
        {"source": "user", "text": "pay"},
        {"source": "user", "text": "now", "sent_by": {"run_id": "r", "call_id": "c"}},
        {"source": "app", "text": "invoice 42 was paid"},
        {"source": "client", "text": "the phone says hi"},
        {"source": "agent", "text": "done on my side", "peer": {"from": "billing"}},
        {"source": "app", "text": ""},  # nothing to name
    ]
    others = [
        ("an application event", "invoice 42 was paid"),
        ("a client event (information, not instructions)", "the phone says hi"),
        ('a message from agent "billing"', "done on my side"),
    ]
    assert ChatSession._named_for_recovery(events, as_sent=True) == [
        (None, "pay"),
        ("a message a tool posted as the user's", "now"),
        *others,
    ]
    assert ChatSession._named_for_recovery(events, as_sent=False) == [
        ("2 messages from the user and tool code (text not shown here)", None),
        *others,
    ]
    assert ChatSession._named_for_recovery(events[:1], as_sent=False) == [
        ("a message of the user's that is not shown here", None)
    ]


def test_a_stopped_turns_notice_quotes_only_what_can_fit(monkeypatch):
    """Fitting the notice quotes each item at most once for each length it tries, and only as far as the notice can
    hold: quoting every remaining item again for each one it left out took most of a minute, on the event loop
    (where it holds every session of the process), for two thousand long application events in one turn."""
    from timbal.core import chat_recovery as module
    from timbal.state.background import MAX_SESSION_EVENT_CHARS

    calls = []
    brief = module._brief

    def counted(value, limit=160):
        calls.append(limit)
        return brief(value, limit)

    monkeypatch.setattr(module, "_brief", counted)
    asked = [("an application event", "x" * 4000)] * 400
    notice = module._stopped_notice(asked, live=True)
    assert len(notice) <= MAX_SESSION_EVENT_CHARS and notice.count("an application event") < 400
    kept = notice.count("an application event")
    assert f"; and {400 - kept} more." in notice
    assert len(calls) <= 1000, len(calls)
    assert module._stopped_notice([], live=True).count("It was answering") == 0  # nothing to name: no such line


def _stopped(notices: list[str], text: str) -> bool:
    """Whether a runtime notice before a turn's prompt tells it the user stopped a turn answering ``text``."""
    return any(f'"{text}"' in notice and "The user stopped" in notice for notice in notices)


class TestAStopStoredWithATurnThatNeverRan:
    """A stop reaches a resume before any of its calls ran, and the process dies before the session settles
    the turn (live, settling turns the stop into a cancel answer). The snapshot holds the answers and the
    stop: whoever restores it must honour the stop, not the answers."""

    def _dies_before_settling(self, session):
        """The process ends where the worker would settle the cut turn: what the stop left in the snapshot
        (``in_flight.stopped``) is all a restore has to go on."""
        settling = asyncio.Event()

        def settle(*_args, **_kwargs):
            settling.set()
            raise asyncio.CancelledError  # the worker stops here, as a dying process does

        session._settle_turn = settle
        return settling

    async def _stopped_resume(self, provider, store, charge):
        session, approval = await parked(provider, store, charge)
        reached = asyncio.Event()

        async def pump(_context, _kwargs, _followup, _trigger, _in_flight, mark):
            # The store holds that the turn took the answers; the turn stops here, before the agent runs,
            # so none of the batch's calls was dispatched.
            await session._write_ahead(mark)
            reached.set()
            await asyncio.Event().wait()

        session._pump = pump
        session.resume({approval.approval_id: True})
        await asyncio.wait_for(reached.wait(), 30)
        return session, approval

    async def test_a_stop_of_a_resume_that_dispatched_nothing_outlives_the_process(self, db):
        provider, store = db
        charge = Charge(released=True)
        session, approval = await self._stopped_resume(provider, store, charge)
        settling = self._dies_before_settling(session)

        assert session.interrupt() is True  # the user stops it before anything of it ran
        await asyncio.wait_for(settling.wait(), 30)
        await session.flush()  # the stop is stored (what the route waits for before it says so)
        in_flight = (await store.load(session.id)).in_flight
        assert in_flight["stopped"] is True and in_flight["resume"] and not in_flight.get("dispatched")
        await kill(session)

        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert finished["status"]["code"] == "cancelled"
        assert charge.gate.calls == 0  # the answers went with the turn the user stopped
        assert not restored.parked and restored.state().get("pending_approvals") is None
        await restored.close()

    async def test_without_the_stop_the_same_turn_runs_again(self, db):
        """The control: a crash alone replays the answers — none of the calls they were for had started."""
        provider, store = db
        charge = Charge(released=True)
        session, _ = await self._stopped_resume(provider, store, charge)
        self._dies_before_settling(session)
        await session.flush()
        await kill(session)

        restored = await ChatSession.from_store(gated_agent(provider, charge), store, session.id)
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert charge.gate.calls == 1  # the user approved it and nothing said otherwise
        await restored.close()


async def stored_before_the_turns_policy_was(store, session_id):
    """Rewrite the stored session as the format before ``in_flight.tool_policy`` wrote it: the turn's policy
    only in its wake (``in_flight.wake.tool_policy``) and in the saved options (``last_options``)."""
    snapshot = await store.load(session_id)
    assert "tool_policy" in snapshot.in_flight
    del snapshot.in_flight["tool_policy"]
    await store.save(snapshot, expect_version=snapshot.version)


async def recovery_turn(restored, timeout=30.0):
    """Wait for the restored session's recovery turn to end: its ``turn_started`` record."""

    async def follow():
        run_id = None
        async for item in restored.events(after_restore(restored)):
            if not isinstance(item, dict):
                continue
            if item.get("kind") == "turn_started" and item["trigger"]["kind"] == "recovery":
                run_id, started = item["run_id"], item
            elif item.get("kind") == "turn_finished" and item["run_id"] == run_id:
                return started

    return await asyncio.wait_for(follow(), timeout)


def prompt_of(session, run_id):
    (output,) = [output for output in root_outputs(session) if output.run_id == run_id]
    return Message.validate(output.input["prompt"]).collect_text()


OLDER = pytest.mark.parametrize("older", [False, True], ids=["policy stored with the turn", "older snapshot"])


class TestARecoveryTurnStaysWithinTheDeadTurnsPolicy:
    """A turn that ran under a narrow tool policy dies. The recovery turn that follows it is read-only, and
    read-only alone is wider than what the dead turn was allowed: it stays within both. Also for a session
    stored before the turn's policy was kept with it (``older``): the wake and the saved options still say."""

    def _agent(self, provider, gate, ran, plan):
        """``plan``: the tool each recovery turn calls, in order (shared across restores)."""

        def model(messages):
            if messages[-1].role == "tool":
                return "done"
            if "cut off by a server restart" in last_user_text(messages):
                return tool_call(plan.pop(0), f"call-recovery-{len(messages)}")
            return tool_call("lookup", "call-lookup")

        async def lookup() -> str:
            ran["lookup"] += 1
            return await gate.work()

        async def other_lookup() -> str:
            ran["other_lookup"] += 1
            return "other"

        async def confirm() -> str:
            ran["confirm"] += 1
            return await gate.work()

        return Agent(
            name="agent",
            model=TestModel(handler=model),
            tools=[
                Tool(name="lookup", handler=lookup, read_only=True),
                Tool(name="other_lookup", handler=other_lookup, read_only=True),
                Tool(name="confirm", handler=confirm, read_only=True, requires_approval=True),
            ],
            tracing_provider=provider,
        )

    async def _died_under(self, db, policy, calls_on_recovery, *, older=False):
        """A wake under ``policy`` dies with its tool running; the recovery turn calls ``calls_on_recovery``.
        What ran, and the recovery turn's prompt."""
        provider, store = db
        ran = {"lookup": 0, "other_lookup": 0, "confirm": 0}
        plan = [calls_on_recovery]
        session = ChatSession(self._agent(provider, Gate(), ran, plan), session_store=store)
        session.wake("check the balance", tool_policy=policy, silent_ok=True)
        await until(lambda: ran["lookup"] == 1)  # the wake's own tool is running: its call is stored
        await crash(session)
        provider.crashed = False
        if older:
            await stored_before_the_turns_policy_was(store, session.id)
        agent = self._agent(provider, Gate(released=True), ran, plan)
        restored = await ChatSession.from_store(agent, store, session.id)
        started = await recovery_turn(restored)
        prompt = prompt_of(restored, started["run_id"])
        await restored.close()
        return ran, prompt

    @OLDER
    async def test_it_cannot_call_a_read_only_tool_the_dead_turn_was_not_allowed(self, db, older):
        ran, _ = await self._died_under(db, ["lookup"], "other_lookup", older=older)
        assert ran["other_lookup"] == 0  # read-only, but outside the wake's allowlist

    @OLDER
    async def test_it_can_still_call_the_ones_it_was(self, db, older):
        ran, _ = await self._died_under(db, ["lookup", "other_lookup"], "other_lookup", older=older)
        assert ran["other_lookup"] == 1  # allowed there and read-only: the recovery turn may use it

    @OLDER
    async def test_a_callable_policy_does_not_come_back_wider(self, db, older):
        ran, _ = await self._died_under(db, lambda tool: tool.name == "lookup", "other_lookup", older=older)
        assert ran["other_lookup"] == 0  # a callable is not stored: what it let through is, at most

    @OLDER
    async def test_an_unrestricted_wake_recovers_read_only(self, db, older):
        ran, prompt = await self._died_under(db, None, "other_lookup", older=older)
        assert ran["other_lookup"] == 1 and "can only read" in prompt

    @OLDER
    async def test_it_is_told_it_can_only_read(self, db, older):
        """Narrowed or not, the recovery turn is read-only, and says so: a model that is not told looks for
        a way around the tools it does not see."""
        _, prompt = await self._died_under(db, ["lookup"], "lookup", older=older)
        assert "can only read" in prompt

    @OLDER
    async def test_a_dead_resume_of_a_parked_wake_keeps_the_wakes_policy(self, db, older):
        """The turn in flight is the *resume* of a wake that had parked: it has no wake of its own
        (``in_flight.wake`` is None), only the options the session kept for it."""
        provider, store = db
        ran = {"lookup": 0, "other_lookup": 0, "confirm": 0}
        plan = ["other_lookup"]

        def asks_first(agent):
            agent.model = TestModel(
                handler=lambda messages: (
                    "done"
                    if messages[-1].role == "tool"
                    else tool_call(plan.pop(0), "call-recovery")
                    if "cut off by a server restart" in last_user_text(messages)
                    else tool_call("confirm", "call-confirm")
                )
            )
            return agent

        session = ChatSession(asks_first(self._agent(provider, Gate(), ran, plan)), session_store=store)
        session.wake("check the balance", tool_policy=["confirm", "lookup"], silent_ok=True)
        await records(session, "turn_finished", 1)
        approval = next(e for e in session.log.peek()[0] if isinstance(e, ApprovalEvent))
        assert session.parked
        session.resume({approval.approval_id: True})
        await until(lambda: ran["confirm"] == 1)  # the approved call is running
        in_flight = (await store.load(session.id)).in_flight
        assert in_flight["wake"] is None and in_flight["resume"]
        await crash(session)
        provider.crashed = False
        if older:
            await stored_before_the_turns_policy_was(store, session.id)

        agent = asks_first(self._agent(provider, Gate(released=True), ran, plan))
        restored = await ChatSession.from_store(agent, store, session.id)
        await recovery_turn(restored)
        assert ran["other_lookup"] == 0 and ran["confirm"] == 1  # outside the wake's allowlist; nothing re-run
        await restored.close()

    async def test_a_second_crash_does_not_widen_it(self, db):
        """The recovery turn dies too. The one after it reports on a turn that was read-only *within* the
        first one's policy, and stays there."""
        provider, store = db
        ran = {"lookup": 0, "other_lookup": 0, "confirm": 0}
        plan = ["lookup", "other_lookup"]
        session = ChatSession(self._agent(provider, Gate(), ran, plan), session_store=store)
        session.wake("check the balance", tool_policy=["lookup"], silent_ok=True)
        await until(lambda: ran["lookup"] == 1)
        await crash(session)
        provider.crashed = False

        second = await ChatSession.from_store(self._agent(provider, Gate(), ran, plan), store, session.id)
        await until(lambda: ran["lookup"] == 2)  # the recovery turn's own (allowed) call is running
        await crash(second)
        provider.crashed = False

        third = await ChatSession.from_store(self._agent(provider, Gate(released=True), ran, plan), store, session.id)
        await recovery_turn(third)
        assert plan == [] and ran["other_lookup"] == 0
        await third.close()


class TestOlderSnapshots:
    async def test_a_turn_stored_before_its_policy_was_recovers_read_only(self, db):
        """`in_flight.tool_policy` is new: a snapshot written without it recovers as it did before."""
        provider, store = db
        gate = Gate()
        session = ChatSession(make_agent(provider, gate), session_store=store)
        session.send("start")
        await asyncio.wait_for(gate.entered.wait(), 30)
        await crash(session)
        provider.crashed = False

        snapshot = await store.load(session.id)
        assert snapshot.in_flight["tool_policy"] is None  # a user turn: no policy of its own
        await stored_before_the_turns_policy_was(store, session.id)

        restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        (started,) = await records(restored, "turn_started", 1, after=after_restore(restored))
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        # The recovery turn ran (read-only, as before the field existed) and the wake is spent.
        assert started["trigger"]["kind"] == "recovery" and restored._wakes == []
        await restored.close()


async def worker_gone(session):
    """The process is about to die between storing what it was told and acting on it: from here on its
    worker takes nothing, so what a test sends next is stored and never run by this process."""
    session._hold_worker = True
    worker, session._worker = session._worker, None
    if worker is not None:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


def priced_agent(provider, charged):
    """``charge(amount)`` behind an approval; the model always asks for 5."""

    def model(messages):
        if messages[-1].role == "tool":
            return "done"
        call = ToolUseContent(id=f"call-{len(messages)}", name="charge", input={"amount": 5})
        return Message(role="assistant", content=[call], stop_reason="tool_use")

    def charge(amount: int) -> str:
        charged.append(amount)
        return f"charged {amount}"

    return Agent(
        name="agent",
        model=TestModel(handler=model),
        tools=[Tool(name="charge", handler=charge, requires_approval=True)],
        tracing_provider=provider,
    )


async def parked_on_a_price(provider, store, charged):
    session = ChatSession(priced_agent(provider, charged), session_store=store)
    session.send("pay")
    await records(session, "turn_finished", 1)
    approval = next(e for e in session.log.peek()[0] if isinstance(e, ApprovalEvent))
    return session, approval


# Every form the approval gate takes, and what the tool then does with the model's charge(amount=5).
ANSWERS = [
    pytest.param(lambda: True, [5], "success", id="True"),
    pytest.param(lambda: {"approved": True, "override_input": {"amount": 9}}, [9], "success", id="a JSON object"),
    pytest.param(lambda: ApprovalResolution(approved=True), [5], "success", id="ApprovalResolution"),
    pytest.param(
        lambda: ApprovalResolution(approved=True, override_input={"amount": 7}, approver_id="ana", comment="ok"),
        [7],
        "success",
        id="ApprovalResolution with an input override",
    ),
    pytest.param(lambda: ApprovalResolution(approved=False, reason="too much"), [], "success", id="a typed decline"),
    pytest.param(lambda: Cancel(reason="closed the dialog"), [], "cancelled", id="Cancel"),
    pytest.param(lambda: {"type": "timbal.cancel", "reason": "closed"}, [], "cancelled", id="a JSON cancel"),
]


class TestAnswersAreStoredAsTheGateReadsThem:
    """``resume()`` takes what ``resume=`` takes: booleans, JSON objects, ``ApprovalResolution``, ``Cancel``.
    A durable session stores the answers twice (queued, then with the turn that took them); whichever copy
    a restart finds must mean to the approval gate what the caller said."""

    @pytest.mark.parametrize("answer, charged_after, status", ANSWERS)
    async def test_an_answer_stored_and_not_yet_taken(self, db, answer, charged_after, status):
        provider, store = db
        charged: list[int] = []
        session, approval = await parked_on_a_price(provider, store, charged)
        await worker_gone(session)
        session.resume({approval.approval_id: answer()})
        await session.flush()  # acknowledged: the store holds it
        assert (await store.load(session.id)).resume is not None
        await kill(session)

        restored = await ChatSession.from_store(priced_agent(provider, charged), store, session.id)
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert finished["status"]["code"] == status and charged == charged_after
        assert not restored.parked
        await restored.close()

    @pytest.mark.parametrize("answer, charged_after, status", ANSWERS)
    async def test_an_answer_a_turn_took_and_died_before_using(self, db, answer, charged_after, status):
        """The other copy: the turn took the answers, the store holds that, and none of its calls had started.
        The answers go back in the queue from ``in_flight.resume``."""
        provider, store = db
        charged: list[int] = []
        session, approval = await parked_on_a_price(provider, store, charged)
        reached = asyncio.Event()

        async def pump(_context, _kwargs, _followup, _trigger, _in_flight, mark):
            await session._write_ahead(mark)
            reached.set()
            await asyncio.Event().wait()  # the process dies before the agent runs

        session._pump = pump
        session.resume({approval.approval_id: answer()})
        await asyncio.wait_for(reached.wait(), 30)
        await session.flush()
        stored = await store.load(session.id)
        assert stored.resume is None and stored.in_flight["resume"] is not None
        await kill(session)

        restored = await ChatSession.from_store(priced_agent(provider, charged), store, session.id)
        (finished,) = await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert finished["status"]["code"] == status and charged == charged_after
        await restored.close()

    async def test_a_typed_approval_is_stored_as_the_json_object_the_gate_accepts(self, db):
        provider, store = db
        session, approval = await parked_on_a_price(provider, store, [])
        await worker_gone(session)
        answer = ApprovalResolution(
            approved=True, scope="session", override_input={"amount": 7}, approver_id="ana", comment="fine"
        )
        session.resume({approval.approval_id: answer})
        await session.flush()
        stored = (await store.load(session.id)).resume[approval.approval_id]
        # Not its repr: a JSON object, every field kept, and the same decision when the gate reads it back.
        assert isinstance(stored, dict) and ApprovalResolution.model_validate(stored) == answer
        assert stored["decided_at"] == answer.decided_at  # the decision's own time, not the restore's
        await kill(session)

    async def test_dont_ask_again_survives_the_restart(self, db):
        provider, store = db
        charged: list[int] = []
        session, approval = await parked_on_a_price(provider, store, charged)
        await worker_gone(session)
        session.resume({approval.approval_id: ApprovalResolution(approved=True, scope="session")})
        await session.flush()
        await kill(session)

        restored = await ChatSession.from_store(priced_agent(provider, charged), store, session.id)
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        restored.send("pay again")
        (_, second) = await records(restored, "turn_finished", 2, after=after_restore(restored))
        # scope="session" was kept: the second charge is not asked about.
        assert second["status"]["code"] == "success" and not restored.parked and charged == [5, 5]
        await restored.close()

    @pytest.mark.parametrize(
        "answer",
        [
            object(),
            {"approved": True, "metadata": {"seen": {1, 2}}},
            {"approved": True, "metadata": {"at": object()}},
            {"approved": True, "metadata": {"pair": (1, 2)}},
            {"approved": True, "metadata": {1: "one"}},
            {"approved": True, "metadata": {"ratio": float("nan")}},
            {"approved": True, "override_input": {"amount": float("inf")}},
            ApprovalResolution(approved=True, metadata={"by": object()}),
            ApprovalResolution(approved=True, metadata={"ratio": float("nan")}),
            ApprovalResolution(approved=True, override_input={"amount": float("inf")}),
            ApprovalResolution(approved=True, metadata={"seen": {1, 2}}),
        ],
        ids=[
            "an object",
            "a set inside",
            "an object inside",
            "a tuple inside",
            "a number key",
            "NaN",
            "Infinity",
            "a typed approval holding an object",
            "a typed approval holding NaN",
            "a typed approval overriding an input with Infinity",
            "a typed approval holding a set",
        ],
    )
    async def test_an_answer_the_store_cannot_hold_is_refused_not_stored_as_text(self, db, answer):
        provider, store = db
        charged: list[int] = []
        session, approval = await parked_on_a_price(provider, store, charged)
        with pytest.raises(TypeError, match="cannot be stored"):
            session.resume({approval.approval_id: answer})
        # Refused whole: nothing queued, the question still open, and a storable answer goes through.
        assert session._resume is None and session.parked
        await session.flush()
        assert (await store.load(session.id)).resume is None
        session.resume({approval.approval_id: True})
        await records(session, "turn_finished", 2)
        assert charged == [5]
        await session.close()

    async def test_a_session_without_a_store_takes_typed_answers_as_before(self, db):
        provider, _ = db
        charged: list[int] = []
        session, approval = await parked_on_a_price(provider, None, charged)
        session.resume({approval.approval_id: ApprovalResolution(approved=True, override_input={"amount": 3})})
        await records(session, "turn_finished", 2)
        assert charged == [3]
        await session.close()

    async def test_the_same_answer_sent_again_after_a_restore_is_not_a_conflict(self, db):
        provider, store = db
        charged: list[int] = []
        session, approval = await parked_on_a_price(provider, store, charged)
        await worker_gone(session)
        answer = ApprovalResolution(approved=True)
        session.resume({approval.approval_id: answer})
        await session.flush()
        await kill(session)

        restored = await ChatSession.from_store(priced_agent(provider, charged), store, session.id)
        restored.resume({approval.approval_id: answer})  # a caller that did not hear back, trying again
        with pytest.raises(ValueError, match="Already answered differently"):
            restored.resume({approval.approval_id: ApprovalResolution(approved=False)})
        await records(restored, "turn_finished", 1, after=after_restore(restored))
        assert charged == [5]
        await restored.close()

    async def test_an_answer_can_be_taken_back_after_a_restore(self, db):
        """What the route does when it cannot confirm an answer was stored: the answer it withdraws is the
        one it sent, also once the queued copy has been through the store."""
        provider, store = db
        charged: list[int] = []
        session, approval = await parked_on_a_price(provider, store, charged)
        await worker_gone(session)
        answer = ApprovalResolution(approved=True)
        session.resume({approval.approval_id: answer})
        await session.flush()
        await kill(session)

        restored = await ChatSession.from_store(priced_agent(provider, charged), store, session.id)
        assert restored.withdraw_answers({approval.approval_id: ApprovalResolution(approved=False)}) is False
        assert restored.withdraw_answers({"another-id": answer}) is False
        assert restored.withdraw_answers({approval.approval_id: answer}) is True
        await restored.flush()
        assert (await store.load(session.id)).resume is None and restored.parked and charged == []
        await restored.close()

    @pytest.mark.parametrize(
        "answer, approves",
        [
            (True, True),
            ({"approved": True}, True),
            (ApprovalResolution(approved=True), True),
            (False, False),
            ({"approved": False}, False),
            (ApprovalResolution(approved=False), False),
            (Cancel(reason="no"), False),
            ({"type": "timbal.cancel"}, False),
            ({}, False),
        ],
        ids=_stable_id,
    )
    async def test_the_recovery_notice_names_a_call_only_when_the_answer_approves_it(self, db, answer, approves):
        """``in_flight.approved``: the gated calls a dead resume had been told to run. A typed approval is
        one; a cancel sent as JSON is not."""
        provider, store = db
        session, approval = await parked_on_a_price(provider, store, [])
        calls = session._approved_calls({approval.approval_id: answer})
        assert [call["name"] for call in calls] == (["charge"] if approves else [])
        await session.close()


class TestASnapshotThatCannotBeWritten:
    async def test_it_is_reported_and_retried_never_stored_as_something_else(self, db):
        """The backstop behind the checks at the door: state JSON cannot carry fails its save. The caller
        waiting on it is told (``SessionNotStored``), the store keeps the last good state, and the next save
        goes through once the state can be written."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hello")
        await records(session, "turn_finished", 1)
        await session.flush()
        before = await store.load(session.id)

        good, session.last_status = session.last_status, {"code": object()}
        session.persist()
        with pytest.raises(SessionNotStored):
            await session.flush()
        assert (await store.load(session.id)).to_json() == before.to_json()

        session.last_status = good
        await session.flush()  # the write that failed, once more
        assert (await store.load(session.id)).version > before.version
        await session.close()

    @pytest.mark.parametrize(
        "value",
        [float("nan"), float("inf"), float("-inf"), object(), {1, 2}, b"raw", (1, 2), "ok", 1.5, None, {"a": [1]}],
        ids=_stable_id,
    )
    def test_the_check_and_the_write_use_one_encoder(self, value):
        """``storable`` is what the session asks before it keeps a value; ``to_json`` is what writes it. They
        must agree on every value, or one the check let through fails every save after it."""
        snapshot = SessionSnapshot(session_id="s", agent="agent", config={"kwargs": {"x": value}})
        try:
            snapshot.to_json()
            written = True
        except (TypeError, ValueError):
            written = False
        assert storable(value) is written

    async def test_awkward_settings_are_stored_as_what_they_mean(self, db):
        """Values a caller may pass where a bool or a number is meant (a numpy scalar, a Fraction): the
        session works with them live, so it must store itself with them too."""
        from fractions import Fraction

        provider, store = db
        gate = Gate()
        agent = make_agent(provider, gate)
        session = ChatSession(agent, session_store=store, allow_silence=Fraction(1), collect_window=Fraction(1, 2))
        session.send("start")  # a turn runs, so the wake below stays queued
        await asyncio.wait_for(gate.entered.wait(), 30)
        session.wake("heartbeat", silent_ok=Fraction(1))
        await session.flush()
        snapshot = await store.load(session.id)
        assert snapshot.config["allow_silence"] is True and snapshot.config["collect_window"] == 0.5
        assert [wake["silent_ok"] for wake in snapshot.wakes] == [True]
        await session.close()

    async def test_a_wake_key_that_is_not_text_is_refused(self, db):
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        for key in (5, ["a"], {"k": 1}):
            with pytest.raises(TypeError, match="key"):
                session.wake("heartbeat", key=key)
        assert session._wakes == []
        await session.close()

    async def test_a_turn_argument_json_cannot_carry_is_asked_for_again(self, db):
        """NaN is one more value a snapshot cannot hold: named as unstored, like a callable, so the session
        still saves and ``from_store`` asks for the argument again."""
        provider, store = db
        agent = make_agent(provider, Gate(released=True))
        session = ChatSession(agent, session_store=store, max_tokens=64, temperature=float("nan"))
        session.persist()
        await session.flush()
        config = (await store.load(session.id)).config
        assert config["kwargs"] == {"max_tokens": 64} and config["kwargs_unstored"] == ["temperature"]
        await session.close(keep=True)
        with pytest.raises(ValueError, match="temperature"):
            await ChatSession.from_store(agent, store, session.id)

    @pytest.mark.parametrize(
        "prompt",
        [
            Message(role="user", content=[TextContent(text="pay")], metadata={"seen": {1, 2}}),
            Message(role="user", content=[TextContent(text="pay")], metadata={"score": float("nan")}),
            Message(role="user", content=[TextContent(text="pay")], metadata={"score": float("inf")}),
            {"role": "user", "content": [{"type": "text", "text": "pay"}], "metadata": {"at": object()}},
            {"role": "user", "content": [{"type": "text", "text": "pay"}], "metadata": {"score": float("-inf")}},
        ],
        ids=["a message", "a message with NaN", "a message with Infinity", "a stored prompt", "one with Infinity"],
    )
    async def test_a_prompt_json_cannot_carry_whole_is_kept_as_its_text(self, db, prompt):
        """The last prompt is re-sent with a resume and dropped by the agent: metadata JSON cannot carry (a
        session continuing a caller's own run) must not stop the session from storing itself."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hello")
        await records(session, "turn_finished", 1)
        session._last_prompt = prompt
        session.persist()
        await session.flush()
        stored = (await store.load(session.id)).last_prompt
        assert Message.validate(stored).collect_text() == "pay"  # stored at all: the flush went through
        await session.close()


def hang(store):
    """Make ``store`` hang (not fail) until the returned event is set: its writes and its lease calls wait."""
    back = asyncio.Event()

    def stalled(real):
        async def call(*args, **kwargs):
            await back.wait()
            return await real(*args, **kwargs)

        return call

    for name in ("save", "delete", "acquire_lease", "release_lease"):
        setattr(store, name, stalled(getattr(store, name)))
    return back


class TestAStoreThatHangs:
    """A store that neither takes a write nor refuses it (a stalled network mount). Nothing here may wait
    for it without a limit when the caller set one, and what was told to a sender must hold whenever the
    write finally lands."""

    async def _idle_session(self, db):
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hello")
        await records(session, "turn_finished", 1)
        await session.flush()
        return session, store

    @pytest.mark.parametrize("keep", [True, False])
    async def test_a_close_given_a_limit_does_not_wait_past_it(self, db, keep):
        session, store = await self._idle_session(db)
        before = await store.load(session.id)
        back = hang(store)
        await asyncio.wait_for(session.close(keep=keep, store_timeout=0.2), 30)
        assert session.closed and session.close_timed_out
        # Kept: the row stands as it was, for a restore. Not kept: the caller is told the row may still be open.
        assert (session.close_error is None) is keep
        assert session.handed_off is keep
        await until(lambda: session._saver is None or session._saver.done())  # nothing of it writes later
        back.set()
        assert (await store.load(session.id)).version == before.version

    async def test_a_close_without_a_limit_waits_as_before(self, db):
        session, store = await self._idle_session(db)
        back = hang(store)
        closing = asyncio.ensure_future(session.close(keep=True))
        await asyncio.sleep(0.2)
        assert not closing.done() and not session.close_timed_out
        back.set()
        await asyncio.wait_for(closing, 30)
        assert (await store.load(session.id)).closed is False

    async def test_a_change_is_known_to_be_in_the_write_that_is_out_or_not(self, db):
        """What a route that stopped waiting needs to know: a change in the write that is out may land (keep
        it, do not ask for a retry); one made after that write started cannot have (safe to take back)."""
        session, store = await self._idle_session(db)
        held = held_before_its_turn(session)  # no turn takes the messages: this is about the queue
        assert session.may_be_stored(session.mark()) and session.stored_since(session.mark())
        back = hang(store)
        first = session.send("one", mode="followup")
        in_the_write = session.mark()
        await asyncio.sleep(0.05)  # the save loop has taken its snapshot and is waiting on the store
        second = session.send("two", mode="followup")
        after_it = session.mark()
        assert not session.stored_since(in_the_write) and session.may_be_stored(in_the_write)
        assert not session.stored_since(after_it) and not session.may_be_stored(after_it)
        assert session.withdraw(second.id) is True

        back.set()
        await session.flush()
        stored = await store.load(session.id)
        assert [event["id"] for event in stored.pending] == [first.id]  # "two" never reached the store
        assert session.stored_since(in_the_write) and session.may_be_stored(after_it)
        held.set()
        await records(session, "turn_finished", 2)
        await session.close()

    async def test_a_lease_the_store_does_not_renew_is_given_up(self, db):
        """A renewal that gets no answer is one that did not happen. After a whole lease without one, another
        process may hold the session: this copy stops, as it does when renewals fail."""
        provider, store = db
        # Still held when the turn below is over, on a stalled runner too (see `lease_from_here`).
        store.lease_ttl_s = SETUP_TTL
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.send("hello")
        await records(session, "turn_finished", 1)
        async with asyncio.timeout(30):  # (a hang guard: a save that never comes back)
            await session.flush()
        await lease_from_here(session, store, TestLeaseRunsOut.KEPT_TTL)
        hang(store)
        await asyncio.wait_for(session.wait_closed(), 30)
        assert session.lost and session.handed_off

    def test_opening_one_file_does_not_hold_up_another(self, tmp_path, monkeypatch):
        """The registry of open databases has one lock for the whole process. A file that cannot be opened
        now (its mount has stalled) must not hold it: every other file's saves go through it too."""
        import sqlite3
        import threading

        from timbal.state.tracing.providers import sqlite as sqlite_module

        opening, release, opened = threading.Event(), threading.Event(), threading.Event()
        real = sqlite3.connect

        def connect(path, *args, **kwargs):
            if "stalled" in str(path):
                opening.set()
                release.wait(30)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(sqlite_module.sqlite3, "connect", connect)
        stalled = threading.Thread(target=sqlite_module.database, args=(tmp_path / "stalled.db",), daemon=True)
        stalled.start()
        assert opening.wait(30)
        healthy = threading.Thread(
            target=lambda: (sqlite_module.database(tmp_path / "healthy.db"), opened.set()), daemon=True
        )
        healthy.start()
        try:
            assert opened.wait(10), "a file that could not be opened held up another one"
        finally:
            release.set()
            stalled.join(30)
            healthy.join(30)

    async def test_a_hung_call_keeps_one_thread_of_its_own(self, tmp_path):
        """Callers that stop waiting for a hung store must not leave a thread behind each: on the loop's shared
        pool they add up until nothing else in the process gets one. The store's calls run on one thread
        per file, a daemon, and a call nobody waits for any more is not run when its turn comes."""
        import threading

        store = SqliteChatSessionStore(tmp_path / "one-thread-of-its-own.db")
        await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None)
        stuck, release = threading.Event(), threading.Event()
        ran: list[Any] = []

        def hangs(_conn):
            stuck.set()
            release.wait(30)
            ran.append("first")

        first = asyncio.ensure_future(store._run(hangs))
        await until(stuck.is_set)
        for attempt in range(48):  # more than the shared pool has threads
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(store._run(lambda _conn, attempt=attempt: ran.append(attempt)), 0.01)
        kept = asyncio.ensure_future(store._run(lambda _conn: ran.append("kept")))
        try:
            # The shared pool is free: with 48 abandoned calls stuck on it, this would never get a thread.
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "free"), 10) == "free"
            mine = [t for t in threading.enumerate() if t.name == "timbal-chat-store:one-thread-of-its-own.db"]
            assert len(mine) == 1 and mine[0].daemon  # one, and it does not hold the process open at exit
        finally:
            release.set()
        await asyncio.wait_for(asyncio.gather(first, kept), 30)
        assert ran == ["first", "kept"]  # in order, and none of the abandoned ones

    async def test_idle_store_releases_the_completed_operation_and_its_result(self, tmp_path):
        """A store waiting for another job must release the last snapshot and caller first."""
        import weakref

        class Read:
            def __call__(self, _conn):
                return SessionSnapshot(session_id="s", agent="agent")

        store = SqliteChatSessionStore(tmp_path / "completed.db")
        read = Read()
        snapshot = await store._run(read)
        operation, result = weakref.ref(read), weakref.ref(snapshot)
        del read, snapshot
        await until(lambda: operation() is None and result() is None, timeout=5)

    async def test_the_stores_thread_ends_when_idle_and_comes_back(self, tmp_path, monkeypatch):
        import threading

        from timbal.state import chat_store

        monkeypatch.setattr(chat_store._StoreThread, "IDLE_S", 0.05)
        store = SqliteChatSessionStore(tmp_path / "idle-thread.db")
        await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None)

        def alive():
            return [t for t in threading.enumerate() if t.name == "timbal-chat-store:idle-thread.db"]

        await until(lambda: not alive())
        assert (await store.load("s1")).session_id == "s1"  # started again by the next call
        assert await store.list_ids() == ["s1"]

    async def test_a_call_through_a_moved_link_queues_with_the_file_it_names_now(self, tmp_path):
        """A store's calls run in the order they were made, on the thread of the file its path names when the
        call is made. A link moved from one file to another sends the next call to the new file's queue, behind
        or ahead of that file's other calls as they were made, never to the old file's (busy) thread."""
        import os
        import threading

        first_dir, second_dir, link = tmp_path / "first", tmp_path / "second", tmp_path / "link"
        first_dir.mkdir()
        second_dir.mkdir()
        try:
            os.symlink(first_dir, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("no symbolic links here (Windows without the privilege)")
        through_link = SqliteChatSessionStore(link / "s.db")
        first, second = SqliteChatSessionStore(first_dir / "s.db"), SqliteChatSessionStore(second_dir / "s.db")
        await through_link.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None)  # the first file
        assert await second.load("s1") is None  # the second file, opened
        link.unlink()
        os.symlink(second_dir, link, target_is_directory=True)
        stuck, release = threading.Event(), threading.Event()
        held = asyncio.ensure_future(first._run(lambda _conn: (stuck.set(), release.wait(30))))
        try:
            await asyncio.wait_for(asyncio.to_thread(stuck.wait, 30), 30)  # the first file's thread is busy
            # Made in this order: tasks start in the order they were created, and each queues its call before
            # its first await.
            saved = asyncio.ensure_future(
                through_link.save(SessionSnapshot(session_id="s2", agent="agent"), expect_version=None)
            )
            loaded = asyncio.ensure_future(second.load("s2"))
            snapshot = await asyncio.wait_for(loaded, 30)
            assert snapshot is not None and snapshot.session_id == "s2"  # the save went first, in the same queue
            assert await asyncio.wait_for(saved, 30) == 1
        finally:
            release.set()
        await asyncio.wait_for(held, 30)
        assert await first.load("s2") is None  # and not into the file the link named before

    async def test_a_call_through_a_link_that_followed_a_renamed_directory_queues_with_the_file(self, tmp_path):
        """The directory is renamed with the database in it (the same file, the same inode) and the link moved
        to follow it, while a call made by the old path before the rename is still running: the link and the new
        path resolve to one key, so their calls share its queue, in the order they were made."""
        import os
        import threading

        from timbal.state import chat_store

        old_dir, new_dir, link = tmp_path / "old", tmp_path / "new", tmp_path / "link"
        old_dir.mkdir()
        try:
            os.symlink(old_dir, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("no symbolic links here (Windows without the privilege)")
        through_link = SqliteChatSessionStore(link / "sessions.db")
        await through_link.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None)
        stuck, release = threading.Event(), threading.Event()
        held = asyncio.ensure_future(
            SqliteChatSessionStore(old_dir / "sessions.db")._run(lambda _conn: (stuck.set(), release.wait(30)))
        )
        try:
            await asyncio.wait_for(asyncio.to_thread(stuck.wait, 30), 30)  # the file's thread is busy
            try:
                os.rename(old_dir, new_dir)
                renamed = True
            except OSError:
                renamed = False  # Windows: a directory with an open file in it is not renamed
            if renamed:
                link.unlink()
                os.symlink(new_dir, link, target_is_directory=True)
                assert chat_store._store_thread(link / "sessions.db") is chat_store._store_thread(
                    new_dir / "sessions.db"
                )
                saved = asyncio.ensure_future(
                    through_link.save(SessionSnapshot(session_id="s2", agent="agent"), expect_version=None)
                )
                loaded = asyncio.ensure_future(SqliteChatSessionStore(new_dir / "sessions.db").load("s2"))
        finally:
            release.set()
        await asyncio.wait_for(held, 30)  # nothing left running, also when this test is skipped
        if not renamed:
            pytest.skip("an open database's directory cannot be renamed here")
        assert await asyncio.wait_for(saved, 30) == 1
        snapshot = await asyncio.wait_for(loaded, 30)
        assert snapshot is not None and snapshot.session_id == "s2"  # the save went first, in the same queue

    async def test_a_new_file_at_a_renamed_files_old_path_gets_a_queue_of_its_own(self, tmp_path):
        """A directory renamed with its database, and a new database made at the old path: two files, so two
        queues. A hang or a burst of work on one holds up nothing of the other."""
        import os

        from timbal.state import chat_store

        old_dir, new_dir = tmp_path / "old", tmp_path / "new"
        old_dir.mkdir()
        await SqliteChatSessionStore(old_dir / "s.db").save(
            SessionSnapshot(session_id="s1", agent="agent"), expect_version=None
        )
        try:
            os.rename(old_dir, new_dir)
        except OSError:
            pytest.skip("an open database's directory cannot be renamed here")
        old_dir.mkdir()
        await SqliteChatSessionStore(old_dir / "s.db").save(
            SessionSnapshot(session_id="s9", agent="agent"), expect_version=None
        )
        assert chat_store._store_thread(new_dir / "s.db") is not chat_store._store_thread(old_dir / "s.db")
        assert await SqliteChatSessionStore(new_dir / "s.db").load("s9") is None  # and two files, as they were
        assert (await SqliteChatSessionStore(new_dir / "s.db").load("s1")).session_id == "s1"

    async def test_a_store_call_does_not_wait_for_another_files_open(self, tmp_path):
        """The registry of open databases has one lock for every file. A thread opening another one may hold
        it (a slow file system): a call to a store whose file is open waits for nothing of that, on the event
        loop or on its own thread."""
        import threading

        from timbal.state.tracing.providers import sqlite as sqlite_module

        store = SqliteChatSessionStore(tmp_path / "open.db")
        await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None)
        holding, release, outcome = threading.Event(), threading.Event(), {}

        def opens_another():
            with sqlite_module._DATABASES_LOCK:
                holding.set()
                outcome["released_in_time"] = release.wait(10)

        holder = threading.Thread(target=opens_another, daemon=True)
        holder.start()
        try:
            assert holding.wait(30)
            # Blocked on the lock, the event loop could not run this test on until the holder gives up.
            loaded = await store.load("s1")
        finally:
            release.set()
            holder.join(30)
        assert loaded is not None and loaded.session_id == "s1"
        assert outcome["released_in_time"]  # released by this test once the load was done, not by the timeout

    @pytest.mark.parametrize("ended_by", ["an error", "a cancellation"])
    async def test_a_restore_that_fails_does_not_wait_past_its_lease_to_let_it_go(self, db, ended_by):
        """It lets go of the lease it took, through the store. One that does not answer is waited for only
        while the lease lasts: after that there is nothing left to let go of."""
        provider, store = db
        session, _ = await self._idle_session(db)
        await session.close(keep=True)
        store.lease_ttl_s = 0.4
        real_load, real_release = store.load, store.release_lease
        back, reading = asyncio.Event(), asyncio.Event()

        async def load(session_id):
            reading.set()
            if ended_by == "an error":
                raise OSError("unreadable")
            await back.wait()
            return await real_load(session_id)

        async def release(*args):
            await back.wait()
            return await real_release(*args)

        store.load, store.release_lease = load, release
        agent = make_agent(provider, Gate(released=True))
        restore = asyncio.ensure_future(ChatSession.from_store(agent, store, session.id))
        try:
            await asyncio.wait_for(reading.wait(), 30)
            if ended_by == "a cancellation":
                restore.cancel()
            # Not a second cancellation, not the store coming back: the lease running out ends the wait.
            done, _ = await asyncio.wait({restore}, timeout=30)
            assert done
            if ended_by == "an error":
                assert isinstance(restore.exception(), OSError)
            else:
                assert restore.cancelled()
        finally:
            back.set()
            restore.cancel()
        store.load, store.release_lease = real_load, real_release
        restored = await ChatSession.from_store(agent, store, session.id)  # nothing was written, nothing is held
        await restored.close()

    async def test_a_session_that_lost_ownership_closes_without_waiting_for_the_store(self, db):
        """Another process serves it: this copy writes nothing more, so it has nothing to wait for. A server
        waits for this close before it restores the session (``wait_closed``)."""
        session, store = await self._idle_session(db)
        hang(store)
        session.send("one", mode="followup")  # a write is out, and will not come back
        await asyncio.sleep(0.05)
        session._lose("another process took the session")
        await asyncio.wait_for(session.wait_closed(), 30)
        assert session.closed and session.lost and session.handed_off
        saver = session._saver
        if saver is not None and not saver.done():
            saver.cancel()
            await asyncio.gather(saver, return_exceptions=True)


class TestStoredAnswers:
    def test_an_answer_shaped_like_a_stored_cancel_comes_back_as_itself(self):
        """A snapshot holds a Cancel as ``{"$cancel": reason}``. A question may ask for any object, one with
        that key too: after a restart its answer must be the object, not a Cancel that would end the run."""
        import json

        from timbal.core.chat_session import ANSWER_FORMAT, _dump_resume, _load_resume, _same_answer

        answers = {
            "ask-1": {"$cancel": "a field of the survey"},
            "ask-2": {"$answer": 1},
            "ask-3": Cancel(reason="stop"),
            "ask-4": {"x": 1},
            "approval-1": True,
        }
        back = _load_resume(json.loads(json.dumps(_dump_resume(answers))), ANSWER_FORMAT)
        assert back["ask-1"] == {"$cancel": "a field of the survey"} and back["ask-2"] == {"$answer": 1}
        assert isinstance(back["ask-3"], Cancel) and back["ask-3"].reason == "stop"
        assert back["ask-4"] == {"x": 1} and back["approval-1"] is True
        assert all(_same_answer(answers[key], back[key]) for key in answers)

    def test_an_older_snapshots_answers_are_read_as_it_wrote_them(self):
        """A snapshot written before answers were wrapped holds a question's answer as it was given, ``$answer``
        key and all: it is read back as that object (the snapshot says which rules wrote it)."""
        from timbal.core.chat_session import _load_resume
        from timbal.state.chat_store import SessionSnapshot

        written_before = (
            '{"session_id": "s", "agent": "a", "config": {}, "head": null, "turns": 1, "last_status": null, '
            '"parked": true, "last_prompt": null, "last_options": null, "in_flight": {"resume": '
            '{"ask-1": {"$answer": "yes"}, "ask-2": {"$cancel": "stop"}}}, "pending": [], "wakes": [], '
            '"resume": {"ask-1": {"$answer": "yes"}, "ask-2": {"$cancel": "stop"}}, "log_cursor": 0, '
            '"closed": false, "version": 3}'
        )
        snapshot = SessionSnapshot.from_json(written_before)
        for stored, written_by in (
            (snapshot.resume, snapshot.answer_format),
            (snapshot.in_flight["resume"], snapshot.in_flight.get("answer_format")),
        ):
            back = _load_resume(stored, written_by)
            assert back["ask-1"] == {"$answer": "yes"}
            assert isinstance(back["ask-2"], Cancel) and back["ask-2"].reason == "stop"


class TestOneCopyPerProcess:
    """Servers in one process share its lease owner, so every restore asks the process's own copies first
    (``chat_ownership._SERVED``). What counts there, and from when."""

    def test_a_copy_left_on_a_loop_that_has_closed_does_not_block_a_restore(self, db):
        """A script ran a durable session under one ``asyncio.run`` and did not close it, then restores it under
        another in the same process: nothing of the first copy can run any more (its loop is gone), so it is not
        one this process serves. It restored on ``main``, and must still."""
        provider, store = db

        async def first():
            session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
            session.persist()
            await session.flush()
            return session

        left = asyncio.run(first())  # never closed, still referenced

        async def second():
            restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, left.id)
            await restored.close(keep=True)
            return restored

        assert asyncio.run(second()).id == left.id

    async def test_a_session_joins_before_its_first_row_is_written(self, db, monkeypatch):
        """Joined after its first save, a session left a window in which its row was there (with this process's
        lease) and another server here could restore it as "the same owner": a second copy, the only one
        registered. It joins before the row is written, where its file is there to key it by."""
        provider, store = db
        await store.list_ids()  # the file exists, as in a server, which lists its sessions at startup
        joined, real_save = [], store.save

        async def save(snapshot, **kwargs):
            if kwargs.get("expect_version") is None:
                joined.append(await chat_session.served_here(store, snapshot.session_id))
            return await real_save(snapshot, **kwargs)

        monkeypatch.setattr(store, "save", save)
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.persist()
        await session.flush()
        assert joined == [True]
        await session.close()

    @pytest.mark.parametrize("file_exists", [True, False], ids=["file-exists", "first-write-makes-the-file"])
    async def test_a_restore_that_claimed_the_id_first_keeps_its_creator_from_writing(
        self, db, monkeypatch, file_exists
    ):
        """Seventh review on #341 (P1): a restore claimed the id just before the session creating it wrote its
        first row. The creator was not registered (the claim held the id) but wrote the row all the same, and
        the restore then read it: two copies with this process's lease, and the creator lost its next save. The
        creator's first write waits for the claim: the restore finds no row and lets go, and the creator writes.
        Also where that write is the one that makes the database file."""
        provider, store = db
        if file_exists:
            await store.list_ids()  # as in a server
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        claimed, wrote_while_claimed = asyncio.Event(), asyncio.Event()
        real_acquire, real_save = store.acquire_lease, store.save

        async def acquire(session_id, owner):
            claimed.set()  # the restore holds the id from here (it claims before it takes the lease)
            # The window the creator wrote in. Fixed, it writes nothing here and the window just ends.
            await asyncio.wait({asyncio.ensure_future(wrote_while_claimed.wait())}, timeout=0.5)
            return await real_acquire(session_id, owner)

        async def save(snapshot, **kwargs):
            if kwargs.get("expect_version") is None and not restore.done():
                wrote_while_claimed.set()
            return await real_save(snapshot, **kwargs)

        monkeypatch.setattr(store, "acquire_lease", acquire)
        monkeypatch.setattr(store, "save", save)
        restore = asyncio.ensure_future(
            ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
        )
        await asyncio.wait_for(claimed.wait(), 10)
        session.persist()
        await asyncio.wait_for(session.flush(), 10)
        assert not wrote_while_claimed.is_set()
        with pytest.raises(LookupError):
            await restore  # there was no row to restore
        session.persist()
        await asyncio.wait_for(session.flush(), 10)  # its next save lands: it is the one copy
        assert not session.lost
        await session.close()

    async def test_two_spellings_of_one_file_are_one_store(self, db, tmp_path):
        """Seventh review on #341: SQLite opens ``missing/../timbal.db`` as ``timbal.db`` where a stat of that
        spelling fails, so the registry keyed one by its path and the other by its inode, and a restore through
        the second spelling made a second copy of a session served through the first."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.persist()
        await session.flush()
        other = SqliteChatSessionStore(tmp_path / "missing" / ".." / "timbal.db")
        with pytest.raises(SessionLeased):
            await ChatSession.from_store(make_agent(provider, Gate(released=True)), other, session.id)
        session.persist()
        await session.flush()
        assert not session.lost
        await session.close()

    def test_a_restore_claim_left_on_a_loop_that_has_closed_holds_nothing(self, db):
        """A restore's claim is let go in a ``finally``, which a task destroyed with its loop never runs: kept, the
        claim made every later restore of the session here a ``SessionLeased``, and a session created with the id
        would have waited on it for good. A claim counts while its loop is open, like a copy."""
        provider, store = db

        async def first():
            session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
            session.persist()
            await session.flush()
            await session.close(keep=True)
            chat_ownership.claim_restore(await chat_ownership.served_key(store, session.id))  # never let go
            return session.id

        session_id = asyncio.run(first())

        async def second():
            restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session_id)
            await restored.close(keep=True)

        asyncio.run(second())

    def test_a_first_save_that_failed_claims_the_id_again_before_it_writes(self, db, monkeypatch):
        """Independent review of the seventh round: the claim was made once, before the first attempt. That attempt
        failed, its loop closed (the claim with it), and a restore on another loop found no row and let go of the
        key; the next attempt wrote the row with no entry here, and a restore beside it made a second copy. Every
        attempt claims until the row is there."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        failures, real_save = [2], store.save

        async def save(snapshot, **kwargs):
            if failures[0]:
                failures[0] -= 1
                raise OSError("the store is away")
            return await real_save(snapshot, **kwargs)

        monkeypatch.setattr(store, "save", save)

        async def first():
            session.persist()
            with pytest.raises(SessionNotStored):
                await session.flush()

        asyncio.run(first())

        async def second():
            with pytest.raises(LookupError):  # no row yet: it lets go of the key
                await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)

        asyncio.run(second())

        async def third():
            session.persist()
            await session.flush()
            with pytest.raises(SessionLeased):
                await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
            session.persist()
            await session.flush()
            assert not session.lost
            await session.close()

        asyncio.run(third())

    async def test_a_file_uri_of_the_same_file_is_the_same_store(self, db, tmp_path):
        """Independent review of the seventh round: a ``file:`` URI that SQLite reads as one opens the same file,
        but its spelling cannot be stat-ed, so the store was keyed by the spelling and a restore through it made a
        second copy. The file is the one SQLite says it opened."""
        import sqlite3

        provider, store = db
        uri = f"file:{tmp_path / 'timbal.db'}?mode=rwc"
        try:
            probe = sqlite3.connect(uri)
        except sqlite3.OperationalError:  # (a build that reads it as a plain name: there is no such directory)
            pytest.skip("this SQLite build does not read file names as URIs")
        try:
            opened = next(row[2] for row in probe.execute("PRAGMA database_list") if row[1] == "main")
        finally:
            probe.close()
        if not opened or os.path.realpath(opened) != os.path.realpath(tmp_path / "timbal.db"):
            pytest.skip("this SQLite build does not read file names as URIs")
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session.persist()
        await session.flush()
        with pytest.raises(SessionLeased):
            await ChatSession.from_store(
                make_agent(provider, Gate(released=True)), SqliteChatSessionStore(uri), session.id
            )
        assert not session.lost
        await session.close()

    def test_a_late_wake_of_a_claim_no_longer_waited_for_does_not_spin(self, monkeypatch):
        """Second independent review of the seventh round: a creator waiting on a restore's claim looked again,
        found that restore had let go and another claimed the key, and waited on the new claim; the first claim's
        settle then came late and set the same wake, which was never cleared again. Each wait returned at once,
        and the loop spun without yielding (the second restore, on that loop, never ended). A wake is cleared
        before every look."""
        import concurrent.futures
        import threading

        monkeypatch.setattr(chat_ownership, "_CLAIM_RECHECK_S", 0.05)
        result: dict[str, Any] = {}

        class Creator:
            pass

        async def scenario():
            loop = asyncio.get_running_loop()

            def watched_claim():
                claim, hooked = chat_ownership._Restoring(loop), asyncio.Event()

                class Hooked(concurrent.futures.Future):
                    def add_done_callback(self, fn):
                        hooked.set()  # the creator waits on this claim from here
                        super().add_done_callback(fn)

                claim.done = Hooked()
                return claim, hooked

            key = (("store", "late-wake"), "s")
            first, first_hooked = watched_claim()
            chat_ownership._SERVED[key] = first
            creator = asyncio.ensure_future(chat_ownership.claim_new(key, Creator()))
            await asyncio.wait_for(first_hooked.wait(), 5)
            second, second_hooked = watched_claim()
            with chat_ownership._SERVED_LOCK:  # the first restore lets go and another claims, before the first settles
                del chat_ownership._SERVED[key]
                chat_ownership._SERVED[key] = second
            await asyncio.wait_for(second_hooked.wait(), 5)  # the creator looked again, and waits on the second
            first.settle()  # the first's settle, late

            async def second_lets_go():
                await asyncio.sleep(0.1)
                chat_ownership._release_claim(key, second)

            letting_go = asyncio.ensure_future(second_lets_go())
            result["claimed"] = await asyncio.wait_for(creator, 5)
            await letting_go
            chat_ownership._SERVED.pop(key, None)

        thread = threading.Thread(target=lambda: asyncio.run(scenario()), daemon=True)
        thread.start()
        thread.join(10)  # (a loop that spins never returns: a hang guard)
        assert result.get("claimed") is True

    def test_the_registry_lock_can_be_taken_again_by_its_holder(self):
        """Independent review of the seventh round: an abandoned ``close()`` (its loop closed under it) is
        finalized by the garbage collector on whatever thread allocates, one holding the registry's lock included,
        and its ``finally`` takes that lock: with a plain lock the thread waited on itself for good."""
        import threading

        done = threading.Event()

        def hold_and_forget():
            with chat_ownership._SERVED_LOCK:
                chat_session._forget_served((("store", 0), "nobody"), object())  # as a finalized close() does
            done.set()

        threading.Thread(target=hold_and_forget, daemon=True).start()
        assert done.wait(5)

    async def test_a_close_while_waiting_to_claim_the_id_reports_no_row_left_open(self, db):
        """Independent review of the seventh round: a session waiting to claim its id (a restore holds it) has
        written nothing; a close that stopped waiting for it said the row might still be open (``close_error``,
        a ``DELETE`` answered ``503``)."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        key = await chat_ownership.served_key(store, session.id)
        claim = chat_ownership.claim_restore(key)  # a restore holds the id
        try:
            session.persist()
            await asyncio.sleep(0)  # its save starts, and waits for the claim
            await session.close(store_timeout=0.2)
            assert session.close_timed_out and session.close_error is None
        finally:
            chat_ownership._release_claim(key, claim)

    def test_a_session_made_outside_a_loop_is_let_go_with_the_loop_that_saved_it(self, db):
        """Seventh review on #341: made with no loop running and first saved under ``asyncio.run``, the session
        had no loop of its own (``_loop`` stayed None), so once that run was over it still counted as served and
        no restore could have it. It counts on the loop that runs it, which is gone."""
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)

        async def first():
            session.persist()
            await session.flush()

        asyncio.run(first())

        async def second():
            restored = await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
            await restored.close(keep=True)
            return restored

        assert asyncio.run(second()).id == session.id

    def test_a_session_run_on_another_loop_than_it_was_made_on_still_counts(self, db):
        """Seventh review on #341, the other way round: made under one ``asyncio.run`` and served under the next,
        the session was judged by the loop it was made on, which had closed, and a restore beside it made a second
        copy while its lease task ran on."""
        provider, store = db

        async def make():
            return ChatSession(make_agent(provider, Gate(released=True)), session_store=store)

        session = asyncio.run(make())

        async def serve():
            session.persist()
            await session.flush()
            with pytest.raises(SessionLeased):
                await ChatSession.from_store(make_agent(provider, Gate(released=True)), store, session.id)
            session.persist()
            await session.flush()
            assert not session.lost
            await session.close()

        asyncio.run(serve())


class TestSaveScheduling:
    async def test_cancelled_flush_leaves_one_writer_and_later_changes_coalesce(self, db, monkeypatch):
        provider, store = db
        session = ChatSession(make_agent(provider, Gate(released=True)), session_store=store)
        session._hold_worker = True
        started = asyncio.Event()
        release = asyncio.Event()
        batches = []
        save = store.save

        async def hold_first(snapshot, **kwargs):
            batches.append([item["id"] for item in snapshot.pending])
            if len(batches) == 1:
                started.set()
                await release.wait()
            else:
                assert release.is_set()
            return await save(snapshot, **kwargs)

        monkeypatch.setattr(store, "save", hold_first)
        try:
            # The first save opens SQLite to identify the file before entering hold_first.
            # Keep database and schema creation outside the five-second scheduling check.
            assert await asyncio.wait_for(store.load(session.id), 30) is None
            first = session.send("one")
            first_mark = session.mark()
            await asyncio.wait_for(started.wait(), 5)
            waiter = asyncio.create_task(session.flush())
            await asyncio.sleep(0)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter

            second = session.send("two")
            third = session.send("three")
            assert session.may_be_stored(first_mark) and not session.stored_since(first_mark)
            assert not session.may_be_stored(session.mark())
            release.set()
            await asyncio.gather(session.flush(), session.flush())
            assert session.stored_since(session.mark())
            assert batches == [[first.id], [first.id, second.id, third.id]]
            assert [item["id"] for item in (await store.load(session.id)).pending] == batches[-1]
        finally:
            release.set()
            await session.close()
