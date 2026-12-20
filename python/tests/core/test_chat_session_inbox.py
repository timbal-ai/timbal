"""A durable ``ChatSession`` taking what other processes queued for it in its store's inbox (``ChatInbox.drain``): a
wake, the application's own trusted turn, sent to a worker not serving the session. Only wakes: an item of any other
kind (a user message, a message from another agent, a kind it does not know) or a body that is not an object is
refused, logged, acked with its key forgotten, and nothing of it is applied.

It applies each wake as the wake route would have, stores the session, and the item is acked: in that same save with
a store that ``acks_with_save`` (memory, SQLite), after it otherwise, when the snapshot's ``inbox_seen`` keeps an item
pulled again after a crash between the two from being applied twice."""

import asyncio
import sqlite3
import time

import pytest
from timbal import Agent, Tool
from timbal.core import chat_inbox
from timbal.core import chat_session as chat_session_module
from timbal.core.chat_session import ChatSession
from timbal.core.test_model import TestModel
from timbal.state import set_call_id, set_parent_call_id, set_run_context
from timbal.state.background import forget_idle_background_store
from timbal.state.chat_store import (
    MAX_INBOX_ITEMS,
    InMemoryChatSessionStore,
    SessionSnapshot,
    SqliteChatSessionStore,
    process_owner,
)
from timbal.state.tracing.providers import SqliteTracingProvider
from timbal.types.content import ToolUseContent
from timbal.types.message import Message

pytestmark = pytest.mark.usefixtures("loop_watchdog")


@pytest.fixture(autouse=True)
def isolated_context(monkeypatch):
    monkeypatch.setattr(chat_inbox, "_INBOX_RETRY_S", 0.01)
    set_run_context(None)
    set_call_id(None)
    set_parent_call_id(None)
    yield
    set_run_context(None)


class Gate:
    def __init__(self, *, released=False):
        self.entered, self.release = asyncio.Event(), asyncio.Event()
        if released:
            self.release.set()

    async def work(self) -> str:
        self.entered.set()
        await self.release.wait()
        return "worked"


def handler(messages):
    text = next((m.collect_text() for m in reversed(messages) if m.role == "user"), "")
    if messages[-1].role == "tool":
        return "done"
    if text == "start":
        return Message(
            role="assistant",
            content=[ToolUseContent(id=f"w{len(messages)}", name="work", input={})],
            stop_reason="tool_use",
        )
    return f"echo: {text.splitlines()[-1][:60]}"


def make_agent(provider, gate=None):
    gate = gate or Gate(released=True)
    return Agent(
        name="agent",
        model=TestModel(handler=handler),
        tools=[Tool(name="work", handler=gate.work)],
        tracing_provider=provider,
    )


def wake_body(text, *, key=None):
    """A wake as the wake route queues it. All tools and no silence note: its turn answers ``echo: <text>``."""
    return {"text": text, "key": key, "tool_policy": None, "silent_ok": False}


def woken(text):
    """The prompt of a wake turn for ``wake_body(text)``."""
    return f"{chat_session_module._WAKE_HEADER}\n\n{text}"


class AcksApart(SqliteChatSessionStore):
    """A store that acks with a call of its own after the save, as the platform's does."""

    acks_with_save = False


class OlderSqlite(SqliteChatSessionStore):
    """A subclass written before the inbox: its save takes no ``inbox_acked``."""

    async def save(self, snapshot, *, expect_version, owner=None):
        return await super().save(snapshot, expect_version=expect_version, owner=owner)


@pytest.fixture(params=["sqlite", "acks apart", "memory"])
def db(request, tmp_path):
    provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
    if request.param == "memory":
        return provider, InMemoryChatSessionStore()
    store_class = AcksApart if request.param == "acks apart" else SqliteChatSessionStore
    store = store_class(tmp_path / "timbal.db")
    store.inbox_poll_s = 0.01
    return provider, store


async def records(session, kind, count=1, timeout=30.0):  # a hang guard (slow runners stretch timers)
    found = []

    async def collect():
        async for item in session.events(0):
            if isinstance(item, dict) and item.get("kind") == kind:
                found.append(item)
                if len(found) >= count:
                    return

    await asyncio.wait_for(collect(), timeout)
    return found


def logged(session, kind):
    """Every record of ``kind`` in the session's log so far (no waiting)."""
    return [
        item
        for item in session.log.peek(session.log.forgotten_through)[0]
        if isinstance(item, dict) and item.get("kind") == kind
    ]


async def until(condition, timeout=30.0):
    async def poll():
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout)


async def acked(store, session_id, timeout=30.0):
    """Until nothing waits in the session's inbox (with a store that acks apart, the ack follows the save)."""

    async def poll():
        while await store.pull_inbox(session_id, process_owner()):
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout)


async def nothing_waiting(store, session_id, timeout=30.0):
    """Until the store counts no item waiting in the session's inbox (read with no lease)."""

    async def poll():
        while await store.inbox_waiting(session_id):
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout)


async def stored_session(provider, store, gate=None) -> ChatSession:
    """A session stored and leased here: its inbox is being drained."""
    session = ChatSession(make_agent(provider, gate), session_store=store)
    session.persist()
    await session.flush()
    await until(lambda: session._inbox_task is not None)
    return session


async def busy_session(provider, store) -> tuple[ChatSession, Gate]:
    """A stored session running a turn that waits in its tool call: wakes queued meanwhile wait for it."""
    gate = Gate()
    session = await stored_session(provider, store, gate)
    session.send("start")
    await asyncio.wait_for(gate.entered.wait(), 30)
    return session, gate


async def idle(session):
    await until(lambda: not session.busy and not session.pending_messages() and not session._wakes)


async def history(provider, session):
    from timbal.state import RunContext

    trace = await provider.get(RunContext(parent_id=session.head, tracing_provider=provider))
    return [
        block["text"]
        for message in trace.get_path("agent")[0].memory
        for block in message["content"]
        if block.get("type") == "text"
    ]


async def echoes(provider, session):
    """What the session's turns answered (a wake turn: ``echo: <its text>``)."""
    return [text for text in await history(provider, session) if text.startswith("echo: ")]


async def kill(session):
    """The process dies where it stands: nothing more is stored, the session's tasks just stop."""
    session._lost = True
    if session._served_key is not None:  # what this process serves dies with it
        chat_session_module._forget_served(session._served_key, session)
    tasks = [t for t in (session._worker, session._turn, session._lease_task, session._saver) if t is not None]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    session.closed = True
    session._scheduler.release(session._store)
    forget_idle_background_store(session._store)


def insert_raw(path, session_id, item_id, kind, body):
    """An inbox row written by something other than the store's own ``post_inbox`` (no checks on it)."""
    conn = sqlite3.connect(str(path), timeout=10)
    conn.execute(
        "INSERT INTO chat_inbox (id, session_id, kind, body, posted_at) VALUES (?, ?, ?, ?, ?)",
        (item_id, session_id, kind, body, time.time()),
    )
    conn.commit()
    conn.close()


class TestApplying:
    async def test_a_queued_wake_runs_as_a_wake(self, db):
        provider, store = db
        session = await stored_session(provider, store)
        inbox_id = await store.post_inbox(session.id, "wake", wake_body("check in", key="k"), idempotency_key="w-1")
        (applied,) = await records(session, "inbox_item")
        assert applied["inbox_id"] == inbox_id and applied["item_kind"] == "wake" and applied["wake_id"]
        (started,) = await records(session, "turn_started")
        assert started["trigger"]["kind"] == "wake" and started["trigger"]["wake_id"] == applied["wake_id"]
        assert started["trigger"]["key"] == "k"
        await idle(session)
        assert await history(provider, session) == [woken("check in"), "echo: check in"]
        await acked(store, session.id)
        assert await store.find_inbox_key(session.id, "w-1") == (inbox_id, True)  # acked, its key kept
        await session.close()

    @pytest.mark.parametrize(
        "body",
        [
            {"text": "   "},
            {"text": 7},
            {"text": "hi", "key": 7},
            {"text": "hi", "tool_policy": "sideways"},
            {"text": "hi", "trigger": {"kind": "user_message"}},  # (a person's turn: never a wake's trigger)
        ],
        ids=["blank text", "text not a string", "key not a string", "unknown tool policy", "trigger a user's turn"],
    )
    async def test_an_item_the_session_refuses_is_logged_and_never_comes_back(self, db, body):
        provider, store = db
        session = await stored_session(provider, store)
        inbox_id = await store.post_inbox(session.id, "wake", body, idempotency_key="w-1")
        (refused,) = await records(session, "inbox_refused")
        assert refused["inbox_id"] == inbox_id and refused["item_kind"] == "wake" and refused["error"]
        await acked(store, session.id)
        assert await store.find_inbox_key(session.id, "w-1") is None  # acked with its key forgotten
        assert session.turns == 0 and not session._wakes and not session.pending_messages()
        assert logged(session, "inbox_item") == []
        await session.close()

    async def test_a_body_the_store_cannot_read_is_refused_too(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        store.inbox_poll_s = 0.01
        session = await stored_session(provider, store)
        await asyncio.to_thread(insert_raw, tmp_path / "timbal.db", session.id, "in_bad", "wake", "{not json")
        (refused,) = await records(session, "inbox_refused")
        assert refused["inbox_id"] == "in_bad" and refused["item_kind"] == "wake" and "object" in refused["error"]
        await acked(store, session.id)
        assert session.turns == 0 and not session._wakes
        await session.close()

    async def test_items_come_in_the_order_they_were_posted(self, db):
        provider, store = db
        session = await stored_session(provider, store)
        ids = [await store.post_inbox(session.id, "wake", wake_body(f"w{n}")) for n in range(5)]
        applied = await records(session, "inbox_item", 5)
        assert [r["inbox_id"] for r in applied] == ids
        started = await records(session, "turn_started", 5)
        assert [s["trigger"]["wake_id"] for s in started] == [r["wake_id"] for r in applied]
        await idle(session)
        assert await echoes(provider, session) == [f"echo: w{n}" for n in range(5)]
        await session.close()

    async def test_of_two_wakes_with_one_key_the_later_stands(self, db):
        provider, store = db
        session, gate = await busy_session(provider, store)
        first = await store.post_inbox(session.id, "wake", wake_body("first", key="routine"))
        second = await store.post_inbox(session.id, "wake", wake_body("second", key="routine"))
        applied = await records(session, "inbox_item", 2)
        assert [r["inbox_id"] for r in applied] == [first, second]
        (superseded,) = await records(session, "wake_superseded")
        assert superseded["wake_id"] == applied[0]["wake_id"]
        assert [wake.text for wake in session._wakes] == ["second"]
        await acked(store, session.id)
        assert [wake["text"] for wake in (await store.load(session.id)).wakes] == ["second"]
        gate.release.set()
        await until(lambda: session.turns == 2)
        await idle(session)
        (_, woke) = await records(session, "turn_started", 2)
        assert woke["trigger"]["wake_id"] == applied[1]["wake_id"]
        assert await echoes(provider, session) == ["echo: second"]
        await session.close()


class TestADirectWakeAfterAQueuedOne:
    async def test_a_queued_wake_the_drain_pulled_first_does_not_supersede_a_later_direct_one(self, db, monkeypatch):
        """A wake queued with a ``key`` (its sender had its ``202``), pulled by the drain, which has not applied it
        yet when the serving worker takes a later direct wake with the same ``key`` (the route: ``apply_queued()``,
        then ``wake()``). The later one stands: ``apply_queued`` applies the queued one first, and the drain, once it
        goes on, finds it applied and leaves it (Bugbot on #341)."""
        provider, store = db
        real_pull, pulled, go_on = store.pull_inbox, asyncio.Event(), asyncio.Event()

        async def drain_held_after_its_pull(session_id, owner, *, wait_s=0.0):
            items = await real_pull(session_id, owner, wait_s=wait_s)
            if wait_s and items and not go_on.is_set():  # the drain's long poll (apply_queued does not wait)
                pulled.set()
                await go_on.wait()
            return items

        monkeypatch.setattr(store, "pull_inbox", drain_held_after_its_pull)  # before the drain's first pull
        session, gate = await busy_session(provider, store)  # wakes wait for this turn: both stay pending
        try:
            await store.post_inbox(session.id, "wake", wake_body("queued first", key="report"))
            await asyncio.wait_for(pulled.wait(), 30)  # the drain holds it, not applied
            await asyncio.wait_for(session.apply_queued(), 30)  # the route, then its own wake
            queued = [wake.id for wake in session._wakes]
            later = session.wake("direct later", key="report", tool_policy=None, silent_ok=False)
            go_on.set()
            await nothing_waiting(store, session.id)
            assert [wake.text for wake in session._wakes] == ["direct later"]
            superseded = [r["wake_id"] for r in logged(session, "wake_superseded")]
            assert superseded == queued and later not in superseded, logged(session, "wake_superseded")
            gate.release.set()
            await idle(session)
            assert await echoes(provider, session) == ["echo: direct later"]  # the queued one never ran
        finally:
            go_on.set()
            gate.release.set()
            await session.close(keep=True)


    async def test_a_pull_held_past_the_window_does_not_apply_its_items_again(self, db, monkeypatch):
        """The drain's long poll returns, and the drain is held before it takes the lock. Meanwhile the route applies
        and acks that item, then more wakes than the session remembers of what it applied (its window). The drain's
        items are stale by then: applied once more, the acked item became a second wake (review on #341). The drain
        reads what waits again under the lock, so it applies nothing old."""
        provider, store = db
        monkeypatch.setattr(chat_inbox, "MAX_INBOX_ITEMS", 3)  # the window, small for the test
        store.max_inbox_items = 3
        real_pull, pulled, go_on, polls = store.pull_inbox, asyncio.Event(), asyncio.Event(), [0]

        async def drain_held_after_its_pull(session_id, owner, *, wait_s=0.0):
            if wait_s:
                polls[0] += 1  # the drain's long poll (apply_queued does not wait): one per round
            items = await real_pull(session_id, owner, wait_s=wait_s)
            if wait_s and items and not go_on.is_set():
                pulled.set()
                await go_on.wait()
            return items

        monkeypatch.setattr(store, "pull_inbox", drain_held_after_its_pull)  # before the drain's first pull
        session, gate = await busy_session(provider, store)  # wakes wait for this turn: they stay pending
        try:
            first = await store.post_inbox(session.id, "wake", wake_body("first", key="report"))
            await asyncio.wait_for(pulled.wait(), 30)  # the drain holds it, not applied
            await asyncio.wait_for(session.apply_queued(), 30)
            for n in range(3):  # 6 more than the window holds, 2 at a time (the cap is 3)
                for m in range(2):
                    await store.post_inbox(session.id, "wake", wake_body(f"later {n}.{m}", key="report"))
                await asyncio.wait_for(session.apply_queued(), 30)
                await session.flush()  # stored, and so acked (by the save itself, or below)
                if not session._inbox.with_save:  # what the held drain would do once the save landed
                    await store.ack_inbox(session.id, process_owner(), list(session._inbox.seen))
            await nothing_waiting(store, session.id)
            held_round = polls[0]
            go_on.set()
            await until(lambda: polls[0] > held_round)  # the drain is done with the round it was held in
            assert [r["inbox_id"] for r in logged(session, "inbox_item")].count(first) == 1
            assert [wake.text for wake in session._wakes] == ["later 2.1"]
        finally:
            go_on.set()
            gate.release.set()
            await session.close(keep=True)


class TestOnlyWakes:
    async def test_a_message_and_an_agent_message_are_refused_and_change_nothing(self, db, monkeypatch):
        """Queued straight to the store (the server queues only wakes): refused, acked, nothing of them in the
        session; a wake behind them in the same batch is still applied."""
        provider, store = db
        session = await stored_session(provider, store)
        await session.close(keep=True)  # served by nobody while they are queued: the next owner pulls one batch
        message = await store.post_inbox(session.id, "message", {"text": "hi", "mode": None})
        agent_message = await store.post_inbox(
            session.id,
            "agent_message",
            {"from": "bob", "text": "the build is green", "message_id": "am_7", "reply_to": None, "hops": 1},
        )
        wake = await store.post_inbox(session.id, "wake", wake_body("check in"))
        batches, real_pull = [], store.pull_inbox

        async def pull(*args, **kwargs):
            items = await real_pull(*args, **kwargs)
            if items:
                batches.append([item["id"] for item in items])
            return items

        monkeypatch.setattr(store, "pull_inbox", pull)
        restored = await ChatSession.from_store(make_agent(provider), store, session.id)
        refused = await records(restored, "inbox_refused", 2)
        assert [(r["inbox_id"], r["item_kind"]) for r in refused] == [
            (message, "message"),
            (agent_message, "agent_message"),
        ]
        (applied,) = await records(restored, "inbox_item")
        assert applied["inbox_id"] == wake and applied["item_kind"] == "wake"
        await nothing_waiting(store, restored.id)
        # One batch, the refusals did not stop it (the drain's long poll and its read under the lock both see it all)
        assert batches and all(batch == [message, agent_message, wake] for batch in batches), batches
        await until(lambda: restored.turns == 1)
        await idle(restored)
        assert len(logged(restored, "inbox_refused")) == 2 and len(logged(restored, "inbox_item")) == 1  # once each
        assert await history(provider, restored) == [woken("check in"), "echo: check in"]  # the wake's turn alone
        assert logged(restored, "message") == [] and logged(restored, "agent_message") == []
        assert not restored._store.pending_events()
        await until(lambda: not restored._dirty)
        assert (await store.load(restored.id)).pending == []
        await restored.close()

    async def test_a_kind_the_session_does_not_know_is_refused(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        store.inbox_poll_s = 0.01
        session = await stored_session(provider, store)
        await asyncio.to_thread(insert_raw, tmp_path / "timbal.db", session.id, "in_odd", "shout", '{"text": "hi"}')
        (refused,) = await records(session, "inbox_refused")
        assert refused["inbox_id"] == "in_odd" and refused["item_kind"] == "shout"
        await nothing_waiting(store, session.id)
        assert session.turns == 0 and not session._wakes and not session.pending_messages()
        await session.close()


class TestAckedWithItsEffect:
    async def test_an_item_is_applied_once_while_the_store_is_away(self, db, monkeypatch):
        """Pulled again and again while its save fails (the ack waits for it), it is applied once, and acked by the
        save that finally stores it."""
        provider, store = db
        session, gate = await busy_session(provider, store)  # no turn takes the wake meanwhile: it stays pending
        real_save, failed = store.save, []

        async def away(_snapshot, **_kwargs):
            failed.append(1)
            raise OSError("the session store is unreachable")

        monkeypatch.setattr(store, "save", away)
        await store.post_inbox(session.id, "wake", wake_body("hi"))
        await until(lambda: len(failed) >= 4)  # the drain stored, pulled again, stored again...
        assert [wake.text for wake in session._wakes] == ["hi"]  # ...and applied it once
        assert len(await store.pull_inbox(session.id, process_owner())) == 1  # not acked: nothing was stored
        monkeypatch.setattr(store, "save", real_save)
        await acked(store, session.id)  # (with a store that acks apart, once the save that stores it landed)
        assert [wake["text"] for wake in (await store.load(session.id)).wakes] == ["hi"]
        gate.release.set()
        await until(lambda: session.turns == 2)
        await idle(session)
        assert len(logged(session, "inbox_item")) == 1
        assert await echoes(provider, session) == ["echo: hi"]
        await session.close()

    async def test_a_store_that_acks_in_its_saves_is_never_asked_to_ack_apart(self, tmp_path, monkeypatch):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        acked_apart = []
        monkeypatch.setattr(store, "ack_inbox", lambda *args: acked_apart.append(args))
        session = await stored_session(provider, store)
        await store.post_inbox(session.id, "wake", wake_body("hi"))
        await records(session, "inbox_item")
        await until(lambda: session.turns == 1)
        await idle(session)
        assert acked_apart == [] and await store.pull_inbox(session.id, process_owner()) == []
        assert (await store.load(session.id)).inbox_seen == []  # nothing for the snapshot to remember
        await session.close()

    async def test_a_store_whose_save_takes_no_acks_is_acked_apart(self, tmp_path):
        """A subclass written before ``inbox_acked`` existed is never handed it (its save would raise)."""
        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        store = OlderSqlite(tmp_path / "timbal.db")
        store.inbox_poll_s = 0.01
        session = await stored_session(provider, store)
        assert not session._inbox.with_save
        inbox_id = await store.post_inbox(session.id, "wake", wake_body("hi"))
        await records(session, "inbox_item")
        await until(lambda: session.turns == 1)
        await idle(session)
        await acked(store, session.id)
        assert inbox_id in (await store.load(session.id)).inbox_seen
        assert await history(provider, session) == [woken("hi"), "echo: hi"]
        await session.close()


class TestACrashBetweenTheSaveAndTheAck:
    @pytest.mark.parametrize("committed", [False, True])
    async def test_crash_either_side_of_the_wake_save(self, db, monkeypatch, committed):
        """One stored wake or one outstanding delivery must survive the crash."""
        provider, store = db
        session = await stored_session(provider, store)
        session._hold_worker = True
        save, stopped = store.save, asyncio.Event()

        async def interrupted(snapshot, **kwargs):
            if committed:
                await save(snapshot, **kwargs)
            stopped.set()
            await asyncio.Event().wait()

        with monkeypatch.context() as patch:
            patch.setattr(store, "save", interrupted)
            item = await store.post_inbox(session.id, "wake", wake_body("survive"), idempotency_key="k")
            await asyncio.wait_for(stopped.wait(), 10)
            await kill(session)

        previous = await store.load(session.id)
        assert [wake["text"] for wake in previous.wakes] == (["survive"] if committed else [])
        assert previous.inbox_seen == ([item] if committed and not store.acks_with_save else [])
        assert await store.find_inbox_key(session.id, "k") == (item, committed and store.acks_with_save)
        restored = await ChatSession.from_store(make_agent(provider), store, session.id)
        try:
            await records(restored, "turn_finished")
            await nothing_waiting(store, session.id)
            await idle(restored)
            assert await echoes(provider, restored) == ["echo: survive"]
            assert await store.find_inbox_key(session.id, "k") == (item, True)
            assert await store.post_inbox(session.id, "wake", wake_body("retry"), idempotency_key="k") == item
            assert not await store.inbox_waiting(session.id)
        finally:
            await restored.close()

    async def test_a_read_started_before_an_imported_ack_cannot_repeat_the_wake(self, tmp_path, monkeypatch):
        """The older store saved its effect but died before ack. The new store acks in its first save."""
        store = InMemoryChatSessionStore()
        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        await store.save(SessionSnapshot(session_id="s", agent="agent"), expect_version=None)
        item = await store.post_inbox("s", "wake", wake_body("already handled"), idempotency_key="k")
        snapshot = await store.load("s")
        snapshot.inbox_seen = [item]
        await store.save(snapshot, expect_version=snapshot.version)

        read, release, next_poll = asyncio.Event(), asyncio.Event(), asyncio.Event()
        save, pull = store.save, store.pull_inbox

        async def delayed(snapshot, *, expect_version, owner=None, inbox_acked=()):
            if inbox_acked:
                await read.wait()
            return await save(snapshot, expect_version=expect_version, owner=owner, inbox_acked=inbox_acked)

        async def stale(session_id, owner, *, wait_s=0.0):
            if wait_s and read.is_set():
                next_poll.set()
            rows = await pull(session_id, owner, wait_s=wait_s)
            if not wait_s and rows:
                read.set()
                await release.wait()
            return rows

        monkeypatch.setattr(store, "save", delayed)
        monkeypatch.setattr(store, "pull_inbox", stale)
        restored = await ChatSession.from_store(make_agent(provider), store, "s")
        try:
            await asyncio.wait_for(read.wait(), 10)
            await asyncio.wait_for(restored.flush(), 10)
            assert await store.find_inbox_key("s", "k") == (item, True)
            release.set()
            await asyncio.wait_for(next_poll.wait(), 10)
            assert logged(restored, "inbox_item") == []
            assert restored.turns == 0 and not restored._wakes
            assert (await store.load("s")).inbox_seen == []
        finally:
            release.set()
            await restored.close()

    async def test_the_restored_session_does_not_apply_the_item_again(self, tmp_path, monkeypatch):
        """With a store that acks apart, the process dies after the save that stored the wake and before its
        ack: the next process pulls the item again, and the snapshot's ``inbox_seen`` says it was applied."""
        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        store = AcksApart(tmp_path / "timbal.db")
        store.inbox_poll_s = 0.01
        session, _ = await busy_session(provider, store)  # the wake stays pending in the snapshot until the end
        real_ack, acking = store.ack_inbox, asyncio.Event()

        async def dies_first(*_args, **_kwargs):
            acking.set()
            await asyncio.Event().wait()  # the process dies before this lands

        monkeypatch.setattr(store, "ack_inbox", dies_first)
        inbox_id = await store.post_inbox(session.id, "wake", wake_body("hi"))
        await asyncio.wait_for(acking.wait(), 30)
        snapshot = await store.load(session.id)  # stored, with what it applied
        assert inbox_id in snapshot.inbox_seen and [wake["text"] for wake in snapshot.wakes] == ["hi"]
        await kill(session)
        monkeypatch.setattr(store, "ack_inbox", real_ack)

        # (The turn the process died in is dropped: the one turn left is the wake's.)
        restored = await ChatSession.from_store(make_agent(provider), store, session.id, on_dead_turn="drop")
        before = restored.turns
        await until(lambda: restored.turns == before + 1)
        await idle(restored)
        await until(lambda: not restored._dirty)
        assert await echoes(provider, restored) == ["echo: hi"]  # once
        await acked(store, restored.id)  # by the new process
        assert logged(restored, "inbox_item") == []
        await restored.close()

    async def test_a_session_restored_by_a_store_that_acks_in_its_saves_acks_what_an_older_one_applied(self, tmp_path):
        """The snapshot was written with acks apart; the store now acks in its saves: the first save acks them."""
        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        apart = AcksApart(tmp_path / "timbal.db")
        session = await stored_session(provider, apart)
        await session.close(keep=True)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        await store.acquire_lease(session.id, process_owner())
        inbox_id = await store.post_inbox(session.id, "wake", wake_body("hi"))
        snapshot = await store.load(session.id)
        snapshot.inbox_seen = [inbox_id]  # applied by the older process, which died before acking it
        await store.save(snapshot, expect_version=snapshot.version, owner=process_owner())

        restored = await ChatSession.from_store(make_agent(provider), store, session.id)
        await until(lambda: not restored._inbox.pending and not restored._dirty)
        assert await store.pull_inbox(restored.id, process_owner()) == []
        assert restored.turns == 0 and not restored._wakes  # not applied again
        assert logged(restored, "inbox_item") == []
        assert (await store.load(restored.id)).inbox_seen == []
        await restored.close()

    def test_the_window_is_at_least_what_the_store_lets_wait(self, tmp_path):
        """An item pulled again after a crash is one still waiting, and at most ``max_inbox_items`` wait: the
        session keeps at least that many ids, whatever the store's own cap."""
        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        agent = make_agent(provider)
        assert ChatSession(agent, session_store=AcksApart(tmp_path / "a.db"))._inbox.limit == MAX_INBOX_ITEMS
        bigger = AcksApart(tmp_path / "b.db")
        bigger.max_inbox_items = MAX_INBOX_ITEMS * 4
        assert ChatSession(agent, session_store=bigger)._inbox.limit == MAX_INBOX_ITEMS * 4


class TestTheDrainStopsWithTheLease:
    async def test_closing_leaves_nothing_running(self, db):
        provider, store = db
        before = asyncio.all_tasks()
        session = await stored_session(provider, store)
        drain = session._inbox_task
        await session.close()
        await asyncio.wait_for(asyncio.wait({drain}), 10)
        assert drain.done()
        left = [t for t in asyncio.all_tasks() - before if not t.done() and t is not asyncio.current_task()]
        await asyncio.gather(*left, return_exceptions=True)

    async def test_a_session_whose_lease_was_taken_stops_draining_and_applies_nothing(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        store.inbox_poll_s = 0.01
        session = await stored_session(provider, store)

        def taken(conn):
            conn.execute(
                "UPDATE chat_sessions SET lease_owner = 'elsewhere:1:x', lease_until = ? WHERE session_id = ?",
                (time.time() + 3600, session.id),
            )
            conn.commit()

        await store._run(taken)
        await store.post_inbox(session.id, "wake", wake_body("for the new owner"))
        await asyncio.wait_for(session.wait_closed(), 30)
        assert session.lost and not session._wakes and session.turns == 0
        assert [i["body"]["text"] for i in await store.pull_inbox(session.id, "elsewhere:1:x")] == ["for the new owner"]

    async def test_a_session_without_a_store_has_no_drain(self, tmp_path):
        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        session = ChatSession(make_agent(provider))
        session.send("hi")
        await until(lambda: session.turns == 1)
        assert session._inbox_task is None
        await session.close()


async def test_a_snapshot_from_before_the_inbox_restores_with_nothing_seen(tmp_path):
    provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
    store = AcksApart(tmp_path / "timbal.db")
    session = await stored_session(provider, store)
    await session.close(keep=True)

    def as_written_before(conn):
        import json

        raw = conn.execute("SELECT snapshot FROM chat_sessions WHERE session_id = ?", (session.id,)).fetchone()[0]
        data = json.loads(raw)
        del data["inbox_seen"]
        conn.execute("UPDATE chat_sessions SET snapshot = ? WHERE session_id = ?", (json.dumps(data), session.id))
        conn.commit()

    await store._run(as_written_before)
    assert SessionSnapshot.from_json('{"session_id": "x", "agent": "a"}').inbox_seen == []
    restored = await ChatSession.from_store(make_agent(provider), store, session.id)
    assert list(restored._inbox.seen) == []
    await restored.close()


class TestTheDrainKeepsGoing:
    @pytest.mark.parametrize("error", [RuntimeError, KeyError, IndexError])
    async def test_an_unexpected_error_after_a_pull_does_not_stop_the_drain(self, db, monkeypatch, error):
        """Anything but the pull failing in a way the drain does not expect (a save, a snapshot, a store's ack raising
        something else): the drain goes on a round later. Stopped, the session kept its lease, and the wakes queued
        for it (every keyed one goes through the inbox) waited until it was let go (review on #341). A ``KeyError``
        or an ``IndexError`` too, though they are ``LookupError``s: only the store's own "no such session" ends it."""
        provider, store = db
        session = await stored_session(provider, store)
        real, failed = chat_inbox.ChatInbox.finish, []

        async def once_broken(self, *args, **kwargs):
            if not failed:
                failed.append(True)
                raise error("something unexpected, not a store error")
            return await real(self, *args, **kwargs)

        monkeypatch.setattr(chat_inbox.ChatInbox, "finish", once_broken)
        try:
            await store.post_inbox(session.id, "wake", wake_body("first"))
            await records(session, "inbox_item")
            await until(lambda: failed)
            await store.post_inbox(session.id, "wake", wake_body("second"), idempotency_key="k2")
            await records(session, "inbox_item", count=2)
            await nothing_waiting(store, session.id)
            assert not session._inbox_task.done()
            await idle(session)
            assert await echoes(provider, session) == ["echo: first", "echo: second"]
        finally:
            await session.close(keep=True)

    async def test_a_snapshot_that_fails_once_acks_nothing_before_the_wake_is_stored(self, db, monkeypatch):
        """The drain goes on after a save that raised, and the item leaves the inbox only once a save holds its wake.
        A snapshot that failed as it was built used to leave the session marked stored: the drain's next round then
        acked, with a store that acks apart, a wake that was in memory only (review on #341)."""
        provider, store = db
        session, gate = await busy_session(provider, store)  # the wake waits for this turn: it stays pending
        real, raised = ChatSession._snapshot, []

        def once(self):
            if self is session and self._wakes and not raised:
                raised.append(True)
                raise RuntimeError("the snapshot broke once")
            return real(self)

        monkeypatch.setattr(ChatSession, "_snapshot", once)
        try:
            await store.post_inbox(session.id, "wake", wake_body("held"))
            await until(lambda: raised)
            await nothing_waiting(store, session.id)
            stored = await store.load(session.id)
            assert [wake.get("text") for wake in stored.wakes] == ["held"], stored.wakes
        finally:
            gate.release.set()
            await session.close(keep=True)


class TestStoresThatDoNotTakeTheAck:
    async def test_a_save_that_takes_only_kwargs_is_acked_apart(self, tmp_path):
        """It may not hand ``inbox_acked`` on: trusted, the ack it drops left the item to be applied on every pull."""

        class KwargsSqlite(SqliteChatSessionStore):
            async def save(self, snapshot, **kwargs):
                return await super().save(snapshot, expect_version=kwargs["expect_version"], owner=kwargs.get("owner"))

        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        store = KwargsSqlite(tmp_path / "timbal.db")
        store.inbox_poll_s = 0.01
        session = await stored_session(provider, store)
        assert not session._inbox.with_save
        await store.post_inbox(session.id, "wake", wake_body("hi"))
        await records(session, "inbox_item")
        await until(lambda: session.turns == 1)
        await acked(store, session.id)
        await idle(session)
        assert len(logged(session, "inbox_item")) == 1
        assert await history(provider, session) == [woken("hi"), "echo: hi"]
        await session.close()

    async def test_an_item_pulled_again_after_its_ack_is_not_applied_again(self, tmp_path, monkeypatch):
        """A store that takes ``inbox_acked`` and does not ack (or a pull that read the inbox before the save that
        acked it committed): the item comes back, and the session knows it applied it."""

        class DropsAcks(SqliteChatSessionStore):
            async def save(self, snapshot, *, expect_version, owner=None, inbox_acked=()):  # noqa: ARG002
                return await super().save(snapshot, expect_version=expect_version, owner=owner)

        provider = SqliteTracingProvider.configured(_path=tmp_path / "timbal.db")
        store = DropsAcks(tmp_path / "timbal.db")
        store.inbox_poll_s = 0.01
        pulls = []
        real_pull = store.pull_inbox

        async def counted(*args, **kwargs):
            items = await real_pull(*args, **kwargs)
            pulls.append(len(items))
            return items

        monkeypatch.setattr(store, "pull_inbox", counted)
        session = await stored_session(provider, store)
        await store.post_inbox(session.id, "wake", wake_body("hi"))
        await until(lambda: pulls.count(1) >= 4)  # handed out again and again
        await until(lambda: session.turns == 1)
        await idle(session)
        assert len(logged(session, "inbox_item")) == 1
        assert await history(provider, session) == [woken("hi"), "echo: hi"]
        await session.close()


class TestReviewRound8On341:
    """Findings of the eighth review on timbal#341, each reproduced before its fix."""

    async def test_requests_waiting_for_the_inbox_lock_hold_no_copy_of_the_backlog(self, db, monkeypatch):
        """``apply_queued`` read the whole backlog and then waited for the lock the drain holds while it applies a
        batch: every request waiting there held its own copy of the same backlog. It reads under the lock, so a
        request waiting for it holds nothing, and what the requests and the drain apply is applied once."""
        provider, store = db
        session = await stored_session(provider, store)
        await session._inbox.lock.acquire()  # the drain is busy with a batch
        try:
            ids = [await store.post_inbox(session.id, "wake", wake_body(f"queued {n}")) for n in range(3)]
            quick, real_pull = [], store.pull_inbox

            async def pull(session_id, owner, *, wait_s=0.0):
                if not wait_s:  # (the drain's own pull is a long poll)
                    quick.append(session_id)
                return await real_pull(session_id, owner, wait_s=wait_s)

            monkeypatch.setattr(store, "pull_inbox", pull)
            requests = [asyncio.ensure_future(session.apply_queued()) for _ in range(5)]
            # Until every request has either read the backlog or is waiting for the lock (the drain may wait too).
            await until(lambda: len(quick) >= 5 or len(session._inbox.lock._waiters or ()) >= 5)
            assert quick == []
        finally:
            session._inbox.lock.release()
        assert await asyncio.wait_for(asyncio.gather(*requests), 30) == [None] * 5
        applied = await records(session, "inbox_item", 3)
        assert [r["inbox_id"] for r in applied] == ids
        await until(lambda: session.turns == 3)
        await idle(session)
        await acked(store, session.id)
        assert len(logged(session, "inbox_item")) == 3  # each once
        assert await echoes(provider, session) == [f"echo: queued {n}" for n in range(3)]
        await session.close()
