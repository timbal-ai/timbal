"""The Timbal server queueing a wake for a session another live process serves (``POST .../wake``) in the store's
inbox: ``202 {"queued": "inbox", "inbox_id"}`` instead of the ``409`` a store without an inbox still answers. Only
wakes, the application's own trusted turns: a message or a message from another agent sent to a worker that does
not serve the session is still a ``409``, and a session refuses an item of another kind found in its inbox."""

import asyncio
import json
import textwrap
import time

import pytest
from fastapi.testclient import TestClient
from timbal.core.chat_inbox import ChatInbox
from timbal.server.http import create_app
from timbal.state.chat_store import process_owner

AGENT = textwrap.dedent(
    """
    import os
    from pathlib import Path
    from timbal import Agent
    from timbal.core.test_model import TestModel
    from timbal.state.tracing.providers import SqliteTracingProvider

    DIR = Path(os.environ["E2E_DIR"])

    def handler(messages):
        text = next((m.collect_text() for m in reversed(messages) if m.role == "user"), "")
        return f"echo: {text.splitlines()[-1][:60]}"

    agent = Agent(
        name="agent",
        model=TestModel(handler=handler),
        tracing_provider=SqliteTracingProvider.configured(_path=DIR / "timbal.db"),
    )
    """
)

ELSEWHERE = "elsewhere:1:x"  # another host's process: only its lease's expiry would free the session


def use_agent(tmp_path, monkeypatch):
    """The server's agent for this test, with its traces and sessions in ``tmp_path / "timbal.db"``."""
    (tmp_path / "agent.py").write_text(AGENT)
    monkeypatch.setenv("E2E_DIR", str(tmp_path))
    monkeypatch.setenv("TIMBAL_RUNNABLE", f"{tmp_path / 'agent.py'}::agent")
    monkeypatch.delenv("TIMBAL_CHAT_STORE", raising=False)


@pytest.fixture
def client(tmp_path, monkeypatch):
    use_agent(tmp_path, monkeypatch)
    with TestClient(create_app()) as client:
        yield client


def served_elsewhere(client, *, keep_copy=False) -> str:
    """A stored session that another live process serves now: this one let it go, the other took it."""
    session_id = client.post("/chat/sessions", json={"busy_mode": "followup"}).json()["session_id"]
    sessions = client.app.state.chat_sessions
    session = sessions[session_id] if keep_copy else sessions.pop(session_id)
    client.portal.call(lambda: session.close(keep=True))
    client.portal.call(client.app.state.chat_store.acquire_lease, session_id, ELSEWHERE)
    return session_id


def waiting(client, session_id):
    return client.portal.call(client.app.state.chat_store.pull_inbox, session_id, ELSEWHERE)


def inbox_waiting(client, session_id) -> int:
    return client.portal.call(client.app.state.chat_store.inbox_waiting, session_id)


def post(client, session_id, route, body, **headers):
    return client.post(f"/chat/sessions/{session_id}/{route}", json=body, headers=headers)


def wake_item(text="check in", key=None):
    """A wake as the inbox holds it (what the wake route queues)."""
    return {"text": text, "key": key, "tool_policy": "read_only", "silent_ok": True, "trigger": None}


def until(predicate, timeout=30.0, what="the condition"):
    deadline = time.monotonic() + timeout  # a hang guard
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"{what} never came true")
        time.sleep(0.02)


def ran_here(client, session_id, turns=1, timeout=10.0):
    """Wait until this server serves the session and it has run ``turns`` turns."""
    sessions = client.app.state.chat_sessions
    until(
        lambda: (session := sessions.get(session_id)) is not None and session.turns == turns,
        timeout,
        f"{turns} turn(s) of {session_id} here",
    )


def turns_and_applied(client, session_id):
    state = client.get(f"/chat/sessions/{session_id}").json()
    log = client.get(f"/chat/sessions/{session_id}/log", params={"after": 0, "limit": 2000}).json()
    records = [e["data"] for e in log["events"] if isinstance(e["data"], dict) and e["data"].get("type") == "SESSION"]
    return state, records


def settled(client, session_id, done, timeout=30.0):
    deadline = time.monotonic() + timeout  # a hang guard
    while time.monotonic() < deadline:
        state, records = turns_and_applied(client, session_id)
        if done(state, records) and not state["busy"] and not state["pending"] and not state["wakes"]:
            return state, records
        time.sleep(0.02)
    raise AssertionError(f"never settled: {state}")


def wake_turns(records) -> list[str]:
    """The wake ids of the turns the session started for wakes, in order."""
    return [
        r["trigger"]["wake_id"]
        for r in records
        if r["kind"] == "turn_started" and "wake_id" in (r.get("trigger") or {})
    ]


def applied(records) -> list[dict]:
    return [r for r in records if r["kind"] == "inbox_item"]


class TestQueued:
    def test_a_wake_is_queued_for_the_process_that_serves_the_session(self, client):
        session_id = served_elsewhere(client)
        assert client.get(f"/chat/sessions/{session_id}").status_code == 409  # reads still say where it is
        body = {"text": "check in", "key": "daily", "tool_policy": ["lookup"], "trigger": {"kind": "routine"}}
        response = post(client, session_id, "wake", body)
        assert response.status_code == 202, response.text
        answer = response.json()
        assert answer == {"queued": "inbox", "inbox_id": answer["inbox_id"], "session_id": session_id}
        (item,) = waiting(client, session_id)
        assert (item["id"], item["kind"]) == (answer["inbox_id"], "wake")
        assert item["body"] == {**body, "silent_ok": True}

    def test_what_was_queued_is_applied_once_the_session_is_served_here(self, client):
        session_id = served_elsewhere(client)
        ids = [
            post(client, session_id, "wake", {"text": text, "key": key}).json()["inbox_id"]
            for text, key in (("check in", None), ("daily digest", "daily"))
        ]
        client.portal.call(client.app.state.chat_store.release_lease, session_id, ELSEWHERE)  # it let go
        assert client.get(f"/chat/sessions/{session_id}").status_code == 200  # restored here
        state, records = settled(client, session_id, lambda _st, rs: len(wake_turns(rs)) == 2)
        assert [a["inbox_id"] for a in applied(records)] == ids
        assert {a["item_kind"] for a in applied(records)} == {"wake"}
        assert wake_turns(records) == [a["wake_id"] for a in applied(records)]  # in the order they were queued
        assert state["turns"] == 2
        assert client.portal.call(client.app.state.chat_store.pull_inbox, session_id, process_owner()) == []


class TestOnlyWakesAreQueued:
    """The first release queues the application's own wakes only: what a user or another agent sends is taken by
    the worker that serves the session, as on main."""

    @pytest.mark.parametrize("keyed", [False, True])
    @pytest.mark.parametrize(
        ("route", "body"),
        [
            ("messages", {"text": "hi", "mode": "steer"}),
            ("agent_messages", {"from": "bob", "text": "done", "message_id": "am_1"}),
        ],
    )
    def test_a_message_to_a_worker_that_does_not_serve_the_session_is_a_409(self, client, route, body, keyed):
        session_id = served_elsewhere(client)
        headers = {"Idempotency-Key": "send-1"} if keyed else {}
        response = post(client, session_id, route, body, **headers)
        assert response.status_code == 409, response.text
        assert "served by another process" in response.json()["detail"]
        assert inbox_waiting(client, session_id) == 0

    @pytest.mark.parametrize(
        ("kind", "body"),
        [
            ("message", {"text": "hi", "mode": "steer"}),
            (
                "agent_message",
                {
                    "from": "bob",
                    "text": "done",
                    "message_id": "am_1",
                    "reply_to": None,
                    "priority": "urgent",
                    "hops": 0,
                },
            ),
        ],
    )
    def test_an_item_of_another_kind_in_the_store_is_refused(self, client, kind, body):
        """Posted to the store by something else than the wake route: the session that drains it refuses it (it is
        not taken on that writer's word), acks it with its key forgotten, and nothing of it reaches the session."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        store = client.app.state.chat_store
        item_id = client.portal.call(lambda: store.post_inbox(session_id, kind, body, idempotency_key="k1"))
        state, records = settled(client, session_id, lambda _st, rs: any(r["kind"] == "inbox_refused" for r in rs))
        (refused,) = [r for r in records if r["kind"] == "inbox_refused"]
        assert (refused["inbox_id"], refused["item_kind"]) == (item_id, kind)
        until(lambda: inbox_waiting(client, session_id) == 0, what="the refused item acked")
        assert client.portal.call(store.find_inbox_key, session_id, "k1") is None  # its key forgotten
        session = client.app.state.chat_sessions[session_id]
        assert session._store.pending_events() == []
        assert state["turns"] == 0 and state["wakes"] == [] and state["pending"] == []
        kinds = {r["kind"] for r in records}
        assert not kinds & {"message", "agent_message", "wake", "inbox_item", "turn_started"}, kinds


class TestIdempotency:
    def test_a_wake_repeated_with_its_key_is_the_same_item(self, client):
        session_id = served_elsewhere(client)
        first = post(client, session_id, "wake", {"text": "w"}, **{"Idempotency-Key": "fire-9"})
        again = post(client, session_id, "wake", {"text": "w"}, **{"Idempotency-Key": "fire-9"})
        other = post(client, session_id, "wake", {"text": "w"}, **{"Idempotency-Key": "fire-10"})
        assert first.json()["inbox_id"] == again.json()["inbox_id"] != other.json()["inbox_id"]
        assert len(waiting(client, session_id)) == 2

    @pytest.mark.parametrize("key", ["", "k" * 256])
    def test_a_key_the_store_cannot_take_is_a_400(self, client, key):
        session_id = served_elsewhere(client)
        response = post(client, session_id, "wake", {"text": "w"}, **{"Idempotency-Key": key})
        assert response.status_code == 400, response.text
        assert waiting(client, session_id) == []


@pytest.mark.parametrize("first", ["leased", "wrapped", "failed"])
def test_a_keyed_retry_recovers_an_acknowledged_wake_after_a_missed_restore(client, monkeypatch, first):
    """The owner saved the wake and died during its turn. The inbox is empty, so no sweep can recover it."""
    import timbal.server.chat as chat

    monkeypatch.setattr(chat, "_RESTORE_RETRY_S", 0.05)
    store = client.app.state.chat_store
    call = client.portal.call
    # A handed-off copy can still be in the local map when the retry arrives.
    session_id = served_elsewhere(client, keep_copy=first == "leased")
    item = call(lambda: store.post_inbox(session_id, "wake", wake_item(), idempotency_key="fire"))
    snapshot = call(store.load, session_id)
    wake = dict(wake_item(), id="original")
    snapshot.in_flight = {"run_id": "dead", "parent_id": None, "events": [], "trigger": {}, "wake": wake}
    call(lambda: store.save(snapshot, expect_version=snapshot.version, owner=ELSEWHERE, inbox_acked=[item]))
    assert inbox_waiting(client, session_id) == 0

    if first == "wrapped":
        # An overridden lease check must still run, even on SQLite.
        held = store.lease_held

        async def expiring(*args, **kwargs):
            result = await held(*args, **kwargs)
            monkeypatch.setattr(store, "lease_held", held)
            await store.release_lease(session_id, ELSEWHERE)
            return result

        monkeypatch.setattr(store, "lease_held", expiring)
    elif first == "failed":
        call(store.release_lease, session_id, ELSEWHERE)
        acquire = store.acquire_lease

        async def fail_once(*_args, **_kwargs):
            monkeypatch.setattr(store, "acquire_lease", acquire)
            raise OSError("transient store failure")

        monkeypatch.setattr(store, "acquire_lease", fail_once)

    response = post(client, session_id, "wake", {"text": "retry"}, **{"Idempotency-Key": "fire"})
    assert response.status_code == 202 and response.json()["inbox_id"] == item, response.text
    if first == "leased":
        until(lambda: session_id in client.app.state.chat_recovering, timeout=5)
        call(store.release_lease, session_id, ELSEWHERE)
    ran_here(client, session_id, timeout=5)  # No request to the session before its turn runs.
    _, records = settled(client, session_id, lambda state, _: state["turns"] == 1)
    assert wake_turns(records) == ["original"]
    assert not applied(records)
    assert call(store.find_inbox_key, session_id, "fire") == (item, True)
    call(client.app.state.chat_sessions[session_id].flush)
    assert not call(store.load, session_id).has_work()


@pytest.fixture
def completed_wake(client):
    session_id = served_elsewhere(client)
    store = client.app.state.chat_store
    item = client.portal.call(lambda: store.post_inbox(session_id, "wake", wake_item(), idempotency_key="fire"))
    client.portal.call(store.ack_inbox, session_id, ELSEWHERE, [item])
    return session_id, item


def test_a_completed_remote_retry_reads_sqlite_once(client, completed_wake, monkeypatch):
    """The owner finished. Read its lease and receipt together and leave no polling task."""
    session_id, item = completed_wake
    state = client.app.state
    store = state.chat_store
    run = store._run
    reads = 0

    async def counted(*args, **kwargs):
        nonlocal reads
        reads += 1
        return await run(*args, **kwargs)

    monkeypatch.setattr(store, "_run", counted)
    response = post(client, session_id, "wake", {"text": "retry"}, **{"Idempotency-Key": "fire"})
    assert response.status_code == 202 and response.json()["inbox_id"] == item, response.text
    until(lambda: not state.chat_restoring_soon, timeout=5)
    assert reads == 1
    assert session_id not in state.chat_sessions


def test_expired_key_is_new_on_another_worker(client, completed_wake, monkeypatch):
    from timbal.state import chat_store

    session_id, item = completed_wake
    store = client.app.state.chat_store
    later = time.time() + chat_store.INBOX_KEY_KEPT_S + 60
    monkeypatch.setattr(time, "time", lambda: later)
    client.portal.call(store.acquire_lease, session_id, ELSEWHERE)
    response = post(client, session_id, "wake", {"text": "next"}, **{"Idempotency-Key": "fire"})
    assert response.status_code == 202 and response.json()["inbox_id"] != item, response.text
    assert [row["id"] for row in waiting(client, session_id)] == [response.json()["inbox_id"]]


class TestRefusedBeforeQueuing:
    """What the serving process would refuse is refused here: it could tell nobody."""

    @pytest.mark.parametrize(
        "body",
        [
            {"text": "   "},
            {"text": 5},
            {"text": "w", "key": 7},
            {"text": "w", "trigger": {"kind": "user_message"}},
            {"text": "w", "trigger": {"wake_id": "mine"}},
            {"text": "w", "trigger": "routine"},
            {"text": "w", "tool_policy": "everything"},
            '{"text": "w", "trigger": {"at": NaN}}',
        ],
    )
    def test_a_bad_wake_queues_nothing(self, client, body):
        session_id = served_elsewhere(client)
        if isinstance(body, str):  # (JSON the client would not write)
            response = client.post(
                f"/chat/sessions/{session_id}/wake", content=body, headers={"Content-Type": "application/json"}
            )
        else:
            response = post(client, session_id, "wake", body)
        assert response.status_code == 400, response.text
        assert waiting(client, session_id) == []

    def test_an_unknown_session_is_a_404(self, client):
        response = post(client, "no-such-session", "wake", {"text": "w"})
        assert response.status_code == 404, response.text


class TestTheCap:
    def test_a_full_inbox_is_a_429(self, client):
        session_id = served_elsewhere(client)
        client.app.state.chat_store.max_inbox_items = 2
        assert post(client, session_id, "wake", {"text": "1"}).status_code == 202
        assert post(client, session_id, "wake", {"text": "2"}).status_code == 202
        response = post(client, session_id, "wake", {"text": "3"})
        assert response.status_code == 429, response.text
        assert response.headers.get("Retry-After") and "2 inbox items" in response.json()["detail"]
        assert len(waiting(client, session_id)) == 2


class TestAStoreThatDoesNotAnswer:
    @pytest.mark.parametrize("keyed", [False, True])
    def test_a_post_that_may_have_landed_is_a_503_without_retry_after(self, client, monkeypatch, keyed):
        """``Retry-After`` on a ``503`` from this route means nothing was accepted: a post that may have landed never
        says so, keyed or not; the detail says whether a retry with the key is safe."""
        session_id = served_elsewhere(client)
        # A bound above what a slow disk adds to every call (TIMBAL_TEST_SLOW_IO), far below forever.
        monkeypatch.setenv("TIMBAL_CHAT_STORE_TIMEOUT_S", "1")
        store = client.app.state.chat_store

        async def hangs(*_args, **_kwargs):
            await asyncio.Event().wait()

        monkeypatch.setattr(store, "post_inbox", hangs)
        headers = {"Idempotency-Key": "fire-1"} if keyed else {}
        response = post(client, session_id, "wake", {"text": "w"}, **headers)
        assert response.status_code == 503, response.text
        assert "Retry-After" not in response.headers
        assert ("same Idempotency-Key" in response.json()["detail"]) is keyed

    def test_a_store_that_fails_says_so(self, client, monkeypatch):
        session_id = served_elsewhere(client)
        store = client.app.state.chat_store

        async def fails(*_args, **_kwargs):
            raise OSError("disk I/O error")

        monkeypatch.setattr(store, "post_inbox", fails)
        response = post(client, session_id, "wake", {"text": "w"})
        assert response.status_code == 503 and "disk I/O error" in response.json()["detail"]


class TestAStoreWithoutAnInbox:
    @pytest.mark.parametrize(
        ("route", "body"),
        [
            ("messages", {"text": "hi"}),
            ("wake", {"text": "w"}),
            ("agent_messages", {"from": "bob", "text": "x"}),
        ],
    )
    def test_it_still_answers_409(self, client, monkeypatch, route, body):
        session_id = served_elsewhere(client)
        monkeypatch.setattr(client.app.state.chat_store, "supports_inbox", False)
        response = post(client, session_id, route, body)
        assert response.status_code == 409, response.text
        assert "served by another process" in response.json()["detail"]
        assert waiting(client, session_id) == []


class TestAKeyedRequestToTheServingWorker:
    """With a key, the serving worker queues the wake in the inbox too: a retry is the same item whichever worker it
    reaches (it was a second wake when the retry reached the serving worker directly)."""

    def test_a_retry_that_reaches_the_serving_worker_is_the_same_wake(self, client):
        session_id = served_elsewhere(client)
        first = post(client, session_id, "wake", {"text": "check in"}, **{"Idempotency-Key": "fire-1"})
        assert first.json()["queued"] == "inbox"
        client.portal.call(client.app.state.chat_store.release_lease, session_id, ELSEWHERE)
        assert client.get(f"/chat/sessions/{session_id}").status_code == 200  # served here from now on
        again = post(client, session_id, "wake", {"text": "check in"}, **{"Idempotency-Key": "fire-1"})
        assert again.status_code == 202 and again.json()["inbox_id"] == first.json()["inbox_id"], again.text
        state, records = settled(client, session_id, lambda _st, rs: wake_turns(rs))
        assert [a["inbox_id"] for a in applied(records)] == [first.json()["inbox_id"]]
        assert len(wake_turns(records)) == 1 and state["turns"] == 1

    def test_a_keyed_retry_to_a_session_being_deleted_is_a_404(self, client, monkeypatch):
        """A DELETE keeps the session in the map, closed and not kept, until its close is done: every route answers it
        ``404`` from the moment the close starts (``_session``). A keyed retry took it for one served here, answered
        its key from the store before the close's save dropped it, and gave a ``202`` for a session being deleted
        (Bugbot on #341)."""
        store = client.app.state.chat_store
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        key = {"Idempotency-Key": "fire-9"}
        first = post(client, session_id, "wake", {"text": "check in"}, **key)
        assert first.status_code == 202 and first.json()["queued"] == "inbox", first.text
        settled(client, session_id, lambda _st, rs: wake_turns(rs))  # applied: the key names an item acked
        session = client.app.state.chat_sessions[session_id]
        real_save, closing_saved, release = store.save, None, None

        async def held_save(snapshot, *args, **kwargs):
            if snapshot.closed:  # the close's own save: it drops what the inbox holds, keys included
                closing_saved.set()
                await release.wait()
            return await real_save(snapshot, *args, **kwargs)

        async def events():
            nonlocal closing_saved, release
            closing_saved, release = asyncio.Event(), asyncio.Event()

        client.portal.call(events)
        monkeypatch.setattr(store, "save", held_save)
        closing = client.portal.start_task_soon(session.close)
        client.portal.call(lambda: asyncio.wait_for(closing_saved.wait(), 10))
        assert session.closed and not session.handed_off and client.app.state.chat_sessions.get(session_id) is session
        try:
            again = post(client, session_id, "wake", {"text": "check in"}, **key)
            assert again.status_code == 404, again.text
        finally:
            client.portal.call(release.set)
            closing.result(timeout=10)

    def test_a_keyed_wake_to_the_serving_worker_is_queued_and_applied(self, client):
        session_id = client.post("/chat/sessions", json={"busy_mode": "followup"}).json()["session_id"]
        response = post(client, session_id, "wake", {"text": "check in"}, **{"Idempotency-Key": "k"})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        again = post(client, session_id, "wake", {"text": "check in"}, **{"Idempotency-Key": "k"})
        assert again.json()["inbox_id"] == response.json()["inbox_id"]
        state, records = settled(client, session_id, lambda _st, rs: wake_turns(rs))
        assert [a["inbox_id"] for a in applied(records)] == [response.json()["inbox_id"]]
        assert len(wake_turns(records)) == 1 and state["turns"] == 1

    def test_a_retry_through_the_serving_worker_of_a_wake_another_worker_queued_is_the_same_item(
        self, tmp_path, monkeypatch
    ):
        """Two workers on one store. A routine fires a keyed wake at the worker that does not serve the session and
        loses the answer; its retry with the same key reaches the worker that serves it: the same item, applied
        once, and nothing left in the inbox."""
        use_agent(tmp_path, monkeypatch)
        with TestClient(create_app()) as serving, TestClient(create_app()) as other:
            session_id = serving.post("/chat/sessions", json={}).json()["session_id"]
            body = {"text": "check in", "key": "daily", "trigger": {"kind": "routine", "fire_id": "f1"}}
            key = {"Idempotency-Key": "fire-f1"}
            lost = post(other, session_id, "wake", body, **key)  # (its answer never reached the routine)
            assert lost.status_code == 202 and lost.json()["queued"] == "inbox", lost.text
            retried = post(serving, session_id, "wake", body, **key)
            assert retried.status_code == 202, retried.text
            assert retried.json() == {"queued": "inbox", "inbox_id": lost.json()["inbox_id"], "session_id": session_id}
            until(lambda: inbox_waiting(serving, session_id) == 0, what="the inbox drained")
            state, records = settled(serving, session_id, lambda _st, rs: wake_turns(rs))
            assert [a["inbox_id"] for a in applied(records)] == [lost.json()["inbox_id"]]
            assert len(wake_turns(records)) == 1 and state["turns"] == 1
            assert session_id not in other.app.state.chat_sessions

    def test_without_a_key_the_serving_worker_answers_as_before(self, client):
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        response = post(client, session_id, "wake", {"text": "check in"})
        assert response.status_code == 202, response.text
        assert "wake_id" in response.json() and "queued" not in response.json()

    def test_a_store_without_an_inbox_ignores_the_header(self, client, monkeypatch):
        """As before the inbox: not looked at (one a store could not take is no 400)."""
        monkeypatch.setattr(client.app.state.chat_store, "supports_inbox", False)
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        response = post(client, session_id, "wake", {"text": "check in"}, **{"Idempotency-Key": "k" * 300})
        assert response.status_code == 202 and "wake_id" in response.json(), response.text

    def test_a_store_without_an_inbox_refuses_a_held_session_before_reading_the_body(self, client, monkeypatch):
        session_id = served_elsewhere(client)
        monkeypatch.setattr(client.app.state.chat_store, "supports_inbox", False)
        response = client.post(
            f"/chat/sessions/{session_id}/wake", content="not json", headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 409, response.text


class TestOrder:
    def test_of_a_queued_wake_and_a_later_direct_one_with_its_key_the_later_stands(self, client):
        """Queued by another process (its sender had its 202), then a wake with the same ``key`` sent to the serving
        worker directly: the drain sees the other's post only at its watch's next look, and taken first, the direct
        wake was superseded by the older one. The route applies what is queued before it takes its own."""
        store = client.app.state.chat_store
        store.inbox_poll_s = 60.0  # (before the session starts its drain: the watch looks this rarely)
        session_id = client.post("/chat/sessions", json={"busy_mode": "followup"}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        go, real_admit = asyncio.Event(), session._admit

        async def admit():  # a user's turn is due and held: the wakes wait behind it, neither taken yet
            await go.wait()
            await real_admit()

        session._admit = admit
        assert post(client, session_id, "messages", {"text": "hello"}).status_code == 202

        def other_process():
            import sqlite3

            conn = sqlite3.connect(str(store.path), timeout=10)
            conn.execute(
                "INSERT INTO chat_inbox (id, session_id, kind, body, posted_at) VALUES (?, ?, ?, ?, ?)",
                ("in_first", session_id, "wake", json.dumps(wake_item("the older", "daily")), time.time()),
            )
            conn.commit()
            conn.close()

        other_process()
        direct = post(client, session_id, "wake", {"text": "the newer", "key": "daily"})
        assert direct.status_code == 202 and "wake_id" in direct.json(), direct.text
        client.portal.call(go.set)
        _, records = settled(client, session_id, lambda st, _rs: st["turns"] >= 2)
        (queued,) = applied(records)
        assert queued["inbox_id"] == "in_first"
        assert [r["wake_id"] for r in records if r["kind"] == "wake_superseded"] == [queued["wake_id"]]
        assert wake_turns(records) == [direct.json()["wake_id"]]


def test_startup_restores_a_session_whose_only_work_is_its_inbox(tmp_path, monkeypatch):
    """Skipped at startup (its old process's lease still looked live), retried until it is free: a session with
    nothing pending but items in its inbox has work too (it was dropped at the first retry, its items left)."""
    import timbal.server.chat as chat_module
    from timbal.state.chat_store import SessionSnapshot, SqliteChatSessionStore

    use_agent(tmp_path, monkeypatch)
    monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.1)
    store = SqliteChatSessionStore(tmp_path / "timbal.db")
    store.lease_ttl_s = 60.0

    async def seed():
        await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None, owner=ELSEWHERE)
        await store.post_inbox("s1", "wake", wake_item("queued while it moved"))

    asyncio.run(seed())
    with TestClient(create_app()) as client:
        assert "s1" not in client.app.state.chat_sessions  # skipped: the lease was still live
        client.portal.call(client.app.state.chat_store.release_lease, "s1", ELSEWHERE)
        ran_here(client, "s1")


class TestReviewOn341:
    """Findings of the review on timbal#341, each reproduced before its fix."""

    def test_a_session_of_another_agent_is_not_queued_for(self, client):
        """Two agents on one store: the lease is met before the snapshot's agent is read. A wake is not queued for a
        session that is not this agent's (its own worker would then run it): the wake route reads whose it is, and
        it is a ``404``. The other routes queue nothing and answer as on main, the ``409``."""
        from timbal.state.chat_store import SessionSnapshot

        store = client.app.state.chat_store
        snapshot = SessionSnapshot(session_id="not-mine", agent="another_agent")
        client.portal.call(lambda: store.save(snapshot, expect_version=None, owner=ELSEWHERE))
        for route, body, headers, status in (
            ("wake", {"text": "check"}, {}, 404),
            ("wake", {"text": "check"}, {"Idempotency-Key": "k1"}, 404),
            ("messages", {"text": "hi"}, {}, 409),
            ("agent_messages", {"from": "bob", "text": "x", "message_id": "am_1"}, {}, 409),
        ):
            response = post(client, "not-mine", route, body, **headers)
            assert response.status_code == status, (route, headers, response.text)
        assert waiting(client, "not-mine") == []

    def test_work_queued_for_a_session_its_owner_then_lets_go_is_applied(self, client, monkeypatch):
        """The owner lets the session go (idle reaping) before it pulls what was queued: the worker that took the
        request restores the session once it is free, and applies it (it waited for the next startup)."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        session_id = served_elsewhere(client)
        assert post(client, session_id, "wake", {"text": "while it moved"}).json()["queued"] == "inbox"
        client.portal.call(client.app.state.chat_store.release_lease, session_id, ELSEWHERE)  # let go, undrained
        ran_here(client, session_id)

    def test_a_direct_request_waits_no_longer_than_the_store_bound_for_what_is_queued(self, client, monkeypatch):
        """The read of what is queued comes before the wake is taken: a store that does not answer is a 503 that
        took nothing (with Retry-After), within the routes' bound, not a request that waits with it."""
        # A bound above what a slow disk adds to every call (TIMBAL_TEST_SLOW_IO), far below how long the read hangs.
        monkeypatch.setenv("TIMBAL_CHAT_STORE_TIMEOUT_S", "1")
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        store = client.app.state.chat_store

        async def hangs(*_args, **_kwargs):
            await asyncio.sleep(20)
            return []

        monkeypatch.setattr(store, "pull_inbox", hangs)
        started = time.monotonic()
        response = post(client, session_id, "wake", {"text": "check in"})
        assert time.monotonic() - started < 15  # a hang guard: it answered, it did not wait out the read
        assert response.status_code == 503 and response.headers.get("Retry-After"), response.text
        assert client.app.state.chat_sessions[session_id]._wakes == []

    def test_a_direct_request_is_not_taken_ahead_of_queued_work_it_could_not_read(self, client, monkeypatch):
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        store = client.app.state.chat_store

        async def fails(*_args, **_kwargs):
            raise OSError("disk I/O error")

        monkeypatch.setattr(store, "pull_inbox", fails)
        response = post(client, session_id, "wake", {"text": "check in"})
        assert response.status_code == 503 and response.headers.get("Retry-After"), response.text
        assert client.app.state.chat_sessions[session_id]._wakes == []


def inbox_rows(client, session_id):
    def count(conn):
        return conn.execute("SELECT count(*) FROM chat_inbox WHERE session_id = ?", (session_id,)).fetchone()[0]

    return client.portal.call(client.app.state.chat_store._run, count)


class TestReviewRound2On341:
    """Findings of the second review on timbal#341 (of the fixes for the first), each reproduced before its fix."""

    def test_a_message_taken_directly_writes_nothing_to_the_inbox(self, client):
        """A single worker never queues a message: it must not pay a write and a row per message. Its
        ``Idempotency-Key`` is not read either (one the store could not take is no 400)."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        for n in range(5):
            response = post(
                client,
                session_id,
                "agent_messages",
                {"from": "bob", "text": f"m{n}", "message_id": f"am_{n}"},
                **{"Idempotency-Key": f"k{n}"},
            )
            assert response.status_code == 202
        response = post(client, session_id, "messages", {"text": "hi"}, **{"Idempotency-Key": "k" * 300})
        assert response.status_code == 202 and "message" in response.json(), response.text
        assert inbox_rows(client, session_id) == 0

    def test_a_store_whose_post_takes_no_agent_still_queues_and_refuses_other_agents(self, client, monkeypatch):
        """A store written before ``agent=``: its post is not handed it (it raised TypeError, a 400), and another
        agent's session is refused all the same."""
        from timbal.state.chat_store import SessionSnapshot

        store = client.app.state.chat_store
        real_post = store.post_inbox

        async def older(session_id, kind, body, *, idempotency_key=None):
            return await real_post(session_id, kind, body, idempotency_key=idempotency_key)

        monkeypatch.setattr(store, "post_inbox", older)
        session_id = served_elsewhere(client)
        assert post(client, session_id, "wake", {"text": "check in"}).status_code == 202
        snapshot = SessionSnapshot(session_id="not-mine", agent="another_agent")
        client.portal.call(lambda: store.save(snapshot, expect_version=None, owner=ELSEWHERE))
        assert post(client, "not-mine", "wake", {"text": "check in"}).status_code == 404

    def test_routes_that_queue_nothing_answer_a_session_held_elsewhere_as_main_did(self, client, monkeypatch):
        """Another live process holds the lease: every route but the wake answers ``409`` at once, as on main,
        whoever's session it is, and reads no snapshot for it (one that is slow or fails added a store bound and
        made it a ``503``). Telling another agent's session from this agent's there is a change of its own (review
        on #341)."""
        from timbal.state.chat_store import SessionSnapshot

        store = client.app.state.chat_store
        for session_id, agent in (("not-mine", "another_agent"), ("mine", "agent")):
            snapshot = SessionSnapshot(session_id=session_id, agent=agent)
            client.portal.call(lambda s=snapshot: store.save(s, expect_version=None, owner=ELSEWHERE))

        async def unreadable(session_id):
            raise OSError("the snapshot cannot be read")

        monkeypatch.setattr(store, "load", unreadable)
        for session_id in ("not-mine", "mine"):
            base = f"/chat/sessions/{session_id}"
            assert client.get(base).status_code == 409
            assert client.post(f"{base}/interrupt").status_code == 409
            assert client.post(f"{base}/resume", json={"resume": {"a": True}}).status_code == 409
            assert client.post(f"{base}/messages", json={"text": "hi"}).status_code == 409
            agent_message = {"from": "bob", "text": "x", "message_id": "am_1"}
            assert client.post(f"{base}/agent_messages", json=agent_message).status_code == 409

    def test_a_keyed_retry_is_its_item_even_where_the_session_cannot_be_restored(self, client):
        """The key is answered before the session is looked up: a retry, after the worker that held the session let it
        go, reached a worker that cannot restore it (a runtime argument the session was opened with, which no store
        keeps), and that restore was its ``404``, though the store held the item (review on #341)."""
        from timbal.state.chat_store import SessionSnapshot

        store = client.app.state.chat_store
        snapshot = SessionSnapshot(session_id="opened-elsewhere", agent="agent", config={"kwargs_unstored": ["tools"]})
        client.portal.call(lambda: store.save(snapshot, expect_version=None, owner=ELSEWHERE))
        key = {"Idempotency-Key": "fire-7"}
        first = post(client, "opened-elsewhere", "wake", {"text": "check in"}, **key)
        assert first.status_code == 202 and first.json()["queued"] == "inbox", first.text
        client.portal.call(store.release_lease, "opened-elsewhere", ELSEWHERE)  # its owner let it go
        again = post(client, "opened-elsewhere", "wake", {"text": "check in"}, **key)
        assert again.status_code == 202, again.text
        assert again.json() == {
            "queued": "inbox",
            "inbox_id": first.json()["inbox_id"],
            "session_id": "opened-elsewhere",
        }
        assert "opened-elsewhere" not in client.app.state.chat_sessions  # nothing of it needed the session here
        # A new key still needs the session: this worker cannot restore it, as on main.
        assert (
            post(client, "opened-elsewhere", "wake", {"text": "new"}, **{"Idempotency-Key": "fire-8"}).status_code
            == 404
        )

    def test_a_keyed_wake_to_the_serving_worker_reads_no_snapshot(self, client, monkeypatch):
        """The session is served here, so it is this agent's: a keyed wake asks the store only for its key (an
        unreadable snapshot does not make it a ``503``) (review on #341)."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        store = client.app.state.chat_store

        async def unreadable(session_id):
            raise OSError("the snapshot cannot be read")

        monkeypatch.setattr(store, "load", unreadable)
        response = post(client, session_id, "wake", {"text": "check in"}, **{"Idempotency-Key": "here-1"})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text

    def test_a_keyed_retry_brings_back_a_session_nobody_serves(self, client, monkeypatch):
        """A retry answered from the store still asks for the session, as any request does: one nobody serves (its
        owner let it go, or died) is restored here, in the background, and what waits in it applied, without waiting
        for a watch's round (here the watch and the sweep never come round) (review on #341)."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 3600.0)
        monkeypatch.setattr(chat_module, "_INBOX_SWEEP_S", 3600.0)
        session_id = served_elsewhere(client)
        key = {"Idempotency-Key": "fire-9"}
        first = post(client, session_id, "wake", {"text": "check in"}, **key)
        assert first.status_code == 202 and first.json()["queued"] == "inbox", first.text
        store = client.app.state.chat_store
        client.portal.call(store.release_lease, session_id, ELSEWHERE)  # its owner let it go: nobody serves it
        again = post(client, session_id, "wake", {"text": "check in"}, **key)
        assert again.status_code == 202 and again.json()["inbox_id"] == first.json()["inbox_id"], again.text
        until(lambda: session_id in client.app.state.chat_sessions, what="the session restored here")
        until(lambda: inbox_waiting(client, session_id) == 0, what="its wake applied")

    def test_a_keyed_post_to_a_session_this_worker_then_lets_go_is_applied(self, client, monkeypatch):
        """Keyed, the serving worker queues the wake in its own inbox; if it lets the session go before its drain
        takes it (idle reaping, a shutdown), the item is restored and applied all the same."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        real_take = ChatInbox.take

        async def held_back(self, target, *args, **kwargs):
            if target is session:
                await asyncio.Event().wait()  # let go before it takes them (cancelled with its lease)
            return await real_take(self, target, *args, **kwargs)

        monkeypatch.setattr(ChatInbox, "take", held_back)
        response = post(client, session_id, "wake", {"text": "keyed"}, **{"Idempotency-Key": "k1"})
        assert response.status_code == 202, response.text
        sessions = client.app.state.chat_sessions
        client.portal.call(lambda: session.close(keep=True))  # let go, as idle reaping does: closed, then unmapped
        if sessions.get(session_id) is session:
            sessions.pop(session_id)
        ran_here(client, session_id)

    def test_a_post_that_may_have_landed_is_watched_too(self, client, monkeypatch):
        """A 503 that says the post may have been queued: if it was, its session is watched like any other."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        monkeypatch.setenv("TIMBAL_CHAT_STORE_TIMEOUT_S", "1")
        session_id = served_elsewhere(client)
        store = client.app.state.chat_store
        real_post = store.post_inbox

        async def lands_then_hangs(*args, **kwargs):
            await real_post(*args, **kwargs)
            await asyncio.sleep(20)

        monkeypatch.setattr(store, "post_inbox", lands_then_hangs)
        assert post(client, session_id, "wake", {"text": "maybe"}).status_code == 503
        monkeypatch.setattr(store, "post_inbox", real_post)
        client.portal.call(store.release_lease, session_id, ELSEWHERE)
        ran_here(client, session_id)

    def test_the_watch_ends_once_nothing_waits_in_the_inbox(self, client, monkeypatch):
        """The owner took the item, and the session still has work of its own (a turn, a pending wake): the
        watch stops there, rather than taking the file's write lock every round for as long as that lasts."""
        import timbal.server.chat as chat_module
        from timbal.state.chat_store import SessionSnapshot

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        store = client.app.state.chat_store
        busy = SessionSnapshot(session_id="busy", agent="agent", wakes=[{"id": "w1", "text": "later"}])
        client.portal.call(lambda: store.save(busy, expect_version=None, owner=ELSEWHERE))
        assert post(client, "busy", "wake", {"text": "check in"}).json()["queued"] == "inbox"
        items = client.portal.call(store.pull_inbox, "busy", ELSEWHERE)
        client.portal.call(store.ack_inbox, "busy", ELSEWHERE, [i["id"] for i in items])  # the owner took it
        watches = lambda: getattr(client.app.state, "chat_queued_watch", None) or {}  # noqa: E731
        until(lambda: watches().get("busy") is None, 10, "the watch's end")

    def test_a_direct_request_waiting_for_queued_work_being_applied_is_not_blamed_on_the_store(
        self, client, monkeypatch
    ):
        monkeypatch.setenv("TIMBAL_CHAT_STORE_TIMEOUT_S", "1")
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        store = client.app.state.chat_store
        client.portal.call(session._inbox.lock.acquire)  # the drain applying a batch
        try:
            client.portal.call(lambda: store.post_inbox(session_id, "wake", wake_item("queued")))
            response = post(client, session_id, "wake", {"text": "check in"})
        finally:
            client.portal.call(session._inbox.lock.release)
        assert response.status_code == 503 and response.headers.get("Retry-After")
        assert "did not answer" not in response.json()["detail"], response.text

    def test_the_watch_restores_a_session_only_once_the_copy_here_is_done_closing(self, client, monkeypatch):
        """This process lets the session go while items wait (idle reaping): until its close is done, that copy may
        still run its turn and holds the session's task store. A copy the watch made meanwhile was a second one
        (under the same lease owner), and the wake was lost between them."""
        import timbal.server.chat as chat_module
        from timbal.core.chat_session import ChatSession

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.02)
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        order = []
        real_take, real_settle = ChatInbox.take, session._settle_store

        async def held_back(self, target, *args, **kwargs):
            if target is session:
                await asyncio.Event().wait()  # let go before it takes them (cancelled with its lease)
            return await real_take(self, target, *args, **kwargs)

        async def slow_settle():
            await asyncio.sleep(0.5)  # (a close that takes a while: the window a second copy was made in)
            await real_settle()
            order.append("closed")

        real_restore = ChatSession.from_store.__func__

        async def restore(cls, *args, **kwargs):
            order.append("restore")
            return await real_restore(cls, *args, **kwargs)

        monkeypatch.setattr(ChatInbox, "take", held_back)
        monkeypatch.setattr(ChatSession, "from_store", classmethod(restore))
        session._settle_store = slow_settle
        response = post(client, session_id, "wake", {"text": "keyed"}, **{"Idempotency-Key": "k1"})
        assert response.status_code == 202, response.text
        client.portal.call(lambda: session.close(keep=True))
        ran_here(client, session_id)
        assert order[:2] == ["closed", "restore"], order
        assert client.app.state.chat_sessions[session_id] is not session


async def _nothing_queued():
    return None


class TestBugbotOn341:
    def test_a_session_whose_lease_was_taken_queues_for_its_new_owner(self, client):
        """The read of what is queued finds the lease gone (another process took the session): the wake is queued
        for that one, and so is the next. It was a 409, again and again, until the drain's next pull (after its long
        poll) let the session go."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        store = client.app.state.chat_store
        client.portal.call(store.release_lease, session_id, process_owner())
        client.portal.call(store.acquire_lease, session_id, ELSEWHERE)  # taken; this copy does not know yet
        for text in ("first", "second"):
            response = post(client, session_id, "wake", {"text": text})
            assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        assert [i["body"]["text"] for i in waiting(client, session_id)] == ["first", "second"]
        assert client.app.state.chat_sessions.get(session_id) is None or client.app.state.chat_sessions[session_id].lost

    def _taken_elsewhere(self, client, session_id):
        store = client.app.state.chat_store
        client.portal.call(store.release_lease, session_id, process_owner())
        client.portal.call(store.acquire_lease, session_id, ELSEWHERE)

    def test_a_request_on_a_copy_another_request_just_let_go_is_queued(self, client, monkeypatch):
        """Two requests in flight: the other one found the lease gone and let the session go; this one had passed
        _session() before that, and its read of what is queued returned at once (the copy is lost). It was sent on
        the dying copy, whose store write is refused: a 409."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        self._taken_elsewhere(client, session_id)

        async def other_request_lost_it():
            session._lose("taken: found by another request")

        monkeypatch.setattr(session, "apply_queued", other_request_lost_it)
        response = post(client, session_id, "wake", {"text": "hi"})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        assert [i["body"]["text"] for i in waiting(client, session_id)] == ["hi"]

    def test_a_wake_whose_copy_is_lost_while_it_is_stored_is_queued(self, client, monkeypatch):
        """Taken here, and the copy lost before the wake was stored (a lost copy writes nothing): it is queued for
        whoever serves the session now."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        self._taken_elsewhere(client, session_id)
        real_wake = session.wake

        def then_lost(*args, **kwargs):
            wake_id = real_wake(*args, **kwargs)
            session._lose("taken while it was stored")
            return wake_id

        monkeypatch.setattr(session, "wake", then_lost)
        monkeypatch.setattr(session, "apply_queued", _nothing_queued)
        response = post(client, session_id, "wake", {"text": "x"})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        assert [i["body"]["text"] for i in waiting(client, session_id)] == ["x"]

    def test_a_wake_whose_copy_was_let_go_while_it_read_what_is_queued_is_queued(self, client, monkeypatch):
        """Let go here (idle reaping) while the route read what is queued: the wake is queued for whoever restores
        the session, which then runs it, not refused as closed (409) though the session lives on in its store."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        real_apply = session.apply_queued

        async def reaped_meanwhile():
            await real_apply()
            await session.close(keep=True)

        monkeypatch.setattr(session, "apply_queued", reaped_meanwhile)
        response = post(client, session_id, "wake", {"text": "x"})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        ran_here(client, session_id)  # restored by the watch, which applied it
        assert client.app.state.chat_sessions[session_id] is not session

    def test_a_wake_stored_before_its_copy_was_let_go_stands_and_is_not_queued_again(self, client, monkeypatch):
        """Its write landed before the copy learned the lease was gone: whoever restores the session runs it, so it
        is answered as taken, and not queued a second time."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        real_flush = session.flush

        async def stored_then_lost():
            await real_flush()  # stored
            session._lose("taken after it was stored")
            await real_flush()  # (raises: another process serves it now)

        monkeypatch.setattr(session, "flush", stored_then_lost)
        response = post(client, session_id, "wake", {"text": "x"})
        assert response.status_code == 202 and "wake_id" in response.json(), response.text
        assert "queued" not in response.json()
        assert inbox_waiting(client, session_id) == 0  # not queued again

    def test_without_an_inbox_a_wake_on_a_copy_let_go_is_still_a_409(self, client, monkeypatch):
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        monkeypatch.setattr(client.app.state.chat_store, "supports_inbox", False)
        real_wake = session.wake

        def then_lost(*args, **kwargs):
            wake_id = real_wake(*args, **kwargs)
            session._lose("taken")
            return wake_id

        monkeypatch.setattr(session, "wake", then_lost)
        response = post(client, session_id, "wake", {"text": "x"})
        assert response.status_code == 409, response.text


class TestReviewRound3On341:
    """Findings of the third review on timbal#341, each reproduced before its fix."""

    def test_a_wake_a_turn_that_never_started_took_is_queued_for_the_new_owner(self, client, monkeypatch):
        """An idle session: its worker takes the wake for a turn, whose start waits on the same save as the route,
        and that save finds another owner. Not taken back at once (the turn holds it), but no run started with it:
        it is dropped as the copy closes. Answered "do not resend", it was nowhere the new owner looks."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        TestBugbotOn341()._taken_elsewhere(client, session_id)  # no patched wake: a real save conflict
        monkeypatch.setattr(session, "apply_queued", _nothing_queued)
        response = post(client, session_id, "wake", {"text": "check in"})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        assert len(waiting(client, session_id)) == 1
        client.portal.call(lambda: asyncio.wait_for(session.wait_closed(), 10))
        # The closed copy's task store is not kept registered for a restore here to adopt (it was, until one did).
        from timbal.state.background import _STORES_BY_RUN_ID

        assert session._store not in _STORES_BY_RUN_ID.values()

    def test_a_post_that_lands_while_the_watch_reads_an_empty_inbox_keeps_it_watching(self, client, monkeypatch):
        """The watch read the inbox empty (the owner took the first item) while a second post was in flight: that
        post found the watch alive and left it to the watch, which then ended on what it had read. Once the owner
        let the session go, nobody applied the second wake."""
        import threading

        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        session_id = served_elsewhere(client)
        store = client.app.state.chat_store
        real_waiting = store.inbox_waiting
        read_empty, release = threading.Event(), asyncio.Event()

        async def a_slow_read(sid):
            count = await real_waiting(sid)
            if count == 0 and not read_empty.is_set():
                read_empty.set()
                await release.wait()  # its answer arrives after the next post's 202
            return count

        monkeypatch.setattr(store, "inbox_waiting", a_slow_read)
        assert post(client, session_id, "wake", {"text": "first"}).json()["queued"] == "inbox"
        first = waiting(client, session_id)
        client.portal.call(store.ack_inbox, session_id, ELSEWHERE, [i["id"] for i in first])  # the owner took it
        assert read_empty.wait(10)
        assert post(client, session_id, "wake", {"text": "second"}).json()["queued"] == "inbox"
        client.portal.call(release.set)
        client.portal.call(store.release_lease, session_id, ELSEWHERE)  # let go before it took the second one
        ran_here(client, session_id)


class TestReviewRound4On341:
    """Findings of the fourth review on timbal#341, each reproduced before its fix."""

    @pytest.mark.parametrize("where", ["post", "queued", "key", "stored", "restore", "create"])
    def test_a_store_that_times_out_with_no_route_deadline_is_a_503(self, client, monkeypatch, where):
        """TIMBAL_CHAT_STORE_TIMEOUT_S=0 (no deadline) and a store whose own call times out: the 503's text read
        the deadline as a number, and the route answered 500 (a post that had landed was then not watched)."""
        import timbal.server.chat as chat_module
        from timbal.core.chat_session import ChatSession

        monkeypatch.setenv("TIMBAL_CHAT_STORE_TIMEOUT_S", "0")
        store = client.app.state.chat_store

        async def times_out(*_args, **_kwargs):
            raise TimeoutError

        if where == "post":
            session_id = served_elsewhere(client)
            real_post = store.post_inbox

            async def lands_then_times_out(*args, **kwargs):
                await real_post(*args, **kwargs)
                raise TimeoutError

            monkeypatch.setattr(store, "post_inbox", lands_then_times_out)
            response = post(client, session_id, "wake", {"text": "w"})
            watches = getattr(client.app.state, "chat_queued_watch", None) or {}
            assert session_id in watches  # watched: it landed
        elif where in ("queued", "key", "stored"):
            session_id = client.post("/chat/sessions", json={}).json()["session_id"]
            session = client.app.state.chat_sessions[session_id]
            if where == "queued":
                monkeypatch.setattr(session, "apply_queued", times_out)
                response = post(client, session_id, "wake", {"text": "w"})
            elif where == "key":
                # Looked up for a keyed wake too large to queue: a retry of an item accepted already is that item.
                monkeypatch.setattr(store, "find_inbox_key", times_out)
                body = {"text": "x" * (300 * 1024)}
                response = post(client, session_id, "wake", body, **{"Idempotency-Key": "big-1"})
            else:
                monkeypatch.setattr(session, "flush", times_out)  # (the routes' own _stored, for main's routes too)
                response = post(client, session_id, "messages", {"text": "hi"})
        elif where == "restore":
            monkeypatch.setattr(chat_module, "_restore_once", times_out)
            response = client.get("/chat/sessions/not-here")
        else:
            monkeypatch.setattr(ChatSession, "flush", times_out)
            response = client.post("/chat/sessions", json={})
        assert response.status_code == 503, response.text
        assert "timed out" in response.json()["detail"], response.text

    def test_no_inbox_statement_scans_the_table(self, client):
        """Every statement the store sends on its inbox finds its rows by an index: the cleanup of a session's old
        keys (on each ack, in the write's transaction) and a session's close and delete scanned every session's
        rows."""
        from timbal.state.chat_store import SessionSnapshot

        store = client.app.state.chat_store
        sent: list[str] = []
        client.portal.call(lambda: store._run(lambda conn: conn.set_trace_callback(sent.append)))
        try:
            for n in range(3):
                sid = f"s{n}"
                client.portal.call(
                    lambda s=sid: store.save(
                        SessionSnapshot(session_id=s, agent="agent"), expect_version=None, owner=ELSEWHERE
                    )
                )
                for k in range(3):
                    key = f"k{k}" if k else None
                    client.portal.call(
                        lambda s=sid, key=key: store.post_inbox(s, "wake", wake_item("x"), idempotency_key=key)
                    )
                items = client.portal.call(lambda s=sid: store.pull_inbox(s, ELSEWHERE))
                client.portal.call(lambda s=sid, i=items: store.ack_inbox(s, ELSEWHERE, [x["id"] for x in i[:2]]))
                client.portal.call(lambda s=sid: store.find_inbox_key(s, "k1"))
                client.portal.call(lambda s=sid: store.inbox_waiting(s))
            client.portal.call(lambda: store.list_ids(with_work=True))
            client.portal.call(lambda: store.unheld_sessions_with_items("agent"))  # the sweep's listing
            client.portal.call(lambda: store.lease_held("s1"))  # the watch's look
            snapshot = client.portal.call(lambda: store.load("s1"))
            closing = SessionSnapshot(session_id="s1", agent="agent", closed=True)
            client.portal.call(lambda: store.save(closing, expect_version=snapshot.version, owner=ELSEWHERE))
            client.portal.call(lambda: store.delete("s2", owner=ELSEWHERE))
        finally:
            client.portal.call(lambda: store._run(lambda conn: conn.set_trace_callback(None)))

        def plan(statement):
            return client.portal.call(
                lambda: store._run(lambda conn: [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + statement)])
            )

        statements = sorted(
            {s for s in sent if "chat_inbox" in s and not s.lstrip().upper().startswith(("CREATE", "EXPLAIN"))}
        )
        assert any("agent = " in s for s in statements)  # (the sweep's listing was recorded)
        assert any("acked_at <" in s for s in statements) and any(
            s.startswith("DELETE FROM chat_inbox WHERE session_id = '") and s.rstrip().endswith("'") for s in statements
        )
        # A scan is of the table, or of every entry of an index: only the partial index of waiting items is small
        # enough for that (the sessions with items waiting, which the inbox watch asks every quarter of a second).
        scans = {
            s: lines
            for s in statements
            for lines in [plan(s)]
            if any(line.startswith("SCAN chat_inbox") and not line.endswith("idx_chat_inbox_waiting") for line in lines)
        }
        assert scans == {}, scans

    def test_a_wake_on_a_session_deleted_while_it_reads_the_inbox_is_refused_as_closed(self, client, monkeypatch):
        """A DELETE as a direct wake reads what is queued (the session closes, not kept): the read stopped there and
        the wake was queued, with a 202, in an inbox the delete then cleared. Refused as closed, as before."""
        store = client.app.state.chat_store
        real_pull, held = store.pull_inbox, {}

        async def deleted_meanwhile(sid, owner, **kwargs):
            if kwargs.get("wait_s"):
                await asyncio.Event().wait()  # the drain: it never takes the item here
            items = await real_pull(sid, owner, **kwargs)
            if items and "session" in held:  # the route's read
                asyncio.ensure_future(held["session"].close())
                await asyncio.sleep(0)  # (closed from here on; the row goes when the close gets to it)
            return items

        monkeypatch.setattr(store, "pull_inbox", deleted_meanwhile)
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = held["session"] = client.app.state.chat_sessions[session_id]
        client.portal.call(lambda: store.post_inbox(session_id, "wake", wake_item("queued")))
        response = post(client, session_id, "wake", {"text": "check in"})
        client.portal.call(lambda: asyncio.wait_for(session.wait_closed(), 10))
        assert response.status_code == 409, response.text


class TestReviewRound5On341:
    """Findings of the fifth review on timbal#341, each reproduced before its fix."""

    @pytest.fixture
    def swept(self, tmp_path, monkeypatch):
        """A server whose inbox sweep and watches look every 50 ms (a third of a lease, 10 s, by default)."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_INBOX_SWEEP_S", 0.05, raising=False)
        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        use_agent(tmp_path, monkeypatch)
        with TestClient(create_app()) as client:
            yield client

    def test_a_running_worker_applies_what_a_worker_that_shut_down_queued(self, swept):
        """Another worker queued a keyed wake for a session it served, and shut down before it applied it: its
        watch went with it. This one, already running, left the wake waiting until a request asked for the
        session. It finds it now, and runs it once the session is free."""
        client = swept
        session_id = served_elsewhere(client)  # (another worker holds it)
        store = client.app.state.chat_store
        client.portal.call(lambda: store.post_inbox(session_id, "wake", wake_item(), idempotency_key="w1"))
        client.portal.call(store.release_lease, session_id, ELSEWHERE)  # it shut down
        ran_here(client, session_id)

    def test_the_sweep_leaves_another_agents_sessions_alone(self, swept, monkeypatch):
        """Several agents may share a store: the sweep never takes the lease of a session that is not this
        agent's, however long its items wait."""
        from timbal.state.chat_store import SessionSnapshot

        client = swept
        store = client.app.state.chat_store
        client.portal.call(lambda: store.save(SessionSnapshot(session_id="theirs", agent="other"), expect_version=None))
        client.portal.call(lambda: store.post_inbox("theirs", "wake", wake_item()))
        leased, real_acquire = [], store.acquire_lease

        async def acquire(session_id, owner):
            leased.append(session_id)
            return await real_acquire(session_id, owner)

        monkeypatch.setattr(store, "acquire_lease", acquire)
        swept_before = getattr(client.app.state, "chat_inbox_sweeps", 0)
        sweeps = lambda: getattr(client.app.state, "chat_inbox_sweeps", 0)  # noqa: E731
        until(lambda: sweeps() >= swept_before + 3, 10, "three sweeps")  # it does sweep
        assert "theirs" not in leased and "theirs" not in client.app.state.chat_sessions

    def test_a_watch_whose_restore_keeps_failing_backs_off(self, swept, monkeypatch):
        """A session with items waiting that cannot be restored for now (its run's trace cannot be read): every
        worker's watch now tries, and each try takes and lets go of the session's lease. It backs off instead of
        trying every round, and stays (the sweep would only start it again)."""
        from timbal.core.chat_session import ChatSession

        client = swept
        session_id = served_elsewhere(client)
        tries = []

        async def unreadable(*_args, **_kwargs):
            tries.append(time.monotonic())
            raise RuntimeError("the trace store cannot be read")

        monkeypatch.setattr(ChatSession, "from_store", classmethod(unreadable))
        store = client.app.state.chat_store
        client.portal.call(lambda: store.post_inbox(session_id, "wake", wake_item()))
        client.portal.call(store.release_lease, session_id, ELSEWHERE)
        until(lambda: bool(tries), 10, "a restore attempt")
        time.sleep(1.5)  # (a window to count the tries in)
        # Rounds of 50 ms: every round is 30 tries in 1.5 s. Doubling to 8 rounds is at most 1 + 4 + 3 = 8 or so
        # (sleeps never end early, so a slow machine only tries less).
        assert len(tries) <= 12, len(tries)
        watches = getattr(client.app.state, "chat_queued_watch", None) or {}
        assert session_id in watches  # still watching, not started again by every sweep

    def test_the_cleanup_of_old_keys_seeks_them_by_their_ack(self, client):
        """On each ack, the session's keys older than a day go, in the write's transaction: found by the session
        alone, that visited every key it kept (25,000 on a busy one), for none to delete."""
        from timbal.state.chat_store import SessionSnapshot

        store = client.app.state.chat_store
        sent: list[str] = []
        client.portal.call(
            lambda: store.save(SessionSnapshot(session_id="s", agent="agent"), expect_version=None, owner=ELSEWHERE)
        )
        item = client.portal.call(lambda: store.post_inbox("s", "wake", wake_item("x"), idempotency_key="k"))
        client.portal.call(lambda: store._run(lambda conn: conn.set_trace_callback(sent.append)))
        try:
            client.portal.call(lambda: store.ack_inbox("s", ELSEWHERE, [item]))
        finally:
            client.portal.call(lambda: store._run(lambda conn: conn.set_trace_callback(None)))
        cleanup = next(s for s in sent if s.startswith("DELETE FROM chat_inbox") and "acked_at <" in s)
        plan = client.portal.call(
            lambda: store._run(lambda conn: [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + cleanup)])
        )
        assert any("acked_at<?" in line for line in plan), plan


class TestReviewRound6On341:
    """Findings of the sixth review on timbal#341, each reproduced before its fix."""

    def test_a_second_server_in_the_process_never_restores_a_session_the_first_serves(self, tmp_path, monkeypatch):
        """Two apps in one process share its lease owner: the second's sweep restored a session the first was
        serving (its lease taken by "the same owner"), ran the item, and the first lost the session on its next
        save. A session a live owner holds, whoever it is, is left to it."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_INBOX_SWEEP_S", 0.05)
        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        use_agent(tmp_path, monkeypatch)
        held, real_take = {}, ChatInbox.take

        async def drain_held(self, target, *args, **kwargs):
            if target is held.get("session"):
                await asyncio.Event().wait()  # the first is busy with it (cancelled as it closes)
            return await real_take(self, target, *args, **kwargs)

        monkeypatch.setattr(ChatInbox, "take", drain_held)
        with TestClient(create_app()) as first, TestClient(create_app()) as second:
            session_id = first.post("/chat/sessions", json={}).json()["session_id"]
            session = held["session"] = first.app.state.chat_sessions[session_id]
            store = first.app.state.chat_store
            first.portal.call(lambda: store.post_inbox(session_id, "wake", wake_item()))
            sweeps = lambda: getattr(second.app.state, "chat_inbox_sweeps", 0)  # noqa: E731
            before = sweeps()
            until(lambda: sweeps() >= before + 4, 10, "the second's sweeps")
            # A watch a sweep started gets rounds of its own (50 ms each) while the second sweeps on.
            later = sweeps()
            until(lambda: sweeps() >= later + 4, 10, "the second's sweeps")
            assert session_id not in second.app.state.chat_sessions
            assert not session.lost and first.app.state.chat_sessions.get(session_id) is session

    def test_no_worker_takes_and_lets_go_of_a_lease_a_live_owner_holds(self, client, monkeypatch):
        """Items wait for a session another live process is draining: every observing worker took and let go of
        its lease every round (two writes each), for as long as an item waited. It looks first, and writes only
        to take a lease that is free."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_INBOX_SWEEP_S", 0.05)
        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        session_id = served_elsewhere(client)
        store = client.app.state.chat_store
        writes, real_acquire = [], store.acquire_lease

        async def acquire(sid, owner):
            writes.append(sid)
            return await real_acquire(sid, owner)

        # Posted through the route (which tries the lease itself, to learn it is held: one write, as on main): its
        # own watch, and (once the sweep's next round runs) the sweep's. Counted from then on.
        assert post(client, session_id, "wake", {"text": "x"}).json()["queued"] == "inbox"
        monkeypatch.setattr(store, "acquire_lease", acquire)
        sweeps = getattr(client.app.state, "chat_inbox_sweeps", 0)
        # A hang guard: the sweep's first round waits out the default interval.
        until(lambda: getattr(client.app.state, "chat_inbox_sweeps", 0) >= sweeps + 4, 15, "four sweeps")
        time.sleep(0.3)  # (a window for the watch's rounds)
        assert session_id not in writes, len(writes)

    def test_a_post_counts_for_a_watch_the_sweep_started(self, client):
        """The sweep starts a watch with nothing counted: the first post found the counter empty and made a new
        one (``or {}``), which the running watch never reads. A post answered during its last empty read was then
        missed, and the item waited for the sweep's next round."""
        import timbal.server.chat as chat_module

        app, store = client.app, client.app.state.chat_store
        agent = app.state.runnable

        async def start_then_post():
            chat_module._watch_queued(app, agent, store, "s", posted=False)  # as the sweep does
            counted = app.state.chat_queued_posts
            chat_module._watch_queued(app, agent, store, "s")  # a post answered meanwhile
            return counted

        counted = client.portal.call(start_then_post)
        assert app.state.chat_queued_posts is counted and counted.get("s") == 1

    def test_a_second_server_starting_in_the_process_does_not_restore_a_session_the_first_serves(
        self, tmp_path, monkeypatch
    ):
        """Its startup restores the sessions with work, and the lease (the same owner) let it take one the first
        server was serving: two copies, the second treating the first's running turn as dead (independent review
        of the fix above). Every way into a restore asks the process's own copies first."""
        use_agent(tmp_path, monkeypatch)
        with TestClient(create_app()) as first:
            session_id = first.post("/chat/sessions", json={}).json()["session_id"]
            session = first.app.state.chat_sessions[session_id]
            go, real_admit = asyncio.Event(), session._admit

            async def admit():  # the message waits: the session has work
                await go.wait()
                await real_admit()

            session._admit = admit
            assert first.post(f"/chat/sessions/{session_id}/messages", json={"text": "held"}).status_code == 202
            with TestClient(create_app()) as second:  # its lifespan restores sessions with work
                assert session_id not in second.app.state.chat_sessions
                response = second.get(f"/chat/sessions/{session_id}")  # nor a request to it
                assert response.status_code == 409, response.text
                assert session_id not in second.app.state.chat_sessions
            first.portal.call(go.set)
            assert not session.lost

    def test_a_session_one_server_let_go_is_restored_by_another_in_the_process(self, tmp_path, monkeypatch):
        """The check is for a copy that is live: once the first server has let the session go (idle reaping,
        closed and kept), the second restores it as before."""
        use_agent(tmp_path, monkeypatch)
        with TestClient(create_app()) as first, TestClient(create_app()) as second:
            session_id = first.post("/chat/sessions", json={}).json()["session_id"]
            session = first.app.state.chat_sessions.pop(session_id)
            first.portal.call(lambda: session.close(keep=True))
            assert second.get(f"/chat/sessions/{session_id}").status_code == 200
            assert session_id in second.app.state.chat_sessions


class TestBugbotOn341Round2:
    def test_a_lease_this_process_kept_after_letting_go_does_not_hold_up_recovery(self, tmp_path, monkeypatch):
        """A copy closed and kept whose lease was not let go (the store did not answer in time, or the release
        failed): the lease is this process's own, unexpired, with no copy here serving it. Read as a live owner's,
        the sweep and the watches left its items for a whole lease (30 s); whether a copy here serves a session is
        the registry's to say, so they restore it at once."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_INBOX_SWEEP_S", 0.05)
        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        use_agent(tmp_path, monkeypatch)
        with TestClient(create_app()) as client:
            store = client.app.state.chat_store
            session_id = client.post("/chat/sessions", json={}).json()["session_id"]
            session = client.app.state.chat_sessions.pop(session_id)

            async def kept_its_lease(*_args, **_kwargs):
                return None  # the release did not happen

            monkeypatch.setattr(store, "release_lease", kept_its_lease)
            client.portal.call(lambda: session.close(keep=True))
            assert client.portal.call(store.lease_held, session_id)  # held, by this process, for ~30 s more
            client.portal.call(lambda: store.post_inbox(session_id, "wake", wake_item()))
            ran_here(client, session_id)  # (well under the lease)


class TestReviewRound7On341:
    """Findings of the seventh review on timbal#341, each reproduced before its fix."""

    def test_the_startup_retry_leaves_sessions_a_live_owner_holds_alone(self, tmp_path, monkeypatch):
        """Sessions whose only work is items in their inbox, skipped at startup because a healthy worker holds
        them: every retry round took and let go of each one's lease (two writes a session), and listed the whole
        store once per session to learn it had items. It asks the session's own inbox, and reads the lease first,
        as the watch does."""
        import timbal.server.chat as chat_module
        from timbal.state.chat_store import SessionSnapshot, SqliteChatSessionStore

        use_agent(tmp_path, monkeypatch)
        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        store.lease_ttl_s = 60.0
        ids = [f"s{n}" for n in range(4)]

        async def seed():
            for session_id in ids:
                snapshot = SessionSnapshot(session_id=session_id, agent="agent")
                await store.save(snapshot, expect_version=None, owner=ELSEWHERE)
                await store.post_inbox(session_id, "wake", wake_item("for the live owner"))

        asyncio.run(seed())
        calls: dict[str, int] = {"acquire": 0, "release": 0, "list": 0, "load": 0}
        real = {name: getattr(SqliteChatSessionStore, name) for name in ("acquire_lease", "release_lease", "list_ids")}
        real_load = SqliteChatSessionStore.load

        def counted(name, key):
            async def call(self, *args, **kwargs):
                calls[key] += 1
                return await real[name](self, *args, **kwargs)

            return call

        async def load(self, session_id):
            if session_id in ids:
                calls["load"] += 1
            return await real_load(self, session_id)

        with TestClient(create_app()) as client:
            assert not any(session_id in client.app.state.chat_sessions for session_id in ids)  # skipped: held
            for name, key in (("acquire_lease", "acquire"), ("release_lease", "release"), ("list_ids", "list")):
                monkeypatch.setattr(SqliteChatSessionStore, name, counted(name, key))
            monkeypatch.setattr(SqliteChatSessionStore, "load", load)
            until(lambda: calls["load"] >= 4 * len(ids), 10, "the retry's rounds")
            assert (calls["acquire"], calls["release"], calls["list"]) == (0, 0, 0), calls

    async def test_the_sweep_reads_the_file_once_a_round_not_once_a_session(self, tmp_path, monkeypatch):
        """The sweep asked whether a copy here served each session it found, and each ask stat-ed the store's
        file on the event loop: with 40 sessions and a slow mount, the loop stood still for every one. The file is
        found on its own thread, once a round; what the loop still reads is the lookup of that thread, which every
        store call makes, and that does not grow with the sessions. Measured against one such call here: its cost
        is the Python version's (3.11's ``Path.resolve`` stats the file after ``realpath``; 3.13's does not)."""
        import os
        import threading
        import types

        import timbal.server.chat as chat_module
        from timbal.state.chat_store import SqliteChatSessionStore

        store = SqliteChatSessionStore(tmp_path / "sweep.db")  # its own file: no other server's sweep reads it
        await store.list_ids()  # (the file exists)
        ids = [f"s{n}" for n in range(40)]
        watched, on_loop, real_stat, real_lstat = [], [], os.stat, os.lstat
        loop_thread = threading.get_ident()

        def seen(path):
            if threading.get_ident() == loop_thread and os.fspath(path).endswith("sweep.db"):
                on_loop.append(os.fspath(path))

        def stat(path, *args, **kwargs):
            seen(path)
            return real_stat(path, *args, **kwargs)

        def lstat(path, *args, **kwargs):
            seen(path)
            return real_lstat(path, *args, **kwargs)

        async def unheld(_agent, *, ignoring=None):  # noqa: ARG001
            return list(ids)

        app = types.SimpleNamespace(state=types.SimpleNamespace(chat_closing=False, chat_sessions={}))
        monkeypatch.setattr(store, "unheld_sessions_with_items", unheld)
        monkeypatch.setattr(chat_module, "_INBOX_SWEEP_S", 0.01)
        monkeypatch.setattr(
            chat_module, "_watch_queued", lambda _app, _agent, _store, session_id, **_: watched.append(session_id)
        )
        monkeypatch.setattr(os, "stat", stat)
        monkeypatch.setattr(os, "lstat", lstat)
        try:
            await store.inbox_waiting("calibrate")  # one store call: what the loop reads for it
            per_call, on_loop[:] = len(on_loop), []
            sweep = asyncio.ensure_future(chat_module._sweep_inboxes(app, types.SimpleNamespace(name="agent"), store))
            try:
                deadline = time.monotonic() + 10  # a hang guard
                while time.monotonic() < deadline and len(watched) < len(ids):
                    await asyncio.sleep(0.01)
            finally:
                sweep.cancel()
                await asyncio.wait({sweep})
        finally:
            monkeypatch.setattr(os, "stat", real_stat)
            monkeypatch.setattr(os, "lstat", real_lstat)
        assert len(watched) >= len(ids)
        rounds = app.state.chat_inbox_sweeps
        # One store call a round (the patched listing makes none): it was 40 a round more, a stat per session.
        assert len(on_loop) <= rounds * per_call, (len(on_loop), rounds, per_call)


class TestReviewRound8On341:
    """Findings of the eighth review on timbal#341, each reproduced before its fix."""

    def test_a_queued_item_holds_what_the_checks_took(self, client):
        """The route checked the trimmed text and key (and the trigger) but queued the body as it came: a wake kept
        what its checks had trimmed. The item is what the checks returned."""
        session_id = served_elsewhere(client)
        body = {"text": "  check in  ", "key": " k1 ", "trigger": {"kind": "cron"}}
        response = post(client, session_id, "wake", body)
        assert response.status_code == 202, response.text
        (wake,) = waiting(client, session_id)
        assert wake["body"] == {
            "text": "check in",
            "key": "k1",
            "tool_policy": "read_only",
            "silent_ok": True,
            "trigger": {"kind": "cron"},
        }

    def test_a_queued_item_is_capped_at_the_platforms_size(self, client):
        """Nothing bounded a queued item, so the store took what the platform's routes refuse (256 KiB) and the
        owner read it back whole. Past it the route answers ``413`` and queues nothing."""
        session_id = served_elsewhere(client)
        response = post(client, session_id, "wake", {"text": "x" * (300 * 1024)})
        assert response.status_code == 413, response.text
        assert waiting(client, session_id) == []

    def test_a_queued_item_is_measured_as_the_store_writes_it(self, client):
        """Independent review of the round: the size was measured with Python's default separators, a byte more
        per key and list element than the store's compact encoding, so a wake the store would hold in 200 KB was
        refused as 300 KB."""
        session_id = served_elsewhere(client)
        response = post(client, session_id, "wake", {"text": "go", "trigger": {"kind": "cron", "xs": [0] * 100_000}})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text


class TestAWakeTooLargeToQueue:
    """A keyed wake goes through the inbox on every worker, the serving one too, so a new one larger than an item may
    be is a ``413`` wherever it is sent; a retry whose key the inbox already took is that item."""

    @pytest.mark.parametrize("where", ["serving", "elsewhere"])
    def test_a_new_oversized_keyed_wake_is_a_413_on_every_worker(self, client, where):
        session_id = (
            client.post("/chat/sessions", json={}).json()["session_id"]
            if where == "serving"
            else served_elsewhere(client)
        )
        body = {"text": "go", "trigger": {"kind": "cron", "blob": "y" * (300 * 1024)}}
        response = post(client, session_id, "wake", body, **{"Idempotency-Key": "big-1"})
        assert response.status_code == 413 and "as queued" in response.json()["detail"], response.text
        assert inbox_rows(client, session_id) == 0
        if where == "serving":
            state, records = turns_and_applied(client, session_id)
            assert state["wakes"] == [] and state["turns"] == 0, state
            assert not {r["kind"] for r in records} & {"wake", "inbox_item"}, records
            # Without a key the serving worker takes it directly, as on main: nothing of it goes to the inbox.
            response = post(client, session_id, "wake", body)
            assert response.status_code == 202 and "wake_id" in response.json(), response.text
            assert inbox_rows(client, session_id) == 0

    @pytest.mark.parametrize("where", ["serving", "elsewhere"])
    def test_an_oversized_retry_of_a_key_already_accepted_is_that_item(self, client, where):
        """The key names an item the inbox took (still waiting, or applied and acked: its key is kept a day): that
        item's answer, whatever this body holds."""
        session_id = (
            client.post("/chat/sessions", json={}).json()["session_id"]
            if where == "serving"
            else served_elsewhere(client)
        )
        key = {"Idempotency-Key": "fire-1"}
        first = post(client, session_id, "wake", {"text": "check in"}, **key)
        assert first.status_code == 202 and first.json()["queued"] == "inbox", first.text
        retry = post(client, session_id, "wake", {"text": "x" * (300 * 1024)}, **key)
        assert retry.status_code == 202, retry.text
        assert retry.json() == {"queued": "inbox", "inbox_id": first.json()["inbox_id"], "session_id": session_id}
        if where == "elsewhere":
            assert [item["id"] for item in waiting(client, session_id)] == [first.json()["inbox_id"]]
        else:
            state, records = settled(client, session_id, lambda _st, rs: wake_turns(rs))
            assert [a["inbox_id"] for a in applied(records)] == [first.json()["inbox_id"]]
            assert len(wake_turns(records)) == 1 and state["turns"] == 1

    @pytest.mark.parametrize("bad", ["too large", "bad key"])
    def test_a_keyed_wake_is_checked_before_the_session_is_looked_up(self, client, bad):
        """A keyed wake that cannot be queued is refused before anything is done for it: on a worker where nobody
        holds the session, looking it up would restore it here (its lease taken, its worker and a recovery started)
        for a request that is then refused (review on #341)."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions.pop(session_id)
        client.portal.call(lambda: session.close(keep=True))  # let go: nobody holds it
        store = client.app.state.chat_store
        if bad == "too large":
            body, headers, status = {"text": "x" * (300 * 1024)}, {"Idempotency-Key": "big-1"}, 413
        else:
            body, headers, status = {"text": "go"}, {"Idempotency-Key": "k" * 300}, 400
        response = post(client, session_id, "wake", body, **headers)
        assert response.status_code == status, response.text
        assert session_id not in client.app.state.chat_sessions  # not restored here
        assert not client.portal.call(lambda: store.lease_held(session_id))
        assert inbox_rows(client, session_id) == 0

    def test_an_oversized_keyed_wake_for_another_agents_session_says_nothing_of_its_inbox(self, client):
        """Another agent's session: an oversized keyed wake is its ``404``, whether or not the key names an item in that
        session's inbox. Looked up first, a key it held turned the answer into another status (review on #341)."""
        from timbal.state.chat_store import SessionSnapshot

        store = client.app.state.chat_store
        snapshot = SessionSnapshot(session_id="not-mine", agent="another_agent")
        client.portal.call(lambda: store.save(snapshot, expect_version=None, owner=ELSEWHERE))
        client.portal.call(lambda: store.post_inbox("not-mine", "wake", wake_item(), idempotency_key="theirs"))
        big = {"text": "x" * (300 * 1024)}
        for key in ("theirs", "new"):
            response = post(client, "not-mine", "wake", big, **{"Idempotency-Key": key})
            assert response.status_code == 404, (key, response.text)

    def test_a_keyed_wake_is_measured_as_it_would_be_queued(self, client):
        """What decides between queuing a keyed wake and a ``413`` is the item the inbox would get (``silent_ok``
        made a bool, an empty trigger as none), not the body as it came: a few bytes off, a wake at the cap was
        refused, or one past it queued. At the cap it is queued; a byte more is a ``413``."""
        from timbal.server.chat import MAX_INBOX_ITEM_BYTES, _queued_size

        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        empty = {"text": "", "key": None, "tool_policy": "read_only", "silent_ok": False, "trigger": None}
        body = {"text": "x" * (MAX_INBOX_ITEM_BYTES - _queued_size(empty)), "silent_ok": 0, "trigger": {}}
        at_the_cap = post(client, session_id, "wake", body, **{"Idempotency-Key": "edge"})
        assert at_the_cap.status_code == 202 and at_the_cap.json()["queued"] == "inbox", at_the_cap.text
        over = post(client, session_id, "wake", {**body, "text": body["text"] + "x"}, **{"Idempotency-Key": "edge-2"})
        assert over.status_code == 413, over.text
