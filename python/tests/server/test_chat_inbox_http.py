"""The Timbal server queueing a request for a session another live process serves (``POST .../messages``,
``.../wake``, ``.../agent_messages``) in the store's inbox: ``202 {"queued": "inbox", "inbox_id"}`` instead of the
``409`` a store without an inbox still answers."""

import asyncio
import json
import textwrap
import time

import pytest
from fastapi.testclient import TestClient
from timbal.server.http import create_app
from timbal.state.chat_store import process_owner

AGENT = textwrap.dedent(
    """
    import json
    import os
    from pathlib import Path
    from timbal import Agent
    from timbal.core.test_model import TestModel
    from timbal.guardrails import Verdict, guardrail
    from timbal.state.tracing.providers import SqliteTracingProvider

    DIR = Path(os.environ["E2E_DIR"])

    def handler(messages):
        text = next((m.collect_text() for m in reversed(messages) if m.role == "user"), "")
        return f"echo: {text.splitlines()[-1][:60]}"

    # Refuses what says "forbidden" while the file `blocking` exists: a refusal a test can lift (a rail that failed).
    rail = guardrail(
        lambda text: Verdict.block("forbidden") if "forbidden" in text and (DIR / "blocking").exists() else True,
        name="forbidden",
        stages=["input"],
    )

    # Redacts a marker: what it takes out must never reach the session store.
    secrets = guardrail(
        lambda text: text.replace("SECRET", "[redacted]") if "SECRET" in text else True,
        name="secrets",
        stages=["input"],
        action="redact",
    )

    # Writes down every message from an agent it screens, with the envelope it saw, while the file `counting` exists.
    def seen(text, ctx):
        peer = (getattr(ctx.payload, "metadata", None) or {}).get("peer")
        if peer and (DIR / "counting").exists():
            with open(DIR / "screens", "a") as screens:
                screens.write(json.dumps({"message_id": peer.get("message_id"), "hops": peer.get("hops")}) + "\\n")
        return True

    counted = guardrail(seen, name="counted", stages=["input"])

    agent = Agent(
        name="agent",
        model=TestModel(handler=handler),
        guardrails=[rail, secrets, counted],
        tracing_provider=SqliteTracingProvider.configured(_path=DIR / "timbal.db"),
    )
    """
)

ELSEWHERE = "elsewhere:1:x"  # another host's process: only its lease's expiry would free the session


@pytest.fixture
def client(tmp_path, monkeypatch):
    (tmp_path / "agent.py").write_text(AGENT)
    monkeypatch.setenv("E2E_DIR", str(tmp_path))
    monkeypatch.setenv("TIMBAL_RUNNABLE", f"{tmp_path / 'agent.py'}::agent")
    monkeypatch.delenv("TIMBAL_CHAT_STORE", raising=False)
    with TestClient(create_app()) as client:
        yield client


def served_elsewhere(client) -> str:
    """A stored session that another live process serves now: this one let it go, the other took it."""
    session_id = client.post("/chat/sessions", json={"busy_mode": "followup"}).json()["session_id"]
    session = client.app.state.chat_sessions.pop(session_id)
    client.portal.call(lambda: session.close(keep=True))
    client.portal.call(client.app.state.chat_store.acquire_lease, session_id, ELSEWHERE)
    return session_id


def waiting(client, session_id):
    return client.portal.call(client.app.state.chat_store.pull_inbox, session_id, ELSEWHERE)


def post(client, session_id, route, body, **headers):
    return client.post(f"/chat/sessions/{session_id}/{route}", json=body, headers=headers)


class TestQueued:
    def test_a_message_is_queued_for_the_process_that_serves_the_session(self, client):
        session_id = served_elsewhere(client)
        assert client.get(f"/chat/sessions/{session_id}").status_code == 409  # reads still say where it is
        response = post(client, session_id, "messages", {"text": "hi", "mode": "steer"})
        assert response.status_code == 202, response.text
        answer = response.json()
        assert answer == {"queued": "inbox", "inbox_id": answer["inbox_id"], "session_id": session_id}
        (item,) = waiting(client, session_id)
        assert (item["id"], item["kind"], item["body"]) == (
            answer["inbox_id"],
            "message",
            {"text": "hi", "mode": "steer"},
        )

    def test_a_wake_is_queued(self, client):
        session_id = served_elsewhere(client)
        body = {"text": "check in", "key": "daily", "tool_policy": ["lookup"], "trigger": {"kind": "routine"}}
        response = post(client, session_id, "wake", body)
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        (item,) = waiting(client, session_id)
        assert item["kind"] == "wake"
        assert item["body"] == {**body, "silent_ok": True}

    def test_an_agent_message_is_queued(self, client):
        session_id = served_elsewhere(client)
        body = {"from": "bob", "text": "done", "message_id": "am_1", "priority": "urgent", "hops": 2}
        response = post(client, session_id, "agent_messages", body)
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        (item,) = waiting(client, session_id)
        assert item["kind"] == "agent_message"
        # (``screened``: what the recipient's rails decided where it was queued: which rails, none of them fired, and
        # no id of its own, since the sender gave one)
        screened = item["body"].pop("screened")
        assert item["body"] == {**body, "reply_to": None}
        assert screened["records"] == [] and screened["message_id"] is None and screened["rails"]

    def test_what_was_queued_is_applied_once_the_session_is_served_here(self, client):
        session_id = served_elsewhere(client)
        post(client, session_id, "messages", {"text": "one"})
        post(client, session_id, "wake", {"text": "check in"})
        post(client, session_id, "agent_messages", {"from": "bob", "text": "two", "message_id": "am_1"})
        client.portal.call(client.app.state.chat_store.release_lease, session_id, ELSEWHERE)  # it let go
        assert client.get(f"/chat/sessions/{session_id}").status_code == 200  # restored here
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            state = client.get(f"/chat/sessions/{session_id}").json()
            log = client.get(f"/chat/sessions/{session_id}/log", params={"after": 0, "limit": 2000}).json()
            applied = [
                e["data"]
                for e in log["events"]
                if isinstance(e["data"], dict) and e["data"].get("kind") == "inbox_item"
            ]
            # (the agent's message rides with the user's turn, as any session event does; the wake has its own)
            if len(applied) == 3 and state["turns"] == 2 and not state["busy"] and not state["pending"]:
                break
            time.sleep(0.02)
        else:
            raise AssertionError(f"the queued work did not run: {state}")
        assert sorted(a["item_kind"] for a in applied) == ["agent_message", "message", "wake"]
        assert client.portal.call(client.app.state.chat_store.pull_inbox, session_id, process_owner()) == []


class TestIdempotency:
    def test_a_message_repeated_with_its_key_is_the_same_item(self, client):
        session_id = served_elsewhere(client)
        first = post(client, session_id, "messages", {"text": "hi"}, **{"Idempotency-Key": "send-1"})
        again = post(client, session_id, "messages", {"text": "hi"}, **{"Idempotency-Key": "send-1"})
        other = post(client, session_id, "messages", {"text": "hi"}, **{"Idempotency-Key": "send-2"})
        assert first.json()["inbox_id"] == again.json()["inbox_id"] != other.json()["inbox_id"]
        assert len(waiting(client, session_id)) == 2

    def test_a_wake_repeated_with_its_key_is_the_same_item(self, client):
        session_id = served_elsewhere(client)
        first = post(client, session_id, "wake", {"text": "w"}, **{"Idempotency-Key": "fire-9"})
        again = post(client, session_id, "wake", {"text": "w"}, **{"Idempotency-Key": "fire-9"})
        assert first.json()["inbox_id"] == again.json()["inbox_id"]
        assert len(waiting(client, session_id)) == 1

    def test_an_agent_message_is_keyed_by_its_sender_and_id(self, client):
        session_id = served_elsewhere(client)
        body = {"from": "bob", "text": "done", "message_id": "am_1"}
        first = post(client, session_id, "agent_messages", body)
        again = post(client, session_id, "agent_messages", body)
        from_carol = post(client, session_id, "agent_messages", {**body, "from": "carol"})
        unkeyed = [post(client, session_id, "agent_messages", {"from": "bob", "text": "x"}) for _ in range(2)]
        assert first.json()["inbox_id"] == again.json()["inbox_id"] != from_carol.json()["inbox_id"]
        assert unkeyed[0].json()["inbox_id"] != unkeyed[1].json()["inbox_id"]
        assert len(waiting(client, session_id)) == 4

    @pytest.mark.parametrize("key", ["", "k" * 256])
    def test_a_key_the_store_cannot_take_is_a_400(self, client, key):
        session_id = served_elsewhere(client)
        response = post(client, session_id, "messages", {"text": "hi"}, **{"Idempotency-Key": key})
        assert response.status_code == 400, response.text
        assert waiting(client, session_id) == []


class TestRefusedBeforeQueuing:
    """What the serving process would refuse is refused here: it could tell nobody."""

    @pytest.mark.parametrize(
        ("route", "body", "status"),
        [
            ("messages", {"text": 5}, 400),
            ("messages", {"text": "   "}, 400),
            ("messages", {"text": "hi", "mode": "sideways"}, 400),
            ("messages", {"text": "NaN", "mode": float("nan")}, 400),
            ("wake", {"text": "   "}, 400),
            ("wake", {"text": "w", "trigger": {"kind": "user_message"}}, 400),
            ("wake", {"text": "w", "trigger": {"wake_id": "mine"}}, 400),
            ("wake", {"text": "w", "tool_policy": "everything"}, 400),
            ("agent_messages", {"from": "bob", "text": "x", "priority": "asap"}, 422),
            ("agent_messages", {"from": "no spaces", "text": "x"}, 422),
            ("agent_messages", {"from": "bob", "text": "   "}, 422),
            ("agent_messages", {"from": "bob", "text": "x", "message_id": "not an id"}, 422),
            ("agent_messages", {"from": "bob", "text": "x" * 4001}, 422),
            ("agent_messages", {"from": "bob", "text": "x", "hops": "2"}, 400),
        ],
    )
    def test_a_bad_request_queues_nothing(self, client, route, body, status):
        session_id = served_elsewhere(client)
        if isinstance(body.get("mode"), float):
            response = client.post(
                f"/chat/sessions/{session_id}/{route}",
                content='{"text": "hi", "mode": NaN}',
                headers={"Content-Type": "application/json"},
            )
        else:
            response = post(client, session_id, route, body)
        assert response.status_code == status, response.text
        if status == 422:
            assert response.json()["reason"] == "invalid"
        assert waiting(client, session_id) == []

    def test_an_unknown_session_is_a_404(self, client):
        response = post(client, "no-such-session", "messages", {"text": "hi"})
        assert response.status_code == 404, response.text


class TestTheCap:
    def test_a_full_inbox_is_a_429(self, client):
        session_id = served_elsewhere(client)
        client.app.state.chat_store.max_inbox_items = 2
        assert post(client, session_id, "messages", {"text": "1"}).status_code == 202
        assert post(client, session_id, "wake", {"text": "2"}).status_code == 202
        response = post(client, session_id, "messages", {"text": "3"})
        assert response.status_code == 429, response.text
        assert response.headers.get("Retry-After") and "2 inbox items" in response.json()["detail"]
        assert len(waiting(client, session_id)) == 2


class TestAStoreThatDoesNotAnswer:
    @pytest.mark.parametrize("keyed", [False, True])
    def test_a_post_that_may_have_landed_is_a_503_without_retry_after(self, client, monkeypatch, keyed):
        """``Retry-After`` on a ``503`` from these routes means nothing was accepted (``RemotePeer`` reads it as
        "not sent", and a model then sends again under a new id). A post that may have landed never says so,
        keyed or not; the detail says whether a retry with the key is safe."""
        session_id = served_elsewhere(client)
        # A bound above what a slow disk adds to every call (TIMBAL_TEST_SLOW_IO), far below forever.
        monkeypatch.setenv("TIMBAL_CHAT_STORE_TIMEOUT_S", "1")
        store = client.app.state.chat_store

        async def hangs(*_args, **_kwargs):
            await asyncio.Event().wait()

        monkeypatch.setattr(store, "post_inbox", hangs)
        headers = {"Idempotency-Key": "send-1"} if keyed else {}
        response = post(client, session_id, "messages", {"text": "hi"}, **headers)
        assert response.status_code == 503, response.text
        assert "Retry-After" not in response.headers
        assert ("same Idempotency-Key" in response.json()["detail"]) is keyed

    def test_a_store_that_fails_says_so(self, client, monkeypatch):
        session_id = served_elsewhere(client)
        store = client.app.state.chat_store

        async def fails(*_args, **_kwargs):
            raise OSError("disk I/O error")

        monkeypatch.setattr(store, "post_inbox", fails)
        response = post(client, session_id, "messages", {"text": "hi"})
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


def turns_and_applied(client, session_id):
    state = client.get(f"/chat/sessions/{session_id}").json()
    log = client.get(f"/chat/sessions/{session_id}/log", params={"after": 0, "limit": 2000}).json()
    records = [e["data"] for e in log["events"] if isinstance(e["data"], dict) and e["data"].get("type") == "SESSION"]
    return state, records


def settled(client, session_id, done, timeout=30.0):
    deadline = time.monotonic() + timeout  # a hang guard
    while time.monotonic() < deadline:
        state, records = turns_and_applied(client, session_id)
        if done(state, records) and not state["busy"] and not state["pending"]:
            return state, records
        time.sleep(0.02)
    raise AssertionError(f"never settled: {state}")


class TestAKeyedRequestToTheServingWorker:
    """With a key, the serving worker queues the request in the inbox too: a retry is the same item whichever
    worker it reaches (it was a second message when the retry reached the serving worker directly)."""

    def test_a_retry_that_reaches_the_serving_worker_is_the_same_message(self, client):
        session_id = served_elsewhere(client)
        first = post(client, session_id, "messages", {"text": "pay me"}, **{"Idempotency-Key": "send-1"})
        assert first.json()["queued"] == "inbox"
        client.portal.call(client.app.state.chat_store.release_lease, session_id, ELSEWHERE)
        assert client.get(f"/chat/sessions/{session_id}").status_code == 200  # served here from now on
        again = post(client, session_id, "messages", {"text": "pay me"}, **{"Idempotency-Key": "send-1"})
        assert again.status_code == 202 and again.json()["inbox_id"] == first.json()["inbox_id"], again.text
        state, records = settled(client, session_id, lambda st, _rs: st["turns"] >= 1)
        assert [r["text"] for r in records if r["kind"] == "message"] == ["pay me"]
        assert state["turns"] == 1

    def test_a_keyed_message_to_the_serving_worker_is_applied(self, client):
        session_id = client.post("/chat/sessions", json={"busy_mode": "followup"}).json()["session_id"]
        response = post(client, session_id, "messages", {"text": "hi"}, **{"Idempotency-Key": "k"})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        again = post(client, session_id, "messages", {"text": "hi"}, **{"Idempotency-Key": "k"})
        assert again.json()["inbox_id"] == response.json()["inbox_id"]
        state, records = settled(client, session_id, lambda st, _rs: st["turns"] >= 1)
        assert [r["text"] for r in records if r["kind"] == "message"] == ["hi"] and state["turns"] == 1

    def test_without_a_key_the_serving_worker_answers_as_before(self, client):
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        response = post(client, session_id, "messages", {"text": "hi"})
        assert response.status_code == 202 and "message" in response.json() and "queued" not in response.json()

    def test_a_store_without_an_inbox_ignores_the_header(self, client, monkeypatch):
        """As before the inbox: not looked at (one a store could not take is no 400)."""
        monkeypatch.setattr(client.app.state.chat_store, "supports_inbox", False)
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        response = post(client, session_id, "messages", {"text": "hi"}, **{"Idempotency-Key": "k" * 300})
        assert response.status_code == 202 and "message" in response.json(), response.text

    def test_a_store_without_an_inbox_refuses_a_held_session_before_reading_the_body(self, client, monkeypatch):
        session_id = served_elsewhere(client)
        monkeypatch.setattr(client.app.state.chat_store, "supports_inbox", False)
        response = client.post(
            f"/chat/sessions/{session_id}/messages", content="not json", headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 409, response.text


class TestOrder:
    def test_a_queued_message_comes_before_a_later_direct_one(self, client):
        """Queued by another process (its sender had its 202), then a direct one: the serving worker's drain
        sees the other's post only at its watch's next look, and the direct message went first."""
        store = client.app.state.chat_store
        store.inbox_poll_s = 60.0  # (before the session starts its drain: the watch looks this rarely)
        session_id = client.post("/chat/sessions", json={"busy_mode": "followup"}).json()["session_id"]

        def other_process():
            import sqlite3

            conn = sqlite3.connect(str(store.path), timeout=10)
            conn.execute(
                "INSERT INTO chat_inbox (id, session_id, kind, body, posted_at) VALUES (?, ?, ?, ?, ?)",
                ("in_first", session_id, "message", '{"text": "first", "mode": null}', time.time()),
            )
            conn.commit()
            conn.close()

        other_process()
        assert post(client, session_id, "messages", {"text": "second"}).status_code == 202
        _, records = settled(client, session_id, lambda st, _rs: st["turns"] >= 2, timeout=10)
        assert [r["text"] for r in records if r["kind"] == "message"] == ["first", "second"]


def test_startup_restores_a_session_whose_only_work_is_its_inbox(tmp_path, monkeypatch):
    """Skipped at startup (its old process's lease still looked live), retried until it is free: a session with
    nothing pending but items in its inbox has work too (it was dropped at the first retry, its items left)."""
    import timbal.server.chat as chat_module
    from timbal.state.chat_store import SessionSnapshot, SqliteChatSessionStore

    (tmp_path / "agent.py").write_text(AGENT)
    monkeypatch.setenv("E2E_DIR", str(tmp_path))
    monkeypatch.setenv("TIMBAL_RUNNABLE", f"{tmp_path / 'agent.py'}::agent")
    monkeypatch.delenv("TIMBAL_CHAT_STORE", raising=False)
    monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.1)
    store = SqliteChatSessionStore(tmp_path / "timbal.db")
    store.lease_ttl_s = 60.0

    async def seed():
        await store.save(SessionSnapshot(session_id="s1", agent="agent"), expect_version=None, owner=ELSEWHERE)
        await store.post_inbox("s1", "message", {"text": "queued while it moved", "mode": None})

    asyncio.run(seed())
    with TestClient(create_app()) as client:
        sessions = client.app.state.chat_sessions
        assert "s1" not in sessions  # skipped: the lease was still live
        client.portal.call(client.app.state.chat_store.release_lease, "s1", ELSEWHERE)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (sessions.get("s1") and sessions["s1"].turns == 1):
            time.sleep(0.05)
        assert sessions.get("s1") is not None and sessions["s1"].turns == 1


class TestReviewOn341:
    """Findings of the review on timbal#341, each reproduced before its fix."""

    def test_a_session_of_another_agent_is_not_queued_for(self, client):
        """Two agents on one store: the lease is met before the snapshot's agent is read, and the request was
        queued for a session that is not this agent's (its own worker would then run it)."""
        from timbal.state.chat_store import SessionSnapshot

        store = client.app.state.chat_store
        snapshot = SessionSnapshot(session_id="not-mine", agent="another_agent")
        client.portal.call(lambda: store.save(snapshot, expect_version=None, owner=ELSEWHERE))
        for route, body in (
            ("messages", {"text": "hi"}),
            ("wake", {"text": "check"}),
            ("agent_messages", {"from": "bob", "text": "x", "message_id": "am_1"}),
        ):
            response = post(client, "not-mine", route, body)
            assert response.status_code == 404, (route, response.text)
        assert waiting(client, "not-mine") == []

    def test_work_queued_for_a_session_its_owner_then_lets_go_is_applied(self, client, monkeypatch):
        """The owner lets the session go (idle reaping) before it pulls what was queued: the worker that took the
        request restores the session once it is free, and applies it (it waited for the next startup)."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        session_id = served_elsewhere(client)
        assert post(client, session_id, "messages", {"text": "while it moved"}).json()["queued"] == "inbox"
        client.portal.call(client.app.state.chat_store.release_lease, session_id, ELSEWHERE)  # let go, undrained
        deadline = time.monotonic() + 10
        sessions = client.app.state.chat_sessions
        while time.monotonic() < deadline and not (sessions.get(session_id) and sessions[session_id].turns == 1):
            time.sleep(0.02)
        assert sessions.get(session_id) is not None and sessions[session_id].turns == 1

    def _restored_anew(self, client, session_id):
        """This process lets the session go and serves it again from the store: what it held only in memory
        (the last messages from agents, by sender and id) is gone."""
        session = client.app.state.chat_sessions.pop(session_id)
        client.portal.call(lambda: session.close(keep=True))
        assert client.get(f"/chat/sessions/{session_id}").status_code == 200

    def test_an_agent_message_queued_then_retried_at_its_new_owner_is_a_duplicate(self, client):
        session_id = served_elsewhere(client)
        body = {"from": "bob", "text": "the build is green", "message_id": "am_9"}
        assert post(client, session_id, "agent_messages", body).json()["queued"] == "inbox"
        client.portal.call(client.app.state.chat_store.release_lease, session_id, ELSEWHERE)
        assert client.get(f"/chat/sessions/{session_id}").status_code == 200  # restored here, the item applied
        settled(client, session_id, lambda st, _rs: st["turns"] == 1)
        self._restored_anew(client, session_id)
        retried = post(client, session_id, "agent_messages", body)
        assert retried.status_code == 202 and retried.json()["duplicate"] is True, retried.text
        state, records = settled(client, session_id, lambda _st, _rs: True)
        assert state["turns"] == 1 and len([r for r in records if r["kind"] == "agent_message"]) == 0

    @pytest.mark.xfail(
        strict=True,
        reason="Known gap, as on main: a message taken directly, consumed by a turn and forgotten by a restore is not "
        "known to the session's dedupe, so a retry through another worker is queued again. Recording every direct "
        "message's key in the store would cost every worker a write and a row per message (review on #341).",
    )
    def test_an_agent_message_taken_directly_then_retried_through_another_worker_is_not_queued(self, client):
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        body = {"from": "bob", "text": "the build is green", "message_id": "am_9"}
        first = post(client, session_id, "agent_messages", body)
        assert first.status_code == 202 and first.json()["duplicate"] is False, first.text
        settled(client, session_id, lambda st, _rs: st["turns"] == 1)
        session = client.app.state.chat_sessions.pop(session_id)
        client.portal.call(lambda: session.close(keep=True))
        client.portal.call(client.app.state.chat_store.acquire_lease, session_id, ELSEWHERE)  # another worker has it
        retried = post(client, session_id, "agent_messages", body)
        assert retried.status_code == 202, retried.text
        assert waiting(client, session_id) == []  # the same message: nothing more queued for it

    def test_a_direct_request_waits_no_longer_than_the_store_bound_for_what_is_queued(self, client, monkeypatch):
        """The read of what is queued comes before the request is taken: a store that does not answer is a 503
        that took nothing (with Retry-After), within the routes' bound, not a request that waits with it."""
        # A bound above what a slow disk adds to every call (TIMBAL_TEST_SLOW_IO), far below how long the read hangs.
        monkeypatch.setenv("TIMBAL_CHAT_STORE_TIMEOUT_S", "1")
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        store = client.app.state.chat_store

        async def hangs(*_args, **_kwargs):
            await asyncio.sleep(20)
            return []

        monkeypatch.setattr(store, "pull_inbox", hangs)
        started = time.monotonic()
        response = post(client, session_id, "messages", {"text": "hi"})
        assert time.monotonic() - started < 15  # a hang guard: it answered, it did not wait out the read
        assert response.status_code == 503 and response.headers.get("Retry-After"), response.text
        assert client.app.state.chat_sessions[session_id].pending_messages() == []

    def test_a_direct_request_is_not_taken_ahead_of_queued_work_it_could_not_read(self, client, monkeypatch):
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        store = client.app.state.chat_store

        async def fails(*_args, **_kwargs):
            raise OSError("disk I/O error")

        monkeypatch.setattr(store, "pull_inbox", fails)
        response = post(client, session_id, "wake", {"text": "check in"})
        assert response.status_code == 503 and response.headers.get("Retry-After"), response.text
        assert client.app.state.chat_sessions[session_id]._wakes == []

    def test_senders_and_ids_with_colons_are_different_messages(self, client):
        session_id = served_elsewhere(client)
        first = post(client, session_id, "agent_messages", {"from": "support:eu", "text": "a", "message_id": "7"})
        second = post(client, session_id, "agent_messages", {"from": "support", "text": "b", "message_id": "eu:7"})
        assert first.json()["inbox_id"] != second.json()["inbox_id"]
        assert sorted(i["body"]["text"] for i in waiting(client, session_id)) == ["a", "b"]


def inbox_rows(client, session_id):
    def count(conn):
        return conn.execute("SELECT count(*) FROM chat_inbox WHERE session_id = ?", (session_id,)).fetchone()[0]

    return client.portal.call(client.app.state.chat_store._run, count)


class TestReviewRound2On341:
    """Findings of the second review on timbal#341 (of the fixes for the first), each reproduced before its fix."""

    def test_a_queued_agent_message_the_owner_refused_is_screened_again_when_retried(self, client, tmp_path):
        """Refused where it was applied (its guardrail), then retried directly: screened again (the rail may have
        failed for a moment), not answered as a duplicate that was delivered. Queued as an earlier version queued
        it, unscreened (today's route screens it as it queues it, and the owner then takes it as screened): the
        owner screens such an item itself."""
        from timbal.server.chat import _agent_message_key

        session_id = served_elsewhere(client)
        body = {"from": "bob", "text": "a forbidden request", "message_id": "am_r1"}
        store = client.app.state.chat_store
        item = {**body, "reply_to": None, "priority": "normal", "hops": 0}
        key = _agent_message_key("bob", "am_r1")
        client.portal.call(lambda: store.post_inbox(session_id, "agent_message", item, idempotency_key=key))
        (tmp_path / "blocking").touch()  # the owner's screening, as it applies it, refuses it
        client.portal.call(client.app.state.chat_store.release_lease, session_id, ELSEWHERE)
        assert client.get(f"/chat/sessions/{session_id}").status_code == 200  # restored here: refused, logged
        settled(client, session_id, lambda _st, rs: any(r["kind"] == "inbox_refused" for r in rs))
        retried = post(client, session_id, "agent_messages", body)
        assert retried.status_code == 403 and retried.json()["reason"] == "blocked", retried.text
        (tmp_path / "blocking").unlink()  # the rail lets it through now: the retry is taken
        again = post(client, session_id, "agent_messages", body)
        assert again.status_code == 202 and again.json()["duplicate"] is False, again.text

    def test_a_duplicate_still_pending_says_pending(self, client):
        """No turn has taken it yet: a retry is a duplicate of a message still pending (the key the store kept for
        it said "delivered")."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        go, real_admit = asyncio.Event(), session._admit

        async def admit():  # no turn takes it meanwhile
            await go.wait()
            await real_admit()

        session._admit = admit
        body = {"from": "bob", "text": "hold on", "message_id": "am_p"}
        first = post(client, session_id, "agent_messages", body)
        again = post(client, session_id, "agent_messages", body)
        client.portal.call(go.set)
        assert first.json()["duplicate"] is False and again.json()["duplicate"] is True
        assert first.json()["state"] == again.json()["state"] == "pending", (first.text, again.text)

    def test_a_message_taken_directly_writes_nothing_to_the_inbox(self, client):
        """A single worker never queues: it must not pay a write and a row per message from an agent."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        for n in range(5):
            response = post(
                client, session_id, "agent_messages", {"from": "bob", "text": f"m{n}", "message_id": f"am_{n}"}
            )
            assert response.status_code == 202
        assert inbox_rows(client, session_id) == 0

    def test_a_store_whose_post_takes_no_agent_still_queues_and_refuses_other_agents(self, client, monkeypatch):
        """A store written before ``agent=``: its post is not handed it (it raised TypeError, a 400 that RemotePeer
        read as "invalid"), and another agent's session is refused all the same."""
        from timbal.state.chat_store import SessionSnapshot

        store = client.app.state.chat_store
        real_post = store.post_inbox

        async def older(session_id, kind, body, *, idempotency_key=None):
            return await real_post(session_id, kind, body, idempotency_key=idempotency_key)

        monkeypatch.setattr(store, "post_inbox", older)
        session_id = served_elsewhere(client)
        assert post(client, session_id, "messages", {"text": "hi"}).status_code == 202
        snapshot = SessionSnapshot(session_id="not-mine", agent="another_agent")
        client.portal.call(lambda: store.save(snapshot, expect_version=None, owner=ELSEWHERE))
        assert post(client, "not-mine", "messages", {"text": "hi"}).status_code == 404

    def test_another_agents_session_held_elsewhere_is_a_404_on_every_route(self, client):
        from timbal.state.chat_store import SessionSnapshot

        store = client.app.state.chat_store
        snapshot = SessionSnapshot(session_id="not-mine", agent="another_agent")
        client.portal.call(lambda: store.save(snapshot, expect_version=None, owner=ELSEWHERE))
        assert client.get("/chat/sessions/not-mine").status_code == 404
        assert client.post("/chat/sessions/not-mine/interrupt").status_code == 404
        assert client.post("/chat/sessions/not-mine/resume", json={"resume": {"a": True}}).status_code == 404

    def test_a_keyed_post_to_a_session_this_worker_then_lets_go_is_applied(self, client, monkeypatch):
        """Keyed, the serving worker queues the request in its own inbox; if it lets the session go before its
        drain takes it (idle reaping, a shutdown), the item is restored and applied all the same."""
        import timbal.server.chat as chat_module
        from timbal.core.chat_session import ChatSession

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        real_take = ChatSession._take_items

        async def held_back(self, items):
            if self is session:
                await asyncio.Event().wait()  # let go before it takes them (cancelled with its lease)
            return await real_take(self, items)

        monkeypatch.setattr(ChatSession, "_take_items", held_back)
        assert post(client, session_id, "messages", {"text": "keyed"}, **{"Idempotency-Key": "k1"}).status_code == 202
        sessions = client.app.state.chat_sessions
        client.portal.call(lambda: session.close(keep=True))  # let go, as idle reaping does: closed, then unmapped
        if sessions.get(session_id) is session:
            sessions.pop(session_id)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (sessions.get(session_id) and sessions[session_id].turns == 1):
            time.sleep(0.02)
        assert sessions.get(session_id) is not None and sessions[session_id].turns == 1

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
        assert post(client, session_id, "messages", {"text": "maybe"}).status_code == 503
        monkeypatch.setattr(store, "post_inbox", real_post)
        client.portal.call(store.release_lease, session_id, ELSEWHERE)
        sessions = client.app.state.chat_sessions
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (sessions.get(session_id) and sessions[session_id].turns == 1):
            time.sleep(0.02)
        assert sessions.get(session_id) is not None and sessions[session_id].turns == 1

    def test_the_watch_ends_once_nothing_waits_in_the_inbox(self, client, monkeypatch):
        """The owner took the item, and the session still has work of its own (a turn, a pending event): the
        watch stops there, rather than taking the file's write lock every round for as long as that lasts."""
        import timbal.server.chat as chat_module
        from timbal.state.chat_store import SessionSnapshot

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        store = client.app.state.chat_store
        busy = SessionSnapshot(session_id="busy", agent="agent", wakes=[{"id": "w1", "text": "later"}])
        client.portal.call(lambda: store.save(busy, expect_version=None, owner=ELSEWHERE))
        assert post(client, "busy", "messages", {"text": "hi"}).json()["queued"] == "inbox"
        items = client.portal.call(store.pull_inbox, "busy", ELSEWHERE)
        client.portal.call(store.ack_inbox, "busy", ELSEWHERE, [i["id"] for i in items])  # the owner took it
        deadline = time.monotonic() + 10
        watches = lambda: getattr(client.app.state, "chat_queued_watch", None) or {}  # noqa: E731
        while time.monotonic() < deadline and watches().get("busy") is not None:
            time.sleep(0.02)
        assert watches().get("busy") is None

    def test_a_client_key_cannot_take_an_agents_key(self, client):
        session_id = served_elsewhere(client)
        response = post(client, session_id, "messages", {"text": "hi"}, **{"Idempotency-Key": "agent_message:3:bob:m1"})
        assert response.status_code == 400, response.text
        assert waiting(client, session_id) == []

    def test_a_direct_request_waiting_for_queued_work_being_applied_is_not_blamed_on_the_store(
        self, client, monkeypatch
    ):
        monkeypatch.setenv("TIMBAL_CHAT_STORE_TIMEOUT_S", "1")
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        store = client.app.state.chat_store
        client.portal.call(session._inbox_lock.acquire)  # the drain applying a slow batch (a guardrail's model call)
        try:
            client.portal.call(lambda: store.post_inbox(session_id, "message", {"text": "queued", "mode": None}))
            response = post(client, session_id, "messages", {"text": "hi"})
        finally:
            client.portal.call(session._inbox_lock.release)
        assert response.status_code == 503 and response.headers.get("Retry-After")
        assert "did not answer" not in response.json()["detail"], response.text

    def test_the_watch_restores_a_session_only_once_the_copy_here_is_done_closing(self, client, monkeypatch):
        """This process lets the session go while items wait (idle reaping): until its close is done, that copy may
        still run its turn and holds the session's task store. A copy the watch made meanwhile was a second one
        (under the same lease owner), and the message was lost between them."""
        import timbal.server.chat as chat_module
        from timbal.core.chat_session import ChatSession

        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.02)
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        order = []
        real_take, real_settle = ChatSession._take_items, session._settle_store

        async def held_back(self, items):
            if self is session:
                await asyncio.Event().wait()  # let go before it takes them (cancelled with its lease)
            return await real_take(self, items)

        async def slow_settle():
            await asyncio.sleep(0.5)
            await real_settle()
            order.append("closed")

        real_restore = ChatSession.from_store.__func__

        async def restore(cls, *args, **kwargs):
            order.append("restore")
            return await real_restore(cls, *args, **kwargs)

        monkeypatch.setattr(ChatSession, "_take_items", held_back)
        monkeypatch.setattr(ChatSession, "from_store", classmethod(restore))
        session._settle_store = slow_settle
        assert post(client, session_id, "messages", {"text": "keyed"}, **{"Idempotency-Key": "k1"}).status_code == 202
        client.portal.call(lambda: session.close(keep=True))
        sessions = client.app.state.chat_sessions
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (sessions.get(session_id) and sessions[session_id].turns == 1):
            time.sleep(0.02)
        assert order[:2] == ["closed", "restore"], order
        assert sessions[session_id] is not session and sessions[session_id].turns == 1


class TestBugbotOn341:
    def test_a_session_whose_lease_was_taken_queues_for_its_new_owner(self, client):
        """The read of what is queued finds the lease gone (another process took the session): the request is
        queued for that one, and so is the next. It was a 409, again and again, until the drain's next pull
        (after its long poll) let the session go."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        store = client.app.state.chat_store
        client.portal.call(store.release_lease, session_id, process_owner())
        client.portal.call(store.acquire_lease, session_id, ELSEWHERE)  # taken; this copy does not know yet
        for text in ("first", "second"):
            response = post(client, session_id, "messages", {"text": text})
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
        response = post(client, session_id, "messages", {"text": "hi"})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        assert [i["body"]["text"] for i in waiting(client, session_id)] == ["hi"]

    def test_an_agent_message_whose_copy_is_lost_while_it_is_stored_is_queued(self, client, monkeypatch):
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        self._taken_elsewhere(client, session_id)
        real_receive = session.receive_agent_message

        async def then_lost(*args, **kwargs):
            receipt = await real_receive(*args, **kwargs)
            session._lose("taken while it was stored")  # nothing of it is stored now: a lost copy writes nothing
            return receipt

        monkeypatch.setattr(session, "receive_agent_message", then_lost)
        monkeypatch.setattr(session, "apply_queued", _nothing_queued)
        response = post(client, session_id, "agent_messages", {"from": "bob", "text": "x", "message_id": "am_1"})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        assert [i["body"]["text"] for i in waiting(client, session_id)] == ["x"]

    def test_an_agent_message_whose_copy_was_let_go_before_it_was_taken_is_queued(self, client, monkeypatch):
        """Let go here (idle reaping) between the read of what is queued and the message being taken: refused
        as closed (409), though the session lives on in its store."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        store = client.app.state.chat_store
        real_find = store.find_inbox_key

        async def reaped_meanwhile(*args, **kwargs):
            await session.close(keep=True)
            return await real_find(*args, **kwargs)

        monkeypatch.setattr(store, "find_inbox_key", reaped_meanwhile)
        response = post(client, session_id, "agent_messages", {"from": "bob", "text": "x", "message_id": "am_1"})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text

    def test_a_request_stored_before_its_copy_was_let_go_stands_and_is_not_queued_again(self, client, monkeypatch):
        """Its write landed before the copy learned the lease was gone: whoever restores the session runs it, so it
        is answered as taken, and not queued a second time."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        real_receive = session.receive_agent_message

        async def stored_then_lost(*args, **kwargs):
            receipt = await real_receive(*args, **kwargs)
            await session.flush()  # stored
            session._lose("taken after it was stored")
            return receipt

        monkeypatch.setattr(session, "receive_agent_message", stored_then_lost)
        response = post(client, session_id, "agent_messages", {"from": "bob", "text": "x", "message_id": "am_1"})
        assert response.status_code == 202 and "queued" not in response.json(), response.text
        assert response.json()["duplicate"] is False
        assert client.portal.call(client.app.state.chat_store.inbox_waiting, session_id) == 0  # not queued again

    def test_without_an_inbox_a_request_on_a_copy_let_go_is_still_a_409(self, client, monkeypatch):
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        monkeypatch.setattr(client.app.state.chat_store, "supports_inbox", False)
        real_send = session.send

        def then_lost(*args, **kwargs):
            event = real_send(*args, **kwargs)
            session._lose("taken")
            return event

        monkeypatch.setattr(session, "send", then_lost)
        response = post(client, session_id, "messages", {"text": "hi"})
        assert response.status_code == 409, response.text


class TestReviewRound3On341:
    """Findings of the third review on timbal#341, each reproduced before its fix."""

    def test_a_message_a_turn_took_before_its_copy_was_lost_is_not_queued_again(self, client, monkeypatch):
        """A running turn took the message (steered into it: its trace has it) while the snapshot save was still
        out, and then the lease moved: it cannot be taken back, and queued again it was a second copy, under a
        new event id, in the restored conversation."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        TestBugbotOn341()._taken_elsewhere(client, session_id)
        real_send = session.send

        def taken_by_a_turn_then_lost(*args, **kwargs):
            event = real_send(*args, **kwargs)
            session._store.drain_events("run_steered", where=lambda e: e.id == event.id)  # as a steering turn does
            session._lose("taken while it was stored")
            return event

        monkeypatch.setattr(session, "send", taken_by_a_turn_then_lost)
        monkeypatch.setattr(session, "apply_queued", _nothing_queued)
        response = post(client, session_id, "messages", {"text": "steered in", "mode": "steer"})
        assert response.status_code == 503 and "Retry-After" not in response.headers, response.text
        assert "do not resend" in response.json()["detail"].lower()
        assert waiting(client, session_id) == []  # not a second copy for the new owner

    @pytest.mark.parametrize(
        ("route", "body"),
        [
            ("messages", {"text": "hello", "mode": "steer"}),
            ("wake", {"text": "check in"}),
            ("agent_messages", {"from": "bob", "text": "news", "message_id": "am_z"}),
        ],
    )
    def test_work_a_turn_that_never_started_took_is_queued_for_the_new_owner(self, client, monkeypatch, route, body):
        """An idle session: its worker takes the request for a turn, whose start waits on the same save as the
        route, and that save finds another owner. Not taken back at once (the turn holds it), but no run started
        with it: it hands it back as the copy closes. Answered "do not resend", it was nowhere the new owner looks.
        And taken back from the closed copy once it is back there: left, a restore in this process would bring it
        back next to the queued item (a review of the fix for the test above)."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        TestBugbotOn341()._taken_elsewhere(client, session_id)  # no patched send: a real save conflict
        monkeypatch.setattr(session, "apply_queued", _nothing_queued)
        response = post(client, session_id, route, body)
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text
        assert len(waiting(client, session_id)) == 1
        client.portal.call(session.wait_closed)
        assert [e.text for e in session._store.pending_events()] == []
        # Nothing is left in it: not kept registered for a restore here to adopt (it was, until one did).
        from timbal.state.background import _STORES_BY_RUN_ID

        assert session._store not in _STORES_BY_RUN_ID.values()

    @pytest.mark.parametrize("sender", ["bob", " bob "])
    def test_an_agent_message_a_turn_took_before_its_copy_was_lost_is_not_queued_again(
        self, client, monkeypatch, sender
    ):
        """As for a user message: an urgent message from an agent, steered into the running turn, then the lease
        moved. The event was looked up by the sender's name as it came, which the session keeps trimmed: a name
        with spaces around it found nothing, and the message was queued as a second copy."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        TestBugbotOn341()._taken_elsewhere(client, session_id)
        real_receive = session.receive_agent_message

        async def steered_then_lost(*args, **kwargs):
            receipt = await real_receive(*args, **kwargs)
            session._store.drain_events("run_steered", where=lambda e: e.id == receipt["event_id"])
            session._lose("taken while it was stored")
            return receipt

        monkeypatch.setattr(session, "receive_agent_message", steered_then_lost)
        monkeypatch.setattr(session, "apply_queued", _nothing_queued)
        body = {"from": sender, "text": "news", "message_id": "am_u", "priority": "urgent"}
        response = post(client, session_id, "agent_messages", body)
        assert response.status_code == 503 and "Retry-After" not in response.headers, response.text
        assert waiting(client, session_id) == []

    def test_a_message_the_closed_copy_cannot_give_back_is_not_queued(self, client, monkeypatch):
        """Not taken back once the copy is done closing, and no run started with it: something else holds it
        (nothing found today does), and queued it could be a second copy. Answered "do not resend" instead."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        TestBugbotOn341()._taken_elsewhere(client, session_id)
        monkeypatch.setattr(session, "apply_queued", _nothing_queued)
        monkeypatch.setattr(session, "withdraw", lambda _work_id: False)
        response = post(client, session_id, "messages", {"text": "hello"})
        assert response.status_code == 503 and "Retry-After" not in response.headers, response.text
        assert waiting(client, session_id) == []

    def test_a_post_that_lands_while_the_watch_reads_an_empty_inbox_keeps_it_watching(self, client, monkeypatch):
        """The watch read the inbox empty (the owner took the first item) while a second post was in flight: that
        post found the watch alive and left it to the watch, which then ended on what it had read. Once the owner
        let the session go, nobody applied the second message."""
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
        assert post(client, session_id, "messages", {"text": "first"}).json()["queued"] == "inbox"
        first = waiting(client, session_id)
        client.portal.call(store.ack_inbox, session_id, ELSEWHERE, [i["id"] for i in first])  # the owner took it
        assert read_empty.wait(10)
        assert post(client, session_id, "messages", {"text": "second"}).json()["queued"] == "inbox"
        client.portal.call(release.set)
        client.portal.call(store.release_lease, session_id, ELSEWHERE)  # let go before it took the second one
        sessions = client.app.state.chat_sessions
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (sessions.get(session_id) and sessions[session_id].turns == 1):
            time.sleep(0.02)
        assert sessions.get(session_id) is not None and sessions[session_id].turns == 1

    def test_a_retry_of_a_coalesced_agent_message_names_no_event_it_did_not_become(self, client):
        """Two queued messages from one sender with the same text and two ids are delivered once: the second is a
        duplicate of the first's event. Its retry, once the session forgot both (a turn took the event, a restore),
        is found by its key, and answered with an event id made from its own inbox row, an event that never was."""
        from timbal.server.chat import _agent_message_key

        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        store = client.app.state.chat_store
        go, real_admit = asyncio.Event(), session._admit

        async def admit():  # no turn takes the first before the second arrives
            await go.wait()
            await real_admit()

        session._admit = admit
        ids = {}
        for message_id in ("am_c1", "am_c2"):
            body = {"from": "bob", "text": "the same news", "message_id": message_id, "reply_to": None}
            body.update(priority="normal", hops=0)
            key = _agent_message_key("bob", message_id)
            ids[message_id] = client.portal.call(
                lambda b=body, k=key: store.post_inbox(session_id, "agent_message", b, idempotency_key=k)
            )
        client.portal.call(session.apply_queued)
        client.portal.call(go.set)
        _state, records = settled(client, session_id, lambda st, _rs: st["turns"] == 1)
        applied = {r["inbox_id"]: r for r in records if r["kind"] == "inbox_item"}
        assert applied[ids["am_c2"]]["duplicate"] is True  # coalesced into the first's event
        TestReviewOn341()._restored_anew(client, session_id)
        retried = post(
            client, session_id, "agent_messages", {"from": "bob", "text": "the same news", "message_id": "am_c2"}
        )
        assert retried.status_code == 202, retried.text
        answer = retried.json()
        assert answer["duplicate"] is True and answer.get("event_id") in (None, applied[ids["am_c2"]]["event_id"])
        assert answer == {"queued": "inbox", "inbox_id": ids["am_c2"], "session_id": session_id, "duplicate": True}


class TestReviewRound4On341:
    """Findings of the fourth review on timbal#341, each reproduced before its fix."""

    def test_a_coalesced_retry_whose_copy_is_lost_before_its_id_is_stored_is_not_queued(self, client, monkeypatch):
        """A retry under another id, with the text of a message the session has pending (stored): delivered once,
        its id remembered with that message, and the lease moved before that was stored. Queued under its own id,
        it reached a new owner that had taken the message it repeats, did not know the id, and started a second
        turn. It has nothing of its own: a 503 that says not to resend."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        go, real_admit = asyncio.Event(), session._admit

        async def admit():  # the first stays pending
            await go.wait()
            await real_admit()

        session._admit = admit
        first = post(client, session_id, "agent_messages", {"from": "bob", "text": "the build", "message_id": "am_1"})
        assert first.status_code == 202 and first.json()["duplicate"] is False, first.text  # stored
        TestBugbotOn341()._taken_elsewhere(client, session_id)
        real_receive = session.receive_agent_message

        async def then_lost(*args, **kwargs):
            receipt = await real_receive(*args, **kwargs)
            session._lose("taken before the retry's id was stored")
            return receipt

        monkeypatch.setattr(session, "receive_agent_message", then_lost)
        monkeypatch.setattr(session, "apply_queued", _all_applied)
        retry = post(client, session_id, "agent_messages", {"from": "bob", "text": "the build", "message_id": "am_2"})
        client.portal.call(go.set)
        assert retry.status_code == 503 and "Retry-After" not in retry.headers, retry.text
        assert waiting(client, session_id) == []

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
            response = post(client, session_id, "messages", {"text": "hi"})
            watches = getattr(client.app.state, "chat_queued_watch", None) or {}
            assert session_id in watches  # watched: it landed
        elif where in ("queued", "key", "stored"):
            session_id = client.post("/chat/sessions", json={}).json()["session_id"]
            session = client.app.state.chat_sessions[session_id]
            if where == "queued":
                monkeypatch.setattr(session, "apply_queued", times_out)
            elif where == "key":
                monkeypatch.setattr(store, "find_inbox_key", times_out)
            else:
                monkeypatch.setattr(session, "flush", times_out)
            route, body = (
                ("agent_messages", {"from": "bob", "text": "x", "message_id": "am_1"})
                if where == "key"
                else ("messages", {"text": "hi"})
            )
            response = post(client, session_id, route, body)
        elif where == "restore":
            monkeypatch.setattr(chat_module, "_restore_once", times_out)
            response = client.get("/chat/sessions/not-here")
        else:
            monkeypatch.setattr(ChatSession, "flush", times_out)
            response = client.post("/chat/sessions", json={})
        assert response.status_code == 503, response.text
        assert "timed out" in response.json()["detail"], response.text

    def test_a_direct_request_is_queued_behind_an_item_that_had_to_wait(self, client, monkeypatch):
        """The item queued first could not be taken yet (a message from an agent for a session served on a loop
        that is not running): the read of what is queued stopped there, and the route took the request ahead of
        it. Queued behind it instead, in the order they came."""
        from timbal.core import chat_session as chat_session_module
        from timbal.core.chat_session import ChatSession

        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        store = client.app.state.chat_store
        real_apply = ChatSession._apply_inbox

        async def must_wait(self, item_id, item):
            if self is session and item["kind"] == "agent_message":
                return chat_session_module._INBOX_LATER
            return await real_apply(self, item_id, item)

        monkeypatch.setattr(ChatSession, "_apply_inbox", must_wait)
        body = {"from": "bob", "text": "first", "message_id": "am_w", "reply_to": None, "priority": "normal", "hops": 0}
        client.portal.call(lambda: store.post_inbox(session_id, "agent_message", body))
        response = post(client, session_id, "messages", {"text": "second"})
        assert response.status_code == 202 and response.json().get("queued") == "inbox", response.text
        items = client.portal.call(lambda: store.pull_inbox(session_id, process_owner()))
        assert [item["kind"] for item in items] == ["agent_message", "message"]
        assert session.turns == 0  # the direct message did not go first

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
                        lambda s=sid, key=key: store.post_inbox(
                            s, "message", {"text": "x", "mode": None}, idempotency_key=key
                        )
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

    def test_a_direct_request_on_a_session_deleted_while_it_reads_the_inbox_is_refused_as_closed(
        self, client, monkeypatch
    ):
        """A DELETE as a direct request reads what is queued (the session closes, not kept): the read stopped there
        and the request was queued, with a 202, in an inbox the delete then cleared. Refused as closed, as before."""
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
        client.portal.call(lambda: store.post_inbox(session_id, "message", {"text": "queued", "mode": None}))
        response = post(client, session_id, "messages", {"text": "hi"})
        client.portal.call(session.wait_closed)
        assert response.status_code == 409, response.text


class TestReviewRound5On341:
    """Findings of the fifth review on timbal#341, each reproduced before its fix."""

    @pytest.fixture
    def swept(self, tmp_path, monkeypatch):
        """A server whose inbox sweep and watches look every 50 ms (a third of a lease, 10 s, by default)."""
        import timbal.server.chat as chat_module

        monkeypatch.setattr(chat_module, "_INBOX_SWEEP_S", 0.05, raising=False)
        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        (tmp_path / "agent.py").write_text(AGENT)
        monkeypatch.setenv("E2E_DIR", str(tmp_path))
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{tmp_path / 'agent.py'}::agent")
        monkeypatch.delenv("TIMBAL_CHAT_STORE", raising=False)
        with TestClient(create_app()) as client:
            yield client

    def test_a_running_worker_applies_what_a_worker_that_shut_down_queued(self, swept):
        """Another worker queued a keyed wake for a session it served, and shut down before it applied it: its
        watch went with it. This one, already running, left the wake waiting until a request asked for the
        session. It finds it now, and runs it once the session is free."""
        client = swept
        session_id = served_elsewhere(client)  # (another worker holds it)
        store = client.app.state.chat_store
        wake = {"text": "check in", "key": None, "tool_policy": "read_only", "silent_ok": True, "trigger": None}
        client.portal.call(lambda: store.post_inbox(session_id, "wake", wake, idempotency_key="w1"))
        client.portal.call(store.release_lease, session_id, ELSEWHERE)  # it shut down
        sessions = client.app.state.chat_sessions
        deadline = time.monotonic() + 10  # a hang guard
        while time.monotonic() < deadline and not (sessions.get(session_id) and sessions[session_id].turns == 1):
            time.sleep(0.02)
        assert sessions.get(session_id) is not None and sessions[session_id].turns == 1

    def test_the_sweep_leaves_another_agents_sessions_alone(self, swept, monkeypatch):
        """Several agents may share a store: the sweep never takes the lease of a session that is not this
        agent's, however long its items wait."""
        from timbal.state.chat_store import SessionSnapshot

        client = swept
        store = client.app.state.chat_store
        client.portal.call(lambda: store.save(SessionSnapshot(session_id="theirs", agent="other"), expect_version=None))
        client.portal.call(lambda: store.post_inbox("theirs", "message", {"text": "x", "mode": None}))
        leased, real_acquire = [], store.acquire_lease

        async def acquire(session_id, owner):
            leased.append(session_id)
            return await real_acquire(session_id, owner)

        monkeypatch.setattr(store, "acquire_lease", acquire)
        swept_before = getattr(client.app.state, "chat_inbox_sweeps", 0)
        deadline = time.monotonic() + 10  # a hang guard: until it has swept a few times
        while time.monotonic() < deadline and getattr(client.app.state, "chat_inbox_sweeps", 0) < swept_before + 3:
            time.sleep(0.02)
        assert getattr(client.app.state, "chat_inbox_sweeps", 0) >= swept_before + 3  # it does sweep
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
        client.portal.call(lambda: store.post_inbox(session_id, "message", {"text": "x", "mode": None}))
        client.portal.call(store.release_lease, session_id, ELSEWHERE)
        deadline = time.monotonic() + 10  # a hang guard: until it has tried
        while time.monotonic() < deadline and not tries:
            time.sleep(0.01)
        assert tries
        time.sleep(1.5)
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
        item = client.portal.call(
            lambda: store.post_inbox("s", "message", {"text": "x", "mode": None}, idempotency_key="k")
        )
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
        from timbal.core.chat_session import ChatSession

        monkeypatch.setattr(chat_module, "_INBOX_SWEEP_S", 0.05)
        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        (tmp_path / "agent.py").write_text(AGENT)
        monkeypatch.setenv("E2E_DIR", str(tmp_path))
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{tmp_path / 'agent.py'}::agent")
        monkeypatch.delenv("TIMBAL_CHAT_STORE", raising=False)
        held, real_take = {}, ChatSession._take_items

        async def drain_held(self, items):
            if self is held.get("session"):
                await asyncio.Event().wait()  # the first is busy with it (cancelled as it closes)
            return await real_take(self, items)

        monkeypatch.setattr(ChatSession, "_take_items", drain_held)
        with TestClient(create_app()) as first, TestClient(create_app()) as second:
            session_id = first.post("/chat/sessions", json={}).json()["session_id"]
            session = held["session"] = first.app.state.chat_sessions[session_id]
            store = first.app.state.chat_store
            first.portal.call(lambda: store.post_inbox(session_id, "message", {"text": "x", "mode": None}))
            before = getattr(second.app.state, "chat_inbox_sweeps", 0)
            deadline = time.monotonic() + 10  # a hang guard: until the second has swept a few times
            while time.monotonic() < deadline and getattr(second.app.state, "chat_inbox_sweeps", 0) < before + 4:
                time.sleep(0.02)
            assert getattr(second.app.state, "chat_inbox_sweeps", 0) >= before + 4
            # A watch a sweep started gets rounds of its own (50 ms each) while the second sweeps on.
            later = getattr(second.app.state, "chat_inbox_sweeps", 0)
            while time.monotonic() < deadline and getattr(second.app.state, "chat_inbox_sweeps", 0) < later + 4:
                time.sleep(0.02)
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
        assert post(client, session_id, "messages", {"text": "x"}).json()["queued"] == "inbox"
        monkeypatch.setattr(store, "acquire_lease", acquire)
        sweeps = getattr(client.app.state, "chat_inbox_sweeps", 0)
        deadline = time.monotonic() + 15  # a hang guard: the sweep's first round waits out the default interval
        while time.monotonic() < deadline and getattr(client.app.state, "chat_inbox_sweeps", 0) < sweeps + 4:
            time.sleep(0.02)
        time.sleep(0.3)  # the watch's rounds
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

    @staticmethod
    def _two_apps(tmp_path, monkeypatch):
        (tmp_path / "agent.py").write_text(AGENT)
        monkeypatch.setenv("E2E_DIR", str(tmp_path))
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{tmp_path / 'agent.py'}::agent")
        monkeypatch.delenv("TIMBAL_CHAT_STORE", raising=False)

    def test_a_second_server_starting_in_the_process_does_not_restore_a_session_the_first_serves(
        self, tmp_path, monkeypatch
    ):
        """Its startup restores the sessions with work, and the lease (the same owner) let it take one the first
        server was serving: two copies, the second treating the first's running turn as dead (independent review
        of the fix above). Every way into a restore asks the process's own copies first."""
        self._two_apps(tmp_path, monkeypatch)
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
        self._two_apps(tmp_path, monkeypatch)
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
        (tmp_path / "agent.py").write_text(AGENT)
        monkeypatch.setenv("E2E_DIR", str(tmp_path))
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{tmp_path / 'agent.py'}::agent")
        monkeypatch.delenv("TIMBAL_CHAT_STORE", raising=False)
        with TestClient(create_app()) as client:
            store = client.app.state.chat_store
            session_id = client.post("/chat/sessions", json={}).json()["session_id"]
            session = client.app.state.chat_sessions.pop(session_id)

            async def kept_its_lease(*_args, **_kwargs):
                return None  # the release did not happen

            monkeypatch.setattr(store, "release_lease", kept_its_lease)
            client.portal.call(lambda: session.close(keep=True))
            assert client.portal.call(store.lease_held, session_id)  # held, by this process, for ~30 s more
            client.portal.call(lambda: store.post_inbox(session_id, "message", {"text": "x", "mode": None}))
            sessions = client.app.state.chat_sessions
            deadline = time.monotonic() + 10  # a hang guard, well under the lease
            while time.monotonic() < deadline and not (sessions.get(session_id) and sessions[session_id].turns == 1):
                time.sleep(0.02)
            assert sessions.get(session_id) is not None and sessions[session_id].turns == 1


async def _all_applied():
    return True


async def _nothing_queued():
    return None


class TestReviewRound7On341:
    """Findings of the seventh review on timbal#341, each reproduced before its fix."""

    def test_the_startup_retry_leaves_sessions_a_live_owner_holds_alone(self, tmp_path, monkeypatch):
        """Sessions whose only work is items in their inbox, skipped at startup because a healthy worker holds
        them: every retry round took and let go of each one's lease (two writes a session), and listed the whole
        store once per session to learn it had items. It asks the session's own inbox, and reads the lease first,
        as the watch does."""
        import timbal.server.chat as chat_module
        from timbal.state.chat_store import SessionSnapshot, SqliteChatSessionStore

        (tmp_path / "agent.py").write_text(AGENT)
        monkeypatch.setenv("E2E_DIR", str(tmp_path))
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{tmp_path / 'agent.py'}::agent")
        monkeypatch.delenv("TIMBAL_CHAT_STORE", raising=False)
        monkeypatch.setattr(chat_module, "_RESTORE_RETRY_S", 0.05)
        store = SqliteChatSessionStore(tmp_path / "timbal.db")
        store.lease_ttl_s = 60.0
        ids = [f"s{n}" for n in range(4)]

        async def seed():
            for session_id in ids:
                snapshot = SessionSnapshot(session_id=session_id, agent="agent")
                await store.save(snapshot, expect_version=None, owner=ELSEWHERE)
                await store.post_inbox(session_id, "message", {"text": "for the live owner", "mode": None})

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
            deadline = time.monotonic() + 10  # a hang guard: until the retry has gone round a few times
            while time.monotonic() < deadline and calls["load"] < 4 * len(ids):
                time.sleep(0.02)
            assert calls["load"] >= 4 * len(ids)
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

    @staticmethod
    def _stored_bytes(tmp_path) -> bytes:
        return b"".join(path.read_bytes() for path in tmp_path.glob("timbal.db*"))

    def test_an_agent_message_is_screened_before_it_is_queued(self, client, tmp_path):
        """A message from another agent queued for a session another worker serves was written to the store as it
        came, before any guardrail of the recipient read it: what a rail redacts (a secret) sat in the file, and in
        its backups, until the owner took it. On ``main`` such a message is screened before anything stores it. The
        worker that queues it screens it with the same agent's rails, and queues what they leave."""
        session_id = served_elsewhere(client)
        response = post(client, session_id, "agent_messages", {"from": "bob", "text": "the code is SECRET"})
        assert response.status_code == 202, response.text
        (item,) = waiting(client, session_id)
        assert item["body"]["text"] == "the code is [redacted]"
        client.portal.call(client.app.state.chat_store.list_ids)  # (a store call: every write before it has landed)
        assert b"SECRET" not in self._stored_bytes(tmp_path)

    def test_an_agent_message_the_rails_block_is_refused_before_it_is_queued(self, client, tmp_path):
        """Blocked by the recipient's rails, it was queued all the same and dropped by the owner with a log line, the
        sender told it was sent. Refused as the direct path refuses it: ``403 blocked``, nothing queued."""
        session_id = served_elsewhere(client)
        (tmp_path / "blocking").touch()
        response = post(client, session_id, "agent_messages", {"from": "bob", "text": "forbidden plans"})
        assert response.status_code == 403 and response.json()["reason"] == "blocked", response.text
        assert waiting(client, session_id) == []

    def test_a_queued_item_holds_what_the_checks_took(self, client):
        """The routes checked the trimmed text (and sender, key, trigger) but queued the body as it came: an agent
        message padded with whitespace passed the 4,000-character check and was stored at any size, and a wake kept
        what its checks had trimmed. The item is what the checks returned."""
        session_id = served_elsewhere(client)
        padded = "  hi there" + " " * 50_000
        response = post(client, session_id, "agent_messages", {"from": " bob ", "text": padded, "message_id": "m1"})
        assert response.status_code == 202, response.text
        response = post(
            client, session_id, "wake", {"text": "  check in  ", "key": " k1 ", "trigger": {"kind": "cron"}}
        )
        assert response.status_code == 202, response.text
        message, wake = waiting(client, session_id)
        assert message["body"]["text"] == "hi there" and message["body"]["from"] == "bob"
        assert wake["body"]["text"] == "check in" and wake["body"]["key"] == "k1"

    def test_a_queued_item_is_capped_at_the_platforms_size(self, client):
        """Nothing bounded a queued item (a user's message has no length limit), so the store took what the
        platform's routes refuse (256 KiB) and the owner read it back whole. Past it the route answers ``413`` and
        queues nothing; a message to the worker that serves the session is taken as before."""
        session_id = served_elsewhere(client)
        response = post(client, session_id, "messages", {"text": "x" * (300 * 1024)})
        assert response.status_code == 413, response.text
        assert waiting(client, session_id) == []

    def test_a_retry_of_a_queued_agent_message_is_that_item_whatever_the_rails_say_now(self, client, tmp_path):
        """Independent review of the round: the retry was screened again before its key was looked up, and a rail
        that decided otherwise the second time refused it (``403``) while the message stood queued, so the sender
        was told it was not sent. A retry of a queued message is that item."""
        session_id = served_elsewhere(client)
        body = {"from": "bob", "text": "forbidden plans", "message_id": "am_q1"}
        first = post(client, session_id, "agent_messages", body)
        assert first.status_code == 202, first.text
        (tmp_path / "blocking").touch()  # the rail decides otherwise now
        again = post(client, session_id, "agent_messages", body)
        assert again.status_code == 202, again.text
        assert again.json()["inbox_id"] == first.json()["inbox_id"] and again.json()["duplicate"] is True
        assert len(waiting(client, session_id)) == 1

    def test_an_oversized_keyed_request_to_the_serving_worker_is_taken_as_main_took_it(self, client):
        """Independent review of the round: with an ``Idempotency-Key`` the serving worker queues a request too,
        so the size cap refused (``413``) what main took there (it ignored the header). Too large to queue, it is
        taken directly, as on main."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        response = post(client, session_id, "messages", {"text": "x" * (300 * 1024)}, **{"Idempotency-Key": "big-1"})
        assert response.status_code == 202 and "message" in response.json(), response.text
        trigger = {"kind": "cron", "blob": "y" * (300 * 1024)}
        response = post(client, session_id, "wake", {"text": "go", "trigger": trigger}, **{"Idempotency-Key": "big-2"})
        assert response.status_code == 202 and "wake_id" in response.json(), response.text

    def test_a_queued_item_is_measured_as_the_store_writes_it(self, client):
        """Independent review of the round: the size was measured with Python's default separators, a byte more
        per key and list element than the store's compact encoding, so a wake the store would hold in 200 KB was
        refused as 300 KB."""
        session_id = served_elsewhere(client)
        response = post(client, session_id, "wake", {"text": "go", "trigger": {"kind": "cron", "xs": [0] * 100_000}})
        assert response.status_code == 202 and response.json()["queued"] == "inbox", response.text

    def test_a_redaction_that_lengthens_the_text_past_the_cap_is_refused_as_directly(self, client):
        """Independent review of the round: a rail's redaction can make the text longer than an event holds
        (4,000 characters). The direct path refuses that (``422 invalid``); queued, the owner refused it with a log
        line, its sender told it was queued."""
        session_id = served_elsewhere(client)
        response = post(client, session_id, "agent_messages", {"from": "bob", "text": "SECRET " * 570})
        assert response.status_code == 422 and response.json()["reason"] == "invalid", response.text
        assert waiting(client, session_id) == []


class TestScreenedOnceWhereQueued:
    """A message from another agent queued for the worker that serves the session is screened once, where it is
    queued, and the item carries what the rails decided (independent review of the eighth round on timbal#341)."""

    @staticmethod
    def _applied_here(client, session_id):
        """The worker that held the session lets it go; this one restores it and applies what was queued."""
        client.portal.call(client.app.state.chat_store.release_lease, session_id, ELSEWHERE)
        assert client.get(f"/chat/sessions/{session_id}").status_code == 200
        settled(client, session_id, lambda st, rs: any(r["kind"] == "inbox_item" for r in rs) and st["turns"] >= 1)

    @staticmethod
    def _screens(tmp_path):
        path = tmp_path / "screens"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_the_rails_run_once_for_a_queued_message(self, client, tmp_path):
        """Screened where it was queued and again where it was applied: every rail ran twice, a model's call too,
        and a rail that alerts alerted twice. The owner takes the item as screened."""
        session_id = served_elsewhere(client)
        (tmp_path / "counting").touch()
        response = post(client, session_id, "agent_messages", {"from": "bob", "text": "status?", "message_id": "am_o1"})
        assert response.status_code == 202, response.text
        self._applied_here(client, session_id)
        assert [screen["message_id"] for screen in self._screens(tmp_path)] == ["am_o1"]

    def test_the_run_that_takes_it_records_the_rails_that_fired_where_it_was_queued(self, client):
        """The owner screened the text the queueing worker had redacted already, so a redaction rail did not fire
        again and the run's guardrail report left it out (the direct path reports it). The item carries the rails
        that fired, and the run that takes the message records them."""
        import json as json_module

        from timbal.state import RunContext

        session_id = served_elsewhere(client)
        response = post(client, session_id, "agent_messages", {"from": "bob", "text": "the code is SECRET"})
        assert response.status_code == 202, response.text
        self._applied_here(client, session_id)
        provider = client.app.state.runnable.tracing_provider
        session = client.app.state.chat_sessions[session_id]
        trace = client.portal.call(lambda: provider.get(RunContext(parent_id=session.head, tracing_provider=provider)))
        report = trace.get_path("agent")[0].metadata.get("guardrails")
        assert "secrets" in json_module.dumps(report), report

    def test_the_rails_see_the_envelope_the_message_is_stored_with(self, client, tmp_path):
        """A message sent without an id was screened with none (the owner then gave it one), and with hops as sent
        (the owner clamps them): a rail that reads the envelope saw other values than the stored event has."""
        session_id = served_elsewhere(client)
        (tmp_path / "counting").touch()
        response = post(client, session_id, "agent_messages", {"from": "bob", "text": "ping", "hops": -2})
        assert response.status_code == 202, response.text
        (item,) = waiting(client, session_id)
        (screen,) = self._screens(tmp_path)
        assert item["body"]["message_id"] is None  # (the sender's: it gave none)
        assert screen["message_id"] == item["body"]["screened"]["message_id"] and screen["message_id"].startswith("am_")
        assert screen["hops"] == 0
        self._applied_here(client, session_id)
        (event,) = [r for r in turns_and_applied(client, session_id)[1] if r["kind"] == "agent_message"]
        assert event["message_id"] == screen["message_id"]  # stored with the envelope the rails saw


class TestTheScreeningMarker:
    """Second independent review of the eighth round: what an item's ``screened`` may vouch for, and what else the
    screened path changed."""

    @pytest.mark.parametrize("which", ["a list", "other rails", "records that are not"])
    def test_a_marker_that_does_not_name_the_owners_rails_is_screened(self, client, tmp_path, which):
        """Any list was taken as "screened", whoever wrote the item (an application's own post, an earlier shape),
        and so was an item screened by a worker whose rails differ (a rolling deploy). The owner takes an item as
        screened only when the marker names its own input rails; anything else it screens."""
        from timbal.core.chat_session import input_rails_digest

        session_id = served_elsewhere(client)
        mine = input_rails_digest(client.app.state.runnable)
        marker = {
            "a list": [],
            "other rails": {"rails": "0" * 32, "records": [], "message_id": None},
            "records that are not": {"rails": mine, "records": [1], "message_id": None},
        }[which]
        body = {"from": "bob", "text": "forbidden plans", "message_id": "am_m1", "reply_to": None}
        body.update(priority="normal", hops=0, screened=marker)
        store = client.app.state.chat_store
        client.portal.call(lambda: store.post_inbox(session_id, "agent_message", body))
        (tmp_path / "blocking").touch()  # the owner's rail refuses it, if the owner screens it
        client.portal.call(store.release_lease, session_id, ELSEWHERE)
        assert client.get(f"/chat/sessions/{session_id}").status_code == 200
        settled(client, session_id, lambda _st, rs: any(r["kind"] in ("inbox_refused", "inbox_item") for r in rs))
        kinds = [r["kind"] for r in turns_and_applied(client, session_id)[1]]
        assert "inbox_refused" in kinds and "agent_message" not in kinds, kinds

    def test_copies_without_an_id_add_no_aliases(self, client):
        """The id a server gave a message sent without one was the item's ``message_id``, so the owner took it as
        the sender's: a copy coalesced by its text stood as an alias, a write each, and copies pushed real ids out
        of the event's aliases and the session's map. It is the envelope's, carried in the marker."""
        session_id = served_elsewhere(client)
        assert post(
            client, session_id, "agent_messages", {"from": "bob", "text": "ping", "message_id": "am_m1"}
        ).is_success
        for _ in range(3):
            assert post(client, session_id, "agent_messages", {"from": "bob", "text": "ping"}).is_success
        TestScreenedOnceWhereQueued._applied_here(client, session_id)
        session = client.app.state.chat_sessions[session_id]
        assert [key for key in session._agent_messages if key[0] == "bob"] == [("bob", "am_m1")]

    def test_a_retry_while_its_refused_item_is_being_forgotten_is_taken(self, client, tmp_path, monkeypatch):
        """The session here refused the item under a key and had not forgotten it yet: a retry with that key was
        queued, ``post_inbox`` answered it with the refused item, and it was dropped with it. Taken directly."""
        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        session = client.app.state.chat_sessions[session_id]
        store = client.app.state.chat_store
        real_ack, forgetting = store.ack_inbox, asyncio.Event()

        async def slow_forget(sid, owner, ids, forget=False):
            if forget:
                await forgetting.wait()
            return await real_ack(sid, owner, ids, forget=forget)

        monkeypatch.setattr(store, "ack_inbox", slow_forget)
        (tmp_path / "blocking").touch()
        old = {"from": "bob", "text": "forbidden plans", "message_id": None, "reply_to": None}
        old.update(priority="normal", hops=0)  # (queued unscreened, by an earlier version: the owner's rail refuses it)
        refused = client.portal.call(lambda: store.post_inbox(session_id, "agent_message", old, idempotency_key="K1"))
        deadline = time.monotonic() + 10  # a hang guard
        while time.monotonic() < deadline and not session.refused_from_inbox(refused):
            time.sleep(0.01)
        assert session.refused_from_inbox(refused)
        retry = post(
            client, session_id, "agent_messages", {"from": "bob", "text": "fine now"}, **{"Idempotency-Key": "K1"}
        )
        client.portal.call(forgetting.set)
        assert retry.status_code == 202, retry.text
        settled(client, session_id, lambda _st, rs: any(r.get("text") == "fine now" for r in rs))

    def test_a_keyed_wake_is_measured_as_it_would_be_queued(self, client):
        """The estimate that decides whether a keyed request to the serving worker is queued or taken directly
        read the body as it came, ``silent_ok`` true and the trigger as sent: a few bytes under the item the inbox
        would get, so a wake at the cap was queued and refused with ``413``. It measures that item."""
        from timbal.server.chat import MAX_INBOX_ITEM_BYTES, _queued_size

        session_id = client.post("/chat/sessions", json={}).json()["session_id"]
        base = {"text": "", "key": None, "tool_policy": "read_only", "silent_ok": True, "trigger": {}}
        body = {"text": "x" * (MAX_INBOX_ITEM_BYTES - _queued_size(base)), "silent_ok": False, "trigger": {}}
        keyed = post(client, session_id, "wake", body, **{"Idempotency-Key": "edge"})
        assert keyed.status_code == 202, keyed.text
