"""``current_voice_session()`` in an agent whose call's audio the platform runs: the session is in another process."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from timbal import Agent, Tool, Workflow
from timbal.core.voice_context import CALL_TOKEN_HEADER, CURRENT_VOICE_SESSION, CallControl
from timbal.server import session_requests
from timbal.server.session_requests import SESSION_RPC_METHOD, answer_session_request, serve_session_requests
from timbal.state import set_run_context
from timbal.state.context import RunContext
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.types.message import SESSION_EVENT_KIND
from timbal.voice import (
    AudioOutput,
    RemoteVoiceSession,
    SessionError,
    TranscriptEvent,
    VoiceSession,
    current_voice_session,
    remote_session,
)
from timbal.voice.config import HANGUP_GRACE_MAX_SECS
from timbal.voice.openai_live import LiveSession

from .test_openai_live import FakeLiveTransport
from .test_session import MockTTS
from .test_voice_events import _GatedModel, _Model, _run, _session, _texts, _tool_call, _until

TOKEN = "call-token"
CONTROL = {"url": "https://api.example.com/orgs/1/voice/calls/c1", "token": TOKEN}


@pytest.mark.parametrize("announce", ["silent", "when_idle"])
async def test_the_caller_speaks_before_a_remote_notice(announce: str) -> None:
    host, _, _ = _session(_Model())
    event = await host.notify("The order is ready.", key="order", announce=announce)
    held = host.take_remote_turn_notice()
    assert held is not None
    wire = {"text": held.prompt.collect_text(), "event_ids": [e.id for e in held.events]}
    provider = InMemoryTracingProvider.configured(_storage={})
    model = _Model("It is ready.", "Goodbye.")
    agent = Agent(name="shop", model=model.model, tracing_provider=provider)
    ctx = RunContext(modality="voice", call_control=CONTROL, voice_session_notice=wire, tracing_provider=provider)
    set_run_context(ctx)
    answer = await agent(prompt="What is the status?").collect()
    assert answer.status.code == "success", answer.error
    held.started(ctx, own_turn=False)
    held.release()
    assert event.state == "delivered" and event.run_id == answer.run_id
    assert ctx.trigger is None and host.take_remote_turn_notice() is None
    assert "voice_session_notice" not in ctx.model_dump()
    notice, caller = model.calls[0][-2:]
    assert notice.is_runtime() and notice.metadata["kind"] == SESSION_EVENT_KIND
    assert notice.metadata["event_ids"] == [event.id]
    assert "The order is ready." in notice.collect_text()
    assert caller.collect_text() == "What is the status?" and not caller.is_runtime()

    set_run_context(
        RunContext(modality="voice", call_control=CONTROL, parent_id=answer.run_id, tracing_provider=provider)
    )
    result = await agent(prompt="Thanks.").collect()
    assert result.status.code == "success", result.error
    assert sum("The order is ready." in msg.collect_text() for msg in model.calls[1]) == 1


async def test_a_remote_notice_reaches_the_workflow_speaker_but_not_its_tool() -> None:
    wire = {"text": "Status changed.", "event_ids": ["evt"]}
    set_run_context(RunContext(modality="voice", call_control=CONTROL, voice_session_notice=wire))
    helper = _Model("A1")
    tool = Agent(name="lookup", model=helper.model)
    lookup = _tool_call("lookup")
    lookup.content[0].input = {"prompt": "Check stock."}
    speaker = _Model(lookup, "In stock.")
    workflow = Workflow(name="reception").step(Agent(name="shop", model=speaker.model, tools=[tool]))
    result = await workflow(prompt="Hello").collect()
    assert result.status.code == "success", result.error
    assert speaker.calls[0][-2].collect_text() == wire["text"]
    assert all(wire["text"] not in msg.collect_text() for msg in helper.calls[0])


@pytest.mark.parametrize(
    "overrides",
    [
        {"modality": "text"},
        {"call_control": None},
        {"voice_session_notice": {"text": "Status changed.", "event_ids": "evt"}},
    ],
)
async def test_only_a_remote_call_takes_a_well_formed_notice(overrides: dict[str, Any]) -> None:
    wire = {"text": "Status changed.", "event_ids": ["evt"]}
    context = {"modality": "voice", "call_control": CONTROL, "voice_session_notice": wire}
    set_run_context(RunContext.model_validate({**context, **overrides}))
    model = _Model("Hello.")
    result = await Agent(name="shop", model=model.model)(prompt="Hi").collect()
    assert result.status.code == "success", result.error
    assert all(wire["text"] not in msg.collect_text() for msg in model.calls[0])


class Session:
    """The real session's side, with what it was asked."""

    closed = False

    def superseded(self, _run_id: str, _call_id: str | None = None) -> bool:
        return False

    def __init__(self) -> None:
        self.asked: list[tuple[str, Any]] = []
        self.stays = True

    def end_call(self, *, grace_secs: float | None = None) -> None:
        self.asked.append(("end_call", grace_secs))

    async def commit_hangup(self) -> bool:
        self.asked.append(("commit_hangup", None))
        return self.stays

    async def set_language(self, language: str | None) -> bool:
        if language == "xx-bad":
            raise ValueError("xx-bad is not a language")
        self.asked.append(("set_language", language))
        return True

    async def notify(self, text: str, *, key: str | None = None, announce: str | None = None) -> Any:
        self.asked.append(("notify", (text, key, announce)))
        return SimpleNamespace(id="ev1", key=key)


STATUS = {"closed": 409, "invalid": 422, "unsupported": 501, "forbidden": 403, "failed": 500}


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> Session:
    """A session behind a platform that passes requests on, as the real one does."""
    real = Session()

    async def platform(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{CONTROL['url']}/session"
        token = request.headers[CALL_TOKEN_HEADER]
        answer = await answer_session_request(
            real, json.dumps({**json.loads(request.content), "token": token}), token=TOKEN
        )
        if error := answer.get("error"):
            return httpx.Response(STATUS[error["code"]], json={"message": error["message"]})
        return httpx.Response(200, json=answer)

    monkeypatch.setattr(
        remote_session, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(platform))
    )
    return real


@pytest.fixture
def remote() -> RemoteVoiceSession:
    return RemoteVoiceSession(CallControl(**CONTROL))


def test_a_tool_gets_the_call_it_is_on() -> None:
    set_run_context(RunContext())
    assert current_voice_session() is None
    set_run_context(RunContext(call_control=CONTROL))
    assert isinstance(current_voice_session(), RemoteVoiceSession)
    # Where the session runs, it is the session.
    here = object()
    token = CURRENT_VOICE_SESSION.set(here)
    try:
        assert current_voice_session() is here
    finally:
        CURRENT_VOICE_SESSION.reset(token)


async def test_the_session_does_what_the_agent_asks(session: Session, remote: RemoteVoiceSession) -> None:
    assert await remote.commit_hangup() is True
    session.stays = False
    assert await remote.commit_hangup() is False
    assert await remote.set_language("ca") is True
    await remote.set_language(None)
    event = await remote.notify("The report is ready.", key="report")
    assert (event.id, event.key, event.text) == ("ev1", "report", "The report is ready.")
    assert remote.end_call(grace_secs=2) is None
    await asyncio.gather(*remote_session._SENDING)
    assert session.asked == [
        ("commit_hangup", None),
        ("commit_hangup", None),
        ("set_language", "ca"),
        ("set_language", None),
        ("notify", ("The report is ready.", "report", None)),
        ("end_call", 2),
    ]
    assert session.language_requests == 2


async def test_a_hang_up_is_tied_to_the_tool_call_that_asked(session: Session) -> None:
    async def end_call() -> str:
        return "ending" if await current_voice_session().commit_hangup() else "stay"  # type: ignore[union-attr]

    def hang_up_now() -> str:
        current_voice_session().end_call()  # type: ignore[union-attr]
        return "ending"

    async def other() -> str:
        return "nothing to do with it"

    asked = {}
    for handler in (end_call, hang_up_now, other):
        set_run_context(RunContext(call_control=CONTROL))
        output = await Tool(name=handler.__name__, handler=handler)().collect()
        assert output.status.code == "success", output.error
        if handler is end_call:
            assert output.metadata["voice_hangup_call_id"] == output.call_id
        else:
            assert "voice_hangup_call_id" not in output.metadata
        await asyncio.sleep(0.05)  # ``end_call()`` does not wait for the request
        asked[handler.__name__] = output.call_id in getattr(session, "hangup_call_ids", ())
    assert asked == {"end_call": True, "hang_up_now": True, "other": False}


async def test_end_call_output_identifies_the_request_before_the_rpc_arrives(monkeypatch: pytest.MonkeyPatch) -> None:
    release = asyncio.Event()
    received = []

    async def platform(request: httpx.Request) -> httpx.Response:
        await release.wait()
        received.append(json.loads(request.content)["args"])
        return httpx.Response(200, json={"result": None})

    async def end_call() -> str:
        current_voice_session().end_call(grace_secs=5)  # type: ignore[union-attr]
        return "Goodbye."

    monkeypatch.setattr(
        remote_session, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(platform))
    )
    set_run_context(RunContext(call_control=CONTROL))
    try:
        output = await asyncio.wait_for(Tool(name="end_call", handler=end_call)().collect(), 2)
        wire = output.model_dump(mode="json")
        assert wire["metadata"]["voice_hangup_call_id"] == wire["call_id"]
        assert not received
    finally:
        release.set()
        await asyncio.gather(*remote_session._SENDING)
    [args] = received
    assert args["grace_secs"] == 5 and output.call_id in args["call_ids"]


async def test_a_tool_in_a_worker_thread_does_not_wait_for_the_answer(
    remote: RemoteVoiceSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked, answer = threading.Event(), threading.Event()

    async def platform(_request: httpx.Request) -> httpx.Response:
        asked.set()
        while not answer.is_set():
            await asyncio.sleep(0.01)
        return httpx.Response(200, json={"result": None})

    monkeypatch.setattr(
        remote_session, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(platform))
    )
    try:
        await asyncio.wait_for(asyncio.to_thread(remote.end_call), 2)
        assert await asyncio.to_thread(asked.wait, 2) and not answer.is_set()
        [sending] = remote_session._SENDING
    finally:
        answer.set()  # a thread that does wait must not hang the test run
    await asyncio.wait_for(asyncio.wrap_future(sending), 2)  # type: ignore[arg-type]


async def test_call_over_does_not_turn_a_declined_hangup_into_a_legacy_hangup(session: Session) -> None:
    session.closed = True  # 409 before the request can record a call id on the session

    async def end_call() -> str:
        return "ending" if await current_voice_session().commit_hangup() else "stay"  # type: ignore[union-attr]

    set_run_context(RunContext(call_control=CONTROL))
    result = await Tool(name="end_call", handler=end_call)().collect()
    assert result.status.code == "success" and result.output == "stay"
    assert result.metadata["voice_hangup_call_id"] == result.call_id
    assert not hasattr(session, "hangup_call_ids")


async def test_a_window_out_of_range_is_refused_at_once(session: Session, remote: RemoteVoiceSession) -> None:
    # As on the session itself. Only logged, the tool would succeed and the call would stay up.
    with pytest.raises(ValueError, match="between 0 and"):
        remote.end_call(grace_secs=60)
    assert session.asked == [] and not remote_session._SENDING


async def test_a_refused_hang_up_is_not_noted() -> None:
    class Strict(Session):
        def end_call(self, *, grace_secs: float | None = None) -> None:
            raise ValueError(f"{grace_secs} is out of range")

    real = Strict()
    request = {"token": TOKEN, "method": "end_call", "args": {"grace_secs": 60, "request_id": "r1", "call_ids": ["c1"]}}
    assert (await answer_session_request(real, json.dumps(request), token=TOKEN))["error"]["code"] == "invalid"
    assert not hasattr(real, "hangup_call_ids")


async def test_what_the_session_refuses_is_said(session: Session, remote: RemoteVoiceSession) -> None:
    with pytest.raises(ValueError, match="xx-bad is not a language"):
        await remote.set_language("xx-bad")
    assert not hasattr(session, "language_requests")
    with pytest.raises(ValueError, match="needs a text"):
        await remote.notify("  ")
    with pytest.raises(NotImplementedError):
        await (await remote.notify("Done.")).settled()
    session.closed = True
    with pytest.raises(RuntimeError, match="The call has ended"):
        await remote.notify("Done.")
    assert await remote.commit_hangup() is False
    remote.end_call()
    await asyncio.gather(*remote_session._SENDING)


@pytest.mark.parametrize(
    ("status", "says"),
    [
        (404, "does not support it yet"),
        (501, "not supported on this call"),
        (502, "answered 502"),
        (503, "answered 503"),
    ],
)
async def test_an_older_or_broken_platform_is_an_error(
    status: int, says: str, remote: RemoteVoiceSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport = httpx.MockTransport(lambda _request: httpx.Response(status, text="no"))
    monkeypatch.setattr(remote_session, "_http_client", lambda: httpx.AsyncClient(transport=transport))
    with pytest.raises(RuntimeError, match=says):
        await remote.commit_hangup()
    remote.end_call()  # logged, not raised: nobody waits for it
    await asyncio.gather(*remote_session._SENDING)


async def test_a_live_call_takes_them_too() -> None:
    async def backend(_session: Any, _id: str, _prompt: str) -> str:
        return ""

    live = LiveSession(FakeLiveTransport([]), on_delegation=backend)
    codes = {}
    asked = {"set_language": {"language": "ca"}, "notify": {"text": "x"}, "end_call": {}, "commit_hangup": {}}
    for method, args in asked.items():
        request = {"token": TOKEN, "method": method, "args": {**args, "request_id": method}}
        codes[method] = await answer_session_request(live, json.dumps(request), token=TOKEN)
    event_id = live._events.pending_events()[0].id
    assert codes == {
        "set_language": {"result": True},
        "notify": {"result": {"id": event_id, "key": None}},
        "end_call": {"result": None},
        "commit_hangup": {"result": True},
    }
    live._end_call_task.cancel()  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("ask", "result"),
    [
        (lambda r: r.commit_hangup(), {"result": "false"}),
        (lambda r: r.commit_hangup(), {"result": None}),
        (lambda r: r.commit_hangup(), {"error": {"code": "failed"}}),
        (lambda r: r.set_language("ca"), {"result": 1}),
        (lambda r: r.notify("Done."), {"error": {"code": "failed"}}),
        (lambda r: r.notify("Done."), {"result": {"id": None, "key": None}}),
        (lambda r: r.notify("Done."), {"result": True}),
        (lambda r: r.notify("Done."), ["result"]),
    ],
)
async def test_an_answer_that_is_not_one_is_an_error(
    ask: Any, result: Any, remote: RemoteVoiceSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Taken for a yes, a tool would do what it keeps for a call that has really ended.
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=result))
    monkeypatch.setattr(remote_session, "_http_client", lambda: httpx.AsyncClient(transport=transport))
    with pytest.raises(RuntimeError):
        await ask(remote)


def test_what_is_not_offered_says_so(remote: RemoteVoiceSession) -> None:
    assert not hasattr(remote, "on_close")
    with pytest.raises(AttributeError, match="commit_hangup, end_call, notify, refuse_recording, set_language"):
        remote.transcript  # noqa: B018


@pytest.mark.parametrize("stays", [True, False])
async def test_a_hang_up_can_take_longer_than_one_request(
    stays: bool, session: Session, remote: RemoteVoiceSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(session_requests, "_HOLD_SECS", 0.01)
    decided = asyncio.Event()

    async def commit_hangup() -> bool:
        session.asked.append(("commit_hangup", None))
        await decided.wait()
        session.closed = stays  # by the time it is asked for again, a call that hung up may be closed
        return stays

    session.commit_hangup = commit_hangup  # type: ignore[method-assign]
    answer = asyncio.create_task(remote.commit_hangup())
    await asyncio.sleep(0.1)
    assert not answer.done()
    decided.set()
    assert await answer is stays
    # Asked for many times, and it was the same hang-up.
    assert session.asked == [("commit_hangup", None)]


async def test_a_request_is_not_waited_for_forever(
    session: Session, remote: RemoteVoiceSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert remote_session._MAX_SECS > VoiceSession.END_CALL_MAX_WAIT_SECS + HANGUP_GRACE_MAX_SECS + 10
    monkeypatch.setattr(session_requests, "_HOLD_SECS", 0.01)
    monkeypatch.setattr(remote_session, "_MAX_SECS", 0.05)
    session.commit_hangup = asyncio.Event().wait  # type: ignore[method-assign,assignment]
    with pytest.raises(RuntimeError, match="did not finish in time"):
        await remote.commit_hangup()
    for task in session._remote_requests.values():  # type: ignore[attr-defined]
        task.cancel()


async def test_a_hang_up_the_caller_cut_short_is_a_no(session: Session, remote: RemoteVoiceSession) -> None:
    async def cut() -> bool:
        raise asyncio.CancelledError  # as `commit_hangup` does when the caller speaks over its goodbye

    session.commit_hangup = cut  # type: ignore[method-assign]
    assert await remote.commit_hangup() is False
    session.set_language = lambda _language: cut()  # type: ignore[method-assign,assignment]
    with pytest.raises(RuntimeError, match="The call has ended"):
        await remote.set_language("ca")


async def test_a_request_delivered_twice_is_carried_out_once() -> None:
    # LiveKit does it when the first answer takes 3 s. Two events would have the agent say it twice.
    assert session_requests._HOLD_SECS < 3
    real = Session()
    request = {"token": TOKEN, "method": "notify", "args": {"text": "The report is ready.", "request_id": "r1"}}
    answers = [await answer_session_request(real, json.dumps(request), token=TOKEN) for _ in range(2)]
    assert answers == [{"result": {"id": "ev1", "key": None}}] * 2 and len(real.asked) == 1
    request["args"]["request_id"] = "r2"  # type: ignore[index]
    await answer_session_request(real, json.dumps(request), token=TOKEN)
    assert len(real.asked) == 2


def test_the_methods_are_the_sessions_own() -> None:
    for name in remote_session.REMOTE_METHODS:
        assert callable(getattr(VoiceSession, name)) and callable(getattr(RemoteVoiceSession, name))


@pytest.mark.parametrize(
    ("request_", "says"),
    [
        ({"method": "end_call"}, "not this call's token"),
        ({"token": "other", "method": "end_call"}, "not this call's token"),
        ({"token": "tóken", "method": "end_call"}, "not this call's token"),
        ({"token": TOKEN, "method": "close"}, "unknown method"),
        ({"token": TOKEN, "method": "_run_turn"}, "unknown method"),
        ({"token": TOKEN, "method": "end_call", "args": {"grace_secs": "soon", "request_id": "r1"}}, "wrong type"),
        ({"token": TOKEN, "method": "end_call", "args": {"grace_secs": True, "request_id": "r1"}}, "wrong type"),
        (
            {"token": TOKEN, "method": "notify", "args": {"text": "x", "source": "client", "request_id": "r1"}},
            "takes no",
        ),
        ({"token": TOKEN, "method": "notify", "args": ["x"]}, "must be an object"),
        ({"token": TOKEN, "method": "end_call"}, "needs a request_id"),
        ("not an object", "not a JSON object"),
    ],
)
async def test_a_request_is_checked_before_the_session_sees_it(request_: Any, says: str) -> None:
    real = Session()
    answer = await answer_session_request(real, json.dumps(request_), token=TOKEN)
    assert says in answer["error"]["message"]
    assert real.asked == [] and not hasattr(real, "hangup_call_ids")


async def test_requests_arrive_by_rpc_and_need_a_token() -> None:
    methods: dict[str, Any] = {}
    room = SimpleNamespace(local_participant=SimpleNamespace(register_rpc_method=methods.__setitem__))
    assert not serve_session_requests(room, lambda: None, token="")
    assert not serve_session_requests(SimpleNamespace(local_participant=object()), lambda: None, token=TOKEN)
    assert methods == {}

    real = Session()
    assert serve_session_requests(room, lambda: real, token=TOKEN)
    payload = json.dumps({"token": TOKEN, "method": "set_language", "args": {"language": "gl", "request_id": "r1"}})
    assert json.loads(await methods[SESSION_RPC_METHOD](SimpleNamespace(payload=payload))) == {"result": True}
    assert real.asked == [("set_language", "gl")]


# -- Against a real session, with the caller speaking while a request is on its way ----------------


class Line:
    """A call whose agent asks through the platform, which holds the requests until the test lets them go."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, tts: Any = None, model: _Model | None = None) -> None:
        self.go = asyncio.Event()
        self.answers: list[Any] = []

        async def ask() -> str:
            self.answers.append(await self.ask(RemoteVoiceSession(CallControl(**CONTROL))))
            return "ok"

        async def platform(request: httpx.Request) -> httpx.Response:
            await self.go.wait()
            body = json.dumps({**json.loads(request.content), "token": TOKEN})
            return httpx.Response(200, json=await answer_session_request(self.session, body, token=TOKEN))

        monkeypatch.setattr(
            remote_session, "_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(platform))
        )
        model = model or (
            _Model(_tool_call("ask"), "How can I help?")
            if tts
            else _Model(_tool_call("ask"), "Bye!", "How can I help?")
        )
        self.session, self.stt, self.tts = _session(model, tts=tts, tools=[Tool(name="ask", handler=ask)])

    async def ask(self, remote: RemoteVoiceSession) -> Any:
        return remote.end_call()

    async def says(self, text: str) -> None:
        await self.stt.inject(TranscriptEvent(type="committed", text=text))


@pytest.mark.parametrize("on_its_way", [True, False])
async def test_a_hang_up_that_arrives_after_the_caller_went_on_is_ignored(
    on_its_way: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    line = Line(monkeypatch)
    if not on_its_way:
        line.go.set()

    async def drive(events: list[Any]) -> None:
        await line.says("Goodbye.")
        await _until(lambda: "Bye!" in _texts(events))
        await line.says("Wait, I need more help.")
        await _until(lambda: "How can I help?" in _texts(events))
        line.go.set()
        await asyncio.gather(*remote_session._SENDING)
        await asyncio.sleep(0.6)
        assert not line.session.closed and line.session._end_call_task is None

    await _run(line.session, line.stt, drive)


async def test_a_hang_up_that_arrives_late_to_a_quiet_line_still_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    line = Line(monkeypatch)

    async def drive(events: list[Any]) -> None:
        await line.says("Goodbye.")
        await _until(lambda: "Bye!" in _texts(events))
        line.go.set()
        await _until(lambda: line.session.closed)

    await _run(line.session, line.stt, drive)


async def test_a_job_left_behind_by_a_turn_can_hang_up_later(monkeypatch: pytest.MonkeyPatch) -> None:
    line, jobs, done = Line(monkeypatch), [], asyncio.Event()
    line.go.set()

    async def ask(remote: RemoteVoiceSession) -> None:
        async def job() -> None:
            await done.wait()
            remote.end_call()

        jobs.append(asyncio.create_task(job()))

    line.ask = ask  # type: ignore[method-assign]

    async def drive(events: list[Any]) -> None:
        await line.says("I need a taxi, please.")
        await _until(lambda: "Bye!" in _texts(events))
        await line.says("Thank you very much.")
        await _until(lambda: "How can I help?" in _texts(events))
        done.set()  # it asks for itself, after all the caller has said
        await _until(lambda: line.session.closed)

    await _run(line.session, line.stt, drive)


async def test_a_job_that_asks_during_its_turn_outlives_it(monkeypatch: pytest.MonkeyPatch) -> None:
    line, jobs = Line(monkeypatch), []
    line.go.set()
    line.session.hangup_grace_secs = 0.5  # the turn is over long before

    async def ask(remote: RemoteVoiceSession) -> None:
        jobs.append(asyncio.create_task(remote.commit_hangup()))
        await asyncio.sleep(0)

    line.ask = ask  # type: ignore[method-assign]

    async def drive(events: list[Any]) -> None:
        await line.says("Goodbye.")
        await _until(lambda: "Bye!" in _texts(events))
        assert await asyncio.wait_for(jobs[0], 5) is True
        await _until(lambda: line.session.closed)

    await _run(line.session, line.stt, drive)


@pytest.mark.parametrize("method", ["commit_hangup", "end_call"])
@pytest.mark.parametrize("arrives", ["during the tool", "after the tool", "after the timeout"])
async def test_a_background_hang_up_survives_a_timeout_after_its_tool_returns(
    monkeypatch: pytest.MonkeyPatch, arrives: str, method: str
) -> None:
    model = _GatedModel(_tool_call("ask"), "Bye!", gate_at=1)
    line, jobs = Line(monkeypatch, model=model), []
    line.session.turn_timeout_secs = 0.4
    line.session.hangup_grace_secs = 0.8

    async def ask(remote: RemoteVoiceSession) -> None:
        if method == "end_call":
            remote.end_call()
        else:
            jobs.append(asyncio.create_task(remote.commit_hangup()))
        if arrives == "during the tool":
            line.go.set()
            await _until(lambda: line.session._hangup_commits > 0 or line.session._end_call_task is not None)

    line.ask = ask  # type: ignore[method-assign]

    async def drive(events: list[Any]) -> None:
        await line.says("Goodbye.")
        await asyncio.wait_for(model.entered.wait(), 5)  # Only the second model step is still running.
        if arrives == "after the tool":
            line.go.set()  # The request can reach the session on either side of the tool result.
        await _until(lambda: any(isinstance(e, SessionError) and "timed out" in e.message for e in events))
        line.go.set()
        for job in jobs:
            assert await asyncio.wait_for(job, 5) is True
        await _until(lambda: line.session.closed)

    await _run(line.session, line.stt, drive)


async def test_a_hang_up_of_a_tool_the_timeout_cut_is_refused_when_it_arrives(monkeypatch: pytest.MonkeyPatch) -> None:
    line = Line(monkeypatch)
    line.session.turn_timeout_secs = 0.4

    async def ask(remote: RemoteVoiceSession) -> None:
        remote.end_call()
        await asyncio.sleep(3600)  # never returned: here, it would have been cancelled with the turn

    line.ask = ask  # type: ignore[method-assign]

    async def drive(events: list[Any]) -> None:
        await line.says("Goodbye.")
        await _until(lambda: any(isinstance(e, SessionError) and "timed out" in e.message for e in events))
        line.go.set()
        await asyncio.gather(*remote_session._SENDING)
        await asyncio.sleep(0.5)
        assert line.session._end_call_task is None and not line.session.closed

    await _run(line.session, line.stt, drive)


@pytest.mark.parametrize("timeout", [False, True])
async def test_a_goodbye_cut_short_does_not_come_out_later(monkeypatch: pytest.MonkeyPatch, timeout: bool) -> None:
    class Held(MockTTS):
        go, started = asyncio.Event(), asyncio.Event()

        async def synthesize(self, text: str) -> AsyncIterator[bytes]:
            if text == "Goodbye.":
                self.started.set()
                await self.go.wait()
            async for chunk in super().synthesize(text):
                yield chunk

    tts = Held()
    line = Line(monkeypatch, tts=tts)
    line.go.set()
    if timeout:
        line.session.turn_timeout_secs = 0.4
        line.session.turn_timeout_fallback = "Sorry, try again."

    async def ask(remote: RemoteVoiceSession) -> bool:
        return await remote.commit_hangup()

    line.ask = ask  # type: ignore[method-assign]

    async def drive(events: list[Any]) -> None:
        await line.says("Goodbye.")
        await asyncio.wait_for(tts.started.wait(), 5)  # the session's own farewell is being made
        if timeout:
            await _until(lambda: any(isinstance(e, SessionError) and "timed out" in e.message for e in events))
            expected = "Sorry, try again."
        else:
            await line.says("Wait, I need more help.")
            expected = "How can I help?"
        await _until(lambda: expected in _texts(events))
        audio = len([e for e in events if isinstance(e, AudioOutput)])
        tts.go.set()
        await asyncio.sleep(0.4)
        assert len([e for e in events if isinstance(e, AudioOutput)]) == audio
        assert line.session.transcript[-1].text == expected and not line.session.closed

    await _run(line.session, line.stt, drive)


@pytest.mark.parametrize("blips", [1, 3])
async def test_a_connection_that_fails_is_tried_again(monkeypatch, blips: int) -> None:
    """One lost hang-up leaves the line open. The session carries out each ``request_id`` once."""
    asked: list[str] = []

    async def platform(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content)["args"]["request_id"])
        if len(asked) <= blips:
            raise httpx.ReadError("connection reset")
        return httpx.Response(200, json={"result": True})

    client = lambda: httpx.AsyncClient(transport=httpx.MockTransport(platform))  # noqa: E731
    monkeypatch.setattr(remote_session, "_http_client", client)
    monkeypatch.setattr(remote_session, "_RETRY_SECS", 0.01)
    session = RemoteVoiceSession(CallControl(**CONTROL))
    if blips == 1:
        assert await session.refuse_recording() is True
    else:
        with pytest.raises(RuntimeError, match="no answer from the platform"):
            await session.refuse_recording()
    assert len(asked) == min(blips + 1, 3) and len(set(asked)) == 1
