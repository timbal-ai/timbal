"""``current_voice_session()`` in an agent whose call's audio the platform runs: the session is in another process."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from timbal.core.voice_context import CALL_TOKEN_HEADER, CURRENT_VOICE_SESSION, CallControl
from timbal.server.session_requests import SESSION_RPC_METHOD, answer_session_request, serve_session_requests
from timbal.state import set_run_context
from timbal.state.context import RunContext
from timbal.voice import RemoteVoiceSession, VoiceSession, current_voice_session, remote_session

TOKEN = "call-token"
CONTROL = {"url": "https://api.example.com/orgs/1/voice/calls/c1", "token": TOKEN}


class Session:
    """The real session's side, with what it was asked."""

    closed = False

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
        remote_session, "_http_client", lambda _secs: httpx.AsyncClient(transport=httpx.MockTransport(platform))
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
    await asyncio.gather(*remote._sending)
    assert session.asked == [
        ("commit_hangup", None),
        ("commit_hangup", None),
        ("set_language", "ca"),
        ("set_language", None),
        ("notify", ("The report is ready.", "report", None)),
        ("end_call", 2),
    ]
    assert (session.hangup_requests, session.language_requests) == (3, 2)


async def test_a_tool_that_is_not_async_can_end_the_call(session: Session, remote: RemoteVoiceSession) -> None:
    await asyncio.to_thread(remote.end_call)
    assert session.asked == [("end_call", None)]


async def test_a_window_out_of_range_is_refused_at_once(session: Session, remote: RemoteVoiceSession) -> None:
    # As on the session itself. Only logged, the tool would succeed and the call would stay up.
    with pytest.raises(ValueError, match="between 0 and"):
        remote.end_call(grace_secs=60)
    assert session.asked == [] and not remote._sending


async def test_a_refused_hang_up_is_not_counted() -> None:
    class Strict(Session):
        def end_call(self, *, grace_secs: float | None = None) -> None:
            raise ValueError(f"{grace_secs} is out of range")

    real = Strict()
    request = {"token": TOKEN, "method": "end_call", "args": {"grace_secs": 60}}
    assert (await answer_session_request(real, json.dumps(request), token=TOKEN))["error"]["code"] == "invalid"
    assert not hasattr(real, "hangup_requests")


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
    await asyncio.gather(*remote._sending)


@pytest.mark.parametrize(
    ("status", "says"), [(404, "does not support it yet"), (501, "does not"), (502, "answered 502")]
)
async def test_an_older_or_broken_platform_is_an_error(
    status: int, says: str, remote: RemoteVoiceSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport = httpx.MockTransport(lambda _request: httpx.Response(status, text="no"))
    monkeypatch.setattr(remote_session, "_http_client", lambda _secs: httpx.AsyncClient(transport=transport))
    with pytest.raises(RuntimeError, match=says):
        await remote.commit_hangup()
    remote.end_call()  # logged, not raised: nobody waits for it
    await asyncio.gather(*remote._sending)


def test_what_is_not_offered_says_so(remote: RemoteVoiceSession) -> None:
    assert not hasattr(remote, "on_close")
    with pytest.raises(AttributeError, match="commit_hangup, end_call, notify, set_language"):
        remote.transcript  # noqa: B018


def test_the_methods_are_the_sessions_own() -> None:
    for name in remote_session.REMOTE_METHODS:
        assert callable(getattr(VoiceSession, name)) and callable(getattr(RemoteVoiceSession, name))


@pytest.mark.parametrize(
    ("request_", "code"),
    [
        ({"method": "end_call"}, "forbidden"),
        ({"token": "other", "method": "end_call"}, "forbidden"),
        ({"token": "tóken", "method": "end_call"}, "forbidden"),
        ({"token": TOKEN, "method": "close"}, "unsupported"),
        ({"token": TOKEN, "method": "_run_turn"}, "unsupported"),
        ({"token": TOKEN, "method": "end_call", "args": {"grace_secs": "soon"}}, "invalid"),
        ({"token": TOKEN, "method": "end_call", "args": {"grace_secs": True}}, "invalid"),
        ({"token": TOKEN, "method": "notify", "args": {"text": "x", "source": "client"}}, "invalid"),
        ({"token": TOKEN, "method": "notify", "args": ["x"]}, "invalid"),
        ("not an object", "invalid"),
    ],
)
async def test_a_request_is_checked_before_the_session_sees_it(request_: Any, code: str) -> None:
    real = Session()
    answer = await answer_session_request(real, json.dumps(request_), token=TOKEN)
    assert answer["error"]["code"] == code
    assert real.asked == [] and not hasattr(real, "hangup_requests")


async def test_requests_arrive_by_rpc_and_need_a_token() -> None:
    methods: dict[str, Any] = {}
    room = SimpleNamespace(local_participant=SimpleNamespace(register_rpc_method=methods.__setitem__))
    assert not serve_session_requests(room, lambda: None, token="")
    assert not serve_session_requests(SimpleNamespace(local_participant=object()), lambda: None, token=TOKEN)
    assert methods == {}

    real = Session()
    assert serve_session_requests(room, lambda: real, token=TOKEN)
    payload = json.dumps({"token": TOKEN, "method": "set_language", "args": {"language": "gl"}})
    assert json.loads(await methods[SESSION_RPC_METHOD](SimpleNamespace(payload=payload))) == {"result": True}
    assert real.asked == [("set_language", "gl")]
