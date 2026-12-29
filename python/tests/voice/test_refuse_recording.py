"""``refuse_recording()``: the caller does not want to be recorded, so nothing of the call is kept."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import structlog
from structlog.testing import capture_logs
from timbal import Agent, Tool
from timbal.core import voice_context
from timbal.core.test_model import TestModel
from timbal.core.voice_context import CURRENT_VOICE_SESSION, CallControl
from timbal.logs import _refused_words_filter
from timbal.server.session_requests import answer_session_request
from timbal.state import set_run_context
from timbal.state.context import RunContext
from timbal.voice import AudioInputConfig, LiveSessionSummary, RemoteVoiceSession, TranscriptEvent, remote_session
from timbal.voice.recording import CallRecorder

from .test_openai_live import delegation, user
from .test_openai_live_session import Call, until
from .test_session import DelayedMockSTT
from .test_voice_events import _Model, _run, _session, _texts, _tool_call, _until

SPEECH = b"\x10\x20" * 16_000


class Recording:
    """A recorder with a second of audio in it, and what was saved of it."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.saved: list[Any] = []

        async def on_saved(result: Any) -> None:
            self.saved.append(json.loads(result.manifest_path.read_text()))

        self.recorder = CallRecorder(folder / "call.mp3", on_saved=on_saved)
        self.recorder.add_mic(SPEECH)

    @property
    def files(self) -> list[str]:
        return sorted(p.name for p in self.folder.iterdir())


@pytest.fixture
def recording(tmp_path: Path) -> Recording:
    made = Recording(tmp_path)
    assert made.files == ["call.mp3"]
    return made


@contextmanager
def logged() -> Iterator[list[Any]]:
    """The log as timbal writes it, but for its rendering. With the runs' events, which are on by default."""
    runs = logging.getLogger("timbal.core.runnable")
    level = runs.level
    runs.setLevel(logging.INFO)
    try:
        with capture_logs() as lines:
            structlog.get_config()["processors"].insert(0, _refused_words_filter)
            yield lines
    finally:
        runs.setLevel(level)


@pytest.mark.parametrize("refused", [True, False])
async def test_nothing_of_a_refused_call_is_kept(refused: bool, recording: Recording) -> None:
    session, stt, _ = _session(_Model("Of course.", "It is noted."), recorder=recording.recorder)

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text="Please do not record me."))
        # The reply over, not only written: words said during it are joined to the caller's last ones.
        await _until(lambda: "Of course." in _texts(events) and not session._assistant_active)
        if refused:
            assert await session.refuse_recording() is True
            assert recording.files == []  # now, not when the call ends
            assert await session.refuse_recording() is True
        await stt.inject(TranscriptEvent(type="committed", text="My number is a secret."))
        await _until(lambda: "It is noted." in _texts(events))

    with logged() as lines:
        await _run(session, stt, drive)
    # The call went on as before, and so did the agent's memory of it.
    assert [e.text for e in session.transcript][-2:] == ["My number is a secret.", "It is noted."]
    runs = [line for line in lines if line["event"] in ("START", "OUTPUT")]
    assert runs and all(line["run_id"] and line["path"] for line in runs)
    if refused:
        assert recording.files == [] and recording.saved == []
        assert "secret" not in str(lines) and "It is noted" not in str(lines)
    else:
        assert recording.files == ["call.json", "call.mp3"]
        assert "My number is a secret." in str(recording.saved)
        # Or the checks above would prove nothing.
        assert "secret" in str(runs) and "secret" in str([line for line in lines if line not in runs])


@pytest.mark.parametrize("protected", [False, True])
async def test_keypad_from_the_carrier_obeys_recording_refusal(protected: bool) -> None:
    active, release = asyncio.Event(), asyncio.Event()

    async def lookup() -> str:
        """Check status."""
        active.set()
        await release.wait()
        return "ok"

    tool = Tool(handler=lookup, interruption_mode="disable_during_tool")
    model = _Model(_tool_call("lookup"), "Done.", "Noted.") if protected else _Model("Noted.")
    session, stt, _ = _session(model, tools=[tool], dtmf_timeout_secs=0.05)

    async def drive(events: list[Any]) -> None:
        assert await session.refuse_recording()
        if protected:
            await stt.inject(TranscriptEvent(type="committed", text="Check my order please."))
            await asyncio.wait_for(active.wait(), 5)
        # Like the carrier, this task runs outside the session. Exercise both ways an entry ends.
        assert CURRENT_VOICE_SESSION.get() is None
        digits = "482931#" if protected else "482931"
        for key in digits:
            assert session.submit_dtmf(key)
        if protected:
            await _until(lambda: bool(session._deferred_user_text))
            release.set()
        await _until(lambda: "Noted." in _texts(events))

    with logged() as lines:
        await _run(session, stt, drive)
    assert any(e.text.startswith("Keypad: 482931") for e in session.transcript)
    assert "Keypad: 482931" not in str(lines)


async def test_a_call_that_is_not_recorded_can_refuse_too() -> None:
    session, _, _ = _session(_Model())
    assert await session.refuse_recording() is True


async def test_raw_audio_in_memory_goes_too() -> None:
    session, _, _ = _session(_Model(), record_audio=True)
    session._input_audio_chunks.append(SPEECH)
    assert await session.refuse_recording() and session.input_audio == b"" and not session._record_audio


async def test_a_file_that_cannot_be_deleted_is_not_a_yes(
    recording: Recording, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, stt, _ = _session(_Model("Hello."), recorder=recording.recorder)
    unlink, stuck = Path.unlink, [True]

    def busy(self: Path, missing_ok: bool = False) -> None:
        if stuck[0]:
            raise PermissionError("in use")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", busy)

    async def drive(_events: list[Any]) -> None:
        with pytest.raises(RuntimeError, match="could not be deleted: in use"):
            await session.refuse_recording()
        size = recording.recorder.audio_path.stat().st_size
        recording.recorder.add_mic(SPEECH * 5)
        assert recording.recorder.audio_path.stat().st_size == size  # stopped all the same
        stuck[0] = False

    await _run(session, stt, drive)
    assert recording.files == [] and recording.saved == []  # the end of the call tried again


async def test_a_recording_that_was_saved_cannot_be_taken_back(recording: Recording) -> None:
    session, _, _ = _session(_Model(), recorder=recording.recorder)
    recording.recorder.close(manifest={})
    with pytest.raises(RuntimeError, match="already been saved"):
        await session.refuse_recording()
    assert recording.files == ["call.json", "call.mp3"] and not session.recording_refused


async def test_a_provider_opened_before_the_call_starts_logs_in_its_name() -> None:
    # A phone call is prepared before it is answered. A transcriber's own log lines quote the caller too.
    seen: list[Any] = []

    class STT(DelayedMockSTT):
        async def connect(self, config: AudioInputConfig) -> None:
            async def receive() -> None:
                seen.append(CURRENT_VOICE_SESSION.get())

            await asyncio.create_task(receive())
            await super().connect(config)

    session, _, _ = _session(_Model())
    session.stt = STT()
    await session.prepare()
    assert seen == [session] and CURRENT_VOICE_SESSION.get() is None
    await session.close()


async def test_a_live_call_keeps_nothing_either(recording: Recording) -> None:
    agent = Agent(name="a", model=TestModel(responses=["The secret answer."]))
    async with Call(agent=agent, recorder=recording.recorder) as call:
        call.model.put(user(" do not record me, my secret is", 1000, 1800), delegation("d1", 1800))
        await until(call.said)
        call.model.put(user(" and a secret more", 5000, 5600))
        await until(lambda: len(call.session.transcript) >= 2)
        assert "secret" in LiveSessionSummary.from_session(call.session).model_dump_json()
        assert await call.session.refuse_recording() is True
        assert recording.files == []
    summary = LiveSessionSummary.from_session(call.session)
    assert recording.files == [] and recording.saved == []
    assert summary.recording_refused and "secret" not in summary.model_dump_json()
    assert summary.usage_seconds == 20.0 and summary.delegations["d1"]["status"] == "done"


async def test_an_agent_in_another_process_can_ask(recording: Recording, monkeypatch: pytest.MonkeyPatch) -> None:
    answers: list[Any] = []

    async def refuse() -> str:
        """The caller does not want to be recorded."""
        control = CallControl(url="https://api.example.com/calls/c1", token="t")
        answers.append(await RemoteVoiceSession(control).refuse_recording())
        return "ok"

    model = _Model(_tool_call("refuse"), "You are not recorded.", "It is noted.")
    session, stt, _ = _session(model, tools=[Tool(name="refuse", handler=refuse)], recorder=recording.recorder)

    async def platform(request: httpx.Request) -> httpx.Response:
        body = json.dumps({**json.loads(request.content), "token": "t"})
        return httpx.Response(200, json=await answer_session_request(session, body, token="t"))

    transport = httpx.MockTransport(platform)
    monkeypatch.setattr(remote_session, "_http_client", lambda: httpx.AsyncClient(transport=transport))

    async def drive(events: list[Any]) -> None:
        await stt.inject(TranscriptEvent(type="committed", text="Please do not record me."))
        await _until(lambda: "You are not recorded." in _texts(events))
        assert answers == [True] and recording.files == []

    await _run(session, stt, drive)
    assert recording.saved == []


@pytest.mark.parametrize("answer", [{"result": False}, {"result": None}, {}])
async def test_a_platform_that_did_not_do_it_is_an_error(answer: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=answer))
    monkeypatch.setattr(remote_session, "_http_client", lambda: httpx.AsyncClient(transport=transport))
    with pytest.raises(RuntimeError):
        await RemoteVoiceSession(CallControl(url="https://api.example.com/calls/c1", token="t")).refuse_recording()


async def test_what_a_remote_request_logs_is_the_calls_own() -> None:
    session, _, _ = _session(_Model())
    session._active_turn_user_text = "My number is a secret."
    request = {"token": "t", "method": "commit_hangup", "args": {"request_id": "r1"}}
    with logged() as lines:
        await answer_session_request(session, json.dumps(request), token="t")
        assert "secret" in str(lines)
        lines.clear()
        await session.refuse_recording()
        await answer_session_request(session, json.dumps({**request, "args": {"request_id": "r2"}}), token="t")
    assert any(line["event"] == "end_call_refused" for line in lines) and "secret" not in str(lines)


@pytest.mark.parametrize("refused,other_calls", [(False, 0), (True, 0), (True, 1000)])
async def test_the_agents_own_process_goes_quiet_too(
    refused: bool, other_calls: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # It has no session: it knows the call by its handle, turn after turn.
    monkeypatch.setattr(voice_context, "_REFUSED_CALLS", set())
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json={"result": True}))
    monkeypatch.setattr(remote_session, "_http_client", lambda: httpx.AsyncClient(transport=transport))
    control = {"url": f"https://api.example.com/calls/{refused}", "token": "t"}

    async def helper() -> str:
        # An agent of its own, in a run of its own.
        nested = Agent(name="nested", model=TestModel(responses=["The nested secret."]))
        return (await nested(prompt="Tell me the secret.").collect()).output.collect_text()

    async def turn(call_control: Any) -> None:
        set_run_context(RunContext(call_control=call_control))
        structlog.get_logger().info("caller", text_preview="Caller preview.")
        model = _Model(_tool_call("helper"), "The secret is safe.").model
        agent = Agent(name="a", model=model, tools=[Tool(name="helper", handler=helper)])
        assert (await agent(prompt="My number is a secret.").collect()).status.code == "success"

    if refused:
        assert await RemoteVoiceSession(CallControl(**control)).refuse_recording()
    # Other callers can refuse between two turns of this same call.
    for i in range(other_calls):
        voice_context.note_recording_refused(CallControl(url=f"https://api.example.com/calls/other-{i}", token="t"))
    with logged() as lines:
        await turn(control)
        assert {line["path"].split(".")[0] for line in lines if line["event"] == "START"} == {"a", "nested"}
        assert ("secret" in str(lines)) is not refused
        assert ("Caller preview." in str(lines)) is not refused
        lines.clear()
        await turn({**control, "url": "https://api.example.com/calls/another"})
        assert "secret" in str(lines)  # somebody else's call is logged as ever
        assert "Caller preview." in str(lines)
