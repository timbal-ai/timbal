"""``VoiceSession.listen``: a person has the call, and the agent stays in it, silent.

The agent is the one of ``test_bridge_call``: the session sees only its events.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import random
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.state.background import MAX_SESSION_EVENT_CHARS
from timbal.types.content import ToolUseContent
from timbal.types.message import Message
from timbal.voice import (
    AgentTextDone,
    AudioOutput,
    FillerConfig,
    FillerSpoken,
    SessionEnded,
    SessionError,
    SessionStarted,
    TranscriptEvent,
    VoiceSession,
)
from timbal.voice.listening import LineStart, PersonListener, ended_note
from timbal.voice.providers import AudioInputConfig
from timbal.voice.recording import CallRecorder, LiveSides

from .test_bridge_call import _EventsOnly
from .test_session import DelayedMockSTT, SlowMockTTS
from .test_voice_events import _until

REQUEST = "put me through to the operator"
CHUNK = b"\x01\x00" * 320  # 20 ms at 16 kHz


def committed(text: str) -> TranscriptEvent:
    return TranscriptEvent(type="committed", text=text)


def partial(text: str) -> TranscriptEvent:
    return TranscriptEvent(type="partial", text=text)


class CountingTTS(SlowMockTTS):
    """What the agent's words cost: every text it was asked to say."""

    def __init__(self) -> None:
        super().__init__(delay=0.005, chunk=b"\x05\x00" * 50, num_chunks=2)
        self.asked: list[str] = []

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        self.asked.append(text)
        async for chunk in super().synthesize(text):
            yield chunk


class Call:
    """A session whose agent bridges, saves a note when the bridge is made, and files the call at its end."""

    def __init__(
        self, *, person_stt: Any = "mock", recorder: CallRecorder | None = None, last_turn: Any = None
    ) -> None:
        self.answered = asyncio.Event()
        self.ran: list[str] = []
        self.notes: list[str] = []
        self.stt, self.person_stt, self.tts = DelayedMockSTT(), DelayedMockSTT(), CountingTTS()
        self.person_audio: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.mic: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.events: list[Any] = []

        async def bridge_call(destination: str) -> dict[str, Any]:
            await asyncio.wait_for(self.answered.wait(), timeout=5)
            self.ran.append("bridge_call")
            return {"status": "bridged", "agent": "listening", "destination": destination}

        async def save_note(what: str) -> str:
            self.ran.append(f"save_note {what}")
            return "saved"

        async def file_call() -> str:
            if last_turn is not None:
                await last_turn()
            self.ran.append("file_call")
            return "filed"

        def use(name: str, **arguments: Any) -> Message:
            block = ToolUseContent(id=f"t{len(self.ran)}{name}", name=name, input=arguments)
            return Message(role="assistant", stop_reason="tool_use", content=[block])

        def reply(messages: list[Message]) -> str | Message:
            text = "\n".join(str(block) for block in messages[-1].content)
            if REQUEST in text:
                return use("bridge_call", destination="operator")
            if "bridged" in text:
                return use("save_note", what="handed over")
            if "The call has ended" in text:
                self.notes.append(messages[-1].collect_text())
                return use("file_call")
            if "ticket" in text:
                return use("save_note", what="ticket")
            return "Nobody hears this."

        inner = Agent(name="reception", model=TestModel(handler=reply), tools=[bridge_call, save_note, file_call])
        self.session = VoiceSession(
            agent=_EventsOnly(inner), stt=self.stt, tts=self.tts, turn_detector="heuristic", recorder=recorder
        )
        self.session.person_stt_factory = None if person_stt is None else (lambda: self.person_stt)

    @staticmethod
    async def _drain(queue: asyncio.Queue[bytes | None]) -> AsyncIterator[bytes]:
        while (chunk := await queue.get()) is not None:
            yield chunk

    async def hand_over(self) -> None:
        """As the platform does it: the session listens first, and only then does the tool hear ``bridged``."""
        await self.stt.inject(committed(REQUEST))
        await _until(lambda: self.session._current_turn_task is not None)
        self.session.listen(self._drain(self.person_audio))
        self.answered.set()
        await _until(lambda: "save_note handed over" in self.ran)

    async def run(self, drive: Any) -> list[Any]:
        async def go() -> None:
            async with aclosing(self.session.run(self._drain(self.mic))) as stream:
                driver: asyncio.Task[None] | None = None
                async for event in stream:
                    self.events.append(event)
                    if isinstance(event, SessionStarted):
                        driver = asyncio.create_task(drive())
                assert driver is not None
                await driver

        await asyncio.wait_for(go(), timeout=15)
        return self.events

    @property
    def said(self) -> list[tuple[str, str]]:
        return [(entry.role, entry.text) for entry in self.session._transcript]


async def test_the_turn_that_bridged_goes_on_and_nobody_hears_it() -> None:
    call = Call()

    async def drive() -> None:
        await call.hand_over()
        await _until(lambda: call.session._current_turn_task.done())
        heard = sum(isinstance(event, AudioOutput) for event in call.events)
        assert (heard, call.tts.asked) == (0, []), "not even synthesized"
        assert not call.session.closed
        await call.session.close()

    events = await call.run(drive)
    assert call.ran == ["bridge_call", "save_note handed over"]
    assert [e.text for e in events if isinstance(e, AgentTextDone)] == [""]
    assert ("assistant", "Nobody hears this.") not in call.said


@pytest.mark.parametrize("already_synthesizing", [False, True])
async def test_handover_stops_the_bridge_filler(already_synthesizing: bool) -> None:
    call = Call()
    session = call.session
    phrase = "Still dialing."
    session.filler = FillerConfig(phrases=[phrase], delay_secs=0 if already_synthesizing else 0.1)
    started = asyncio.Event()
    release = asyncio.Event()

    async def synthesize(text: str) -> AsyncIterator[bytes]:
        call.tts.asked.append(text)
        started.set()
        await asyncio.wait_for(release.wait(), timeout=2)
        yield CHUNK

    call.tts.synthesize = synthesize

    async def drive() -> None:
        await call.stt.inject(committed(REQUEST))
        await _until(lambda: session._turn_filler_task is not None)
        filler = session._turn_filler_task
        if already_synthesizing:
            await asyncio.wait_for(started.wait(), timeout=2)
        session.listen(call._drain(call.person_audio))
        release.set()
        await _until(filler.done)
        call.answered.set()
        await _until(lambda: session._current_turn_task.done())
        await session.close()

    events = await call.run(drive)
    assert call.tts.asked == ([phrase] if already_synthesizing else [])
    assert not any(isinstance(event, AudioOutput | FillerSpoken) for event in events)
    assert call.said == [("user", REQUEST)]
    assert call.ran == ["bridge_call", "save_note handed over"]


async def test_both_sides_are_transcribed_and_open_no_turn() -> None:
    call = Call()

    async def drive() -> None:
        # A partial settled by the bridge request must not date the caller's next line.
        await call.stt.inject(partial("put me through"))
        await call.hand_over()
        await _until(lambda: call.session._current_turn_task.done())
        turn = call.session._current_turn_task
        await call.person_stt.inject(committed("Operator speaking."))
        await _until(lambda: len(call.said) == 2)
        await call.stt.inject(TranscriptEvent(type="partial", text="my car is"))
        await call.stt.inject(committed("My car is stuck."))
        await _until(lambda: len(call.said) == 3)
        await call.person_stt.inject(committed("I will open the barrier."))
        await _until(lambda: len(call.said) == 4)
        await asyncio.sleep(0.3)
        assert call.session._current_turn_task is turn
        await call.session.close()

    await call.run(drive)
    assert call.said == [
        ("user", REQUEST),
        ("operator", "Operator speaking."),
        ("user", "My car is stuck."),
        ("operator", "I will open the barrier."),
    ]
    assert call.person_stt._closed


async def test_an_answer_transcribed_first_still_comes_after_the_question(monkeypatch: pytest.MonkeyPatch) -> None:
    """The operator pauses, so their line is passed on after the caller's reply to it."""
    call = Call()

    async def drive() -> None:
        await call.hand_over()
        now = call.session._listening_tick + 1
        monkeypatch.setattr("timbal.voice.listening.perf_counter", lambda: now)
        await call.person_stt.inject(partial("Hello, car park"))
        await _until(call.person_stt._queue.empty)
        now += 1
        await call.stt.inject(partial("Hello, I am"))
        await _until(call.stt._queue.empty)
        now += 1
        await call.person_stt.inject(partial("Hello, car park. Right."))
        await call.stt.inject(partial("Hello, I am locked in."))
        await call.stt.inject(committed("Hello, I am locked in."))
        await _until(lambda: len(call.said) == 2)
        await call.person_stt.inject(committed("Hello, car park. Right."))
        await _until(lambda: len(call.said) == 3)
        await call.session.close()

    await call.run(drive)
    assert call.said == [
        ("user", REQUEST),
        ("operator", "Hello, car park. Right."),
        ("user", "Hello, I am locked in."),
    ]
    _, question, answer = call.session._transcript
    assert question.timestamp == call.session._listening_since + 1
    assert answer.timestamp == call.session._listening_since + 2


async def test_a_line_is_never_dated_before_the_handover() -> None:
    call = Call()

    async def drive() -> None:
        await call.hand_over()
        call.session._add_heard_line("operator", "Speaking.", said_at=0.0)
        await call.session.close()

    await call.run(drive)
    request, line = call.session._transcript
    assert line.timestamp == call.session._listening_since >= request.timestamp


def test_a_line_is_dated_by_its_first_partial(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("timbal.voice.listening.perf_counter", lambda: now[0])
    line = LineStart()

    def hear(at: float, text: str) -> None:
        now[0] = at
        assert line.read(partial(text)) is None

    hear(100.0, "Hello")
    hear(101.0, "Hello, car")
    hear(107.0, "Hello, car park. Right.")  # a long pause inside one line
    now[0] = 111.0  # A late final with the same first word still belongs to this line.
    assert line.read(committed("Hello, car park. Right.")) == ("Hello, car park. Right.", 100.0)

    assert line.read(committed("Yes.")) == ("Yes.", 111.0)  # Only the present moment is known.

    hear(112.0, "Uh")  # a noise that never became a line
    hear(140.0, "Is anyone")
    hear(140.5, "")
    hear(141.0, "¿Is anyone there?")
    assert line.read(committed("Is anyone there?")) == ("Is anyone there?", 140.0)


class _TimedWs:
    """A provider's socket: each frame after its delay, in seconds. Sending does nothing."""

    close_code = 1000

    def __init__(self, frames: list[tuple[float, dict[str, Any]]]) -> None:
        self._frames, self._closed = list(frames), asyncio.Event()
        self.sent_at: list[float] = []

    async def send(self, _data: Any) -> None: ...

    async def close(self, *_a: Any, **_kw: Any) -> None:
        self._closed.set()

    def __aiter__(self) -> _TimedWs:
        return self

    async def __anext__(self) -> str:
        if not self._frames:
            await self._closed.wait()
            raise StopAsyncIteration
        delay, frame = self._frames.pop(0)
        await asyncio.sleep(delay)
        self.sent_at.append(time.perf_counter())
        return json.dumps(frame)


def _nova(text: str, *, final: bool = False, end: bool = False) -> dict[str, Any]:
    channel = {"alternatives": [{"transcript": text}]}
    return {"type": "Results", "is_final": final, "speech_final": end, "channel": channel}


@pytest.mark.parametrize(
    ("module", "transcriber", "frames"),
    [
        (
            "elevenlabs",
            "ElevenLabsRealtimeSTT",
            [
                (0.0, {"message_type": "session_started", "session_id": "s"}),
                (0.0, {"message_type": "partial_transcript", "text": "Uh"}),
                (0.0, {"message_type": "committed_transcript", "text": ""}),
                (0.1, {"message_type": "partial_transcript", "text": "Hello,"}),
                (0.2, {"message_type": "partial_transcript", "text": "Hello, car park."}),
                (0.4, {"message_type": "committed_transcript", "text": "Hello, car park."}),
                (0.1, {"message_type": "partial_transcript", "text": "Which"}),
                (0.5, {"message_type": "committed_transcript", "text": "Which floor?"}),
            ],
        ),
        (
            "deepgram",
            "DeepgramNovaSTT",
            [
                (0.0, _nova("Uh")),
                (0.0, _nova("", final=True, end=True)),
                (0.1, _nova("Hello,")),
                (0.2, _nova("Hello, car", final=True)),
                (0.4, _nova("park.", final=True, end=True)),
                (0.1, _nova("Which")),
                (0.5, _nova("Which floor?", final=True, end=True)),
            ],
        ),
    ],
)
async def test_each_provider_dates_a_line_by_its_first_word(
    module: str, transcriber: str, frames: list[tuple[float, dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = importlib.import_module(f"timbal.voice.{module}")
    socket = _TimedWs(frames)

    async def connect(_uri: str, **_kw: Any) -> _TimedWs:
        return socket

    monkeypatch.setattr(provider, "ws_connect", connect)
    lines: list[tuple[str, float]] = []
    audio: asyncio.Queue[bytes | None] = asyncio.Queue()
    person = PersonListener(
        Call._drain(audio),
        config=AudioInputConfig(),
        stt=getattr(provider, transcriber)(api_key="test-key"),
        on_audio=lambda _chunk: None,
        on_text=lambda text, said_at: lines.append((text, said_at)),
    )
    person.start()
    await _until(lambda: len(lines) == 2)
    await person.aclose()
    assert [text for text, _ in lines] == ["Hello, car park.", "Which floor?"]
    # Use actual frame delivery times. An asyncio timer can wake before its requested deadline.
    hello, revision, _, which, final = socket.sent_at[-5:]
    assert hello <= lines[0][1] < revision
    assert which <= lines[1][1] < final


@pytest.mark.parametrize("provider", ["nova", "flux", "elevenlabs", "munsit", "openai"])
async def test_an_empty_final_dropped_by_the_provider_ends_the_pending_caption(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from timbal.voice import DeepgramFluxSTT, DeepgramNovaSTT, ElevenLabsRealtimeSTT, MunsitStreamSTT, OpenAIRealtimeSTT

    # Queue the frames before reading. A provider-wide "last empty" time cannot tell which events it separates.
    stt: Any
    if provider == "nova":
        stt = DeepgramNovaSTT()
        for frame in [_nova("Uh"), _nova("", final=True, end=True), _nova("Yes.", final=True, end=True)]:
            await stt._handle_message(frame)
    elif provider == "flux":
        stt = DeepgramFluxSTT()
        for kind, text in [("Update", "Uh"), ("EndOfTurn", ""), ("EndOfTurn", "Yes.")]:
            await stt._handle_message({"type": "TurnInfo", "event": kind, "transcript": text})
    elif provider == "elevenlabs":
        stt = ElevenLabsRealtimeSTT()
        stt._ws = _TimedWs(
            [
                (0, {"message_type": "partial_transcript", "text": "Uh"}),
                (0, {"message_type": "committed_transcript", "text": ""}),
                (0, {"message_type": "committed_transcript", "text": "Yes."}),
            ]
        )
        await stt._ws.close()
        await stt._receive_loop()
    elif provider == "munsit":
        stt = MunsitStreamSTT()
        for text, final in [("Uh", False), ("", True), ("Yes.", True)]:
            await stt._handle_message({"type": "Results", "transcript": text, "is_final": final, "speech_final": final})
    else:
        stt = OpenAIRealtimeSTT(api_key="test-key")
        prefix = "conversation.item.input_audio_transcription."

        async def connect(_uri: str, **_kw: Any) -> _TimedWs:
            return _TimedWs(
                [
                    (0, {"type": "session.updated"}),
                    (0, {"type": "input_audio_buffer.committed", "item_id": "a"}),
                    (0, {"type": prefix + "delta", "item_id": "a", "delta": "Uh"}),
                    (0, {"type": prefix + "completed", "item_id": "a", "transcript": ""}),
                    (0, {"type": "input_audio_buffer.committed", "item_id": "b"}),
                    (0, {"type": prefix + "completed", "item_id": "b", "transcript": "Yes."}),
                ]
            )

        monkeypatch.setattr("timbal.voice.openai.ws_connect", connect)
        await stt.connect(AudioInputConfig())
        try:
            await _until(lambda: stt._queue.qsize() >= 2)
        finally:
            await stt.close()
    stt._queue.put_nowait(None)
    events = [event async for event in stt.events()]
    assert events == [partial("Uh"), committed("Yes.")]
    assert events[1].model_dump() == committed("Yes.").model_dump()

    call = Call()

    async def drive() -> None:
        await call.stt.inject(committed(REQUEST))
        await _until(lambda: call.session._current_turn_task is not None)
        await call.stt.inject(events[0])
        await _until(lambda: call.session._caller.pending_partial)
        call.session.listen(call._drain(call.person_audio))
        await call.person_stt.inject(committed("Are you there?"))
        await _until(lambda: len(call.said) == 2)
        await call.stt.inject(events[1])
        await _until(lambda: len(call.said) == 3)
        await call.session.close()

    await call.run(drive)
    assert call.said == [("user", REQUEST), ("operator", "Are you there?"), ("user", "Yes.")]


async def test_talking_does_not_cut_a_turn_that_is_still_running() -> None:
    call = Call()

    async def drive() -> None:
        await call.stt.inject(committed(REQUEST))
        await _until(lambda: call.session._current_turn_task is not None)
        call.session.listen(call._drain(call.person_audio))
        for text in ("hello", "is anyone there"):
            await call.stt.inject(TranscriptEvent(type="partial", text=text))
            await call.stt.inject(committed(text))
        await _until(lambda: len(call.said) == 3)
        call.answered.set()
        await _until(lambda: "save_note handed over" in call.ran)
        await call.session.close()

    await call.run(drive)


@pytest.mark.parametrize("more_partials", [False, True])
async def test_a_sentence_begun_before_the_handover_is_kept_once(
    more_partials: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = Call()
    # The watchdog that settles words a transcriber forgot, without its usual wait.
    call.session._stale_partial_commit_secs = call.session._stale_partial_poll_secs = 0.05

    async def drive() -> None:
        await call.stt.inject(committed(REQUEST))
        await _until(lambda: call.session._current_turn_task is not None)
        await call.stt.inject(partial("so as I was saying"))
        await _until(lambda: call.session._caller.pending_partial)
        # On a coarse wall clock, the operator can reply in the same tick as the handover.
        with monkeypatch.context() as clock:
            tick = time.time()
            clock.setattr(time, "time", lambda: tick)
            call.session.listen(call._drain(call.person_audio))
            await call.person_stt.inject(committed("Go on."))
            await _until(lambda: len(call.said) == 2)
        if more_partials:
            await call.stt.inject(partial("so as I was saying it is"))
        await asyncio.sleep(0.8)
        await call.stt.inject(committed("so as I was saying it is broken"))
        await _until(lambda: any("broken" in text for _, text in call.said))
        await call.session.close()

    await call.run(drive)
    assert call.said == [("user", REQUEST), ("user", "so as I was saying it is broken"), ("operator", "Go on.")]
    assert call.session._transcript[1].timestamp == call.session._listening_since


@pytest.mark.parametrize("empty_commit", [False, True])
async def test_a_discarded_partial_does_not_date_a_later_final_without_partials(
    empty_commit: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = Call()

    async def drive() -> None:
        await call.hand_over()
        now = call.session._listening_tick
        monkeypatch.setattr("timbal.voice.listening.perf_counter", lambda: now)
        await call.person_stt.inject(partial("Uh"))
        if empty_commit:
            await call.person_stt.inject(committed(""))
        await _until(call.person_stt._queue.empty)
        now += 1 if empty_commit else 10
        await call.stt.inject(committed("Are you there?"))
        await _until(lambda: len(call.said) == 2)
        now += 1
        await call.person_stt.inject(committed("Yes."))
        await _until(lambda: len(call.said) == 3)
        await call.session.close()

    await call.run(drive)
    assert call.said == [("user", REQUEST), ("user", "Are you there?"), ("operator", "Yes.")]
    assert call.session._transcript[-1].timestamp == call.session._listening_since + (2 if empty_commit else 11)


async def test_the_project_can_still_ask_for_work_while_they_talk() -> None:
    call = Call()

    async def drive() -> None:
        await call.stt.inject(committed(REQUEST))
        await _until(lambda: call.session._current_turn_task is not None)
        # The caller is in the middle of a sentence as the person takes the call: no line gets quieter than that.
        await call.stt.inject(TranscriptEvent(type="partial", text="so as I was"))
        await _until(lambda: call.session._caller.pending_partial)
        call.session.listen(call._drain(call.person_audio))
        call.answered.set()
        await _until(lambda: "save_note handed over" in call.ran and call.session._current_turn_task.done())
        await call.session.notify("Open a ticket")
        await _until(lambda: "save_note ticket" in call.ran, timeout=2.0)
        await call.session.close()

    await call.run(drive)
    assert call.tts.asked == []


@pytest.mark.parametrize(("ended_by", "says"), [("caller", "The caller hung up."), ("operator", "The person you")])
async def test_the_agent_is_told_how_it_ended_and_gets_a_last_turn(ended_by: str, says: str) -> None:
    call = Call()

    async def drive() -> None:
        await call.hand_over()
        await call.person_stt.inject(committed("Operator speaking."))
        await call.stt.inject(committed("My car is stuck."))
        await _until(lambda: len(call.said) == 3)
        await call.session.finish_listening(ended_by=ended_by)
        assert call.session.closed

    events = await call.run(drive)
    assert call.ran[-1] == "file_call"
    [note] = call.notes
    assert says in note
    assert "operator: Operator speaking." in note and "caller: My car is stuck." in note
    assert REQUEST not in note, "the agent was there for that part"
    assert "Nobody hears or reads what you write" in note and "Tell the user" not in note
    assert call.tts.asked == []
    assert isinstance(events[-1], SessionEnded)
    meta = call.session.recording_meta
    assert meta["ended_by"] == ended_by and meta["operator_talk_ms"] >= 0 and meta["operator_from_ms"] >= 0


async def test_long_call_delivers_the_last_turn_and_preserves_the_full_transcript() -> None:
    call = Call(person_stt=None)
    lines = [f"line {i} " + "x" * 100 for i in range(50)]

    async def drive() -> None:
        await call.hand_over()
        for line in lines:
            await call.stt.inject(committed(line))
        await _until(lambda: len(call.said) == len(lines) + 1)
        await call.session.finish_listening(ended_by="caller")

    await call.run(drive)
    assert call.ran.count("file_call") == 1
    [note] = call.notes
    assert "The caller hung up." in note and "earlier part left out" in note
    assert lines[-1] in note and lines[0] not in note
    assert call.said[1:] == [("user", line) for line in lines]


async def test_final_without_partial_after_caller_commit_is_kept_without_operator_stt() -> None:
    call = Call(person_stt=None)
    words = "Keep my appointment."

    async def drive() -> None:
        await call.hand_over()
        call.mic.put_nowait(CHUNK)
        ending = asyncio.create_task(call.session.finish_listening(ended_by="operator"))
        # The provider answers after the audio pump has returned, with no preceding partial.
        await _until(call.session._mic_feed_task.done)
        await call.stt.inject(committed(words))
        await call.stt.finish()
        await asyncio.wait_for(ending, timeout=4)

    await call.run(drive)
    assert ("user", words) in call.said
    assert len(call.notes) == 1 and f"caller: {words}" in call.notes[0]


async def test_a_last_turn_that_hangs_does_not_keep_the_session() -> None:
    call = Call(last_turn=lambda: asyncio.sleep(60))

    async def drive() -> None:
        await call.hand_over()
        loop = asyncio.get_running_loop()
        began = loop.time()
        await call.session.finish_listening(ended_by="caller", timeout_secs=0.5)
        assert loop.time() - began < 5

    await call.run(drive)
    assert call.session.closed


async def test_the_call_ending_twice_asks_for_one_last_turn() -> None:
    call = Call()

    async def drive() -> None:
        await call.hand_over()
        await asyncio.gather(
            call.session.finish_listening(ended_by="operator"), call.session.finish_listening(ended_by="caller")
        )

    await call.run(drive)
    assert call.ran.count("file_call") == 1
    assert call.session.recording_meta["ended_by"] == "operator", "who left first"


async def test_a_transcriber_that_fails_leaves_the_call_and_the_recording(tmp_path: Path) -> None:
    class Broken(DelayedMockSTT):
        async def connect(self, config: AudioInputConfig) -> None:  # noqa: ARG002
            raise RuntimeError("no more connections")

    recorder = CallRecorder(tmp_path / "call.mp3", layout="split")
    call = Call(recorder=recorder)
    call.person_stt = Broken()

    async def drive() -> None:
        await call.hand_over()
        for _ in range(10):
            call.person_audio.put_nowait(CHUNK)
        await _until(lambda: recorder.agent_pending_bytes == 10 * len(CHUNK))
        await call.stt.inject(committed("My car is stuck."))
        await _until(lambda: ("user", "My car is stuck.") in call.said)
        await call.session.finish_listening(ended_by="caller")

    await call.run(drive)
    assert call.ran[-1] == "file_call"


async def test_the_caller_losing_their_transcriber_does_not_end_the_listening() -> None:
    call = Call()

    async def drive() -> None:
        await call.hand_over()
        await call.stt.finish()
        await asyncio.sleep(0.2)
        assert not call.session.closed
        await call.person_stt.inject(committed("Still here."))
        await _until(lambda: ("operator", "Still here.") in call.said)
        await call.session.finish_listening(ended_by="operator")

    await call.run(drive)


class RecordingSTT(DelayedMockSTT):
    """What it was sent, in order. ``overlaps``: a push that began before the last one ended."""

    def __init__(self, *, stalls: bool = False, stalls_closing: bool = False, first_push_secs: float = 0.002) -> None:
        super().__init__()
        self.pushed: list[bytes] = []
        self.overlaps = 0
        self.stalls, self.stalls_closing, self.first_push_secs = stalls, stalls_closing, first_push_secs
        self._pushing = False

    async def push_audio(self, chunk: bytes) -> None:
        self.overlaps += self._pushing
        self._pushing = True
        try:
            if self.stalls:
                await asyncio.sleep(60)
            await asyncio.sleep(0.002 if self.pushed else self.first_push_secs)
            self.pushed.append(chunk)
        finally:
            self._pushing = False

    async def close(self) -> None:
        if self.stalls_closing:
            await asyncio.sleep(60)
        await super().close()


def _speech_after_silence(pushed: list[bytes]) -> list[bytes]:
    first = next((i for i, chunk in enumerate(pushed) if not any(chunk)), len(pushed))
    return [chunk for chunk in pushed[first:] if any(chunk)]


@pytest.mark.parametrize("still_there", ["caller", "operator"])
async def test_whoever_is_still_on_the_line_is_not_mixed_into_the_ending(still_there: str) -> None:
    # The other one hung up. This one's audio goes on until the platform closes the room.
    call = Call()
    call.stt, call.person_stt = RecordingSTT(), RecordingSTT()
    call.session.stt = call.stt
    recorded: list[bytes] = []
    call.session._record_person = recorded.append  # type: ignore[method-assign]
    line = call.mic if still_there == "caller" else call.person_audio
    talking = True

    async def talk() -> None:
        while talking:
            line.put_nowait(CHUNK)
            await asyncio.sleep(0.005)

    async def drive() -> None:
        nonlocal talking
        await call.hand_over()
        speaker = asyncio.create_task(talk())
        await asyncio.sleep(0.1)
        await call.session.finish_listening(ended_by="operator" if still_there == "caller" else "caller")
        talking = False
        await speaker

    await call.run(drive)
    stt = call.stt if still_there == "caller" else call.person_stt
    assert sum(chunk == CHUNK for chunk in stt.pushed) > 10
    assert _speech_after_silence(stt.pushed) == []
    assert stt.overlaps == 0
    if still_there == "operator":
        assert recorded == [chunk for chunk in stt.pushed if any(chunk)], "recorded and transcribed alike"


@pytest.mark.parametrize("who", ["caller", "operator"])
async def test_a_slow_transcriber_still_gets_everything_said_before_the_end(who: str, tmp_path: Path) -> None:
    # One push outlasts the time given to audio on its way: what arrived meanwhile must not be left unread.
    recorder = CallRecorder(tmp_path / "call.mp3", layout="split")
    call = Call(recorder=recorder)
    slow = RecordingSTT(first_push_secs=0.6)
    if who == "caller":
        call.stt = call.session.stt = slow
    else:
        call.person_stt = slow
    line = call.mic if who == "caller" else call.person_audio
    words = [bytes([n + 1, 0]) * 320 for n in range(20)]

    async def drive() -> None:
        await call.hand_over()
        line.put_nowait(words[0])
        await _until(lambda: slow._pushing)
        for word in words[1:]:
            line.put_nowait(word)
        await call.session.finish_listening(ended_by=who)

    await call.run(drive)
    assert [chunk for chunk in slow.pushed if any(chunk)] == words
    assert slow.overlaps == 0
    assert recorder.duration_secs == pytest.approx(20 * 0.02, abs=0.01)


@pytest.mark.parametrize("record", [False, True])
async def test_ordinary_calls_send_each_frame_directly_before_reading_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: bool
) -> None:
    recorder = CallRecorder(tmp_path / "ordinary.mp3") if record else None
    call = Call(recorder=recorder)
    blocked, release = asyncio.Event(), asyncio.Event()
    pushed: list[bytes] = []
    seen = []

    async def push(chunk: bytes) -> None:
        if not pushed:
            blocked.set()
            await asyncio.wait_for(release.wait(), timeout=3)
        pushed.append(chunk)

    monkeypatch.setattr(call.stt, "push_audio", push)
    words = [CHUNK, b"\x02\x00" * 320]

    async def drive() -> None:
        for word in words:
            call.mic.put_nowait(word)
        await asyncio.wait_for(blocked.wait(), timeout=2)
        seen.append((call.mic.qsize(), call.session._mic_feed, call.session._mic_feed_task))
        release.set()
        await _until(lambda: len(pushed) == 2)
        await call.session.close()

    await call.run(drive)
    assert seen == [(1, None, None)]
    assert pushed == words
    if recorder is not None:
        assert recorder.duration_secs == pytest.approx(0.04)


@pytest.mark.parametrize("ring_during_push", [False, True])
async def test_unsuccessful_bridge_drains_then_resumes_direct_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ring_during_push: bool
) -> None:
    recorder = CallRecorder(tmp_path / "call.mp3")
    call = Call(recorder=recorder)
    session = call.session
    blocked, release = asyncio.Event(), asyncio.Event()
    pushed: list[bytes] = []
    senders = []

    async def push(chunk: bytes) -> None:
        senders.append(asyncio.current_task())
        if chunk == CHUNK:
            blocked.set()
            await asyncio.wait_for(release.wait(), timeout=3)
        pushed.append(chunk)

    monkeypatch.setattr(call.stt, "push_audio", push)
    words = [CHUNK, b"\x02\x00" * 320, b"\x03\x00" * 320]

    async def drive() -> None:
        if not ring_during_push:
            session._note_tool_start("desk.bridge_call", "dial")
        call.mic.put_nowait(words[0])
        await asyncio.wait_for(blocked.wait(), timeout=2)
        if ring_during_push:
            session._note_tool_start("desk.bridge_call", "dial")
        call.mic.put_nowait(words[1])
        await _until(lambda: recorder.duration_secs >= 0.04)
        session._note_tool_output("desk.bridge_call", paused=False)
        release.set()
        await _until(lambda: len(pushed) == 2)
        call.mic.put_nowait(words[2])
        await _until(lambda: len(pushed) == 3)
        await session.close()

    await call.run(drive)
    assert pushed == words
    assert senders[0] is senders[1] and senders[2] is not senders[1]
    assert session._mic_feed is None and session._mic_feed_task is None
    assert recorder.duration_secs == pytest.approx(0.06)


async def test_a_push_failing_during_handover_does_not_strand_queued_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = CallRecorder(tmp_path / "call.mp3")
    call = Call(recorder=recorder, person_stt=None)
    blocked, release = asyncio.Event(), asyncio.Event()
    pushed: list[bytes] = []
    after = b"\x02\x00" * 320

    async def push(chunk: bytes) -> None:
        pushed.append(chunk)
        if chunk == CHUNK:
            blocked.set()
            await asyncio.wait_for(release.wait(), timeout=3)
            raise RuntimeError("single failed push")

    monkeypatch.setattr(call.stt, "push_audio", push)

    async def drive() -> None:
        call.mic.put_nowait(CHUNK)
        await asyncio.wait_for(blocked.wait(), timeout=2)
        await call.hand_over()
        call.mic.put_nowait(after)
        await _until(call.mic.empty)
        release.set()
        await _until(lambda: after in pushed or any(isinstance(e, SessionError) for e in call.events))
        await call.session.close()

    events = await call.run(drive)
    assert pushed == [CHUNK, after]
    assert not any(isinstance(e, SessionError) for e in events)
    assert recorder.duration_secs == pytest.approx(0.04)


@pytest.mark.parametrize("handover", ["bridge", "direct", "same_tick"])
async def test_a_blocked_caller_push_does_not_move_speech_across_handover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handover: str
) -> None:
    recorder = CallRecorder(tmp_path / "call.mp3", layout="split")
    call = Call(recorder=recorder, person_stt=None)
    now = 100.0
    monkeypatch.setattr("timbal.voice.recording.time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    written: list[tuple[bytes, bytes]] = []
    write = recorder._write

    def capture(left: bytes, right: bytes) -> None:
        written.append((left, right))
        write(left, right)

    monkeypatch.setattr(recorder, "_write", capture)
    blocked, release = asyncio.Event(), asyncio.Event()
    pushed: list[bytes] = []

    async def push(chunk: bytes) -> None:
        if chunk == CHUNK:
            blocked.set()
            await asyncio.wait_for(release.wait(), timeout=3)
        pushed.append(chunk)

    monkeypatch.setattr(call.stt, "push_audio", push)
    before = b"\x02\x00" * 320
    after = b"\x03\x00" * 320
    person = b"\x04\x00" * 320

    async def drive() -> None:
        nonlocal now
        call.mic.put_nowait(CHUNK)
        await asyncio.wait_for(blocked.wait(), timeout=2)
        for _ in range(10):
            now += 0.02
            call.mic.put_nowait(before)
        if handover == "bridge":
            await call.hand_over()
        else:
            if handover == "same_tick":
                call.session._note_tool_start("desk.bridge_call", "dial")
            call.session.listen(call._drain(call.person_audio))
        call.person_audio.put_nowait(person)
        call.mic.put_nowait(after)
        await _until(call.person_audio.empty)
        release.set()
        await _until(lambda: after in pushed)
        await call.session.close()

    await call.run(drive)
    left, right = (b"".join(side) for side in zip(*written, strict=True))
    assert left == CHUNK + before * 10 + after
    assert right == bytes(len(CHUNK) + 10 * len(before)) + person
    assert pushed == [CHUNK, *([before] * 10), after]


@pytest.mark.parametrize("handover", [False, True])
async def test_recorded_caller_with_a_full_transcription_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, handover: bool
) -> None:
    # One chunk in flight, one queued, one waiting for space.
    monkeypatch.setattr("timbal.voice.listening._BACKLOG_SECS", 0.02)
    recorder = CallRecorder(tmp_path / "call.mp3")
    call = Call(recorder=recorder, person_stt=None)
    release = asyncio.Event()
    pushed: list[bytes] = []

    async def push(chunk: bytes) -> None:
        await asyncio.wait_for(release.wait(), timeout=3)
        pushed.append(chunk)

    monkeypatch.setattr(call.stt, "push_audio", push)
    words = [bytes([n, 0]) * 320 for n in range(1, 5)]

    async def drive() -> None:
        # Only a ringing bridge needs to keep capturing independently of STT.
        await call.stt.inject(committed(REQUEST))
        await _until(lambda: call.session._mic_feed is not None)
        for word in words[:3]:
            call.mic.put_nowait(word)
        await _until(lambda: recorder.duration_secs >= 0.06)
        if handover:
            call.session.listen(call._drain(call.person_audio))
            call.answered.set()
        call.mic.put_nowait(words[3])
        if handover:
            # Keep recording the caller even while STT is still stuck.
            await _until(lambda: recorder.agent_pending_bytes == len(CHUNK))
        release.set()
        await _until(lambda: len(pushed) == (2 if handover else 4))
        await call.session.close()

    await call.run(drive)
    assert pushed == (words[:2] if handover else words)
    assert recorder.duration_secs == pytest.approx(0.08)


async def test_audio_on_its_way_at_the_hang_up_is_still_taken() -> None:
    call = Call()
    call.person_stt = RecordingSTT()
    last = b"\x07\x00" * 320

    async def drive() -> None:
        await call.hand_over()
        ending = asyncio.create_task(call.session.finish_listening(ended_by="operator"))
        await asyncio.sleep(0.05)
        call.person_audio.put_nowait(last)
        await ending

    await call.run(drive)
    assert call.person_stt.pushed[0] == last and _speech_after_silence(call.person_stt.pushed) == []


@pytest.mark.parametrize("stuck", ["caller", "person", "person closing"])
async def test_a_transcriber_that_stalls_at_the_end_does_not_lose_the_recording(
    stuck: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("timbal.voice.session.SETTLE_SECS", 0.8)
    monkeypatch.setattr("timbal.voice.listening._LAST_WORDS_SECS", 0.3)
    monkeypatch.setattr("timbal.voice.listening._CLOSE_SECS", 0.3)
    recorder = CallRecorder(tmp_path / "call.mp3", layout="split")
    call = Call(recorder=recorder)
    if stuck == "caller":
        call.stt = call.session.stt = RecordingSTT(stalls=True)
    else:
        call.person_stt = RecordingSTT(stalls=stuck == "person", stalls_closing=stuck == "person closing")

    async def drive() -> None:
        await call.hand_over()
        for _ in range(10):
            call.mic.put_nowait(CHUNK)
            call.person_audio.put_nowait(CHUNK)
        await asyncio.sleep(0.1)
        loop = asyncio.get_running_loop()
        began = loop.time()
        await call.session.finish_listening(ended_by="caller")
        assert loop.time() - began < 6

    await call.run(drive)
    assert call.ran[-1] == "file_call", "the agent still has its last turn"
    assert (tmp_path / "call.json").exists() and (tmp_path / "call.mp3").stat().st_size > 0


async def test_a_session_closed_while_it_listens_does_not_wait_on_a_stuck_transcriber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The platform took the agent out: no last turn, and no overall limit on the ending either.
    monkeypatch.setattr("timbal.voice.listening._CLOSE_SECS", 0.3)
    call = Call(recorder=CallRecorder(tmp_path / "call.mp3", layout="split"))
    call.person_stt = RecordingSTT(stalls_closing=True)

    async def drive() -> None:
        await call.hand_over()
        await call.session.close()

    await call.run(drive)
    assert (tmp_path / "call.json").exists()


async def test_the_agent_cannot_hang_up_on_two_people_talking() -> None:
    call = Call()

    async def drive() -> None:
        await call.hand_over()
        await _until(lambda: call.session._current_turn_task.done())
        call.session.end_call(grace_secs=0)
        assert call.session._end_call_task is None
        await asyncio.sleep(0.3)
        assert not call.session.closed
        await call.session.close()

    await call.run(drive)


async def test_handover_disarms_a_pending_hangup() -> None:
    call = Call(person_stt=None)
    session = call.session

    async def drive() -> None:
        await call.stt.inject(committed(REQUEST))
        await _until(lambda: session._current_turn_task is not None)
        session.end_call(grace_secs=0.2)
        hangup = session._end_call_task
        session.listen(call._drain(call.person_audio))
        call.answered.set()
        await _until(hangup.done)
        await session.finish_listening(ended_by="operator")

    await call.run(drive)
    assert call.ran == ["bridge_call", "save_note handed over", "file_call"]


async def test_handover_during_hangup_grace_prevents_commit() -> None:
    call = Call()
    session = call.session
    session.hangup_grace_secs = 10
    session._hangup_farewell_text = "Goodbye."
    results = []

    async def drive() -> None:
        hangup = asyncio.create_task(session.commit_hangup())
        await _until(lambda: session._hangup_commits == 1)
        session.listen(call._drain(call.person_audio))
        results.append(await asyncio.wait_for(hangup, timeout=2))
        await session.close()

    await call.run(drive)
    assert results == [False]
    assert not session._hangup_committed


async def test_listening_cannot_report_a_successful_hangup() -> None:
    call = Call()
    session = call.session
    results = []

    async def drive() -> None:
        await call.hand_over()
        event = await session.notify("Open a ticket")
        await asyncio.wait_for(event.settled(), timeout=3)
        await _until(lambda: session._current_turn_task.done())
        results.append(await asyncio.wait_for(session.commit_hangup(), timeout=3))
        await session.close()

    await call.run(drive)
    assert results == [False]
    assert call.tts.asked == []


async def test_the_recording_has_the_caller_left_and_the_person_right(tmp_path: Path) -> None:
    import av

    recorder = CallRecorder(tmp_path / "call.mp3", layout="split", bitrate_kbps=64)
    call = Call(recorder=recorder)
    rate = recorder.sample_rate

    def tone(hz: int, ms: int, start: int) -> bytes:
        t = (np.arange(rate * ms // 1000) + start) / rate
        return (8000 * np.sin(2 * np.pi * hz * t)).astype(np.int16).tobytes()

    async def drive() -> None:
        await call.hand_over()
        # Two seconds, both talking at once.
        for i in range(100):
            start = i * rate // 50
            call.person_audio.put_nowait(tone(900, 20, start))
            await asyncio.sleep(0)
            call.mic.put_nowait(tone(400, 20, start))
            await asyncio.sleep(0.001)
        await _until(lambda: recorder.duration_secs >= 1.99)
        await call.session.finish_listening(ended_by="caller")

    await call.run(drive)
    with av.open(str(tmp_path / "call.mp3")) as container:
        left, right = np.concatenate([frame.to_ndarray() for frame in container.decode(audio=0)], axis=1)

    def level(side: np.ndarray, hz: int) -> float:
        part = side[rate // 2 : rate * 3 // 2].astype(float)
        return float(abs((part * np.exp(-2j * np.pi * hz * np.arange(len(part)) / rate)).mean()) * 2)

    assert level(left, 400) > 10 * level(left, 900)
    assert level(right, 900) > 10 * level(right, 400)
    manifest = json.loads((tmp_path / "call.json").read_text())
    assert manifest["meta"]["operator_from_ms"] >= 0


STEP = 640  # 20 ms at 16 kHz
CALLER, PERSON = 0, 1


def _said(step: int) -> bytes:
    return (step + 1).to_bytes(2, "little") * (STEP // 2)


class Timeline:
    """Two people's streams, 20 ms a step. ``written[side][n]`` was said in that step (-1: silence).

    ``streams``: the steps each of a side's streams lasts. ``held_up``: steps during which this process does nothing,
    and what comes meanwhile waits outside. That is all that happens to a stream on its way here: measured on LiveKit
    with a sender that stopped, a server that froze and a receiver that did.
    """

    def __init__(self, caller: list[range], person: list[range], *, held_up: list[range] = []) -> None:  # noqa: B006
        audio = (bytearray(), bytearray())
        now = 0.0

        def write(*sides: bytes) -> None:
            assert len(sides[0]) == len(sides[1])
            for written, more in zip(audio, sides, strict=True):
                written.extend(more)

        sides = LiveSides(16_000, write, clock=lambda: now)
        self.most_waiting = 0
        outside: list[tuple[int, int]] = []
        for step in range(max(stream.stop for stream in [*caller, *person])):
            for side, streams in ((PERSON, person), (CALLER, caller)):
                now = step * 0.02
                if any(stream.start == step for stream in streams):
                    sides.begin(side)
                if any(step in stream for stream in streams):
                    outside.append((side, step))
            if any(step in stall for stall in held_up):
                continue
            for side, said in outside:
                sides.add(side, _said(said))
            outside.clear()
            self.most_waiting = max(self.most_waiting, sides.waiting_bytes)
        for side, said in outside:
            sides.add(side, _said(said))
        sides.finish()
        assert sides.waiting_bytes == 0
        self.written = [
            [int.from_bytes(side[at : at + 2], "little") - 1 for at in range(0, len(side), STEP)] for side in audio
        ]


@pytest.mark.parametrize("seed", range(40))
def test_everything_is_written_when_it_was_said(seed: int) -> None:
    # Lines that drop and come back, on either side, and a process that is held up at any time.
    rng = random.Random(seed)

    def some(most: int, apart: int) -> list[range]:
        spans, at = [], rng.randint(0, 100)
        while at < 2000:
            spans.append(range(at, min(2000, at + rng.randint(1, most))))
            at = spans[-1].stop + rng.randint(1, apart)
        return spans

    # A stream cannot be started while the process is held up.
    held_up = some(400, 300)
    starts = {step for stall in held_up for step in stall}
    caller, person = ([s for s in some(900, 400) if s.start not in starts] for _ in range(2))
    caller, person = caller or [range(2000)], person or [range(2000)]
    call = Timeline(caller, person, held_up=held_up)
    end = max(stream.stop for stream in [*caller, *person])
    for side, streams in ((CALLER, caller), (PERSON, person)):
        said = {step for stream in streams for step in stream}
        assert call.written[side] == [step if step in said else -1 for step in range(end)]


@pytest.mark.parametrize("gone", [CALLER, PERSON], ids=["caller", "person"])
def test_a_side_with_no_stream_does_not_hold_back_the_other(gone: int) -> None:
    streams = [[range(3000)], [range(3000)]]
    streams[gone] = [range(50), range(2900, 3000)]
    call = Timeline(*streams)
    assert call.written[1 - gone] == list(range(3000))
    assert call.written[gone] == [step if step < 50 or step >= 2900 else -1 for step in range(3000)]
    assert call.most_waiting <= 10.1 * 32_000


def test_a_rejoined_caller_does_not_inherit_the_stalled_streams_delay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 100.0
    monkeypatch.setattr("timbal.voice.recording.time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    recorder = CallRecorder(tmp_path / "call.mp3", layout="split")
    recorder.add_mic(CHUNK)
    now += 1
    recorder.start_person(mic_blocked=True)
    recorder.add_agent(_said(2))
    recorder.add_mic(b"")
    recorder.add_mic(_said(3))
    recorder.close()
    assert recorder.duration_secs == pytest.approx(0.04), "the new stream and the operator overlap"


def test_the_recorder_writes_what_the_agent_had_left_to_say_for_nobody(tmp_path: Path) -> None:
    recorder = CallRecorder(tmp_path / "call.mp3", layout="mixed")
    recorder.add_agent(CHUNK * 100)
    recorder.start_person()
    assert recorder.agent_pending_bytes == 0, "it was not heard"
    recorder.add_mic(CHUNK * 10)
    recorder.add_agent(CHUNK * 60)
    recorder.close()
    assert recorder.duration_secs == pytest.approx(60 * 0.02)


def test_cutting_the_agent_off_does_not_cut_the_person(tmp_path: Path) -> None:
    # Closing the session drops what the agent had not been heard to say. By now that side is somebody else.
    recorder = CallRecorder(tmp_path / "call.mp3", layout="split")
    recorder.start_person()
    recorder.add_agent(CHUNK * 5)
    assert recorder.drop_agent_tail(10 * len(CHUNK)) == 0
    assert recorder.agent_pending_bytes == 5 * len(CHUNK)
    recorder.close()


def test_a_long_conversation_keeps_its_end() -> None:
    said = [("caller", f"line {i} " + "x" * 90) for i in range(1000)]
    note = ended_note(ended_by=None, talked_secs=61.4, said=said)
    assert len(note) <= MAX_SESSION_EVENT_CHARS
    assert "line 999 " in note and "line 1 " not in note and "earlier part left out" in note
    assert "61 seconds" in note and "not known who hung up" in note


def test_exact_fit_keeps_even_a_short_first_line() -> None:
    said = [("caller", "ok"), ("operator", "done")]
    room = MAX_SESSION_EVENT_CHARS - len(ended_note(ended_by="caller", talked_secs=2, said=said))
    said[-1] = ("operator", "x" * room + "done")
    note = ended_note(ended_by="caller", talked_secs=2, said=said)
    assert len(note) == MAX_SESSION_EVENT_CHARS
    assert "caller: ok" in note and "earlier part left out" not in note


def test_oversized_last_line_keeps_its_speaker_and_tail() -> None:
    text = "x" * (MAX_SESSION_EVENT_CHARS * 2) + " appointment confirmed"
    note = ended_note(ended_by="operator", talked_secs=123, said=[("operator", text)])
    assert len(note) <= MAX_SESSION_EVENT_CHARS
    assert "earlier part left out" in note and "operator: " in note and "appointment confirmed" in note
    assert "</conversation>" in note
