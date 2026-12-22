"""``VoiceSession.listen``: a person has the call, and the agent stays in it, silent.

The agent is the one of ``test_bridge_call``: the session sees only its events.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.types.content import ToolUseContent
from timbal.types.message import Message
from timbal.voice import AgentTextDone, AudioOutput, SessionEnded, SessionStarted, TranscriptEvent, VoiceSession
from timbal.voice.listening import MAX_NOTE_CHARS, ended_note
from timbal.voice.providers import AudioInputConfig
from timbal.voice.recording import CallRecorder

from .test_bridge_call import _EventsOnly
from .test_session import DelayedMockSTT, SlowMockTTS
from .test_voice_events import _until

REQUEST = "put me through to the operator"
CHUNK = b"\x01\x00" * 320  # 20 ms at 16 kHz


def committed(text: str) -> TranscriptEvent:
    return TranscriptEvent(type="committed", text=text)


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


async def test_both_sides_are_transcribed_and_open_no_turn() -> None:
    call = Call()

    async def drive() -> None:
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


async def test_a_sentence_begun_before_the_handover_is_kept_once() -> None:
    call = Call()
    # The watchdog that settles words a transcriber forgot, without its usual wait.
    call.session._stale_partial_commit_secs = call.session._stale_partial_poll_secs = 0.05

    async def drive() -> None:
        await call.stt.inject(committed(REQUEST))
        await _until(lambda: call.session._current_turn_task is not None)
        await call.stt.inject(TranscriptEvent(type="partial", text="so as I was saying"))
        await _until(lambda: call.session._caller.pending_partial)
        call.session.listen(call._drain(call.person_audio))
        await asyncio.sleep(0.8)
        await call.stt.inject(committed("so as I was saying it is broken"))
        await _until(lambda: any("broken" in text for _, text in call.said))
        await call.session.close()

    await call.run(drive)
    assert call.said == [("user", REQUEST), ("user", "so as I was saying it is broken")]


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


class Timeline:
    """A recorder told what each side said when, in 20 ms steps, and what it wrote: (caller, person)."""

    def __init__(self, tmp_path: Path) -> None:
        self.recorder = CallRecorder(tmp_path / "call.mp3", layout="split")
        self.recorder.add_agent(CHUNK * 100)
        self.recorder.start_person()
        assert self.recorder.agent_pending_bytes == 0, "what the agent had left to say was not heard"
        self.caller, self.person = b"", b""
        write = self.recorder._write

        def note(caller: bytes, person: bytes) -> None:
            self.caller += caller
            self.person += person
            write(caller, person)

        self.recorder._write = note  # type: ignore[method-assign]

    @staticmethod
    def said(step: int) -> bytes:
        return (step % 30_000 + 1).to_bytes(2, "little") * 320

    def steps(self, side: bytes) -> list[int]:
        """The step heard in each 20 ms written, 0 for silence."""
        return [int.from_bytes(side[i : i + 2], "little") for i in range(0, len(side), 640)]


def test_late_caller_audio_goes_beside_what_was_said_at_the_time(tmp_path: Path) -> None:
    call = Timeline(tmp_path)
    late: list[bytes] = []
    for step in range(500):
        call.recorder.add_agent(call.said(step))
        late.append(call.said(step))
        # Two seconds of it are stuck on the way, and then come at once.
        if not 100 <= step < 200:
            for chunk in late:
                call.recorder.add_mic(chunk)
            late.clear()
    assert call.steps(call.caller) == call.steps(call.person) == list(range(1, 501))
    call.recorder.close()


def test_a_caller_who_pauses_loses_nobodys_words_and_the_two_meet_again(tmp_path: Path) -> None:
    call = Timeline(tmp_path)
    for step in range(1500):
        call.recorder.add_agent(call.said(step))
        if not 100 <= step < 250:
            call.recorder.add_mic(call.said(step))
    said = [step for step in call.steps(call.caller) if step]
    assert said == [*range(1, 101), *range(251, 1501)]
    assert call.steps(call.person) == list(range(1, 1501)), "in the time it took"
    assert call.steps(call.caller)[-500:] == call.steps(call.person)[-500:]
    call.recorder.close()


def test_a_caller_who_is_gone_does_not_hold_back_the_person(tmp_path: Path) -> None:
    call = Timeline(tmp_path)
    call.recorder.add_mic(call.said(0))
    for step in range(3000):
        call.recorder.add_agent(call.said(step))
        assert call.recorder.agent_pending_bytes <= 2 * 5.1 * call.recorder.sample_rate * 2
    call.recorder.close()
    assert [step for step in call.steps(call.person) if step] == list(range(1, 3001))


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
    assert len(note) < MAX_NOTE_CHARS + 1000
    assert "line 999 " in note and "line 1 " not in note and "earlier part left out" in note
    assert "61 seconds" in note and "not known who hung up" in note
