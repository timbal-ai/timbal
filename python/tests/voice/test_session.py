"""Tests for VoiceSession lifecycle, transcript accumulation, audio recording, and error propagation."""
# ruff: noqa: ARG002

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from timbal import Agent
from timbal.core.llm.prompt_cache import system_prompt_text
from timbal.core.test_model import TestModel
from timbal.state import get_run_context
from timbal.voice import (
    AgentTextDelta,
    AgentTextDone,
    AudioInputConfig,
    AudioOutput,
    AudioOutputConfig,
    SessionError,
    SessionInterrupted,
    SessionStarted,
    SpeechToText,
    TextToSpeech,
    TranscriptCommitted,
    TranscriptEvent,
    TranscriptPartial,
    TTSStream,
    VoiceSession,
    VoiceSessionEvent,
)
from timbal.voice.events import TranscriptEntry
from timbal.voice.metrics import TurnMetricsEvent
from timbal.voice.playback import PlaybackTracker, map_played_bytes_to_text
from timbal.voice.session import _flush_segment, _strip_markdown
from timbal.voice.turn_detection import (
    CommitAction,
    CommitDecision,
    PartialDecision,
    TurnDetector,
)

# ---------------------------------------------------------------------------
# Mock STT / TTS
# ---------------------------------------------------------------------------


class MockSTT(SpeechToText):
    """STT that replays a scripted sequence of TranscriptEvents.

    After events() exhausts, VoiceSession._process_stt_events calls session.close()
    automatically, so no special teardown logic is needed here.
    """

    def __init__(self, script: list[TranscriptEvent] | None = None) -> None:
        self._script = list(script or [])
        self._queue: asyncio.Queue[TranscriptEvent | None] = asyncio.Queue()
        self._connected = False
        self._closed = False

    async def connect(self, config: AudioInputConfig) -> None:
        self._connected = True
        for ev in self._script:
            await self._queue.put(ev)
        await self._queue.put(None)

    async def push_audio(self, chunk: bytes) -> None:
        pass

    async def commit(self) -> None:
        pass

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            if item.type == "error":
                raise RuntimeError(item.text)
            if item.text:
                yield item

    async def close(self) -> None:
        self._closed = True


class SlowMockTTS(TextToSpeech):
    """TTS that introduces a delay between chunks to simulate real synthesis latency."""

    def __init__(self, delay: float = 0.2, chunk: bytes = b"\x00\x01" * 16, num_chunks: int = 2) -> None:
        self._delay = delay
        self._chunk = chunk
        self._num_chunks = num_chunks
        self._connected = False
        self._closed = False

    async def connect(self, config: AudioOutputConfig) -> None:
        self._connected = True

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        for _ in range(self._num_chunks):
            await asyncio.sleep(self._delay)
            yield self._chunk

    async def close(self) -> None:
        self._closed = True


class DelayedMockSTT(SpeechToText):
    """STT whose events are pushed externally, allowing precise timing control."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[TranscriptEvent | None] = asyncio.Queue()
        self._connected = False
        self._closed = False

    async def connect(self, config: AudioInputConfig) -> None:
        self._connected = True

    async def push_audio(self, chunk: bytes) -> None:
        pass

    async def commit(self) -> None:
        pass

    async def inject(self, event: TranscriptEvent) -> None:
        await self._queue.put(event)

    async def finish(self) -> None:
        await self._queue.put(None)

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            if item.type == "error":
                raise RuntimeError(item.text)
            # An empty commit can resume an interrupted reply.
            if item.text or item.type == "committed":
                yield item

    async def close(self) -> None:
        self._closed = True


class MockTTSStream(TTSStream):
    """In-memory TTSStream: each feed enqueues len(text)*bytes_per_char of PCM."""

    def __init__(self, bytes_per_char: int = 10, chunk_delay: float = 0.0) -> None:
        self.fed: list[str] = []
        self.ended = False
        self.aborted = False
        self._bytes_per_char = bytes_per_char
        self._chunk_delay = chunk_delay
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def feed(self, text: str) -> None:
        if self.ended or self.aborted:
            return
        self.fed.append(text)
        data = b"\x00" * (len(text) * self._bytes_per_char)
        # Emit in sub-chunks so tests can interrupt mid-drain.
        step = 100
        for i in range(0, len(data), step):
            await self._queue.put(data[i : i + step])

    async def end(self) -> None:
        if self.ended or self.aborted:
            return
        self.ended = True
        await self._queue.put(None)

    async def abort(self) -> None:
        self.aborted = True
        self._queue.put_nowait(None)

    async def audio(self) -> AsyncIterator[bytes]:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            if self._chunk_delay:
                await asyncio.sleep(self._chunk_delay)
            yield item


class StreamingMockTTS(TextToSpeech):
    """TTS advertising ``open_stream``; per-segment ``synthesize`` should never run."""

    def __init__(self, bytes_per_char: int = 10, chunk_delay: float = 0.0) -> None:
        self.streams: list[MockTTSStream] = []
        self.synthesize_calls: list[str] = []
        self._bytes_per_char = bytes_per_char
        self._chunk_delay = chunk_delay
        self._connected = False
        self._closed = False

    async def connect(self, config: AudioOutputConfig) -> None:
        self._connected = True

    def open_stream(self) -> MockTTSStream:
        stream = MockTTSStream(bytes_per_char=self._bytes_per_char, chunk_delay=self._chunk_delay)
        self.streams.append(stream)
        return stream

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        self.synthesize_calls.append(text)
        yield b"\x00" * 4

    async def close(self) -> None:
        self._closed = True


class MockTTS(TextToSpeech):
    """TTS that returns fixed PCM chunks per synthesize call."""

    def __init__(self, chunk: bytes = b"\x00\x01" * 16, num_chunks: int = 2) -> None:
        self._chunk = chunk
        self._num_chunks = num_chunks
        self._connected = False
        self._closed = False
        self.synthesized_texts: list[str] = []

    async def connect(self, config: AudioOutputConfig) -> None:
        self._connected = True

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        self.synthesized_texts.append(text)
        for _ in range(self._num_chunks):
            yield self._chunk

    async def close(self) -> None:
        self._closed = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FAKE_PCM = b"\x00\x01" * 16


async def _collect_events(session: VoiceSession) -> list[VoiceSessionEvent]:
    """Run the session with an empty audio stream and collect all events."""

    async def _empty_audio() -> AsyncIterator[bytes]:
        return
        yield  # noqa: RET504 — make it an async generator

    events: list[VoiceSessionEvent] = []
    async with aclosing(session.run(_empty_audio())) as stream:
        async for ev in stream:
            events.append(ev)
    return events


def _make_session(
    stt_script: list[TranscriptEvent] | None = None,
    responses: list[str] | None = None,
    tts_chunk: bytes = _FAKE_PCM,
    tts_num_chunks: int = 2,
    record_audio: bool = False,
) -> tuple[VoiceSession, MockSTT, MockTTS]:
    agent = Agent(
        name="test_voice",
        model=TestModel(responses=responses or ["Hello back!"]),
        tools=[],
    )
    stt = MockSTT(script=stt_script)
    tts = MockTTS(chunk=tts_chunk, num_chunks=tts_num_chunks)
    session = VoiceSession(
        agent=agent,
        stt=stt,
        tts=tts,
        record_audio=record_audio,
        # These tests exercise session mechanics with scripted STT text and no
        # real mic audio — pin the holdless heuristic so the default ("local",
        # Smart Turn HOLD + VAD endpointing) doesn't shape their timing.
        turn_detector="heuristic",
    )
    return session, stt, tts


# ---------------------------------------------------------------------------
# Tests: basic lifecycle
# ---------------------------------------------------------------------------


class TestVoiceSessionLifecycle:
    async def test_empty_session_emits_started_and_ended(self) -> None:
        session, stt, tts = _make_session(stt_script=[])
        events = await _collect_events(session)

        types = [e.type for e in events]
        assert types[0] == "session_started"
        assert types[-1] == "session_ended"
        assert stt._connected
        assert tts._connected

    async def test_close_is_idempotent(self) -> None:
        session, _, _ = _make_session(stt_script=[])
        await _collect_events(session)
        await session.close()
        await session.close()

    async def test_prepare_then_run_connects_once(self) -> None:
        """A transport may open STT/TTS ahead of run() (SIP answers only once
        our track is published — we must be listening by then); run() must not
        reconnect on top."""
        session, stt, tts = _make_session(stt_script=[])
        await session.prepare()
        assert stt._connected and tts._connected
        stt._connected = False  # would flip back to True on a second connect
        events = await _collect_events(session)
        assert events[0].type == "session_started"
        assert stt._connected is False
        assert stt._closed and tts._closed  # run()'s finally still cleans up

    async def test_close_after_prepare_without_run_closes_the_adapters(self) -> None:
        """prepare() opened the provider sockets; if run() never starts (BYE
        during the connects, publish failure, cancellation) close() is the
        only teardown left — it must not leak them (Bugbot, PR 170)."""
        session, stt, tts = _make_session(stt_script=[])
        await session.prepare()
        assert stt._connected and not stt._closed
        await session.close()
        assert stt._closed and tts._closed
        assert session.closed
        await session.close()  # still idempotent

    async def test_half_open_prepare_closes_what_it_opened(self) -> None:
        session, stt, tts = _make_session(stt_script=[])

        async def _boom(_config: object) -> None:
            raise RuntimeError("tts down")

        tts.connect = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            await session.prepare()
        assert stt._connected and stt._closed  # STT was opened, then closed again
        assert not session._prepared

    async def test_call_context_seeded_into_session_bag(self) -> None:
        """Empty-``_trace`` reuse: turn 1's callable reads the session bag."""
        session, _, _ = _make_session(stt_script=[])
        session.call_context = {"rep_id": "R001", "task": "eod_checkin"}
        await session._seed_call_context()
        ctx = get_run_context()
        assert ctx is not None
        data = await ctx.get_session()
        assert data["rep_id"] == "R001"
        assert data["task"] == "eod_checkin"
        # Empty trace is what lets runnable.py reuse this context on turn 1
        # instead of forking a child that would drop extra attrs.
        assert not ctx._trace


# ---------------------------------------------------------------------------
# Tests: transcript accumulation
# ---------------------------------------------------------------------------


class TestTranscript:
    async def test_single_turn_transcript(self) -> None:
        session, _, _ = _make_session(
            stt_script=[
                TranscriptEvent(type="committed", text="Hi there"),
            ],
            responses=["Hello!"],
        )
        await _collect_events(session)

        assert session.transcript[0].role == "user"
        assert session.transcript[0].text == "Hi there"
        assert session.transcript[1].role == "assistant"
        assert "Hello" in session.transcript[1].text

    async def test_multi_turn_transcript(self) -> None:
        session, stt, _ = _make_session(
            stt_script=[
                TranscriptEvent(type="committed", text="First question"),
            ],
            responses=["Answer one", "Answer two"],
        )
        await _collect_events(session)

        assert len(session.transcript) >= 2
        assert session.transcript[0].role == "user"
        assert session.transcript[0].text == "First question"

    async def test_partial_events_not_in_transcript(self) -> None:
        session, _, _ = _make_session(
            stt_script=[
                TranscriptEvent(type="partial", text="Hi th"),
                TranscriptEvent(type="partial", text="Hi there"),
                TranscriptEvent(type="committed", text="Hi there"),
            ],
            responses=["Hello!"],
        )
        events = await _collect_events(session)

        event_types = [e.type for e in events]
        assert "transcript_partial" in event_types

        for entry in session.transcript:
            assert entry.role in ("user", "assistant")

    async def test_transcript_entries_have_timestamps(self) -> None:
        session, _, _ = _make_session(
            stt_script=[TranscriptEvent(type="committed", text="test")],
            responses=["ok"],
        )
        await _collect_events(session)
        for entry in session.transcript:
            assert entry.timestamp > 0


# ---------------------------------------------------------------------------
# Tests: audio recording
# ---------------------------------------------------------------------------


class TestAudioRecording:
    async def test_output_audio_recorded_when_enabled(self) -> None:
        chunk = b"\x01\x02" * 8
        session, _, tts = _make_session(
            stt_script=[TranscriptEvent(type="committed", text="Say something")],
            responses=["Hi"],
            tts_chunk=chunk,
            tts_num_chunks=3,
            record_audio=True,
        )
        await _collect_events(session)

        assert len(session.output_audio) == len(chunk) * 3
        assert session.output_audio == chunk * 3

    async def test_output_audio_empty_when_disabled(self) -> None:
        session, _, _ = _make_session(
            stt_script=[TranscriptEvent(type="committed", text="Say something")],
            responses=["Hi"],
            record_audio=False,
        )
        await _collect_events(session)
        assert session.output_audio == b""

    async def test_input_audio_recorded(self) -> None:
        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        stt = MockSTT(script=[])
        tts = MockTTS()
        session = VoiceSession(agent=agent, stt=stt, tts=tts, record_audio=True, turn_detector="heuristic")

        audio_chunks = [b"\x00\x01" * 10, b"\x02\x03" * 10]

        async def _audio_source() -> AsyncIterator[bytes]:
            for c in audio_chunks:
                yield c

        async with aclosing(session.run(_audio_source())) as stream:
            async for _ in stream:
                pass

        assert session.input_audio == b"".join(audio_chunks)

    async def test_input_audio_empty_when_disabled(self) -> None:
        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        stt = MockSTT(script=[])
        tts = MockTTS()
        session = VoiceSession(agent=agent, stt=stt, tts=tts, record_audio=False, turn_detector="heuristic")

        async def _audio_source() -> AsyncIterator[bytes]:
            yield b"\x00\x01" * 10

        async with aclosing(session.run(_audio_source())) as stream:
            async for _ in stream:
                pass

        assert session.input_audio == b""


# ---------------------------------------------------------------------------
# Tests: LLM connection warmup
# ---------------------------------------------------------------------------


class TestLlmWarmup:
    async def test_warmup_uses_session_model_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Playground per-session model must warm that provider, not agent.model."""
        warmed: list[str] = []

        async def _fake_warmup(model: str) -> None:
            warmed.append(model)

        monkeypatch.setattr("timbal.core.llm.warmup_llm_connection", _fake_warmup)
        agent = Agent(name="t", model="groq/openai/gpt-oss-20b", tools=[])
        session = VoiceSession(
            agent=agent,
            stt=MockSTT(),
            tts=MockTTS(),
            model="openai/gpt-4o-mini",
            turn_detector="heuristic",
        )
        session._start_llm_warmup()
        assert session._llm_warmup_task is not None
        await session._llm_warmup_task
        assert warmed == ["openai/gpt-4o-mini"]

    async def test_warmup_falls_back_to_agent_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        warmed: list[str] = []

        async def _fake_warmup(model: str) -> None:
            warmed.append(model)

        monkeypatch.setattr("timbal.core.llm.warmup_llm_connection", _fake_warmup)
        agent = Agent(name="t", model="groq/openai/gpt-oss-20b", tools=[])
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic")
        session._start_llm_warmup()
        assert session._llm_warmup_task is not None
        await session._llm_warmup_task
        assert warmed == ["groq/openai/gpt-oss-20b"]

    def test_warmup_skips_test_model(self) -> None:
        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic")
        session._start_llm_warmup()
        assert session._llm_warmup_task is None


# ---------------------------------------------------------------------------
# Tests: event types emitted
# ---------------------------------------------------------------------------


class TestEventTypes:
    async def test_committed_text_emits_transcript_committed(self) -> None:
        session, _, _ = _make_session(
            stt_script=[TranscriptEvent(type="committed", text="Hello")],
            responses=["Hi!"],
        )
        events = await _collect_events(session)
        committed = [e for e in events if isinstance(e, TranscriptCommitted)]
        assert len(committed) == 1
        assert committed[0].text == "Hello"

    async def test_agent_response_emits_text_deltas_and_done(self) -> None:
        session, _, _ = _make_session(
            stt_script=[TranscriptEvent(type="committed", text="Tell me something")],
            responses=["Sure thing!"],
        )
        events = await _collect_events(session)
        deltas = [e for e in events if isinstance(e, AgentTextDelta)]
        dones = [e for e in events if isinstance(e, AgentTextDone)]
        assert len(deltas) >= 1
        assert len(dones) == 1

    async def test_tts_emits_audio_output(self) -> None:
        session, _, _ = _make_session(
            stt_script=[TranscriptEvent(type="committed", text="Speak")],
            responses=["Words"],
            tts_num_chunks=2,
        )
        events = await _collect_events(session)
        audio_events = [e for e in events if isinstance(e, AudioOutput)]
        assert len(audio_events) == 2

    async def test_partial_events_emitted(self) -> None:
        session, _, _ = _make_session(
            stt_script=[
                TranscriptEvent(type="partial", text="Hel"),
                TranscriptEvent(type="partial", text="Hello"),
                TranscriptEvent(type="committed", text="Hello"),
            ],
            responses=["Hi"],
        )
        events = await _collect_events(session)
        partials = [e for e in events if isinstance(e, TranscriptPartial)]
        assert len(partials) == 2


# ---------------------------------------------------------------------------
# Tests: error propagation
# ---------------------------------------------------------------------------


class TestErrorPropagation:
    async def test_stt_error_event_becomes_session_error(self) -> None:
        session, _, _ = _make_session(
            stt_script=[TranscriptEvent(type="error", text="STT auth failed")],
        )
        events = await _collect_events(session)
        errors = [e for e in events if isinstance(e, SessionError)]
        assert len(errors) >= 1
        assert "STT" in errors[0].message


# ---------------------------------------------------------------------------
# Tests: agent-turn timeout
# ---------------------------------------------------------------------------


class _HungAgent:
    """Duck-typed agent whose event stream never yields — models a hung LLM."""

    def __call__(self, **_kwargs: object) -> AsyncIterator[object]:
        return self._gen()

    async def _gen(self) -> AsyncIterator[object]:
        await asyncio.Event().wait()
        if False:  # pragma: no cover — keep this an async generator
            yield None


class _HungTTS(TextToSpeech):
    """TTS whose synthesize never yields — models a hung synthesis provider."""

    def __init__(self) -> None:
        self.synthesize_calls: list[str] = []

    async def connect(self, config: AudioOutputConfig) -> None:
        pass

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        self.synthesize_calls.append(text)
        await asyncio.Event().wait()
        if False:  # pragma: no cover — keep this an async generator
            yield b""

    async def close(self) -> None:
        pass


class TestTurnTimeout:
    async def test_hung_agent_times_out_speaks_fallback_and_stays_open(self) -> None:
        """A silent hung turn must not leave the caller waiting forever.

        Expect: SessionError, spoken fallback, session accepts a second turn.
        """
        stt = DelayedMockSTT()
        tts = MockTTS()
        session = VoiceSession(
            agent=_HungAgent(),  # type: ignore[arg-type]
            stt=stt,
            tts=tts,
            turn_detector="heuristic",
            turn_timeout_secs=0.15,
            turn_timeout_fallback="Sorry, try again.",
        )
        # Swap in a real agent for the *second* turn after the timeout.
        live_agent = Agent(name="t", model=TestModel(responses=["Recovered."]), tools=[])

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)

            await stt.inject(TranscriptEvent(type="committed", text="Are you there?"))
            while not any(isinstance(e, SessionError) and "timed out" in e.message for e in events):
                await asyncio.sleep(0.01)
            while not any(isinstance(e, AgentTextDone) for e in events):
                await asyncio.sleep(0.01)
            # AgentTextDone is emitted while the turn's ``finally`` is still
            # retiring it. A commit landing in that window sees an active
            # assistant and gets dismissed as a trailing crumb of "Are you
            # there?" — correct product behavior, wrong test timing. Wait for
            # the turn task itself.
            while session._current_turn_task is not None and not session._current_turn_task.done():
                await asyncio.sleep(0.01)

            session.agent = live_agent
            await stt.inject(TranscriptEvent(type="committed", text="Hello again"))
            while sum(1 for e in events if isinstance(e, AgentTextDone)) < 2:
                await asyncio.sleep(0.01)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=5)

        errors = [e for e in events if isinstance(e, SessionError)]
        assert any("timed out" in e.message for e in errors)
        assert "Sorry, try again." in tts.synthesized_texts
        assert any(isinstance(e, AgentTextDone) and e.text == "Sorry, try again." for e in events)
        assert session.transcript[-1].role == "assistant"
        assert "Recovered" in session.transcript[-1].text

    async def test_hung_tts_cannot_hang_the_timeout_rescue(self) -> None:
        """When the TTS is the hung component, the fallback speak is bounded too.

        An unbounded rescue would hang exactly like the turn it rescues: agent
        times out, the apology goes to the same dead TTS, and the caller waits
        forever anyway. Expect: rescue attempted, given up, session closable.
        """
        stt = DelayedMockSTT()
        tts = _HungTTS()
        session = VoiceSession(
            agent=_HungAgent(),  # type: ignore[arg-type]
            stt=stt,
            tts=tts,
            turn_detector="heuristic",
            turn_timeout_secs=0.15,
        )
        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="Hello?"))
            while not any(isinstance(e, SessionError) for e in events):
                await asyncio.sleep(0.01)
            while not tts.synthesize_calls:
                await asyncio.sleep(0.01)
            # The bounded rescue expires after min(turn_timeout_secs, 10s), and the turn then ends on its own: wait
            # for that, not for a time it usually takes.
            while session._current_turn_task is not None and not session._current_turn_task.done():
                await asyncio.sleep(0.01)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)  # a hang guard: the turn takes about 0.2 s

        assert any(isinstance(e, SessionError) and "timed out" in e.message for e in events)
        assert tts.synthesize_calls  # rescue was attempted against the dead TTS
        assert not any(isinstance(e, AgentTextDone) for e in events)  # and abandoned
        assert not session.transcript or session.transcript[-1].role != "assistant"

    async def test_timeout_disabled_when_secs_non_positive(self) -> None:
        """``turn_timeout_secs <= 0`` must not arm a deadline."""
        session, _, _ = _make_session(
            stt_script=[TranscriptEvent(type="committed", text="Hi")],
            responses=["Hello!"],
        )
        session.turn_timeout_secs = 0
        events = await _collect_events(session)
        assert not any(isinstance(e, SessionError) for e in events)
        assert any(isinstance(e, AgentTextDone) for e in events)

    async def test_fast_turn_unaffected_by_default_timeout(self) -> None:
        session, _, tts = _make_session(
            stt_script=[TranscriptEvent(type="committed", text="Hi")],
            responses=["Hello!"],
        )
        assert session.turn_timeout_secs > 0
        events = await _collect_events(session)
        assert not any(isinstance(e, SessionError) for e in events)
        assert any(isinstance(e, AgentTextDone) for e in events)
        assert tts.synthesized_texts  # real reply, not the timeout fallback


# ---------------------------------------------------------------------------
# Tests: _strip_markdown
# ---------------------------------------------------------------------------


class TestStripMarkdown:
    def test_bold(self) -> None:
        assert _strip_markdown("This is **bold** text") == "This is bold text"

    def test_headers(self) -> None:
        assert _strip_markdown("## Title\nBody") == "Title\nBody"
        assert _strip_markdown("# H1\n## H2\n### H3") == "H1\nH2\nH3"

    def test_numbered_list(self) -> None:
        assert _strip_markdown("1. First\n2. Second") == "First\nSecond"

    def test_list_numbers_and_readbacks(self) -> None:
        assert _strip_markdown("10. Ten\n999. Last") == "Ten\nLast"
        assert _strip_markdown("1000. Is that correct?") == "1000. Is that correct?"
        assert _strip_markdown("061284573. Correct?") == "061284573. Correct?"
        assert _strip_markdown("Here it is.\n612345678. Correct?") == "Here it is.\n612345678. Correct?"

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("suffix", [" Is that correct?", " ¿Es correcto?", " És correcte?"])
    async def test_number_readback_reaches_speech(self, streaming: bool, suffix: str) -> None:
        tts = StreamingMockTTS() if streaming else MockTTS()
        session = VoiceSession(
            agent=Agent(name="desk", model=TestModel()), stt=MockSTT(), tts=tts, turn_detector="heuristic"
        )
        reply = "612345678." + suffix
        session._schedule_tts(reply)
        await asyncio.wait_for(session._await_tts_chain(), timeout=5)
        spoken = "".join(tts.streams[0].fed if streaming else tts.synthesized_texts)
        assert spoken == reply

    def test_bullet_list(self) -> None:
        assert _strip_markdown("- Item A\n- Item B") == "Item A\nItem B"
        assert _strip_markdown("* Star A\n* Star B") == "Star A\nStar B"

    def test_combined(self) -> None:
        md = "## **Bold Title**\n1. First item\n- Bullet"
        result = _strip_markdown(md)
        assert "**" not in result
        assert "##" not in result
        assert "1." not in result

    def test_plain_text_unchanged(self) -> None:
        plain = "Hello, how are you doing today?"
        assert _strip_markdown(plain) == plain

    def test_link_said_as_its_words(self) -> None:
        assert _strip_markdown("See [the INE report](https://ine.es/a.b?x=1) for more.") == (
            "See the INE report for more."
        )

    def test_bare_url_said_as_its_domain(self) -> None:
        """Dropped whole, a URL left "The source is." — a sentence with no end."""
        assert _strip_markdown("Source: https://ine.es/daco/salarios.htm today") == "Source: ine.es today"
        assert _strip_markdown("It is here (https://www.example.com/x?a=1).") == "It is here example.com."
        assert _strip_markdown("See http://localhost:8080/admin now") == "See localhost now"

    def test_inline_code_said_as_text(self) -> None:
        assert _strip_markdown("Open `report.pdf` now") == "Open report.pdf now"

    def test_delivery_tags_kept(self) -> None:
        assert _strip_markdown("[warm] Sure, [short pause] here it is.") == "[warm] Sure, [short pause] here it is."

    def test_url_keeps_the_sentence_end(self) -> None:
        assert _strip_markdown("The source is https://ine.es/x.htm. It says 3%.") == "The source is ine.es. It says 3%."
        assert _strip_markdown("Go to https://example.com/a, then call.") == "Go to example.com, then call."


class TestFlushInsideLinks:
    """Stripping runs per TTS segment, so no segment may end inside a link or URL."""

    @staticmethod
    def _spoken(deltas: list[str]) -> list[str]:
        buffer, scheduled, segments = "", "", []
        for delta in deltas:
            buffer += delta
            flush = _flush_segment(buffer, first_segment=not scheduled)
            if flush is not None:
                segments.append(flush)
                scheduled += flush
                buffer = buffer[len(flush) :]
        if buffer:
            segments.append(buffer)
        return [_strip_markdown(s) for s in segments]

    @pytest.mark.parametrize(
        "deltas, spoken",
        [
            (["See [the report](https://ine.", "es/a.b?x=1) for more."], ["See the report for more."]),
            (["Mira [el informe](https:", "//ine.es/x.htm) para más."], ["Mira el informe para más."]),
            (["Go to https://example.", "com/path now."], ["Go to example.com now."]),
        ],
    )
    def test_split_link_or_url_is_stripped(self, deltas: list[str], spoken: list[str]) -> None:
        assert self._spoken(deltas) == spoken

    @pytest.mark.parametrize(
        "text, flushed",
        [
            ("Sure. The source is https://ine.es/x.htm.", "Sure. "),
            ("Claro. Te paso el enlace: https://ine.es/salarios", "Claro. Te paso el enlace: "),
            ("Sure. See [the report](https://ine.", "Sure. "),
        ],
    )
    def test_text_before_a_link_or_url_is_not_held(self, text: str, flushed: str) -> None:
        """A provider sending the whole reply as one ``Text`` block must not
        have its opening sentence held back by a URL at the end."""
        assert _flush_segment(text, first_segment=True) == flushed

    @pytest.mark.parametrize(
        "text, first_segment, flushed",
        [
            (
                "See [the report by Dr. Smith on salaries of the whole workforce in 2025 and beyond](https://ine.",
                True,
                None,
            ),
            ("See [report by Dr. Smith](https://x.com) and more", True, None),
            ("Done. See [report by Dr. Smith](https://x.com) and more", True, "Done. "),
            ("And the summary is in [the U.S. report](https://x.com) for you", False, None),
            (
                "And the summary is in [the U.S. report](https://x.com). More to come",
                False,
                "And the summary is in [the U.S. report](https://x.com). ",
            ),
        ],
    )
    def test_no_split_inside_a_link_label(self, text: str, first_segment: bool, flushed: str | None) -> None:
        assert _flush_segment(text, first_segment=first_segment) == flushed

    def test_long_link_label_split_across_deltas(self) -> None:
        label = "the report by Dr. Smith on salaries of the whole workforce in 2025"
        assert self._spoken([f"See [{label}](https://ine.", "es/x.htm) today."]) == [f"See {label} today."]

    def test_held_url_still_respects_playing_audio(self) -> None:
        assert _flush_segment("Sure. The source is https://ine.es/x.htm.", first_segment=False, audio_playing=True) is None

    def test_whole_reply_in_one_block_with_url(self) -> None:
        assert self._spoken(["Sure. The source is https://ine.es/x.htm."]) == ["Sure. ", "The source is ine.es."]

    def test_delivery_tag_still_flushes(self) -> None:
        assert _flush_segment("[warm] Sure.", first_segment=True) == "[warm] Sure."

    def test_stray_bracket_does_not_hold_the_reply(self) -> None:
        text = "Press [ to open the menu. Then pick the second option from the list, and confirm it."
        assert _flush_segment("Press [ to open the menu.", first_segment=True) is None
        assert _flush_segment(text, first_segment=True) is not None

    def test_hard_cap_still_flushes(self) -> None:
        text = "x" * 200 + " https://example."
        assert _flush_segment(text, first_segment=False) is not None


class TestNestedAgentText:
    """An agent called as a tool streams its text through the turn; only the
    session agent's own reply is spoken."""

    async def test_tool_agent_text_is_not_spoken(self) -> None:
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message

        drafter = Agent(
            name="drafter",
            description="Drafts a document.",
            model=TestModel(responses=["SECRET DRAFT: <html><body>lots of markup</body></html>"]),
        )
        agent = Agent(
            name="test_voice",
            model=TestModel(
                responses=[
                    Message(
                        role="assistant",
                        content=[ToolUseContent(id="c1", name="drafter", input={"prompt": "draft it"})],
                        stop_reason="tool_use",
                    ),
                    "Your document is ready.",
                ]
            ),
            tools=[drafter],
        )
        tts = MockTTS()
        session = VoiceSession(agent=agent, stt=MockSTT(script=[]), tts=tts, turn_detector="heuristic")
        await session._run_turn("write me a document")

        spoken = " ".join(tts.synthesized_texts)
        assert "SECRET" not in spoken
        assert "Your document is ready." in spoken
        replies = [e.text for e in session.transcript if e.role == "assistant"]
        assert replies == ["Your document is ready."]


class TestDeliveryAndPromptSections:
    """What the agent says on a call is read aloud as it streams: the agent's text is the reply."""

    def _llm_inputs(self, session: VoiceSession) -> list[dict]:
        return [span.input for span in session._last_run_context._trace.values() if span.path == "test_voice.llm"]

    async def test_an_agent_that_delivers_by_tool_answers_a_call_in_text(self) -> None:
        agent = Agent(name="test_voice", model=TestModel(responses=["Hello, caller."]), delivery="tool")
        tts = MockTTS()
        session = VoiceSession(agent=agent, stt=MockSTT(script=[]), tts=tts, turn_detector="heuristic")
        await session._run_turn("hi")

        assert "Hello, caller." in " ".join(tts.synthesized_texts)
        (llm_input,) = self._llm_inputs(session)
        # Nothing tells the model its text is private, and it has no tool to answer with instead. (A call's
        # prompt still carries its per-turn facts: the clock, the reply language.)
        prompt = system_prompt_text(llm_input.get("system_prompt")) or ""
        assert "send_message" not in prompt
        assert "Current date and time" in prompt
        assert [tool.name for tool in llm_input.get("tools") or []] == []
        assert "delivery" not in session._last_run_context.root_span().metadata

    async def test_named_sections_reach_the_call_as_text(self) -> None:
        agent = Agent(
            name="test_voice",
            model=TestModel(responses=["Hello, caller."]),
            system_prompt={"role": "You are Ada.", "today": "Today is Monday."},
        )
        session = VoiceSession(agent=agent, stt=MockSTT(script=[]), tts=MockTTS(), turn_detector="heuristic")
        # Joined with the greeting's own lines, and passed as turn one's prompt after an opener.
        assert await session._agent_system_prompt() == "You are Ada.\n\nToday is Monday."


# ---------------------------------------------------------------------------
# Tests: multi-turn conversation (DelayedMockSTT)
# ---------------------------------------------------------------------------


class TestMultiTurn:
    async def test_two_sequential_turns_produce_four_transcript_entries(self) -> None:
        """Two committed events with enough spacing for each to complete independently."""
        agent = Agent(name="t", model=TestModel(responses=["Answer 1", "Answer 2"]), tools=[])
        stt = DelayedMockSTT()
        tts = MockTTS()
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic")

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)

            # Each reply's turn ends before the next line (its text is out before its turn ends): a line in between
            # is the caller talking over the reply, not a second turn.
            await stt.inject(TranscriptEvent(type="committed", text="First question"))
            while (
                sum(1 for e in events if isinstance(e, AgentTextDone)) < 1
                or session._is_speaking
                or session._active_turn_user_text
            ):
                await asyncio.sleep(0.01)

            await stt.inject(TranscriptEvent(type="committed", text="Second question"))
            while (
                sum(1 for e in events if isinstance(e, AgentTextDone)) < 2
                or session._is_speaking
                or session._active_turn_user_text
            ):
                await asyncio.sleep(0.01)

            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        assert len(session.transcript) == 4
        assert session.transcript[0].role == "user"
        assert session.transcript[0].text == "First question"
        assert session.transcript[1].role == "assistant"
        assert session.transcript[2].role == "user"
        assert session.transcript[2].text == "Second question"
        assert session.transcript[3].role == "assistant"

    async def test_interrupt_emitted_when_second_commit_during_turn(self) -> None:
        """A new committed while TTS audio is still 'playing' triggers SessionInterrupted."""
        agent = Agent(name="t", model=TestModel(responses=["First reply", "Second reply"]), tools=[])
        stt = DelayedMockSTT()
        # Large chunks (32 000 bytes = 1s of PCM16@16kHz each) keep _playback_end_estimate
        # far in the future so _assistant_active stays True after the agent turn finishes.
        big_chunk = b"\x00\x01" * 16_000
        tts = SlowMockTTS(delay=0.05, chunk=big_chunk, num_chunks=3)
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic")

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)

            await stt.inject(TranscriptEvent(type="committed", text="Hello there"))
            while not any(isinstance(e, AudioOutput) for e in events):
                await asyncio.sleep(0.01)

            # Text must be >30 chars to bypass the continuation-combine heuristic.
            await stt.inject(TranscriptEvent(type="committed", text="Actually I want to ask about something else entirely"))
            # First turn was interrupted before AgentTextDone, so only the second emits one.
            while sum(1 for e in events if isinstance(e, AgentTextDone)) < 1:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.1)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        types = [type(e) for e in events]
        assert SessionInterrupted in types


# ---------------------------------------------------------------------------
# Tests: per-turn latency metrics
# ---------------------------------------------------------------------------


class TestTurnMetrics:
    async def test_single_turn_emits_metrics_event(self) -> None:
        chunk = b"\x00\x01" * 16
        session, _, _ = _make_session(
            stt_script=[TranscriptEvent(type="committed", text="Hello")],
            responses=["Hi there!"],
            tts_chunk=chunk,
            tts_num_chunks=2,
        )
        events = await _collect_events(session)

        metrics_events = [e for e in events if isinstance(e, TurnMetricsEvent)]
        assert len(metrics_events) == 1
        m = metrics_events[0].metrics

        assert m.turn_index == 1
        assert m.user_text_chars == len("Hello")
        assert m.interrupted is False
        assert m.eou_to_llm_first_token_ms is not None and m.eou_to_llm_first_token_ms >= 0
        assert m.eou_to_first_audio_ms is not None and m.eou_to_first_audio_ms >= 0
        assert m.eou_to_tts_first_byte_ms == m.eou_to_first_audio_ms
        assert m.llm_total_ms is not None and m.llm_total_ms >= 0
        assert m.tts_total_ms is not None and m.tts_total_ms >= 0
        assert m.turn_total_ms >= m.llm_total_ms
        assert m.tts_segments >= 1
        assert m.audio_bytes == len(chunk) * 2

        assert session.metrics == [m]
        # Commit with no partial before it and no local VAD: nothing to measure from.
        assert m.speech_end_to_transcript_ms is None and m.speech_end_source is None

    async def test_asr_latency_is_measured_from_the_last_partial_without_a_vad(self) -> None:
        """Per-user-message ASR latency: end of speech → committed transcript.
        Without a local Silero VAD the STT's last interim is the stand-in for
        end of speech, flagged as ``partial`` so a dashboard can label it."""
        stt = DelayedMockSTT()
        agent = Agent(name="t", model=TestModel(responses=["Hi!"]), tools=[])
        session = VoiceSession(agent=agent, stt=stt, tts=MockTTS(), turn_detector="heuristic")

        async def drive() -> None:
            await asyncio.sleep(0.05)
            await stt.inject(TranscriptEvent(type="partial", text="hel"))
            await asyncio.sleep(0.2)  # the transcriber taking its time to finalize
            await stt.inject(TranscriptEvent(type="committed", text="hello"))
            await asyncio.sleep(0.3)
            await stt.finish()

        driver = asyncio.create_task(drive())
        events = await _collect_events(session)
        await driver
        m = next(e for e in events if isinstance(e, TurnMetricsEvent)).metrics
        assert m.speech_end_source == "partial"
        assert m.speech_end_to_transcript_ms is not None
        assert 150 <= m.speech_end_to_transcript_ms <= 600

    async def test_a_repeated_partial_does_not_move_the_end_of_speech(self) -> None:
        """Deepgram Flux keeps sending the unchanged transcript while it decides the turn is over.
        Stamping end of speech on those repeats hid that wait from the number."""
        stt = DelayedMockSTT()
        agent = Agent(name="t", model=TestModel(responses=["Hi!"]), tools=[])
        session = VoiceSession(agent=agent, stt=stt, tts=MockTTS(), turn_detector="heuristic")

        async def drive() -> None:
            await asyncio.sleep(0.05)
            await stt.inject(TranscriptEvent(type="partial", text="hola"))
            await asyncio.sleep(0.05)
            await stt.inject(TranscriptEvent(type="partial", text="Hola, qué tal"))
            for _ in range(4):  # the end-of-turn wait: same words, new punctuation at most
                await asyncio.sleep(0.1)
                await stt.inject(TranscriptEvent(type="partial", text="Hola, ¿qué tal?"))
            await asyncio.sleep(0.05)
            await stt.inject(TranscriptEvent(type="committed", text="Hola, ¿qué tal?"))
            await asyncio.sleep(0.3)
            await stt.finish()

        driver = asyncio.create_task(drive())
        events = await _collect_events(session)
        await driver
        m = next(e for e in events if isinstance(e, TurnMetricsEvent)).metrics
        assert m.speech_end_source == "partial"
        assert m.speech_end_to_transcript_ms is not None
        assert 400 <= m.speech_end_to_transcript_ms <= 900

    async def test_ignored_commits_do_not_steal_the_pending_asr_latency(self) -> None:
        """A noise commit the detector IGNOREs (mid-HOLD, say) must not overwrite
        the measurement of the utterance that will actually open the turn."""

        class _Ignoring(TurnDetector):
            async def on_partial(self, text, state):
                return None

            async def on_committed(self, text, state):
                return CommitDecision(action=CommitAction.IGNORE, text=text, reason="noise")

        agent = Agent(name="t", model=TestModel(responses=["Hi!"]), tools=[])
        session = VoiceSession(agent=agent, stt=DelayedMockSTT(), tts=MockTTS(), turn_detector=_Ignoring())
        session._pending_stt_latency = (123.0, "partial")  # from an accepted (held) commit
        session._caller.partial_at = session._caller.settled_at + 0.05  # something to measure from

        await session._handle_committed("uh")

        assert session._pending_stt_latency == (123.0, "partial")

    async def test_final_metrics_persisted_by_serializing_provider(self, tmp_path) -> None:
        """Regression: the agent run's trace is saved (provider put) when the
        generator exhausts — before the turn's finally builds final metrics.
        Serializing providers (jsonl, platform) captured that provisional
        snapshot with null llm_total_ms; the turn finally must re-save."""
        import json

        from timbal.state.tracing.providers import JsonlTracingProvider

        provider = JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl")
        agent = Agent(
            name="t",
            model=TestModel(responses=["Hello there friend"]),
            tools=[],
            tracing_provider=provider,
        )
        stt = MockSTT(script=[TranscriptEvent(type="committed", text="What time is it?")])
        session = VoiceSession(agent=agent, stt=stt, tts=MockTTS(), turn_detector="heuristic")
        await _collect_events(session)

        assert len(session.metrics) == 1
        live = session.metrics[0]
        assert live.llm_total_ms is not None

        records = [json.loads(line) for line in (tmp_path / "traces.jsonl").read_text().splitlines()]
        assert len(records) == 1
        persisted = records[0]["spans"][0]["metadata"]["voice_turn_metrics"]
        assert persisted == live.model_dump()
        assert live.run_id == records[0]["run_id"]

    async def test_metrics_emitted_after_agent_text_done(self) -> None:
        session, _, _ = _make_session(
            stt_script=[TranscriptEvent(type="committed", text="Hello")],
            responses=["Hi!"],
        )
        events = await _collect_events(session)
        types = [e.type for e in events]
        assert types.index("metrics") > types.index("agent_text_done")

    async def test_empty_session_has_no_metrics(self) -> None:
        session, _, _ = _make_session(stt_script=[])
        events = await _collect_events(session)
        assert not any(isinstance(e, TurnMetricsEvent) for e in events)
        assert session.metrics == []

    async def test_interrupted_turn_flagged(self) -> None:
        """Barge-in during playback → the first turn's metrics carry interrupted=True."""
        agent = Agent(name="t", model=TestModel(responses=["First reply", "Second reply"]), tools=[])
        stt = DelayedMockSTT()
        big_chunk = b"\x00\x01" * 16_000
        tts = SlowMockTTS(delay=0.05, chunk=big_chunk, num_chunks=3)
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic")

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="Hello there"))
            while not any(isinstance(e, AudioOutput) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="Actually I want to ask about something else entirely"))
            while sum(1 for e in events if isinstance(e, AgentTextDone)) < 1:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.1)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        assert len(session.metrics) == 2
        assert session.metrics[0].interrupted is True
        assert session.metrics[1].interrupted is False
        # Interrupted turns expose the heard position; no acks were sent, so the
        # position is the estimate and the flag says so.
        assert session.metrics[0].heard_bytes is not None
        assert session.metrics[0].heard_bytes >= 0
        assert session.metrics[0].playback_acks_received is False
        assert session.metrics[1].heard_bytes is None


# ---------------------------------------------------------------------------
# Tests: interruption truncation (what the user actually heard)
# ---------------------------------------------------------------------------


class FakePlaybackTracker(PlaybackTracker):
    """Playback tracker with externally controlled position for deterministic tests."""

    def __init__(self) -> None:
        self.emitted_bytes = 0
        self.played = 0
        self.playing = False
        self.interrupt_calls = 0

    def on_audio_emitted(self, num_bytes: int) -> None:
        self.emitted_bytes += num_bytes

    def on_interrupted(self) -> None:
        # Deliberately does not reset ``playing`` — tests control it explicitly.
        self.interrupt_calls += 1

    @property
    def played_bytes(self) -> int:
        return self.played

    @property
    def is_playing(self) -> bool:
        return self.playing


class TestInterruptionTruncation:
    """Invariants under test (voice barge-in / HOLD / CONTINUE):

    * transcript assistant text == heard prefix (or absent if 0 bytes)
    * root.memory last assistant matches that prefix (or both dropped)
    * serializing providers re-save after post-AgentTextDone truncation
    * CONTINUE_TURN: one merged user entry; no stray heard-assistant in
      transcript *or* parent memory
    * interrupt() cancels orphan ``_current_turn_task`` before ``_is_speaking``
    * HOLD expiry must not wipe a refined/re-armed hold
    """

    RESPONSE = "Hello world how are you doing today my friend"
    BARGE_IN = "Actually I want to ask about something else entirely"

    async def _run_barge_in_session(
        self,
        tracker: FakePlaybackTracker,
        *,
        played_bytes: int,
        interrupt_after_done: bool,
        tracing_provider: type | None = None,
    ) -> tuple[VoiceSession, list[VoiceSessionEvent]]:
        """One turn, then a barge-in commit with ``tracker`` reporting ``played_bytes`` heard."""
        # Handler-based model: TestModel(responses=...) picks by assistant-message
        # count in history, which the truncation itself changes (dropping the
        # unheard reply would replay response[0]). The handler advances per call.
        replies = iter([self.RESPONSE, "Second reply", "Third reply"])
        agent_kwargs = {} if tracing_provider is None else {"tracing_provider": tracing_provider}
        agent = Agent(name="t", model=TestModel(handler=lambda _messages: next(replies)), tools=[], **agent_kwargs)
        stt = DelayedMockSTT()
        chunk = b"\x00\x01" * 50  # 100 bytes per chunk
        tts = SlowMockTTS(delay=0.03, chunk=chunk, num_chunks=4) if not interrupt_after_done else MockTTS(chunk=chunk, num_chunks=4)
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic", playback_tracker=tracker)

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="Hello there"))
            if interrupt_after_done:
                while not any(isinstance(e, AgentTextDone) for e in events):
                    await asyncio.sleep(0.01)
            else:
                while not any(isinstance(e, AudioOutput) for e in events):
                    await asyncio.sleep(0.01)
            tracker.playing = True
            tracker.played = played_bytes
            await stt.inject(TranscriptEvent(type="committed", text=self.BARGE_IN))
            while sum(1 for e in events if isinstance(e, AgentTextDone)) < (2 if interrupt_after_done else 1):
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)
        return session, events

    async def test_mid_turn_barge_in_records_heard_prefix(self) -> None:
        tracker = FakePlaybackTracker()
        # 100 bytes per chunk; heard 50 bytes — always a strict, non-empty
        # prefix regardless of how many chunks were emitted before the cancel.
        session, events = await self._run_barge_in_session(
            tracker, played_bytes=50, interrupt_after_done=False
        )

        assistant_entries = [e for e in session.transcript if e.role == "assistant"]
        # First assistant entry is the truncated heard prefix, not the full reply.
        heard = assistant_entries[0].text
        assert heard
        assert heard != self.RESPONSE
        assert self.RESPONSE.startswith(heard)

        interrupted_events = [e for e in events if isinstance(e, SessionInterrupted)]
        assert interrupted_events[0].heard_text == heard

    async def test_mid_turn_barge_in_truncates_memory(self) -> None:
        tracker = FakePlaybackTracker()
        session, _ = await self._run_barge_in_session(
            tracker, played_bytes=50, interrupt_after_done=False
        )
        # The next turn resolved memory from the truncated context: the second
        # turn's run context memory must contain the heard prefix, not the full reply.
        ctx = session._last_run_context
        root = ctx.root_span()
        assistant_msgs = [m for m in root.memory if m.role == "assistant"]
        first_reply_text = assistant_msgs[0].collect_text()
        assert first_reply_text != self.RESPONSE
        assert self.RESPONSE.startswith(first_reply_text)

    async def _stored_barge_in(self, tmp_path, provider_kind: str, *, interrupt_after_done: bool, played_bytes: int):
        """Run a barge-in; return the second turn's context, and the first turn's stored memory,
        output and model call output as messages."""
        from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider
        from timbal.types.message import Message

        if provider_kind == "jsonl":
            provider = JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl")
        else:
            provider = InMemoryTracingProvider
        session, _ = await self._run_barge_in_session(
            FakePlaybackTracker(),
            played_bytes=played_bytes,
            interrupt_after_done=interrupt_after_done,
            tracing_provider=provider,
        )
        second_turn = session._last_run_context
        stored = await provider.get(second_turn)
        root = next(s for s in stored.values() if s.parent_call_id is None)
        llm = next(s for s in stored.values() if s.path.endswith(".llm"))
        memory = [Message.validate(m) for m in root.memory]
        return second_turn, memory, Message.validate(root.output), Message.validate(llm.output)

    @pytest.mark.parametrize("provider_kind", ["jsonl", "in_memory"])
    @pytest.mark.parametrize(("interrupt_after_done", "played_bytes"), [(False, 50), (True, 200)])
    async def test_stored_reply_is_the_heard_prefix(
        self, tmp_path, provider_kind: str, interrupt_after_done: bool, played_bytes: int
    ) -> None:
        """JSONL and platform store the span's dumps, not its live objects: the truncation must
        reach them, or the next turn resolves the full reply the caller never heard. The run's
        output is the heard reply too; the model call's span keeps the full generation, which
        the in-memory provider shows unless the truncation edited the message they share."""
        second_turn, memory, output, llm_output = await self._stored_barge_in(
            tmp_path, provider_kind, interrupt_after_done=interrupt_after_done, played_bytes=played_bytes
        )

        stored_reply = next(m for m in memory if m.role == "assistant")
        resolved_reply = next(m for m in second_turn.root_span().memory if m.role == "assistant")
        for reply in (stored_reply, resolved_reply, output):
            assert reply.collect_text() != self.RESPONSE
            assert self.RESPONSE.startswith(reply.collect_text())
            assert reply.metadata["interrupted"] is True
        assert llm_output.collect_text() == self.RESPONSE

    @pytest.mark.parametrize("provider_kind", ["jsonl", "in_memory"])
    async def test_nothing_heard_stores_an_empty_interrupted_output(self, tmp_path, provider_kind: str) -> None:
        _, memory, output, llm_output = await self._stored_barge_in(
            tmp_path, provider_kind, interrupt_after_done=False, played_bytes=0
        )

        assert [m.role for m in memory] == ["user"]
        assert output.collect_text() == ""
        assert output.metadata["interrupted"] is True
        assert llm_output.collect_text() == self.RESPONSE

    async def test_nothing_heard_drops_assistant_from_memory_and_transcript(self) -> None:
        tracker = FakePlaybackTracker()
        session, events = await self._run_barge_in_session(
            tracker, played_bytes=0, interrupt_after_done=False
        )
        # Nothing was heard: no truncated transcript entry for the first reply.
        assistant_entries = [e for e in session.transcript if e.role == "assistant"]
        assert all(e.text != self.RESPONSE and not self.RESPONSE.startswith(e.text) for e in assistant_entries)

        ctx = session._last_run_context
        root = ctx.root_span()
        assistant_msgs = [m for m in root.memory if m.role == "assistant"]
        # Only the second turn's reply may be in memory.
        assert all(not self.RESPONSE.startswith(m.collect_text() or "x") for m in assistant_msgs)

        interrupted_events = [e for e in events if isinstance(e, SessionInterrupted)]
        assert interrupted_events[0].heard_text is None or interrupted_events[0].heard_text == ""

    async def test_completed_turn_barge_in_rewrites_committed_entry(self) -> None:
        tracker = FakePlaybackTracker()
        session, _ = await self._run_barge_in_session(
            tracker, played_bytes=200, interrupt_after_done=True
        )
        assistant_entries = [e for e in session.transcript if e.role == "assistant"]
        heard = assistant_entries[0].text
        assert heard != self.RESPONSE
        assert self.RESPONSE.startswith(heard)
        # Second turn's reply is intact.
        assert assistant_entries[1].text == "Second reply"

    @pytest.mark.parametrize("producer", ["speech", "turn"])
    async def test_interrupt_discards_final_audio_from_a_cancelling_producer(self, producer: str) -> None:
        agent = Agent(name="t", model=TestModel(responses=["ok"]))
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic")
        session._is_speaking = True
        started = asyncio.Event()

        async def speak() -> None:
            await session._emit(AudioOutput(data=b"queued"))
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                assert session._event_queue.empty()
                await session._emit(AgentTextDone(text="done"))
                await session._emit(AudioOutput(data=b"late"))

        if producer == "speech":
            session._speech.start(speak())
        else:
            session._current_turn_task = asyncio.create_task(speak())
        await started.wait()
        await session.interrupt()
        assert isinstance(session._event_queue.get_nowait(), AgentTextDone)
        assert isinstance(session._event_queue.get_nowait(), SessionInterrupted)
        assert session._event_queue.empty()

    async def test_interrupt_drops_queued_audio_before_interrupted_event(self) -> None:
        """TTS can enqueue far more AudioOutput than the WS drains. Barge-in must
        not wait behind that backlog or long replies keep playing after interrupt."""
        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic")
        await session._emit(AudioOutput(data=b"\x00" * 64))
        await session._emit(AudioOutput(data=b"\x01" * 64))
        await session._emit(AgentTextDone(text="already spoken"))
        await session._emit(AudioOutput(data=b"\x02" * 64))
        dropped = session._drop_queued_audio_output()
        assert dropped == 3
        remaining: list[VoiceSessionEvent] = []
        while True:
            try:
                remaining.append(session._event_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        assert len(remaining) == 1
        assert isinstance(remaining[0], AgentTextDone)

    async def test_interrupt_drops_queued_audio_as_the_line_is_cleared(self) -> None:
        """The transport keeps reading events while interrupt() waits for its TTS tasks to stop. Audio
        still queued then would go out after the transport's clear and fade, at full volume."""
        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic")
        await session._emit(AudioOutput(data=b"\x00" * 64))
        await session._emit(AudioOutput(data=b"\x01" * 64))
        queued_while_stopping: list[int] = []

        async def tts() -> None:
            try:
                await asyncio.sleep(10)
            finally:
                queue = list(session._event_queue._queue)  # type: ignore[attr-defined]
                queued_while_stopping.append(sum(isinstance(e, AudioOutput) for e in queue))

        task = asyncio.create_task(tts())
        await asyncio.sleep(0)
        session._speech.tasks.add(task)
        session._is_speaking = True
        await session.interrupt()
        assert queued_while_stopping == [0]

    async def test_completed_turn_barge_in_resaves_serialized_trace(self) -> None:
        """Regression: interrupt() after AgentTextDone must re-persist the
        truncated memory. Serializing providers already saved the full reply in
        the turn's finally; without a re-save the stored snapshot stays wrong
        even though session_transcript / live memory are truncated."""
        from copy import deepcopy

        from timbal.state.tracing.providers import InMemoryTracingProvider

        class SnapshotProvider(InMemoryTracingProvider):
            """Capture a deep copy on each store — mimics jsonl/platform."""

            _snapshots: dict = {}

            @classmethod
            async def _store(cls, run_context) -> None:
                await super()._store(run_context)
                cls._snapshots[run_context.id] = deepcopy(run_context._trace)

        SnapshotProvider._snapshots = {}
        SnapshotProvider._storage = {}

        tracker = FakePlaybackTracker()
        replies = iter([self.RESPONSE, "Second reply"])
        agent = Agent(
            name="t",
            model=TestModel(handler=lambda _messages: next(replies)),
            tools=[],
            tracing_provider=SnapshotProvider,
        )
        stt = DelayedMockSTT()
        tts = MockTTS(chunk=b"\x00\x01" * 50, num_chunks=4)
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic", playback_tracker=tracker)

        events: list[VoiceSessionEvent] = []
        first_run_id: str | None = None

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            nonlocal first_run_id
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="Hello there"))
            while not any(isinstance(e, AgentTextDone) for e in events):
                await asyncio.sleep(0.01)
            # AgentTextDone is emitted *before* ``_run_turn``'s finally assigns
            # ``_last_run_context``. Wait for that — this test covers the
            # post-finalize barge-in path (turn task done, audio still "playing").
            while session._last_run_context is None:
                await asyncio.sleep(0.01)
            first_run_id = session._last_run_context.id
            tracker.playing = True
            tracker.played = 200  # half of 400 emitted bytes
            await stt.inject(TranscriptEvent(type="committed", text=self.BARGE_IN))
            while sum(1 for e in events if isinstance(e, AgentTextDone)) < 2:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        assert first_run_id is not None
        snap = SnapshotProvider._snapshots.get(first_run_id)
        assert snap is not None
        # Find the root span memory in the serialized snapshot.
        root = next(s for s in snap.values() if getattr(s, "path", None) and "." not in s.path)
        memory = root.memory or []
        assistant_texts = [
            m.collect_text() for m in memory if getattr(m, "role", None) == "assistant"
        ]
        assert assistant_texts, "expected truncated assistant message in stored trace"
        heard = assistant_texts[0]
        assert heard != self.RESPONSE
        assert self.RESPONSE.startswith(heard)

    async def test_barge_in_during_final_tts_wait_rewrites_not_appends(self) -> None:
        """Regression: ``_await_tts_chain`` swallows the cancellation of TTS
        tasks, so a barge-in landing while the turn sits in the *final*
        pre-commit wait lets the turn resume and commit the full reply with
        ``_cancel_turn`` already set. The finally's truncation must then
        rewrite the committed entry in place — append mode would leave the
        full entry plus a duplicate heard-prefix entry. TestModel never
        streams deltas (no pending tail segment), so the window is simulated
        with a held fake TTS task registered in ``_speech.tasks``."""

        class _RaceSession(VoiceSession):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._chain_calls = 0
                self.holding = asyncio.Event()

            async def _await_tts_chain(self) -> None:
                await super()._await_tts_chain()
                self._chain_calls += 1
                # Call 1 drains TTS after the llm OUTPUT event; call 2 is the
                # final wait right before the transcript commit — hold a fake
                # pending segment there until interrupt() cancels it.
                if self._turn_index == 1 and self._chain_calls == 2:
                    waiter = asyncio.ensure_future(asyncio.Event().wait())
                    self._speech.tasks.add(waiter)
                    self.holding.set()
                    try:
                        await waiter
                    except (asyncio.CancelledError, Exception):
                        pass

        tracker = FakePlaybackTracker()
        replies = iter([self.RESPONSE, "Second reply"])
        agent = Agent(name="t", model=TestModel(handler=lambda _messages: next(replies)), tools=[])
        stt = DelayedMockSTT()
        tts = MockTTS(chunk=b"\x00\x01" * 50, num_chunks=4)
        session = _RaceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic", playback_tracker=tracker)

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="Hello there"))
            await asyncio.wait_for(session.holding.wait(), timeout=5)
            tracker.playing = True
            tracker.played = 200  # half of the 400 emitted bytes
            await stt.inject(TranscriptEvent(type="committed", text=self.BARGE_IN))
            while not any(isinstance(e, AgentTextDone) and e.text == "Second reply" for e in events):
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        assistant_entries = [e for e in session.transcript if e.role == "assistant"]
        # Exactly one entry for the first reply (rewritten in place) — append
        # mode would produce two (full + heard prefix).
        assert len(assistant_entries) == 2
        heard = assistant_entries[0].text
        assert heard != self.RESPONSE
        assert self.RESPONSE.startswith(heard)
        assert assistant_entries[1].text == "Second reply"

    async def test_barge_in_during_completed_turn_finally_still_truncates(self) -> None:
        """Regression (Windows CI): the barge-in can land while the *finished*
        turn's finally is still persisting the trace. The task is not done()
        yet, so interrupt() cancels it (swallowed by the shielded aclose/save)
        and the old ``elif _turn_finalized_ok`` branch never ran — no
        truncation at all. A slow tracing provider makes the window
        deterministic."""
        from timbal.state.tracing.providers import InMemoryTracingProvider

        class SlowSaveProvider(InMemoryTracingProvider):
            _storage = {}

            @classmethod
            async def _store(cls, run_context) -> None:
                await asyncio.sleep(0.15)
                cls._storage[run_context.id] = run_context._trace

        tracker = FakePlaybackTracker()
        agent = Agent(
            name="t",
            model=TestModel(responses=[self.RESPONSE, "Second reply"]),
            tools=[],
            tracing_provider=SlowSaveProvider,
        )
        stt = DelayedMockSTT()
        tts = MockTTS(chunk=b"\x00\x01" * 50, num_chunks=4)
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic", playback_tracker=tracker)

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="Hello there"))
            # AgentTextDone is emitted *before* the turn's finally re-saves the
            # trace (0.15s sleep) — inject the barge-in inside that window so
            # interrupt() sees a finalized turn whose task is not done() yet.
            while not any(isinstance(e, AgentTextDone) for e in events):
                await asyncio.sleep(0.005)
            tracker.playing = True
            tracker.played = 200  # half of the 400 emitted bytes
            await stt.inject(TranscriptEvent(type="committed", text=self.BARGE_IN))
            while sum(1 for e in events if isinstance(e, AgentTextDone)) < 2:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        assistant_entries = [e for e in session.transcript if e.role == "assistant"]
        heard = assistant_entries[0].text
        assert heard != self.RESPONSE
        assert self.RESPONSE.startswith(heard)
        assert assistant_entries[1].text == "Second reply"

    @pytest.mark.parametrize("provider_kind", ["in_memory", "jsonl"])
    async def test_continuation_with_heard_audio_merges_user_entry(self, tmp_path, provider_kind: str) -> None:
        """Regression: on CONTINUE_TURN, interrupt() runs before the transcript
        merge, and the aborted fragment turn's truncation can append a heard
        assistant entry. The old merge only replaced the last entry when it was
        ``user``, so it appended a *second* user line and left the spurious
        assistant fragment between them. JSONL stores the memory dump, which the
        cleanup must re-serialize, or the merged turn still sees the fragment."""
        from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider
        from timbal.voice.turn_detection import (
            CommitAction,
            CommitDecision,
            PartialDecision,
            TurnDetector,
        )

        class _ScriptedDetector(TurnDetector):
            def __init__(self, decisions: list[CommitDecision]) -> None:
                self._decisions = list(decisions)

            async def on_partial(self, text, state):  # noqa: ARG002
                return PartialDecision.IGNORE

            async def on_committed(self, text, state):  # noqa: ARG002
                return self._decisions.pop(0)

        fragment = "hello can"
        combined = "hello can you help me with something"
        detector = _ScriptedDetector(
            [
                CommitDecision(action=CommitAction.NEW_TURN, text=fragment, reason="test"),
                CommitDecision(action=CommitAction.CONTINUE_TURN, text=combined, reason="test"),
            ]
        )
        tracker = FakePlaybackTracker()
        # Handler (not responses=): CONTINUE memory cleanup drops the fragment
        # assistant message, so assistant-count-based TestModel would replay
        # response[0] for the merged turn.
        replies = iter([self.RESPONSE, "Second reply"])
        seen_messages: list[list] = []

        def _handler(messages) -> str:
            seen_messages.append(list(messages))
            return next(replies)

        provider = (
            JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl")
            if provider_kind == "jsonl"
            else InMemoryTracingProvider
        )
        agent = Agent(name="t", model=TestModel(handler=_handler), tools=[], tracing_provider=provider)
        stt = DelayedMockSTT()
        tts = SlowMockTTS(delay=0.03, chunk=b"\x00\x01" * 50, num_chunks=4)
        session = VoiceSession(
            agent=agent, stt=stt, tts=tts, turn_detector=detector, playback_tracker=tracker
        )

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text=fragment))
            while not any(isinstance(e, AudioOutput) for e in events):
                await asyncio.sleep(0.01)
            # Part of the fragment reply was heard when the user keeps talking.
            tracker.playing = True
            tracker.played = 50
            await stt.inject(TranscriptEvent(type="committed", text=combined))
            while not any(isinstance(e, AgentTextDone) for e in events):
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        # One merged user entry, one assistant reply — no duplicate user line,
        # no stray assistant fragment in between.
        assert [e.role for e in session.transcript] == ["user", "assistant"]
        assert session.transcript[0].text == combined
        assert session.transcript[1].text == "Second reply"
        committed = [e for e in events if isinstance(e, TranscriptCommitted)]
        assert len(committed) == 2
        assert committed[0].replace is False
        assert committed[0].text == fragment
        assert committed[1].replace is True
        assert committed[1].text == combined
        # The merged turn's LLM input must contain the combined utterance
        # exactly once — the old memory *rewrite* (instead of pop) left it in
        # both the parent memory and the new prompt.
        merged_input = seen_messages[-1]
        user_texts = [m.collect_text() for m in merged_input if m.role == "user"]
        assert user_texts.count(combined) == 1, user_texts
        # Nor the fragment, nor its heard reply: the cleanup dropped both.
        assert [(m.role, m.collect_text()) for m in merged_input] == [("user", combined)]

    async def test_align_continue_memory_drops_heard_assistant(self) -> None:
        """Unit: CONTINUE cleanup must pop assistant:heard AND the fragment user
        entry — the merged turn re-sends the combined text as its prompt, so a
        rewritten (instead of popped) user entry ends up in the LLM input twice."""
        from timbal.state.context import RunContext
        from timbal.state.tracing.span import Span
        from timbal.types.content import TextContent
        from timbal.types.message import Message

        agent = Agent(name="t", model=TestModel(responses=["x"]), tools=[])
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic")
        ctx = RunContext(tracing_provider=None, platform_config=None)
        root = Span(
            path="t",
            call_id="c1",
            parent_call_id=None,
            t0=0,
            memory=[
                Message(role="user", content=[TextContent(text="hello can")]),
                Message(role="assistant", content=[TextContent(text="Hello wor")]),
            ],
        )
        ctx._trace[root.call_id] = root
        session._last_run_context = ctx

        await session._align_continue_memory(fragment_user_text="hello can")
        assert root.memory == []

    async def test_hold_during_tts_does_not_truncate_reply(self) -> None:
        """HOLD while the client is still playing must defer — not amputate the
        greeting for an echo-ish fragment (session log: Hello! How can I…)."""

        class _HoldThenExpire(TurnDetector):
            async def on_partial(self, text, state):  # noqa: ARG002
                return PartialDecision.IGNORE

            async def on_committed(self, text, state):  # noqa: ARG002
                if state.holding:
                    return CommitDecision(action=CommitAction.NEW_TURN, text=text, reason="hold_supersede")
                return CommitDecision(
                    action=CommitAction.HOLD,
                    text=text,
                    reason="audio_hold",
                    hold_timeout_secs=0.15,
                )

        tracker = FakePlaybackTracker()
        agent = Agent(name="t", model=TestModel(responses=[self.RESPONSE, "Second"]), tools=[])
        stt = DelayedMockSTT()
        tts = SlowMockTTS(delay=0.02, chunk=b"\x00\x01" * 50, num_chunks=4)
        session = VoiceSession(
            agent=agent,
            stt=stt,
            tts=tts,
            turn_detector=_HoldThenExpire(),
            playback_tracker=tracker,
        )
        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="Julia."))
            while not any(isinstance(e, AgentTextDone) for e in events):
                await asyncio.sleep(0.01)
            # Client still has queued TTS — HOLD must not emit interrupt/truncate.
            tracker.playing = True
            tracker.played = 80
            await stt.inject(TranscriptEvent(type="committed", text="Hello, hello."))
            await asyncio.sleep(0.05)
            interrupts = [e for e in events if isinstance(e, SessionInterrupted)]
            assert interrupts == [], "HOLD during TTS must not interrupt"
            # Full reply still in transcript (not truncated to a heard prefix).
            assistants = [e for e in session.transcript if e.role == "assistant"]
            assert assistants and assistants[0].text == self.RESPONSE
            tracker.playing = False
            # Let hold expire → turn for the held fragment.
            for _ in range(200):
                if sum(1 for e in events if isinstance(e, AgentTextDone)) >= 2:
                    break
                await asyncio.sleep(0.01)
            else:
                raise AssertionError("second turn never finished after hold expiry")
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)
        assert sum(1 for e in events if isinstance(e, AgentTextDone)) >= 2
        # First assistant entry survived the HOLD (may later be joined by turn 2).
        assert session.transcript[1].role == "assistant"
        assert session.transcript[1].text == self.RESPONSE

    async def test_interrupt_cancels_orphan_turn_before_speaking(self) -> None:
        """``interrupt()`` must cancel a scheduled turn even if ``_is_speaking``
        is still False — otherwise HOLD expiry / commit races double-run agents."""
        gate = asyncio.Event()

        class _GatedSession(VoiceSession):
            async def _run_turn(self, user_text: str) -> None:
                await gate.wait()
                await super()._run_turn(user_text)

        agent = Agent(name="t", model=TestModel(responses=["should not speak", "ok"]), tools=[])
        stt = DelayedMockSTT()
        session = _GatedSession(agent=agent, stt=stt, tts=MockTTS(), turn_detector="heuristic")
        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="Hello there"))
            # Wait until the turn task exists but has not set _is_speaking yet.
            for _ in range(100):
                task = session._current_turn_task
                if task is not None and not task.done() and not session._is_speaking:
                    break
                await asyncio.sleep(0.01)
            else:
                raise AssertionError("orphan turn never scheduled")
            assert session._assistant_active is False
            await session.interrupt()
            assert session._current_turn_task is None or session._current_turn_task.done()
            gate.set()  # would let the orphan proceed if cancel failed
            await asyncio.sleep(0.05)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=5)
        assert not any(isinstance(e, AgentTextDone) for e in events)

    async def test_close_does_not_truncate_completed_turn(self) -> None:
        tracker = FakePlaybackTracker()
        agent = Agent(name="t", model=TestModel(responses=[self.RESPONSE]), tools=[])
        stt = MockSTT(script=[TranscriptEvent(type="committed", text="Hello there, how are you doing?")])
        tts = MockTTS(chunk=b"\x00\x01" * 50, num_chunks=4)
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic", playback_tracker=tracker)
        # Simulate audio still playing (and only partially heard) at close time:
        # close() must NOT rewrite the committed transcript entry.
        tracker.playing = True
        tracker.played = 200
        await _collect_events(session)

        assistant_entries = [e for e in session.transcript if e.role == "assistant"]
        assert assistant_entries[0].text == self.RESPONSE


# ---------------------------------------------------------------------------
# Tests: STT/TTS providers are closed
# ---------------------------------------------------------------------------


class TestResumedTailMemory:
    """A resumed tail is heard: the next turn's history holds the reply through it.

    Invariant: after a barge-in, the interrupted reply in memory (live, and as stored) is everything the
    caller heard of it, the resumed tail included, and no more. A barge-in over the tail cuts it there.
    """

    RESPONSE = "Hello world how are you doing today my friend"
    TAIL_BYTES = 400  # MockTTS below: 4 chunks of 100 bytes per synthesized line

    async def _resume(
        self,
        tmp_path: Path,
        provider_kind: str,
        *,
        resume_played: int | None,
        ack: str | None = "Yeah.",
    ) -> tuple[VoiceSession, list[VoiceSessionEvent], list[list], str, str]:
        """Interrupt a half-heard reply, optionally resume and interrupt again, then make a new request.

        An empty commit and a spoken acknowledgement both resume the tail. None skips the acknowledgement.

        Returns the session, its events, every model call's messages, the first heard prefix and the tail.
        """
        from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider

        provider = (
            JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl")
            if provider_kind == "jsonl"
            else InMemoryTracingProvider
        )
        calls: list[list] = []
        replies = iter([self.RESPONSE, "Second reply"])

        def handler(messages: list) -> str:
            calls.append(list(messages))
            return next(replies)

        agent = Agent(name="t", model=TestModel(handler=handler), tools=[], tracing_provider=provider)
        stt = DelayedMockSTT()
        tracker = FakePlaybackTracker()
        tts = MockTTS(chunk=b"\x00\x01" * 50, num_chunks=4)
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic", playback_tracker=tracker)
        events: list[VoiceSessionEvent] = []
        seen: dict[str, str] = {}

        def done() -> int:
            return sum(1 for e in events if isinstance(e, AgentTextDone))

        async def until(predicate) -> None:
            deadline = asyncio.get_running_loop().time() + 5.0
            while not predicate():
                assert asyncio.get_running_loop().time() < deadline, "condition not met"
                await asyncio.sleep(0.01)

        async def _drive() -> None:
            await until(lambda: any(isinstance(e, SessionStarted) for e in events))
            await stt.inject(TranscriptEvent(type="committed", text="Hello there"))
            # The reply is finished and its turn over: the barge-in is over buffered audio.
            await until(
                lambda: done() == 1 and (session._current_turn_task is None or session._current_turn_task.done())
            )
            tracker.playing, tracker.played = True, 200
            await session.interrupt()
            tracker.playing = False
            assert session._unheard_tail.resumable
            seen["heard"] = session.transcript[-1].text
            seen["tail"] = session._unheard_tail.text
            baseline = tracker.played
            if ack is not None:
                await stt.inject(TranscriptEvent(type="committed", text=ack))
                await until(lambda: done() == 2)
            if resume_played is not None:
                tracker.playing, tracker.played = True, baseline + resume_played
                await session.interrupt()
                tracker.playing = False
            await stt.inject(TranscriptEvent(type="committed", text="And then what?"))
            await until(lambda: done() == (3 if ack is not None else 2))
            await stt.finish()

        async def _no_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _run() -> None:
            async with aclosing(session.run(_no_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await asyncio.wait_for(driver, timeout=5.0)

        await asyncio.wait_for(_run(), timeout=10)
        return session, events, calls, seen["heard"], seen["tail"]

    @staticmethod
    def _replies(messages: list) -> list[str]:
        return [m.collect_text() for m in messages if m.role == "assistant"]

    async def _cut_reply(self, reply: str, tts: MockTTS) -> tuple[VoiceSession, FakePlaybackTracker, list[list]]:
        from timbal.state.tracing.providers import InMemoryTracingProvider

        calls: list[list] = []

        def handler(messages: list) -> str:
            calls.append(list(messages))
            return reply if len(calls) == 1 else "Bye."

        agent = Agent(name="t", model=TestModel(handler=handler), tools=[], tracing_provider=InMemoryTracingProvider)
        tracker = FakePlaybackTracker()
        session = VoiceSession(agent, DelayedMockSTT(), tts, turn_detector="heuristic", playback_tracker=tracker)
        session.started_at = time.time()
        await asyncio.create_task(session._run_turn("Where is it?"))
        tracker.playing, tracker.played = True, 128
        await session.interrupt()
        tracker.playing = False
        return session, tracker, calls

    @pytest.mark.parametrize(
        ("reply", "tail"),
        [
            ("Checking.123456789012 Your order has shipped.", "Your order has shipped."),
            ("**Checking.** Your order has shipped.", "Your order has shipped."),
            ("Checking. 1. Your order has shipped.", "1. Your order has shipped."),
        ],
    )
    async def test_replay_of_cleaned_speech_keeps_the_same_words_on_a_second_cut(self, reply: str, tail: str) -> None:
        tts = MockTTS(chunk=b"\x00\x01" * 50, num_chunks=4)
        session, tracker, _ = await self._cut_reply(reply, tts)
        assert session.transcript[-1].text == "Checking."
        assert session._queue_unheard_tail()
        await session._speech.tail
        assert tts.synthesized_texts == [f"Checking. {tail}", tail]
        root = session._last_run_context.root_span()
        assert root.output.collect_text() == reply
        tracker.playing = True
        tracker.played += self.TAIL_BYTES // 2
        await session.interrupt()
        prefix = map_played_bytes_to_text([(tail, self.TAIL_BYTES)], self.TAIL_BYTES // 2)
        assert self._replies(root.memory) == [f"Checking. {prefix}"]
        assert root.output.collect_text() == f"Checking. {prefix}"

    @pytest.mark.parametrize(
        ("frames", "played", "heard"), [(0, 0, ""), (1, 0, ""), (1, 100, "Your"), (3, 300, "Your order has")]
    )
    @pytest.mark.parametrize("ack", ["", "Yeah."], ids=["empty", "spoken"])
    @pytest.mark.parametrize("typed", [True, False], ids=["typed_request", "spoken_request"])
    async def test_request_stops_pending_replay_before_the_next_reply(
        self, frames: int, played: int, heard: str, ack: str, typed: bool
    ) -> None:
        blocked, release, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class PausingTTS(MockTTS):
            async def synthesize(self, text: str) -> AsyncIterator[bytes]:
                remaining = frames
                async for frame in super().synthesize(text):
                    if text == "Your order has shipped." and remaining == 0:
                        blocked.set()
                        try:
                            await release.wait()
                        finally:
                            stopped.set()
                    yield frame
                    remaining -= 1

        tts = PausingTTS(chunk=b"\x00\x01" * 50, num_chunks=4)
        session, tracker, calls = await self._cut_reply("Checking. Your order has shipped.", tts)
        listener = asyncio.create_task(session._process_stt_events())
        try:
            await session.stt.inject(TranscriptEvent(type="committed", text=ack))
            await asyncio.wait_for(blocked.wait(), timeout=3)
            tracker.played += played
            tracker.playing = played < frames * 100
            if typed:
                assert await asyncio.wait_for(session.submit_user_text("Who sent it?"), timeout=3)
            else:
                await session.stt.inject(TranscriptEvent(type="committed", text="Who sent it?"))
            # The next request must cancel synthesis without waiting for the provider to unblock.
            await asyncio.wait_for(stopped.wait(), timeout=3)
        finally:
            release.set()
            tracker.playing = False
            await session.stt.finish()
            await asyncio.wait_for(listener, timeout=3)

        assert self._replies(calls[1]) == [f"Checking. {heard}".rstrip()]
        expected = ["Checking.", heard, "Bye."] if heard else ["Checking.", "Bye."]
        assert [e.text for e in session.transcript if e.role == "assistant"] == expected
        events = []
        while not session._event_queue.empty():
            events.append(session._event_queue.get_nowait())
        assert sum(len(e.data) for e in events if isinstance(e, AudioOutput)) == self.TAIL_BYTES
        assert [e.text for e in events if isinstance(e, AgentTextDone)][-2:] == [heard, "Bye."]

    @pytest.mark.parametrize(("frames", "failed", "prefix"), [(0, True, ""), (0, False, ""), (1, True, "Your")])
    async def test_incomplete_replay_keeps_only_the_audio_delivered(
        self, frames: int, failed: bool, prefix: str
    ) -> None:
        class IncompleteTTS(MockTTS):
            async def synthesize(self, text: str) -> AsyncIterator[bytes]:
                if text == "Your order has shipped.":
                    for _ in range(frames):
                        yield self._chunk
                    if failed:
                        raise RuntimeError("replay failed")
                    return
                async for frame in super().synthesize(text):
                    yield frame

        tts = IncompleteTTS(chunk=b"\x00\x01" * 50, num_chunks=4)
        session, tracker, calls = await self._cut_reply("Checking. Your order has shipped.", tts)
        await session._begin_user_turn("Yeah.", replace_user_entry=False)
        await session._speech.wait_for(session._speech.tail)
        tracker.played += frames * 100
        events = []
        while not session._event_queue.empty():
            events.append(session._event_queue.get_nowait())
        assert any(isinstance(e, SessionError) for e in events) is failed
        assert [e.text for e in events if isinstance(e, AgentTextDone)][-1] == prefix
        expected_lines = ["Checking.", prefix] if prefix else ["Checking."]
        assert [e.text for e in session.transcript if e.role == "assistant"] == expected_lines
        expected = f"Checking. {prefix}".rstrip()
        assert session._last_run_context.root_span().output.collect_text() == expected
        assert await session.submit_user_text("Who sent it?")
        await session._current_turn_task
        assert self._replies(calls[1]) == [expected]

    async def test_request_before_replay_starts_leaves_the_previous_caption_alone(self) -> None:
        tts = MockTTS(chunk=b"\x00\x01" * 50, num_chunks=4)
        session, _, calls = await self._cut_reply("Checking. Your order has shipped.", tts)
        assert session._queue_unheard_tail()
        assert await session.submit_user_text("Who sent it?")
        await session._current_turn_task
        cuts = []
        while not session._event_queue.empty():
            event = session._event_queue.get_nowait()
            if isinstance(event, SessionInterrupted):
                cuts.append(event.heard_text)
        # No delta opened a new caption. An empty string would erase the first cut.
        assert cuts == ["Checking.", None]
        assert self._replies(calls[1]) == ["Checking."]

    async def test_last_commit_drains_replay_when_transcription_ends(self) -> None:
        tts = MockTTS(chunk=b"\x00\x01" * 50, num_chunks=4)
        reply = "Checking. Your order has shipped."
        session, tracker, _ = await self._cut_reply(reply, tts)
        await session.stt.inject(TranscriptEvent(type="committed", text=""))
        await session.stt.finish()
        await session._process_stt_events()
        assert tracker.emitted_bytes == 2 * self.TAIL_BYTES
        assert session._last_run_context.root_span().output.collect_text() == reply

    @pytest.mark.parametrize("provider_kind", ["jsonl", "in_memory"])
    @pytest.mark.parametrize("ack", ["Yeah.", ""], ids=["spoken", "empty"])
    async def test_the_next_turn_remembers_the_resumed_tail(self, tmp_path, provider_kind: str, ack: str) -> None:
        session, events, calls, heard, tail = await self._resume(tmp_path, provider_kind, resume_played=None, ack=ack)
        assert heard and tail
        # The synthesizer can receive the tail even when cancellation drops every audio frame.
        cut = next(i for i, event in enumerate(events) if isinstance(event, SessionInterrupted))
        end = next(i for i, event in enumerate(events) if i > cut and isinstance(event, AgentTextDone))
        assert sum(len(event.data) for event in events[cut:end] if isinstance(event, AudioOutput)) == self.TAIL_BYTES
        assert len(calls) == 2
        assert self._replies(calls[1]) == [self.RESPONSE]
        assert [e.text for e in session.transcript if e.role == "assistant"][:2] == [heard, tail]

    @pytest.mark.parametrize("provider_kind", ["jsonl", "in_memory"])
    async def test_a_resumed_tail_cut_again_keeps_what_was_heard_of_it(self, tmp_path, provider_kind: str) -> None:
        session, events, calls, heard, tail = await self._resume(
            tmp_path, provider_kind, resume_played=self.TAIL_BYTES // 2
        )
        heard_tail = map_played_bytes_to_text([(tail, self.TAIL_BYTES)], self.TAIL_BYTES // 2)
        assert heard_tail and heard_tail != tail
        assert self._replies(calls[1]) == [f"{heard} {heard_tail}"]
        assert [e.text for e in session.transcript if e.role == "assistant"][:2] == [heard, heard_tail]
        assert [e.heard_text for e in events if isinstance(e, SessionInterrupted)][1] == heard_tail

    @pytest.mark.parametrize("provider_kind", ["jsonl", "in_memory"])
    async def test_a_resumed_tail_cut_before_a_word_of_it_leaves_the_first_cut(
        self, tmp_path, provider_kind: str
    ) -> None:
        session, _events, calls, heard, tail = await self._resume(tmp_path, provider_kind, resume_played=0)
        assert self._replies(calls[1]) == [heard]
        assert tail not in [e.text for e in session.transcript]

    @pytest.mark.parametrize("provider_kind", ["jsonl", "in_memory"])
    async def test_a_request_instead_of_an_ack_leaves_the_tail_unsaid(self, tmp_path, provider_kind: str) -> None:
        # Guard: no ack, no resume. The history holds the heard start and nothing of the tail.
        session, _events, calls, heard, tail = await self._resume(
            tmp_path, provider_kind, resume_played=None, ack=None
        )
        assert self._replies(calls[1]) == [heard]
        assert tail not in [e.text for e in session.transcript]

    @pytest.mark.parametrize("provider_kind", ["jsonl", "in_memory"])
    async def test_a_barge_in_after_the_tail_was_heard_keeps_all_of_it(self, tmp_path, provider_kind: str) -> None:
        # Guard: the tail had played to its end, so the barge-in cuts nothing of it.
        session, events, calls, heard, tail = await self._resume(tmp_path, provider_kind, resume_played=self.TAIL_BYTES)
        assert self._replies(calls[1]) == [self.RESPONSE]
        assert [e.text for e in session.transcript if e.role == "assistant"][:2] == [heard, tail]
        assert [e.heard_text for e in events if isinstance(e, SessionInterrupted)][1] is None


# ---------------------------------------------------------------------------
# Tests: STT/TTS providers are closed
# ---------------------------------------------------------------------------


class TestCloseCommitRace:
    """close() landing while a slow detector decision is in flight must not
    start a new agent turn (the server closes the session the instant the
    client disconnects; local audio EOU can hold ``on_committed`` for a while)."""

    def _make(self, detector) -> tuple[VoiceSession, TestModel]:
        model = TestModel(responses=["should never run"])
        agent = Agent(name="t", model=model, tools=[])
        session = VoiceSession(
            agent=agent, stt=MockSTT(script=[]), tts=MockTTS(), turn_detector=detector
        )
        return session, model

    async def test_slow_detector_commit_does_not_start_turn_after_close(self) -> None:
        from timbal.voice.turn_detection import (
            CommitAction,
            CommitDecision,
            PartialDecision,
            TurnDetector,
        )

        gate = asyncio.Event()

        class _SlowDetector(TurnDetector):
            async def on_partial(self, text, state):
                return PartialDecision.IGNORE

            async def on_committed(self, text, state):
                await gate.wait()  # e.g. Smart Turn inference on the executor
                return CommitDecision(action=CommitAction.NEW_TURN, text=text, reason="test")

        session, model = self._make(_SlowDetector())

        task = asyncio.create_task(session._handle_committed("hello there"))
        await asyncio.sleep(0.01)  # detector is now mid-decision
        await session.close()  # client disconnected
        gate.set()
        await asyncio.wait_for(task, 2)

        assert session.transcript == []
        assert session._current_turn_task is None
        assert model.call_count == 0

    async def test_commit_after_close_is_dropped_before_detector_runs(self) -> None:
        from timbal.voice.turn_detection import (
            CommitAction,
            CommitDecision,
            PartialDecision,
            TurnDetector,
        )

        calls: list[str] = []

        class _CountingDetector(TurnDetector):
            async def on_partial(self, text, state):
                return PartialDecision.IGNORE

            async def on_committed(self, text, state):
                calls.append(text)
                return CommitDecision(action=CommitAction.NEW_TURN, text=text, reason="test")

        session, model = self._make(_CountingDetector())
        await session.close()
        await session._handle_committed("late commit")

        assert calls == []  # no pointless EOU inference after teardown
        assert session.transcript == []
        assert model.call_count == 0


class TestProviderCleanup:
    async def test_stt_and_tts_closed_after_session(self) -> None:
        session, stt, tts = _make_session(stt_script=[])
        await _collect_events(session)
        await session.close()
        assert stt._closed
        assert tts._closed


class _FakeEndpointer:
    """Stands in for VadEndpointer: scripted speech-energy window."""

    only_initial_silence = False

    def __init__(self, speech_secs: float | None) -> None:
        self.speech_secs = speech_secs

    def speech_secs_in_window(self, window_secs: float) -> float | None:
        return self.speech_secs

    def push(self, chunk: bytes) -> None:
        pass

    def notify_committed(self) -> None:
        pass

    async def close(self) -> None:
        pass


def _arm_vad(session: VoiceSession, endpointer: object | None) -> None:
    """Attach a fake endpointer *and* the evidence flag that gates its use.

    ``_vad_evidence`` is a separate flag set by ``_maybe_start_endpointer``
    only when the detector carries an audio EOU model, because the endpointer
    now also arms for text-only detectors that must not inherit the veto
    behaviours. Assigning ``_endpointer`` alone therefore exercises the
    no-evidence path — which is how three tests here went red unnoticed.
    """
    session._endpointer = endpointer  # type: ignore[assignment]
    session._vad_evidence = endpointer is not None


class TestVadBargeInVeto:
    """STT hallucinates plausible phrases from silence (observed live:
    'Not, not too bad, mate.' while nobody spoke) — they pass every text gate
    but carry no mic energy. Partial barge-ins must be corroborated by the
    local VAD when it's armed."""

    def test_veto_matrix(self) -> None:
        session, _, _ = _make_session()
        # No endpointer (heuristic mode, no Silero) → never veto.
        _arm_vad(session, None)
        assert session._vad_vetoes_barge_in("no stop that") is False
        # VAD armed but unhealthy/starved (None) → no evidence, never veto.
        _arm_vad(session, _FakeEndpointer(None))
        assert session._vad_vetoes_barge_in("no stop that") is False
        # Real speech energy present → allow the barge-in.
        _arm_vad(session, _FakeEndpointer(1.0))
        assert session._vad_vetoes_barge_in("no stop that") is False
        # Armed, healthy, and the mic was silent → hallucination, veto.
        _arm_vad(session, _FakeEndpointer(0.0))
        assert session._vad_vetoes_barge_in("no stop that") is True

    async def _run_barge_in_scenario(self, speech_secs: float | None) -> tuple[VoiceSession, list[VoiceSessionEvent]]:
        agent = Agent(
            name="t",
            model=TestModel(responses=["This is a fairly long reply that keeps on playing for a while."]),
            tools=[],
        )
        stt = DelayedMockSTT()
        tts = SlowMockTTS(delay=0.05, num_chunks=6)
        tracker = FakePlaybackTracker()
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic", playback_tracker=tracker)
        _arm_vad(session, _FakeEndpointer(speech_secs))

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="hi there"))
            while not any(isinstance(e, AudioOutput) for e in events):
                await asyncio.sleep(0.01)
            tracker.playing = True
            # Multi-word partial mid-reply: passes all text gates.
            await stt.inject(TranscriptEvent(type="partial", text="not not too bad mate"))
            await asyncio.sleep(0.15)
            # Playback done — otherwise session close() sees audio_playing and
            # emits its own SessionInterrupted, polluting the assertion.
            tracker.playing = False
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)
        return session, events

    async def test_hallucinated_partial_does_not_interrupt(self) -> None:
        session, events = await self._run_barge_in_scenario(speech_secs=0.0)
        assert not any(isinstance(e, SessionInterrupted) for e in events)
        # Reply survived intact.
        assert session.transcript[-1].role == "assistant"
        assert session.transcript[-1].text == "This is a fairly long reply that keeps on playing for a while."
        # Vetoed barge-in partials must not flash in the playground caption.
        vetoed = [
            e
            for e in events
            if isinstance(e, TranscriptPartial) and "not not too bad" in e.text.lower()
        ]
        assert vetoed == []

    async def test_real_speech_partial_still_interrupts(self) -> None:
        _, events = await self._run_barge_in_scenario(speech_secs=1.0)
        assert any(isinstance(e, SessionInterrupted) for e in events)
        assert any(
            isinstance(e, TranscriptPartial) and "not not too bad" in e.text.lower() for e in events
        )


class TestStreamingTTS:
    """Providers with ``open_stream``: one context per reply, fed incrementally."""

    RESPONSE = "Here is the first sentence of the reply. And here comes a second sentence to force another flush."

    def _session(self, tts: StreamingMockTTS, responses: list[str] | None = None) -> VoiceSession:
        agent = Agent(
            name="t",
            model=TestModel(responses=responses or [self.RESPONSE]),
            tools=[],
        )
        return VoiceSession(
            agent=agent,
            stt=MockSTT(script=[TranscriptEvent(type="committed", text="hi")]),
            tts=tts,
            turn_detector="heuristic",
        )

    async def test_single_stream_per_reply(self) -> None:
        """All flushes of one reply feed the SAME stream (no per-segment
        synthesize → no prosody seam), and the stream is properly ended."""
        tts = StreamingMockTTS(bytes_per_char=10)
        session = self._session(tts)
        events = await _collect_events(session)

        assert tts.synthesize_calls == []
        assert len(tts.streams) == 1
        stream = tts.streams[0]
        assert stream.ended is True
        assert stream.aborted is False
        # Every flushed piece landed in the context, in order, covering the
        # whole reply text.
        assert len(stream.fed) >= 1
        assert "".join(stream.fed) == self.RESPONSE
        # Pump emitted the synthesized bytes as AudioOutput.
        audio_bytes = sum(len(e.data) for e in events if isinstance(e, AudioOutput))
        assert audio_bytes == len(self.RESPONSE) * 10
        assert session.transcript[-1].text == self.RESPONSE
        # Metrics carry the stream accounting.
        metrics = [e.metrics for e in events if isinstance(e, TurnMetricsEvent)]
        assert metrics and metrics[0].audio_bytes == audio_bytes
        assert metrics[0].tts_segments == len(stream.fed)

    async def test_interrupt_aborts_stream(self) -> None:
        """Barge-in must close the streaming context and stop its pump."""
        tts = StreamingMockTTS(bytes_per_char=10, chunk_delay=0.2)
        agent = Agent(name="t", model=TestModel(responses=[self.RESPONSE, "second"]), tools=[])
        stt = DelayedMockSTT()
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic")

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="hi"))
            while not any(isinstance(e, AudioOutput) for e in events):
                await asyncio.sleep(0.01)
            await session.interrupt()
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        assert len(tts.streams) == 1
        assert tts.streams[0].aborted is True
        assert session._speech.stream is None
        assert session._speech.pump is None
        assert any(isinstance(e, SessionInterrupted) for e in events)

    async def test_streaming_tts_feeds_call_recorder(self, tmp_path: Path) -> None:
        """Streaming TTS must call CallRecorder.add_agent.

        ElevenLabs (and any ``open_stream`` provider) goes through
        ``_pump_tts_stream``, not ``_speak``. Skipping add_agent there left
        split recordings as caller-left / silence-right.
        """
        from timbal.voice.recording import CallRecorder

        tts = StreamingMockTTS(bytes_per_char=10)
        recorder = CallRecorder(tmp_path / "call.mp3", sample_rate=16_000, layout="split")
        session = VoiceSession(
            agent=Agent(
                name="t",
                model=TestModel(responses=[self.RESPONSE]),
                tools=[],
            ),
            stt=MockSTT(script=[TranscriptEvent(type="committed", text="hi")]),
            tts=tts,
            recorder=recorder,
            turn_detector="heuristic",
        )
        await _collect_events(session)
        assert recorder._agent_bytes > 0
        assert recorder._closed


# ---------------------------------------------------------------------------
# Tests: hold expiry timing (partial-grace anchor)
# ---------------------------------------------------------------------------


class _AlwaysHoldOnceDetector(TurnDetector):
    """HOLDs the first fresh commit with a fixed short timeout; anything while
    holding supersedes into a NEW_TURN (minimal detector for expiry timing)."""

    def __init__(self, timeout_secs: float) -> None:
        self._timeout_secs = timeout_secs

    async def on_partial(self, text: str, state) -> PartialDecision:
        return PartialDecision.IGNORE

    async def on_committed(self, text: str, state) -> CommitDecision:
        if state.holding:
            return CommitDecision(action=CommitAction.NEW_TURN, text=text, reason="new_turn")
        return CommitDecision(
            action=CommitAction.HOLD, text=text, reason="hold", hold_timeout_secs=self._timeout_secs
        )


class TestHoldExpiryTiming:
    def test_hold_vad_recheck_respects_the_shared_budget(self, monkeypatch):
        from timbal.voice import VadEndpointer

        session, _, _ = _make_session()
        ep = VadEndpointer()
        _arm_vad(session, ep)
        clock = SimpleNamespace(monotonic=lambda: 100.0)
        monkeypatch.setattr("timbal.voice.session.time", clock)
        monkeypatch.setattr("timbal.voice._caller_turn.time", clock)
        monkeypatch.setattr("timbal.voice.endpointing.time", clock)
        ep._started = True
        ep._last_frame_at = 100.0
        ep._recent_speech.extend([99.46, 99.49, 99.52, 99.55])
        assert session._hold_vad_extension(99.0) == 0.1
        session._caller.vad_extension = 0.1
        assert session._hold_vad_extension(99.0) == 0.0
        assert not session._vad_hears_speech_now(99.0)  # hangup still uses the normal window
        ep._recent_speech.extend([99.86, 99.89, 99.92, 99.95])
        session._caller.vad_extension = session.HOLD_VAD_MAX_EXTENSION_SECS - 0.05
        assert session._hold_vad_extension(99.0) == pytest.approx(0.05)
        session._caller.vad_extension = session.HOLD_VAD_MAX_EXTENSION_SECS
        assert session._hold_vad_extension(99.0) == 0.0

    @pytest.mark.parametrize("tick", [0.0, 0.015625])
    @pytest.mark.parametrize(
        ("age", "frames", "timeout", "partial", "expected"),
        [
            (0.445, 4, 0.94, False, [0.1]),  # no new caption, retry just once
            (0.445, 10, 0.94, True, [0.1]),  # a partial arrives during the retry
            (0.445, 3, 0.94, False, []),  # less than 100 ms of speech
            (0.445, 4, 0.40, False, []),  # speech predates this commit
            (0.570, 4, 0.94, False, []),  # speech too old
            (0.240, 4, 0.94, False, [0.5]),  # ordinary resumed speech
        ],
    )
    async def test_hold_expiry_rechecks_recent_speech(self, monkeypatch, tick, age, frames, timeout, partial, expected):
        from timbal.voice import VadEndpointer

        session, _, _ = _make_session()
        ep = VadEndpointer()
        _arm_vad(session, ep)
        now = 100.0 - timeout

        def stamp(t):
            return (t // tick) * tick if tick else t

        clock = SimpleNamespace(monotonic=lambda: stamp(now))
        monkeypatch.setattr("timbal.voice.session.time", clock)
        monkeypatch.setattr("timbal.voice._caller_turn.time", clock)
        monkeypatch.setattr("timbal.voice.endpointing.time", clock)
        waits = []

        async def advance(delay):
            nonlocal now
            assert len(waits) < 4
            waits.append(delay)
            if partial and len(waits) == 2:
                session._caller.partial_at = stamp(now + 0.071)
                session._caller.partial_text = "a room"
            now += delay
            ep._started = True
            ep._last_frame_at = stamp(now)
            if len(waits) == 1:
                ep._recent_speech.extend(stamp(now - age - i * 0.032) for i in reversed(range(frames)))

        monkeypatch.setattr("timbal.voice.session.asyncio", SimpleNamespace(**(vars(asyncio) | {"sleep": advance})))
        monkeypatch.setattr(session, "interrupt", AsyncMock())
        begin_turn = AsyncMock()
        monkeypatch.setattr(session, "_begin_user_turn", begin_turn)
        # On Python 3.11 wait_for can run the entire virtual timer before
        # returning from _arm_hold. Capture the task before yielding to it.
        async with asyncio.timeout(2):
            session._arm_hold("I would like to book", timeout)
            task = session._hold_task
            assert task is not None
            await task
        if partial:
            assert len(waits) == 3
            assert waits[:2] == [timeout, *expected]
            assert waits[2] == pytest.approx(session._hold_partial_grace_secs - 0.029, abs=tick + 1e-6)
        else:
            assert waits == [timeout, *expected]
        begin_turn.assert_awaited_once_with("I would like to book", replace_user_entry=False, segment="")

    async def _run_hold_scenario(
        self,
        *,
        grace_secs: float,
        timeout_secs: float,
        partial_after_commit_delay: float | None,
        run_timeout: float = 10.0,
        endpointer: object | None = None,
    ) -> tuple[float, VoiceSession]:
        """Inject partial→commit (HOLD) and return seconds from commit to turn start."""
        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        stt = DelayedMockSTT()
        tts = MockTTS()
        session = VoiceSession(
            agent=agent, stt=stt, tts=tts, turn_detector=_AlwaysHoldOnceDetector(timeout_secs)
        )
        session._hold_partial_grace_secs = grace_secs
        if endpointer is not None:
            _arm_vad(session, endpointer)

        events: list[VoiceSessionEvent] = []
        elapsed = 0.0

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            nonlocal elapsed
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            # The fragment's own partial precedes its commit (STT ordering).
            await stt.inject(TranscriptEvent(type="partial", text="Thank you"))
            await stt.inject(TranscriptEvent(type="committed", text="Thank you."))
            t0 = asyncio.get_event_loop().time()
            if partial_after_commit_delay is not None:
                await asyncio.sleep(partial_after_commit_delay)
                # User resumed speaking mid-hold.
                await stt.inject(TranscriptEvent(type="partial", text="and one more"))
            while not any(isinstance(e, TranscriptCommitted) for e in events):
                await asyncio.sleep(0.01)
            elapsed = asyncio.get_event_loop().time() - t0
            while not any(isinstance(e, AgentTextDone) for e in events):
                await asyncio.sleep(0.01)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=run_timeout)
        return elapsed, session

    async def test_pre_commit_partial_does_not_stretch_hold(self) -> None:
        """Live bug: every commit is preceded by its own partials, so anchoring
        the grace window on *any* recent partial floored each hold at the grace
        window (~2s) instead of the armed timeout (1.2s tier)."""
        elapsed, session = await self._run_hold_scenario(
            grace_secs=5.0,  # deliberately huge: failure mode is unmissable
            timeout_secs=0.2,
            partial_after_commit_delay=None,
        )
        # A stretched hold takes >= grace_secs (5 s); 4 s leaves a busy runner room above the 0.2 s timeout.
        assert elapsed < 4.0, f"hold expiry took {elapsed:.2f}s — pre-commit partial stretched it"
        assert session.transcript[0].text == "Thank you."

    async def test_post_arm_partial_extends_hold(self) -> None:
        """A partial *after* the hold is armed means the user resumed speaking
        — the expiry must wait out the grace window (no VAD in this harness →
        extension is conservative)."""
        elapsed, _ = await self._run_hold_scenario(
            grace_secs=0.8,
            timeout_secs=0.1,
            partial_after_commit_delay=0.05,
        )
        # Must have waited past the bare timeout into the grace window.
        assert elapsed > 0.5, f"hold expired after only {elapsed:.2f}s despite fresh partial"

    async def test_pre_commit_speech_does_not_stretch_via_vad_lookback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Live bug: Silero's 2s lookback still contains the held utterance, so
        ``not vad_contradicts`` was always true after commit — any late STT
        refinement floored a 0.35s text-complete HOLD at the 2s grace window.
        """

        class _StaleSpeechEP:
            """Reports speech only in wide windows (pre-commit residue)."""

            def speech_secs_in_window(self, window_secs: float) -> float:
                return 0.5 if window_secs >= 1.0 else 0.0

            def notify_committed(self) -> None:
                return None

            async def close(self) -> None:
                return None

        session = VoiceSession(
            agent=Agent(name="t", model=TestModel(responses=["ok"]), tools=[]),
            stt=DelayedMockSTT(),
            tts=MockTTS(),
            turn_detector=_AlwaysHoldOnceDetector(0.2),
        )
        _arm_vad(session, _StaleSpeechEP())
        session._hold_partial_grace_secs = 2.0
        session._caller.arrived_at = 100.0
        session._caller.partial_at = 100.0
        now = 100.0
        sleeps: list[float] = []

        async def advance_clock(delay: float) -> None:
            nonlocal now
            sleeps.append(delay)
            # A late refinement arrives after arming, but the mic is quiet.
            session._caller.partial_at = 100.05
            now += delay
            await asyncio.sleep(0)

        # Measure the timer's decisions, not STT delivery, logging, or agent
        # startup. Patch this module's references without changing the real
        # event loop's clock/sleep (used by wait_for and task scheduling).
        clock = SimpleNamespace(monotonic=lambda: now)
        monkeypatch.setattr("timbal.voice.session.time", clock)
        monkeypatch.setattr("timbal.voice._caller_turn.time", clock)
        monkeypatch.setattr(
            "timbal.voice.session.asyncio",
            SimpleNamespace(**(vars(asyncio) | {"sleep": advance_clock})),
        )
        interrupt = AsyncMock()
        begin_turn = AsyncMock()
        monkeypatch.setattr(session, "interrupt", interrupt)
        monkeypatch.setattr(session, "_begin_user_turn", begin_turn)

        session._arm_hold("Thank you.", 0.2)
        await asyncio.wait_for(session._hold_task, timeout=2.0)

        assert sleeps == [0.2], "pre-commit VAD speech stretched the grace"
        interrupt.assert_awaited_once_with()
        begin_turn.assert_awaited_once_with("Thank you.", replace_user_entry=False, segment="")
        assert session._hold_task is None

    async def test_live_mic_extends_hold_without_any_partial(self) -> None:
        """Measured on ElevenLabs at a 0.3s VAD threshold: an interior pause
        commits the fragment, then the next fragment's audio is in flight for
        over a second before the STT emits a partial for it. Extending only on
        partials loses that race and the hold fires mid-sentence, splitting the
        utterance — so mic energy alone has to be enough.
        """

        class _LiveSpeechEP:
            """Mic is hot *now*; the STT has produced nothing for it yet."""

            def speech_secs_in_window(self, window_secs: float) -> float:  # noqa: ARG002
                return 0.5

            def notify_committed(self) -> None:
                return None

            async def close(self) -> None:
                return None

        elapsed, _ = await self._run_hold_scenario(
            grace_secs=2.0,
            timeout_secs=0.2,
            partial_after_commit_delay=None,
            endpointer=_LiveSpeechEP(),
        )
        # Speech never stops, so the extension runs to its cap and no further:
        # unbounded, the assistant's own echo could hold a turn open forever.
        assert elapsed > 1.0, f"hold expired after {elapsed:.2f}s while the mic was live"
        assert elapsed < VoiceSession.HOLD_VAD_MAX_EXTENSION_SECS + 1.5, (
            f"hold ran {elapsed:.2f}s — the extension cap is not holding"
        )

    async def test_dangling_token_hold_is_dropped_on_expiry(self) -> None:
        """Live bug: stale-force-committed \"I\" HOLDs for 3s then becomes a
        user turn and the LLM invents a reply. Dangling tokens must die here."""
        agent = Agent(name="t", model=TestModel(responses=["should not run"]), tools=[])
        stt = DelayedMockSTT()
        tts = MockTTS()
        session = VoiceSession(
            agent=agent, stt=stt, tts=tts, turn_detector=_AlwaysHoldOnceDetector(0.15)
        )
        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="committed", text="I"))
            await asyncio.sleep(0.5)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)
        assert all(entry.role != "user" for entry in session.transcript)
        assert not any(isinstance(e, AgentTextDone) for e in events)


# ---------------------------------------------------------------------------
# Tests: stale partial sweeper
# ---------------------------------------------------------------------------


class _StuckPartialSTT(DelayedMockSTT):
    """STT that transcribes a partial but never commits it on its own — the
    live 'quiet speech during playback' failure. ``commit()`` releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.commit_calls = 0
        self.pending_text: str | None = None

    async def commit(self) -> None:
        self.commit_calls += 1
        if self.pending_text is not None:
            text, self.pending_text = self.pending_text, None
            await self.inject(TranscriptEvent(type="committed", text=text))


class TestStalePartialSweeper:
    @pytest.mark.parametrize("route", ["direct", "hold", "deferred", "held_then_deferred"])
    async def test_replay_tail_belongs_to_the_accepted_segment(
        self, route: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A dropped final must not become the segment of a delayed turn."""
        session, _, _ = _make_session()
        segment = "shipping to London"
        merged = f"Can you check {segment}"
        hold = route in ("hold", "held_then_deferred")
        blocked = route in ("deferred", "held_then_deferred")
        monkeypatch.setattr(session, "_interruptions_suppressed", lambda: blocked)
        monkeypatch.setattr(session, "_run_turn", AsyncMock())
        monkeypatch.setattr(
            session.turn_detector,
            "on_committed",
            AsyncMock(
                side_effect=[
                    CommitDecision(
                        action=CommitAction.HOLD if hold else CommitAction.NEW_TURN,
                        text=merged,
                        reason="merge",
                        hold_timeout_secs=60,
                    ),
                    CommitDecision(action=CommitAction.IGNORE, text="noise", reason="noise"),
                ]
            ),
        )
        async with asyncio.timeout(2):
            await session._handle_committed(segment)
            # Let the original hold expire immediately when the ignored event re-arms it.
            if hold:
                session._caller.deadline = time.monotonic()
            await session._handle_committed("noise")
            if hold:
                assert session._hold_task is not None
                await session._hold_task
            if blocked:
                blocked = False
                assert session._deferred_turn_task is not None
                await session._deferred_turn_task
            assert session._current_turn_task is not None
            await session._current_turn_task
        assert session._transcript[-1].text == merged
        _arm_vad(session, _FakeEndpointer(0.0))
        session._caller.taken_at = time.monotonic() - 0.5
        assert session._is_replayed_commit_tail(segment)

    @pytest.mark.parametrize("deferred", [False, True])
    async def test_tap_does_not_inherit_a_matching_ignored_segment(
        self, deferred: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        session, _, _ = _make_session()
        session.started_at = time.time()
        segment = "shipping to London"
        monkeypatch.setattr(session, "_run_turn", AsyncMock())
        monkeypatch.setattr(session, "_interruptions_suppressed", lambda: deferred)
        monkeypatch.setattr(
            session.turn_detector,
            "on_committed",
            AsyncMock(return_value=CommitDecision(action=CommitAction.IGNORE, text=segment, reason="noise")),
        )
        async with asyncio.timeout(2):
            await session._handle_committed(segment)
            assert await session.submit_user_text(f"Can you check {segment}")
            if deferred:
                deferred = False
                assert session._deferred_turn_task is not None
                await session._deferred_turn_task
            assert session._current_turn_task is not None
            await session._current_turn_task
        _arm_vad(session, _FakeEndpointer(0.0))
        session._caller.taken_at = time.monotonic() - 0.5
        assert not session._is_replayed_commit_tail(segment)

    @pytest.mark.parametrize("dropped_prefix", [False, True])
    async def test_watchdog_does_not_rescue_the_last_segment_of_a_merged_turn(
        self, dropped_prefix: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Scribe repeated the last segment after the merged question was already answered."""
        session, stt, _ = _make_session()
        _arm_vad(session, _FakeEndpointer(0.0))
        session._caller.take("Enviaments a Girona.")
        session._caller.taken_at = session._caller.settled_at = time.monotonic() - 2
        session._transcript.extend(
            [
                TranscriptEntry(role="user", text="Em podeu dir si. Feu amb Enviaments a Girona."),
                TranscriptEntry(role="assistant", text="No ho veig aquí."),
            ]
        )
        if dropped_prefix:
            # In the recording the watchdog first tried the one-word partial. It was ignored as noise.
            session._caller.commit_text = "Enviaments"
            session._caller.consume("Enviaments")
        session._caller.partial_text = "Enviaments a Girona"
        session._caller.partial_at = session._caller.stamp()
        session._stale_partial_poll_secs = 0
        request = AsyncMock()
        monkeypatch.setattr(stt, "commit", request)

        async with asyncio.timeout(2):
            sweeper = asyncio.create_task(session._sweep_stale_partials())
            try:
                while session._caller.checked_at < session._caller.partial_at:
                    await asyncio.sleep(0)
                request.assert_not_awaited()
            finally:
                sweeper.cancel()
                await sweeper

    @pytest.mark.parametrize(
        ("words", "late", "speech", "skip"),
        [
            ("Obriu els diumenges.", "Obriu els diumeng", 0.0, True),
            ("¿Abrís los domingos?", "Abrís los doming", 0.0, True),
            ("Are you open Sundays?", "Are you open Sund", 0.0, True),
            ("Obriu els diumenges.", "Obriu els diumeng", 0.032, False),
            ("Obriu els diumenges.", "Obriu els diumeng", None, False),
            ("Obriu els diumenges.", "Obriu els dissabtes", 0.0, False),
            ("Obriu els diumenges.", "Obriu els diumenges al matí", 0.0, False),
            ("Obriu els diumenges.", "Obriu els diumenges", 0.0, False),
            ("My order is 1003.", "My order is 100", 0.0, False),
            ("Wait for me.", "Wait", 0.0, False),
        ],
    )
    async def test_clipped_replay_after_answer(self, words: str, late: str, speech: float | None, skip: bool) -> None:
        """A stray partial after an answered question used to arm the watchdog for a second answer."""
        session, stt, _ = _make_session([TranscriptEvent(type="partial", text=late)])
        session._transcript.extend(
            [TranscriptEntry(role="user", text=words), TranscriptEntry(role="assistant", text="OK")]
        )
        session._caller.partial_text = words
        session._caller.settled_at = session._caller.taken_at = time.monotonic() - 0.6
        _arm_vad(session, _FakeEndpointer(speech))
        async with asyncio.timeout(3):
            await stt.connect(session.audio_input)
            await session._process_stt_events()
        assert (session._caller.partial_at <= session._caller.settled_at) is skip
        assert session._caller.partial_text == (words if skip else late)

    @pytest.mark.parametrize(
        ("caption", "speech", "skip"),
        [
            ("The bus to P", 0.0, True),
            ("The bus to P", 0.032, False),
            ("The bus to P", None, False),
            ("The bus to London", 0.0, False),
            ("bus to P", 0.0, False),
        ],
    )
    def test_clipped_replay_of_last_caption_after_merged_commit(self, caption, speech, skip):
        session, _, _ = _make_session()
        _arm_vad(session, _FakeEndpointer(speech))
        session._caller.partial_text = "The bus to Paris?"
        session._caller.taken_at = session._caller.settled_at = time.monotonic() - 0.5
        session._transcript.append(TranscriptEntry(role="user", text="Could you check. The bus to Paris?"))
        assert session._is_clipped_replay(caption) is skip

    @pytest.mark.parametrize("reason", ["disabled", "shared_tick", "old", "other_commit", "new_partial", "hold"])
    def test_clipped_replay_needs_reliable_evidence_from_the_same_turn(self, reason: str) -> None:
        session, _, _ = _make_session()
        _arm_vad(session, _FakeEndpointer(0.0))
        words = "Obriu els diumenges."
        session._transcript.append(TranscriptEntry(role="user", text=words))
        session._caller.partial_text = words
        session._caller.settled_at = session._caller.taken_at = time.monotonic() - 0.6
        if reason == "disabled":
            session._vad_evidence = False
        elif reason == "shared_tick":
            session._caller.settled_at = session._caller.taken_at = time.monotonic() + 0.1
        elif reason == "old":
            session._caller.settled_at = session._caller.taken_at = time.monotonic() - 4.0
        elif reason == "other_commit":
            session._caller.settled_at += 0.2
        elif reason == "new_partial":
            session._caller.partial_at = time.monotonic()
        elif reason == "hold":
            session._caller.held_text = words
        assert not session._is_clipped_replay("Obriu els diumeng")

    @pytest.mark.parametrize(
        ("segment", "partial"),
        [
            ("Shipping to London?", "Shipping to London"),
            ("Envíos a Girona.", "¿Envíos a Girona?"),
            ("Enviaments a Girona.", "Enviaments a Girona"),
        ],
    )
    def test_silent_merged_tail_needs_the_same_turn_and_reliable_vad(self, segment: str, partial: str) -> None:
        session, _, _ = _make_session()
        _arm_vad(session, _FakeEndpointer(0.0))
        session._caller.take(segment)
        session._caller.taken_at = time.monotonic() - 0.5
        session._transcript.append(TranscriptEntry(role="user", text=f"Hello. {segment}"))
        assert session._is_replayed_commit_tail(partial)
        assert not session._is_replayed_commit_tail(partial + " tomorrow")
        session._caller.held_text = "Hello."
        assert not session._is_replayed_commit_tail(partial)
        session._caller.held_text = None
        session._vad_evidence = False
        assert not session._is_replayed_commit_tail(partial)
        session._vad_evidence = True
        session._caller.taken_at = time.monotonic() - 4.0
        assert not session._is_replayed_commit_tail(partial)

    @pytest.mark.parametrize(
        ("prefix", "segment", "partial", "speech"),
        [
            ("Can you check", "shipping to London?", "Shipping to London", 0.032),
            ("Can you check", "shipping to London?", "Shipping to London", None),
            ("", "Shipping to London?", "Shipping to London", 0.0),
            ("Can you check", "shipping to London?", "Shipping to York", 0.0),
            ("Can you check", "shipping to London?", "to London", 0.0),
            ("Can you check", "order number 1003?", "Order number 1003", 0.0),
            ("The number is", "one two three", "one two three", 0.0),
        ],
    )
    def test_keep_rescuing_real_repeats_revisions_and_numbers(
        self, prefix: str, segment: str, partial: str, speech: float | None
    ) -> None:
        session, _, _ = _make_session()
        _arm_vad(session, _FakeEndpointer(speech))
        session._caller.take(segment)
        session._caller.taken_at = time.monotonic() - 0.5
        session._transcript.append(TranscriptEntry(role="user", text=f"{prefix} {segment}"))
        assert not session._is_replayed_commit_tail(partial)

    async def test_stuck_partial_is_force_committed(self) -> None:
        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        stt = _StuckPartialSTT()
        tts = MockTTS()
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic")
        session._stale_partial_poll_secs = 0.05
        session._stale_partial_commit_secs = 0.2

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            stt.pending_text = "Cool."
            await stt.inject(TranscriptEvent(type="partial", text="Cool."))
            while not any(isinstance(e, AgentTextDone) for e in events):
                await asyncio.sleep(0.01)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        assert stt.commit_calls >= 1
        assert session.transcript[0].role == "user"
        assert session.transcript[0].text == "Cool."

    async def test_sweeper_does_not_refire_on_ignored_commit(self) -> None:
        """An IGNOREd commit (noise) leaves _caller.settled_at stale; the sweeper
        must force at most one commit per stranded partial, not one per poll."""
        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        stt = _StuckPartialSTT()
        tts = MockTTS()
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic")
        session._stale_partial_poll_secs = 0.05
        session._stale_partial_commit_secs = 0.15

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            # Hesitation-only: the resulting forced commit is IGNOREd by the
            # heuristic detector, so no turn starts and no _caller.settled_at bump.
            stt.pending_text = "Mm-hmm."
            await stt.inject(TranscriptEvent(type="partial", text="Mm-hmm."))
            await asyncio.sleep(1.0)  # several poll+stale windows
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        assert stt.commit_calls == 1
        assert all(entry.role != "user" for entry in session.transcript)

    async def test_noop_commit_provider_synthesizes_stranded_partial(self) -> None:
        """Flux-style STT: commit() is a no-op, so the sweeper must promote the
        stranded partial itself or the UI caption hangs forever."""
        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        stt = DelayedMockSTT()
        tts = MockTTS()
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic")
        session._stale_partial_poll_secs = 0.05
        session._stale_partial_commit_secs = 0.15

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            await stt.inject(TranscriptEvent(type="partial", text="What are you doing?"))
            while not any(isinstance(e, AgentTextDone) for e in events):
                await asyncio.sleep(0.01)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)

        assert session.transcript[0].role == "user"
        assert session.transcript[0].text == "What are you doing?"

    async def test_ignored_acks_are_not_resurrected_by_the_sweeper(self) -> None:
        """The live sequence: Yeah. then Yeah. Okay. are consumed while the
        reply is still in the ear. The stale-partial watchdog must not turn
        that caption into a model turn once the backchannel window closes.
        The next real request runs once. The same words later are a new turn.
        """
        agent = Agent(name="t", model=TestModel(responses=["moon", "again"]), tools=[])
        stt = DelayedMockSTT()
        session = VoiceSession(agent=agent, stt=stt, tts=MockTTS(), turn_detector="provider")
        session._stale_partial_poll_secs = 0.05
        session._stale_partial_commit_secs = 0.25

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        def _user_texts() -> list[str]:
            return [entry.text for entry in session.transcript if entry.role == "user"]

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            session._is_speaking = True
            session._last_assistant_active_at = time.monotonic()
            await stt.inject(TranscriptEvent(type="partial", text="Yeah."))
            await stt.inject(TranscriptEvent(type="committed", text="Yeah."))
            await stt.inject(TranscriptEvent(type="partial", text="Yeah. Okay."))
            await stt.inject(TranscriptEvent(type="committed", text="Yeah. Okay."))
            await asyncio.sleep(0.05)
            # Trailing caption of the ack we already handled.
            await stt.inject(TranscriptEvent(type="partial", text="Yeah. Okay."))
            session._is_speaking = False
            session._last_assistant_active_at = time.monotonic() - 10
            await asyncio.sleep(0.8)
            # The provider's late final of the same acknowledgement is not a new turn.
            await stt.inject(TranscriptEvent(type="committed", text="Yeah. Okay."))
            await asyncio.sleep(0.1)
            assert _user_texts() == []
            await stt.inject(TranscriptEvent(type="partial", text="Tell me about the moon."))
            await stt.inject(TranscriptEvent(type="committed", text="Tell me about the moon."))
            while _user_texts() != ["Tell me about the moon."]:
                await asyncio.sleep(0.01)
            # Over as the caller hears it: an "Okay." while the reply's audio still plays is a backchannel.
            while session._assistant_active:
                await asyncio.sleep(0.01)
            session._last_assistant_active_at = time.monotonic() - 10
            # A later provider commit of the same acknowledgement is new speech.
            await stt.inject(TranscriptEvent(type="partial", text="Yeah. Okay."))
            await stt.inject(TranscriptEvent(type="committed", text="Yeah. Okay."))
            while _user_texts() != ["Tell me about the moon.", "Yeah. Okay."]:
                await asyncio.sleep(0.01)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)
        assert _user_texts() == ["Tell me about the moon.", "Yeah. Okay."]
        assert sum(isinstance(event, AgentTextDone) for event in events) == 2

    async def _run_churn_scenario(self, endpointer: object) -> tuple[_StuckPartialSTT, VoiceSession]:
        """Stranded partial while the provider keeps emitting *new* partials
        faster than the stale threshold, so transcript staleness never accrues.
        """
        agent = Agent(name="t", model=TestModel(responses=["ok"]), tools=[])
        stt = _StuckPartialSTT()
        session = VoiceSession(agent=agent, stt=stt, tts=MockTTS(), turn_detector="heuristic")
        session._stale_partial_poll_secs = 0.05
        session._stale_partial_commit_secs = 0.4
        _arm_vad(session, endpointer)

        events: list[VoiceSessionEvent] = []

        async def _empty_audio() -> AsyncIterator[bytes]:
            return
            yield  # noqa: RET504

        async def _drive() -> None:
            while not any(isinstance(e, SessionStarted) for e in events):
                await asyncio.sleep(0.01)
            stt.pending_text = "Sorry, one more thing."
            # 0.1s apart against a 0.4s threshold: every hallucination resets the
            # anchor well before it can expire.
            for text in ("Sorry, one more thing.", "Yeah.", "I don't know.", "Yeah.", "Mm.", "Yeah."):
                await stt.inject(TranscriptEvent(type="partial", text=text))
                await asyncio.sleep(0.1)
            await stt.finish()

        async def _run() -> None:
            async with aclosing(session.run(_empty_audio())) as stream:
                driver = asyncio.create_task(_drive())
                async for ev in stream:
                    events.append(ev)
                await driver

        await asyncio.wait_for(_run(), timeout=10)
        return stt, session

    async def test_partial_churn_does_not_disarm_sweeper(self) -> None:
        """Measured on ElevenLabs barge-ins: it hallucinates on trailing silence,
        and each invented partial both restarts its own VAD silence timer (so it
        never commits) and refreshes this sweeper's anchor (so the rescue never
        fires). The user's interruption was lost outright in 8 of 12 runs. A quiet
        mic has to be enough to conclude the provider is not going to commit.
        """
        stt, session = await self._run_churn_scenario(_FakeEndpointer(0.0))
        assert stt.commit_calls >= 1, "churning partials kept the sweeper disarmed"
        assert any(e.role == "user" and e.text == "Sorry, one more thing." for e in session.transcript)

    async def test_live_mic_still_defers_the_sweeper(self) -> None:
        """The mirror of the above: partials arriving while the mic is genuinely
        hot mean the user is still talking, and force-committing there would cut
        them off mid-utterance. Only *silence* may substitute for staleness.
        """
        stt, _ = await self._run_churn_scenario(_FakeEndpointer(0.5))
        assert stt.commit_calls == 0, "sweeper force-committed while the user was still speaking"


class TestToolSpeech:
    async def _run_parallel_reply(self, tools, calls, deltas, **agent_options):
        from timbal.state.tracing.providers import InMemoryTracingProvider
        from timbal.types.content import TextContent
        from timbal.types.events import DeltaEvent, OutputEvent
        from timbal.types.events.delta import Text, TextDelta
        from timbal.types.message import Message

        batches = []

        class MixedAgent(Agent):
            async def __call__(self, **kwargs):
                async with aclosing(super().__call__(**kwargs)) as source:
                    async for event in source:
                        if not isinstance(event, OutputEvent) or event.path != "desk.llm":
                            yield event
                            continue
                        # Only part of the batch may stream, under item ids instead of final call ids.
                        if event.output.stop_reason == "tool_use":
                            items = [Text(id="t", text="Checking"), *deltas]
                        else:
                            items = [Text(id="t", text="Both"), TextDelta(id="t", text_delta=" orders")]
                        for item in items:
                            yield DeltaEvent(run_id=event.run_id, path=event.path, call_id=event.call_id, item=item)
                        yield event
                        # Observe before tool start and after both results, before turn cleanup.
                        batches.append((dict(session._turn_open_tools), session._interruptions_suppressed()))

        preamble = Message(
            role="assistant",
            content=[TextContent(text="Checking now."), *calls],
            stop_reason="tool_use",
        )
        model = TestModel(responses=[preamble, "Both orders shipped."])
        agent = MixedAgent(
            name="desk", tools=tools, model=model, tracing_provider=InMemoryTracingProvider, **agent_options
        )
        stt = MockSTT([TranscriptEvent(type="committed", text="Check both orders")])
        tts = MockTTS()
        session = VoiceSession(agent=agent, stt=stt, tts=tts, turn_detector="heuristic")
        events = await _collect_events(session)

        expected = "Checking now. Both orders shipped."
        assert "".join(e.text for e in events if isinstance(e, AgentTextDelta)) == expected
        assert [e.text for e in events if isinstance(e, AgentTextDone)] == [expected]
        assert "".join(tts.synthesized_texts) == expected
        assert [e.text for e in session.transcript if e.role == "assistant"] == [expected]
        return batches

    @pytest.mark.parametrize("streamed_ids", [("fc_a",), ("fc_a", "fc_b"), pytest.param(("b",), id="only-second-id")])
    async def test_reply_joins_partial_text_and_parallel_calls_once(self, streamed_ids):
        from timbal.types.content import ToolUseContent
        from timbal.types.events.delta import ToolUse

        async def lookup() -> str:
            return "shipped"

        calls = [ToolUseContent(id=i, name="lookup", input={}) for i in ("a", "b")]
        deltas = [ToolUse(id=i, name="lookup") for i in streamed_ids]
        batches = await self._run_parallel_reply([lookup], calls, deltas)
        assert batches == [({"lookup": 2}, False), ({}, False)]

    async def test_parallel_dispatch_protects_the_right_tool_until_completion(self):
        from timbal import Tool
        from timbal.types.content import ToolUseContent
        from timbal.types.events.delta import ToolUse

        async def reserve() -> str:
            return "reserved"

        async def lookup() -> str:
            return "shipped"

        tools = [
            Tool(handler=reserve, defer_loading=True, interruption_mode="disable_during_tool"),
            Tool(handler=lookup, defer_loading=True),
        ]
        calls = [
            ToolUseContent(id="a", name="call_tool", input={"name": "reserve", "arguments": {}}),
            ToolUseContent(id="b", name="call_tool", input={"name": "lookup", "arguments": {}}),
        ]
        # Only the second target is known before the final message. Both IDs change.
        deltas = [
            ToolUse(id="fc_1", name="call_tool"),
            ToolUse(id="fc_2", name="call_tool", input='{"name":"lookup","arguments":{}}'),
        ]
        batches = await self._run_parallel_reply(tools, calls, deltas, tool_search="dispatch")
        assert batches == [({"reserve": 1, "lookup": 1}, True), ({}, False)]

    @pytest.mark.parametrize("streamed", [False, True])
    @pytest.mark.parametrize("prefix", ["Checking...", "Checking…", "Let me check that for you."])
    async def test_tool_runs_before_pre_tool_synthesis_finishes(self, streamed, prefix):
        from timbal.types.content import TextContent, ToolUseContent
        from timbal.types.events.delta import DeltaEvent, TextDelta, ToolUse
        from timbal.types.events.output import OutputEvent
        from timbal.types.message import Message

        tool_started = asyncio.Event()
        speech_started = asyncio.Event()

        async def lookup() -> str:
            await asyncio.wait_for(speech_started.wait(), 1)
            tool_started.set()
            return "shipped"

        class GatedTTS(MockTTS):
            async def synthesize(self, text):
                speech_started.set()
                # If the agent waits for TTS before calling the tool this deadlocks.
                await asyncio.wait_for(tool_started.wait(), 1)
                async for chunk in super().synthesize(text):
                    yield chunk

        class StreamingAgent(Agent):
            def __call__(self, **kwargs):
                source = super().__call__(**kwargs)

                async def events():
                    async with aclosing(source):
                        async for event in source:
                            if isinstance(event, OutputEvent) and event.path == "desk.llm":
                                for block in event.output.content:
                                    item = (
                                        TextDelta(id="text", text_delta=block.text)
                                        if isinstance(block, TextContent)
                                        else ToolUse(id=block.id, name=block.name)
                                    )
                                    yield DeltaEvent(
                                        run_id=event.run_id, path=event.path, call_id=event.call_id, item=item
                                    )
                                    if isinstance(item, ToolUse):
                                        # The delta itself must flush, before final LLM output.
                                        await asyncio.wait_for(speech_started.wait(), 1)
                            yield event

                return events()

        agent = (StreamingAgent if streamed else Agent)(
            name="desk",
            tools=[lookup],
            model=TestModel(
                responses=[
                    Message(
                        role="assistant",
                        content=[TextContent(text=prefix), ToolUseContent(id="lookup", name="lookup", input={})],
                        stop_reason="tool_use",
                    ),
                    "It shipped.",
                ]
            ),
        )
        tts = GatedTTS()
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=tts, turn_detector="heuristic")
        await asyncio.wait_for(session._run_turn("check it"), 3)
        assert tool_started.is_set()
        assert "".join(tts.synthesized_texts) == prefix + " It shipped."
        assert [e.text for e in session.transcript if e.role == "assistant"] == [prefix + " It shipped."]

    @pytest.mark.parametrize("tool_delay,pretext", [(0, True), (0.4, True), (0, False)])
    async def test_beat_is_measured_from_pre_tool_audio_not_tool_completion(self, tool_delay, pretext):
        import time

        from timbal.types.content import TextContent, ToolUseContent
        from timbal.types.message import Message

        times = {}

        async def lookup() -> str:
            await asyncio.sleep(tool_delay)
            times["tool_done"] = time.monotonic()
            return "done"

        class TimedTTS(MockTTS):
            async def synthesize(self, text):
                times["pre" if "Checking" in text else "post"] = time.monotonic()
                async for chunk in super().synthesize(text):
                    yield chunk

        content = [TextContent(text="Checking…")] if pretext else []
        content.append(ToolUseContent(id="c1", name="lookup", input={}))
        agent = Agent(
            name="desk",
            tools=[lookup],
            model=TestModel(responses=[Message(role="assistant", content=content, stop_reason="tool_use"), "Done."]),
        )
        session = VoiceSession(
            agent=agent,
            stt=MockSTT(),
            tts=TimedTTS(chunk=b"\x00" * 3200, num_chunks=1),
            turn_detector="heuristic",
            tool_beat_secs=0.1,
        )
        await asyncio.wait_for(session._run_turn("check"), 3)
        assert "post" in times
        if pretext:
            # Windows time.monotonic() has ~15.6ms (1/64s) tick resolution, so
            # a 0.1s playback + 0.1s beat sleep can measure ~0.184s.
            assert times["post"] - times["pre"] >= 0.18
        if tool_delay or not pretext:
            assert times["post"] - times["tool_done"] < 0.08

    async def test_stream_without_flush_finishes_pre_tool_context_and_keeps_post_text(self):
        from timbal.types.content import TextContent, ToolUseContent
        from timbal.types.message import Message

        async def lookup() -> str:
            return "done"

        agent = Agent(
            name="desk",
            tools=[lookup],
            model=TestModel(
                responses=[
                    Message(
                        role="assistant",
                        content=[TextContent(text="Checking…"), ToolUseContent(id="c1", name="lookup", input={})],
                        stop_reason="tool_use",
                    ),
                    "Done.",
                ]
            ),
        )
        tts = StreamingMockTTS()
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=tts, turn_detector="heuristic")
        await session._run_turn("check")
        assert ["".join(s.fed) for s in tts.streams] == ["Checking…", " Done."]
        assert all(s.ended for s in tts.streams)

    @pytest.mark.parametrize("beat", [None, 0])
    async def test_flush_capable_context_stays_open_across_tool(self, beat):
        from timbal.types.content import TextContent, ToolUseContent
        from timbal.types.message import Message

        class FlushStream(MockTTSStream):
            flush_count = 0

            async def flush(self):
                self.flush_count += 1
                return True

            async def drain(self):
                while not self._queue.empty():
                    await asyncio.sleep(0)
                return True

        class FlushTTS(StreamingMockTTS):
            def open_stream(self):
                stream = FlushStream()
                self.streams.append(stream)
                return stream

        tts = FlushTTS()

        async def lookup() -> str:
            await asyncio.sleep(0)
            assert len(tts.streams) == 1
            assert not tts.streams[0].ended
            return "done"

        agent = Agent(
            name="desk",
            tools=[lookup],
            model=TestModel(
                responses=[
                    Message(
                        role="assistant",
                        content=[TextContent(text="Checking…"), ToolUseContent(id="c1", name="lookup", input={})],
                        stop_reason="tool_use",
                    ),
                    "Done.",
                ]
            ),
        )
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=tts, turn_detector="heuristic", tool_beat_secs=beat)
        await session._run_turn("check")
        assert len(tts.streams) == 1
        assert tts.streams[0].fed == ["Checking…", " Done."]
        assert tts.streams[0].flush_count >= 1
        assert tts.streams[0].ended

    async def test_interrupt_cancels_tool_beat_and_post_tool_speech(self):
        session, _, tts = _make_session()
        session.tool_beat_secs = 60
        session._schedule_tts("Checking…")
        session._schedule_tool_boundary()
        session._schedule_tts("Must not be heard.")
        session._current_turn_task = asyncio.create_task(session._await_tts_chain())
        await asyncio.sleep(0.02)
        await asyncio.wait_for(session.interrupt(), 1)
        assert "Must not be heard." not in tts.synthesized_texts
        assert not any(not task.done() for task in session._speech.tasks)

    @pytest.mark.parametrize("tool_delay", [0, 0.9])
    async def test_beat_follows_a_filler_spoken_for_the_tool(self, tool_delay):
        """The model said nothing before the tool, so the wait phrase is the
        pre-tool speech: the result waits for the beat after it, and a tool
        slower than the phrase plus the beat waits for nothing."""
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message
        from timbal.voice import FillerConfig

        times = {}

        async def lookup() -> str:
            await asyncio.sleep(tool_delay)
            times["tool_done"] = time.monotonic()
            return "done"

        class TimedTTS(MockTTS):
            async def synthesize(self, text):
                times["filler" if "moment" in text else "post"] = time.monotonic()
                async for chunk in super().synthesize(text):
                    yield chunk

        call = Message(
            role="assistant",
            content=[ToolUseContent(id="c1", name="lookup", input={})],
            stop_reason="tool_use",
        )
        tts = TimedTTS(chunk=b"\x00" * 3200, num_chunks=1)
        session = VoiceSession(
            agent=Agent(name="desk", tools=[lookup], model=TestModel(responses=[call, "Done."])),
            stt=MockSTT(),
            tts=tts,
            turn_detector="heuristic",
            filler=FillerConfig(phrases=["One moment."], delay_secs=0.0),
            tool_beat_secs=0.5,
        )
        await asyncio.wait_for(session._run_turn("check"), 5)
        assert tts.synthesized_texts == ["One moment.", "Done."]
        if tool_delay:
            # The beat (over 0.6 s after the call) ran out while the tool worked.
            assert times["post"] - times["tool_done"] < 0.4
        else:
            # 0.1 s of phrase audio, then the 0.5 s beat (minus a coarse clock tick).
            assert times["post"] - times["filler"] >= 0.58

    @pytest.mark.parametrize(
        "calls,spoken",
        [
            (["lookup"], ["One moment.", "Done."]),
            (["transfer"], ["Done."]),
            (["transfer", "lookup"], ["Done."]),  # no filler from the unlisted call on
            (["lookup", "transfer"], ["One moment.", "Done."]),
        ],
    )
    async def test_filler_tools_names_the_calls_that_get_one(self, calls, spoken):
        """``delay_secs=0`` speaks the phrase at the call, so a tool that says
        its own line has to be left out by name."""
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message
        from timbal.voice import FillerConfig

        async def lookup() -> str:
            await asyncio.sleep(0.1)  # long enough for the phrase to go out while it works
            return "found"

        async def transfer() -> str:
            return "say: Done."

        steps = [
            Message(role="assistant", content=[ToolUseContent(id=f"c{i}", name=name, input={})], stop_reason="tool_use")
            for i, name in enumerate(calls)
        ]
        tts = MockTTS()
        session = VoiceSession(
            agent=Agent(name="desk", tools=[lookup, transfer], model=TestModel(responses=[*steps, "Done."])),
            stt=MockSTT(),
            tts=tts,
            turn_detector="heuristic",
            filler=FillerConfig(phrases=["One moment."], delay_secs=0.0, tools=["lookup"]),
        )
        await asyncio.wait_for(session._run_turn("check"), 5)
        assert tts.synthesized_texts == spoken

    async def test_filler_that_covered_thinking_alone_gets_no_beat(self):
        session, _, tts = _make_session()
        session.tool_beat_secs = 60
        await session._speak_filler("One moment.", "")
        session._schedule_tts("Answer.")
        await asyncio.wait_for(session._await_tts_chain(), 5)
        assert tts.synthesized_texts == ["One moment.", "Answer."]

    async def test_interrupt_cancels_the_beat_after_a_filler(self):
        session, _, tts = _make_session()
        session.tool_beat_secs = 60
        session._turn_tool_seen_at = time.monotonic()
        await session._speak_filler("One moment.", "lookup")
        session._schedule_tts("Must not be heard.")
        session._current_turn_task = asyncio.create_task(session._await_tts_chain())
        await asyncio.sleep(0.02)
        await asyncio.wait_for(session.interrupt(), 1)
        assert tts.synthesized_texts == ["One moment."]
        assert not any(not task.done() for task in session._speech.tasks)

    async def test_filler_cut_by_a_hangup_leaves_no_beat_before_the_farewell(self):
        started = asyncio.Event()

        class HeldTTS(MockTTS):
            async def synthesize(self, text):
                self.synthesized_texts.append(text)
                yield self._chunk
                if "moment" in text:
                    started.set()
                    await asyncio.Event().wait()

        tts = HeldTTS()
        session = VoiceSession(
            agent=Agent(name="desk", model=TestModel(responses=["done"])),
            stt=MockSTT(),
            tts=tts,
            turn_detector="heuristic",
            tool_beat_secs=60,
        )
        session._turn_tool_seen_at = time.monotonic()
        session._turn_filler_task = asyncio.create_task(session._speak_filler("One moment.", "lookup"))
        await asyncio.wait_for(started.wait(), 5)
        assert session._turn_audio_bytes  # the phrase was cut after some of it went out
        session._block_hangup_filler()
        session._schedule_tts("Goodbye.")
        await asyncio.wait_for(session._await_tts_chain(), 5)
        assert tts.synthesized_texts == ["One moment.", "Goodbye."]


class TestEmptyCallerTurnRecovery:
    @pytest.mark.parametrize("empty_text", ["", "   "])
    async def test_retries_once_with_the_same_messages_and_keeps_history(self, empty_text):
        from timbal.types.content import TextContent
        from timbal.types.message import Message

        calls = []

        def reply(messages):
            from copy import deepcopy

            calls.append(deepcopy(messages))
            if len(calls) == 2:
                return Message(role="assistant", content=[TextContent(text=empty_text)])
            return "First reply." if len(calls) == 1 else "Recovered reply."

        tts = MockTTS()
        session = VoiceSession(
            agent=Agent(name="desk", model=TestModel(handler=reply)), stt=MockSTT(), tts=tts, turn_detector="heuristic"
        )
        await session._run_turn("Remember order 101.")
        await session._run_turn("Where is it?")
        assert len(calls) == 3
        assert [m.collect_text() for m in calls[1]] == [m.collect_text() for m in calls[2]]
        assert [m.collect_text() for m in calls[2]] == ["Remember order 101.", "First reply.", "Where is it?"]
        memory = session._last_run_context.root_span().memory
        assert [m.collect_text() for m in memory] == [
            "Remember order 101.",
            "First reply.",
            "Where is it?",
            "Recovered reply.",
        ]
        assert len(session._metrics) == 2
        assert tts.synthesized_texts == ["First reply.", "Recovered reply."]

    async def test_two_empty_results_stop_after_one_retry(self):
        from timbal.types.message import Message

        model = TestModel(responses=[Message(role="assistant", content=[])])
        session = VoiceSession(
            agent=Agent(name="desk", model=model), stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic"
        )
        await session._run_turn("Hello")
        assert model.call_count == 2
        assert len(session._metrics) == 1

    async def test_silent_event_is_not_retried(self):
        from timbal.core.session_scheduler import Followup
        from timbal.state.background import BackgroundTaskStore
        from timbal.types.message import Message

        model = TestModel(responses=[Message(role="assistant", content=[])])
        session = VoiceSession(
            agent=Agent(name="desk", model=model), stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic"
        )
        followup = Followup(
            prompt=Message.validate("Nothing worth announcing"), store=BackgroundTaskStore(), completions=[], events=[]
        )
        await session._run_turn("", followup=followup)
        assert model.call_count == 1

    async def test_empty_post_tool_response_does_not_repeat_tool(self):
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message

        executions = []

        def place_order():
            executions.append("placed")
            return "Order placed"

        model = TestModel(
            responses=[
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="order", name="place_order", input={})],
                    stop_reason="tool_use",
                ),
                Message(role="assistant", content=[]),
            ]
        )
        session = VoiceSession(
            agent=Agent(name="desk", model=model, tools=[place_order]),
            stt=MockSTT(),
            tts=MockTTS(),
            turn_detector="heuristic",
        )
        await session._run_turn("Place the order")
        assert executions == ["placed"]
        assert model.call_count == 2

    async def test_retry_preserves_notifications_and_session_state(self):
        from copy import deepcopy

        from timbal.types.message import Message

        calls = []
        session_values = []

        async def remember():
            data = await get_run_context().get_session()
            session_values.append(data.get("ticket"))
            data["ticket"] = 101

        def reply(messages):
            calls.append(deepcopy(messages))
            return Message(role="assistant", content=[]) if len(calls) == 1 else "Got the update."

        session = VoiceSession(
            agent=Agent(name="desk", model=TestModel(handler=reply), pre_hook=remember),
            stt=MockSTT(),
            tts=MockTTS(),
            turn_detector="heuristic",
        )
        await session.notify("Order 101 shipped", announce="silent")
        await session._run_turn("Any news?")
        assert len(calls) == 2
        assert session_values == [None, 101]
        assert [m.collect_text() for m in calls[0]] == [m.collect_text() for m in calls[1]]
        assert any("Order 101 shipped" in m.collect_text() for m in calls[1])
        assert len([m for m in calls[1] if m.is_runtime()]) == 1
        await session.close()

    @pytest.mark.parametrize("reason", ["refusal", "content_filter", "max_tokens"])
    async def test_empty_non_completed_response_is_not_retried(self, reason):
        from timbal.types.message import Message

        model = TestModel(responses=[Message(role="assistant", content=[], stop_reason=reason)])
        session = VoiceSession(
            agent=Agent(name="desk", model=model), stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic"
        )
        await session._run_turn("Hello")
        assert model.call_count == 1

    async def test_barge_in_after_empty_response_prevents_retry(self):
        from timbal.types.message import Message

        def reply(_messages):
            session._cancel_turn.set()
            return Message(role="assistant", content=[])

        model = TestModel(handler=reply)
        session = VoiceSession(
            agent=Agent(name="desk", model=model), stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic"
        )
        await session._run_turn("Hello")
        assert model.call_count == 1

    async def test_retry_keeps_original_deadline(self, monkeypatch: pytest.MonkeyPatch):
        import time

        from timbal.types.message import Message

        # The session's clock moves only when the test says so. On the real clock the empty first
        # attempt had to finish inside a 100 ms budget, and on a slow runner it did not: the turn
        # timed out before it could retry.
        now = 1000.0
        monkeypatch.setattr(
            "timbal.voice.session.time",
            SimpleNamespace(**(vars(time) | {"monotonic": lambda: now})),
        )
        turn_timeout_secs = 30.0
        deadlines = []
        replies = iter([Message(role="assistant", content=[]), "Too late"])

        def spend_half_the_budget():
            # Once per attempt. After the retry's the original deadline is reached, while a
            # deadline counted from the retry would have half its budget left.
            nonlocal now
            deadlines.append(session._turn_deadline)
            now += turn_timeout_secs / 2

        model = TestModel(handler=lambda _messages: next(replies))
        session = VoiceSession(
            agent=Agent(name="desk", model=model, pre_hook=spend_half_the_budget),
            stt=MockSTT(),
            tts=MockTTS(),
            turn_detector="heuristic",
            turn_timeout_secs=turn_timeout_secs,
            turn_timeout_fallback=None,
        )
        await asyncio.wait_for(session._run_turn("Hello"), 5)
        assert deadlines == [1000.0 + turn_timeout_secs] * 2
        # Cut at the original deadline, before the retry reached the model.
        assert model.call_count == 1
        assert len(session._metrics) == 1

    @pytest.mark.parametrize("park", [False, True])
    async def test_empty_reply_does_not_retry_failed_or_parked_run(self, park):
        from timbal.state import suspend
        from timbal.types.message import Message

        def after():
            if park:
                suspend({"question": "Continue?"})
            raise RuntimeError("post-hook failed")

        model = TestModel(responses=[Message(role="assistant", content=[])])
        session = VoiceSession(
            agent=Agent(name="desk", model=model, post_hook=after),
            stt=MockSTT(),
            tts=MockTTS(),
            turn_detector="heuristic",
        )
        await session._run_turn("Hello")
        assert model.call_count == 1
        assert session._last_run_context.root_span().status.code != "success"

    async def test_retry_is_interruptible(self):
        from timbal.types.message import Message

        attempts = []
        retry_started = asyncio.Event()

        async def before():
            attempts.append(True)
            if len(attempts) == 2:
                retry_started.set()
                await asyncio.Event().wait()

        model = TestModel(responses=[Message(role="assistant", content=[])])
        session = VoiceSession(
            agent=Agent(name="desk", model=model, pre_hook=before),
            stt=MockSTT(),
            tts=MockTTS(),
            turn_detector="heuristic",
        )
        task = asyncio.create_task(session._run_turn("Hello"))
        session._current_turn_task = task
        try:
            await asyncio.wait_for(retry_started.wait(), 1)
            await asyncio.wait_for(session.interrupt(), 1)
            assert task.done()
            assert model.call_count == 1
            assert not session.tts.synthesized_texts
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_input_redaction_and_warn_guardrails_do_not_block_empty_retry(self):
        from timbal.guardrails import DetectPII, Verdict, guardrail
        from timbal.types.message import Message

        calls = []

        def reply(messages):
            calls.append([m.collect_text() for m in messages])
            return Message(role="assistant", content=[]) if len(calls) == 1 else "Recovered safely."

        agent = Agent(
            name="desk",
            model=TestModel(handler=reply),
            guardrails=[
                DetectPII(on_input="redact", types=["email"]),
                guardrail(lambda _t: Verdict.warn("audit"), stages=["model_output"]),
            ],
        )
        tts = MockTTS()
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=tts, turn_detector="heuristic")
        await session._run_turn("Reach me at alice@example.com")
        assert len(calls) == 2
        assert calls[0] == calls[1]
        assert "alice@example.com" not in calls[1][0]
        assert tts.synthesized_texts == ["Recovered safely."]

    async def test_output_replace_guardrail_suppresses_empty_retry(self):
        from timbal.guardrails import guardrail

        model = TestModel(responses=["secret"])
        agent = Agent(
            name="desk",
            model=model,
            guardrails=[guardrail(lambda _t: "", stages=["model_output"])],
        )
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=MockTTS(), turn_detector="heuristic")
        await session._run_turn("Tell me")
        assert model.call_count == 1


class TestLeakedVoiceDigits:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Let me pull that up for you...10000213197600868032", "Let me pull that up for you..."),
            ("Checking.10000213197600868032 Done.", "Checking. Done."),
            ("Checking…10000213197600868032", "Checking…"),
            ("ID:10000213197600868032", "ID:"),
            ("Call +341234567890", "Call +341234567890"),
            ("Call +1 (212) 555-0123", "Call +1 (212) 555-0123"),
            ("ID: 10000213197600868032", "ID: 10000213197600868032"),
            ("ID.12345678901", "ID.12345678901"),
            ("Value 1.12345678901234", "Value 1.12345678901234"),
            ("Grouped 1234-5678-9012-3456", "Grouped 1234-5678-9012-3456"),
        ],
    )
    def test_sanitizer_preserves_legitimate_numbers(self, text, expected):
        assert _strip_markdown(text) == expected

    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("digits", ["10000213197600868032", "1" * 250])
    async def test_digits_split_from_punctuation_never_reach_tts(self, streaming, digits):
        tts = StreamingMockTTS() if streaming else MockTTS()
        session = VoiceSession(
            agent=Agent(name="desk", model=TestModel()), stt=MockSTT(), tts=tts, turn_detector="heuristic"
        )
        pending = ""
        for chunk in ["Let me check.", *digits, " Done."]:
            pending += chunk
            segment = _flush_segment(pending, first_segment=not session._speech.scheduled)
            if segment:
                session._schedule_tts(segment)
                pending = pending[len(segment) :]
        if pending:
            session._schedule_tts(pending)
        await session._await_tts_chain()
        spoken = "".join(tts.streams[0].fed if streaming else tts.synthesized_texts)
        assert spoken == "Let me check. Done."
        assert "".join(record[0] for record in session._turn_tts_segment_records) == spoken

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_markdown_is_sanitized_only_once(self, streaming):
        tts = StreamingMockTTS() if streaming else MockTTS()
        session = VoiceSession(
            agent=Agent(name="desk", model=TestModel()), stt=MockSTT(), tts=tts, turn_detector="heuristic"
        )
        session._schedule_tts("[1. Sample](https://example.com)")
        await session._await_tts_chain()
        spoken = "".join(tts.streams[0].fed if streaming else tts.synthesized_texts)
        assert spoken == "1. Sample"

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_deferred_speech_keeps_segment_context_and_order(self, streaming):
        from timbal.voice.speculative import AudioHold

        tts = StreamingMockTTS() if streaming else MockTTS()
        session = VoiceSession(
            agent=Agent(name="desk", model=TestModel()), stt=MockSTT(), tts=tts, turn_detector="heuristic"
        )
        hold = session._audio_hold = AudioHold()
        session._schedule_tts("Checking.")
        session._schedule_tts("١٢٣٤٥٦٧٨٩٠١٢ [1. Sample](https://example.com)")
        await session._await_tts_chain()
        assert not (tts.streams if streaming else tts.synthesized_texts)

        hold.release()
        await session._flush_speculative_outputs()
        await session._flush_speculative_outputs()
        session._schedule_tts(" Done.")
        await session._await_tts_chain()
        spoken = [part for stream in tts.streams for part in stream.fed] if streaming else tts.synthesized_texts
        assert spoken == ["Checking.", " 1. Sample", " Done."]
        assert "".join(record[0] for record in session._turn_tts_segment_records) == "".join(spoken)

    async def test_digits_split_between_stream_delta_and_final_message_never_reach_tts(self):
        from contextlib import aclosing

        from timbal.types.events.delta import DeltaEvent, TextDelta
        from timbal.types.events.output import OutputEvent
        from timbal.types.message import Message

        class PartialStreamAgent(Agent):
            def __call__(self, **kwargs):
                source = super().__call__(**kwargs)

                async def events():
                    async with aclosing(source):
                        async for event in source:
                            if isinstance(event, OutputEvent) and event.path == "desk.llm":
                                yield DeltaEvent(
                                    run_id=event.run_id,
                                    path=event.path,
                                    call_id=event.call_id,
                                    item=TextDelta(id="t", text_delta="Let me check.100002"),
                                )
                            yield event

                return events()

        tts = MockTTS()
        agent = PartialStreamAgent(
            name="desk",
            model=TestModel(responses=[Message.validate("Let me check.10000213197600868032 Done.")]),
        )
        session = VoiceSession(agent=agent, stt=MockSTT(), tts=tts, turn_detector="heuristic")
        await session._run_turn("check")
        assert "".join(tts.synthesized_texts) == "Let me check. Done."


@pytest.mark.parametrize("silent", [True, False])
async def test_first_short_partial_needs_evidence_to_discard(silent: bool) -> None:
    session, _, _ = _make_session([TranscriptEvent(type="partial", text="Sí.")])
    ep = _FakeEndpointer(0.0)
    ep.only_initial_silence = silent
    _arm_vad(session, ep)
    assert session._mic_speech_since_last_commit() is (False if silent else None)
    events = await asyncio.wait_for(_collect_events(session), 5)
    assert [ev.text for ev in events if isinstance(ev, TranscriptPartial)] == ([] if silent else ["Sí."])
    assert session._caller.partial_text == ("" if silent else "Sí.")


async def test_ignored_partial_cannot_replace_the_real_caption() -> None:
    real = "On és la comanda 1002?"
    session, _, _ = _make_session(
        [TranscriptEvent(type="partial", text=t) for t in (real, "Mmm.", "De hecho.", "¡Ah!")]
    )
    _arm_vad(session, _FakeEndpointer(0.0))
    events = await asyncio.wait_for(_collect_events(session), 5)
    assert [ev.text for ev in events if isinstance(ev, TranscriptPartial)] == [real]
    assert session._caller.partial_text == real


async def test_silent_initial_commit_does_not_start_a_reply() -> None:
    session, _, tts = _make_session([TranscriptEvent(type="committed", text="Sí.")])
    ep = _FakeEndpointer(0.0)
    ep.only_initial_silence = True
    _arm_vad(session, ep)
    events = await asyncio.wait_for(_collect_events(session), 5)
    assert not any(isinstance(ev, (SessionError, TranscriptCommitted)) for ev in events)
    assert not session.transcript
    assert not tts.synthesized_texts


@pytest.mark.parametrize("speech", [0.0, 0.032, None])
async def test_short_caption_after_commit_keeps_even_a_single_voiced_frame(speech: float | None) -> None:
    session, _, _ = _make_session([TranscriptEvent(type="partial", text="Sí.")])
    _arm_vad(session, _FakeEndpointer(speech))
    session._caller.settled_at = time.monotonic() - 0.5
    events = await asyncio.wait_for(_collect_events(session), 5)
    assert not any(isinstance(ev, SessionError) for ev in events)
    assert [ev.text for ev in events if isinstance(ev, TranscriptPartial)] == ([] if speech == 0.0 else ["Sí."])
