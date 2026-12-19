"""Smart Turn scores each caller turn on its own audio, not on the turn before it too.

Smart Turn was trained on one utterance left-padded with silence. With the caller's
previous line still in the window it reads short finished replies as unfinished
("Do you open on Sundays?" 0.92 alone, 0.47 with the line before it), and each of
those is a hold of 1.2s or more. Pipecat, which ships the model, scores from the
start of the current turn; so do we, from the turn the session last took.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.voice import (
    AudioInputConfig,
    CommitAction,
    LocalAudioTurnDetector,
    SessionStarted,
    TranscriptEvent,
    TurnMetricsEvent,
    VoiceConfig,
    VoiceSession,
    VoiceSessionEvent,
)
from timbal.voice._heard import UnheardTail
from timbal.voice.eou import AudioEouModel

from .test_predictive_eou import _agent, _stub_tts
from .test_session import DelayedMockSTT, MockTTS
from .test_turn_detection import _state
from .test_voice_events import _texts, _until

# Three caller utterances, each 0.75s of PCM16 at 16 kHz (the detector scores from 0.5s), told apart by their bytes.
FIRST = b"\x11\x11" * 12_000
SECOND = b"\x22\x22" * 12_000
THIRD = b"\x33\x33" * 12_000


class _RecordingEou(AudioEouModel):
    """Audio EOU that keeps every window it is asked to score."""

    def __init__(self, *scores: float) -> None:
        self.scores = list(scores)
        self.windows: list[bytes] = []

    async def predict_complete(self, pcm: bytes, *, sample_rate: int) -> float:  # noqa: ARG002
        self.windows.append(pcm)
        return self.scores.pop(0) if len(self.scores) > 1 else self.scores[0]


class TestLocalDetectorWindow:
    async def _detector(self, *scores: float) -> tuple[LocalAudioTurnDetector, _RecordingEou]:
        model = _RecordingEou(*scores)
        detector = LocalAudioTurnDetector(audio_eou=model)
        await detector.start(AudioInputConfig(sample_rate=16_000))
        return detector, model

    async def test_a_taken_turn_starts_the_next_window(self) -> None:
        detector, model = await self._detector(0.9)
        detector.push_audio(FIRST)
        assert (await detector.on_committed("Where is my parcel?", _state())).action is CommitAction.NEW_TURN
        detector.caller_turn_taken()
        detector.push_audio(SECOND)
        await detector.on_committed("Do you open on Sundays?", _state())
        assert model.windows == [FIRST, SECOND]
        await detector.close()

    async def test_a_held_fragment_stays_in_the_window_with_its_end(self) -> None:
        detector, model = await self._detector(0.1, 0.9)
        detector.push_audio(FIRST)
        held = await detector.on_committed("I was wondering", _state())
        assert held.action is CommitAction.HOLD
        detector.push_audio(SECOND)
        await detector.on_committed("if you open on Sundays.", _state(holding=True, active_user_text="I was wondering"))
        assert model.windows == [FIRST, FIRST + SECOND]
        await detector.close()

    async def test_no_audio_since_the_take_is_no_vote(self) -> None:
        detector, model = await self._detector(0.9)
        detector.push_audio(FIRST)
        detector.caller_turn_taken()
        assert await detector.score_recent_audio() is None
        assert model.windows == []
        await detector.close()

    async def test_the_window_is_the_buffer_when_the_turn_outgrew_it(self) -> None:
        detector, model = await self._detector(0.9)
        detector.caller_turn_taken()
        second = 16_000 * 2
        for _ in range(int(LocalAudioTurnDetector.AUDIO_WINDOW_SECS) + 3):
            detector.push_audio(b"\x44\x44" * (second // 2))
        await detector.score_recent_audio()
        assert len(model.windows[0]) == int(LocalAudioTurnDetector.AUDIO_WINDOW_SECS) * second
        await detector.close()


class _Line:
    """The caller's microphone: the session reads what is put, as it is put."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def audio(self) -> AsyncIterator[bytes]:
        while (chunk := await self.queue.get()) is not None:
            yield chunk


class TestSessionWindow:
    def _session(self, model: _RecordingEou, *replies: str, **kwargs) -> tuple[VoiceSession, DelayedMockSTT]:
        stt = DelayedMockSTT()
        session = VoiceSession(
            agent=Agent(name="window", model=TestModel(responses=list(replies)), tools=[]),
            stt=stt,
            tts=MockTTS(),
            turn_detector=LocalAudioTurnDetector(audio_eou=model),
            vad_endpointing=False,
            **kwargs,
        )
        return session, stt

    async def _call(self, session: VoiceSession, line: _Line, events: list[VoiceSessionEvent]) -> asyncio.Task[None]:
        async def _go() -> None:
            async with aclosing(session.run(line.audio())) as stream:
                async for event in stream:
                    events.append(event)

        task = asyncio.create_task(_go())
        await _until(lambda: any(isinstance(e, SessionStarted) for e in events))
        return task

    async def _say(self, session: VoiceSession, line: _Line, pcm: bytes) -> None:
        heard = session.turn_detector._pcm_end + len(pcm)
        await line.queue.put(pcm)
        await _until(lambda: session.turn_detector._pcm_end >= heard)

    @staticmethod
    async def _answered(session: VoiceSession, events: list[VoiceSessionEvent], reply: str) -> None:
        """``reply`` was said and its turn is over: the caller's next line is a turn of its own, not speech over it.

        The reply's text is out before its turn ends (playback, trace save). A line committed in between is read as
        the caller talking over the agent, which is slower to settle on some CI runners (Windows, Python < 3.13).
        """
        await _until(
            lambda: reply in _texts(events) and not session._is_speaking and not session._active_turn_user_text
        )

    async def _hang_up(self, stt: DelayedMockSTT, line: _Line, call: asyncio.Task[None]) -> None:
        await stt.finish()
        await line.queue.put(None)
        await asyncio.wait_for(call, timeout=5.0)

    async def test_each_turn_is_scored_on_its_own_audio(self) -> None:
        model = _RecordingEou(0.9)
        session, stt = self._session(model, "It is on its way.", "We do.")
        line, events = _Line(), []
        call = await self._call(session, line, events)

        await self._say(session, line, FIRST)
        await stt.inject(TranscriptEvent(type="committed", text="Where is my parcel?"))
        await self._answered(session, events, "It is on its way.")
        await self._say(session, line, SECOND)
        await stt.inject(TranscriptEvent(type="committed", text="Do you open on Sundays?"))
        await _until(lambda: "We do." in _texts(events))

        assert model.windows == [FIRST, SECOND]
        await self._hang_up(stt, line, call)

    async def test_a_hold_is_not_a_taken_turn(self) -> None:
        # The session stamps a hold as a commit it took too; the window must not move for it.
        model = _RecordingEou(0.1, 0.9)
        session, stt = self._session(model, "We do.")
        line, events = _Line(), []
        call = await self._call(session, line, events)

        await self._say(session, line, FIRST)
        await stt.inject(TranscriptEvent(type="committed", text="I was wondering"))
        await _until(lambda: len(model.windows) == 1)
        await self._say(session, line, SECOND)
        await stt.inject(TranscriptEvent(type="committed", text="if you open on Sundays."))
        await _until(lambda: "We do." in _texts(events))

        assert model.windows == [FIRST, FIRST + SECOND]
        assert [e.text for e in session.transcript if e.role == "user"] == ["I was wondering if you open on Sundays."]
        await self._hang_up(stt, line, call)

    async def test_a_confirmed_speculative_turn_starts_the_next_window(self) -> None:
        model = _RecordingEou(0.9)
        session, stt = self._session(model, "We do.", "Not on Saturdays.", speculative_generation=True)
        line, events = _Line(), []
        call = await self._call(session, line, events)

        await self._say(session, line, FIRST)
        await stt.inject(TranscriptEvent(type="eager", text="Do you open on Sundays?", confidence=0.9))
        await _until(lambda: session.speculative_generations_started == 1)
        await stt.inject(TranscriptEvent(type="committed", text="Do you open on Sundays?"))
        await self._answered(session, events, "We do.")
        assert [e.metrics.speculative for e in events if isinstance(e, TurnMetricsEvent)] == [True]
        await self._say(session, line, SECOND)
        await stt.inject(TranscriptEvent(type="committed", text="And on Saturdays?"))
        await _until(lambda: "Not on Saturdays." in _texts(events))

        assert model.windows[-1] == SECOND
        await self._hang_up(stt, line, call)

    async def test_speech_used_up_during_a_hold_keeps_the_fragment(self) -> None:
        model = _RecordingEou(0.1, 0.9)
        session, stt = self._session(model, "We do.")
        line, events = _Line(), []
        call = await self._call(session, line, events)

        await self._say(session, line, FIRST)
        await stt.inject(TranscriptEvent(type="committed", text="I was wondering"))
        await _until(lambda: len(model.windows) == 1 and session._hold_task is not None)
        hold = session._hold_task
        await self._say(session, line, SECOND)
        await stt.inject(TranscriptEvent(type="committed", text="(music playing)"))
        # Ignored, and the hold armed again for the fragment still waiting.
        await _until(lambda: session._hold_task is not hold and session._hold_task is not None)
        assert session._caller.held_text == "I was wondering"
        await self._say(session, line, THIRD)
        await stt.inject(TranscriptEvent(type="committed", text="if you open on Sundays."))
        await _until(lambda: "We do." in _texts(events))

        assert model.windows == [FIRST, FIRST + SECOND + THIRD]
        await self._hang_up(stt, line, call)


class TestFluxVoteWindow:
    """Provider mode keeps its own window for the Smart Turn vote on Flux's eager event."""

    async def _session(self, monkeypatch: pytest.MonkeyPatch) -> tuple[VoiceSession, _RecordingEou]:
        from timbal.server.voice import build_voice_session

        monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
        model = _RecordingEou(0.95)
        # The session loads its vote model in the background: hand it this one, and wait for the load.
        monkeypatch.setattr("timbal.voice.turn_detection._default_audio_eou", lambda: model)
        session, _ = build_voice_session(_agent(), VoiceConfig(predict_during_speech=True), {})
        _stub_tts(session)
        await session._maybe_start_endpointer()
        assert session._predict_audio_load_task is not None
        await asyncio.wait_for(session._predict_audio_load_task, timeout=5.0)
        assert session._predict_audio_model is model
        return session, model

    @staticmethod
    async def _eager(session: VoiceSession, text: str) -> None:
        await session._handle_provider_prediction(TranscriptEvent(type="eager", text=text, confidence=0.9))

    async def test_a_turn_ended_by_flux_starts_the_next_window(self, monkeypatch: pytest.MonkeyPatch) -> None:
        session, model = await self._session(monkeypatch)
        session._push_predict_pcm(FIRST)
        await self._eager(session, "Where is my parcel?")
        await session._handle_provider_commit("Where is my parcel?")
        session._push_predict_pcm(SECOND)
        await self._eager(session, "Do you open on Sundays?")
        assert model.windows == [FIRST, SECOND]

    async def test_an_eager_turn_taken_back_keeps_the_whole_utterance(self, monkeypatch: pytest.MonkeyPatch) -> None:
        session, model = await self._session(monkeypatch)
        session._push_predict_pcm(FIRST)
        await self._eager(session, "Hello there.")
        assert session._eager_unconfirmed == "Hello there."
        await session._handle_provider_prediction(
            TranscriptEvent(type="resumed", text="Hello there, I", confidence=0.1)
        )
        session._push_predict_pcm(SECOND)
        await self._eager(session, "Hello there, I need help.")
        # The caller never stopped: the vote hears the utterance from its start.
        assert model.windows == [FIRST, FIRST + SECOND]

        await session._handle_provider_commit("Hello there, I need help.")
        session._push_predict_pcm(THIRD)
        await self._eager(session, "Thanks.")
        assert model.windows[-1] == THIRD

    async def test_a_turn_a_hold_expiry_starts_on_eager_words_waits_for_end_of_turn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Not started by the eager event itself: the hold it armed expires first. TurnResumed still takes it back.
        session, model = await self._session(monkeypatch)
        session.turn_detector.hold_unfinished_secs = 0.2
        session._push_predict_pcm(FIRST)
        await self._eager(session, "I need it for the")
        assert session._caller.held_text == "I need it for the"
        await _until(lambda: session._caller.held_text is None and session._current_turn_task is not None)
        assert session._eager_turn_task is session._current_turn_task
        await session._handle_provider_prediction(
            TranscriptEvent(type="resumed", text="I need it for the", confidence=0.1)
        )
        session._push_predict_pcm(SECOND)
        await self._eager(session, "I need it for the weekend.")
        assert model.windows == [FIRST, FIRST + SECOND]

    async def test_a_turn_held_behind_a_protected_tool_waits_for_end_of_turn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        session, model = await self._session(monkeypatch)
        session._turn_tool_batch_inflight = 1
        session._turn_tool_batch_mode = "disable_during_tool"
        session._push_predict_pcm(FIRST)
        await self._eager(session, "Cancel my booking.")
        assert session._deferred_user_text == "Cancel my booking."
        # The tool ends: the deferred words start their turn, still on the unconfirmed eager event.
        session._turn_tool_batch_inflight = 0
        session._turn_tool_batch_mode = "allow"
        await _until(lambda: session._current_turn_task is not None and not session._deferred_user_text)
        assert session._eager_turn_task is session._current_turn_task
        await session._handle_provider_prediction(
            TranscriptEvent(type="resumed", text="Cancel my booking", confidence=0.1)
        )
        session._push_predict_pcm(SECOND)
        await self._eager(session, "Cancel my booking for Friday.")
        assert model.windows == [FIRST, FIRST + SECOND]

    async def test_an_eager_acknowledgement_does_not_leave_the_next_hold_unprotected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # "Okay." after a false interruption resumes the reply instead of starting a turn. Nothing of it may move
        # the window later, while the caller's next words are held.
        session, model = await self._session(monkeypatch)
        session.turn_detector.hold_unfinished_secs = 5.0
        session._unheard_tail = UnheardTail("and that is all.", resumable=True)
        session._push_predict_pcm(THIRD)
        await self._eager(session, "Okay.")
        await session._handle_provider_commit("Okay.")
        await _until(lambda: not session._assistant_heard_speaking() and not session.playback.is_playing)
        session._push_predict_pcm(FIRST)
        await self._eager(session, "I want to")
        await session._handle_provider_commit("I want to")
        assert session._caller.held_text == "I want to"
        session._push_predict_pcm(SECOND)
        await self._eager(session, "cancel my booking.")
        # The confirmed hold moved nothing: the vote hears the held words with the ones that finish them.
        assert model.windows[-1].endswith(FIRST + SECOND)
        assert model.windows[-2].endswith(FIRST) and SECOND[:2] not in model.windows[-2]
